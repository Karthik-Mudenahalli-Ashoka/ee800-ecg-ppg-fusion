#!/usr/bin/env python3
"""
Phase 1 preprocessing: MIT-BIH (ECG only) + MIMIC PERform AF / non-AF (ECG+PPG).

Run:   python phase1_preprocess.py --data-root data --out-dir out
Needs: pip install wfdb numpy scipy PyWavelets scikit-learn matplotlib pandas

Put the three downloads (zips or unzipped folders) anywhere under --data-root.
Zips are auto-extracted. Folders named __MACOSX are ignored.

Design choices (documented so you can defend them):
  * Everything resampled to 125 Hz (MIT-BIH 360 -> 125 via polyphase 25/72).
  * ECG: 4th-order Butterworth 0.3 Hz high-pass (SOS, zero-phase) as in xECGArch,
         then wavelet denoising (sym5). Level scaled to 6 for 125 Hz (xECGArch used 8 at
         its higher rate). Soft-thresholding of the finest detail levels only: MY choice.
  * PPG: 3rd-order Butterworth band-pass 0.5-8 Hz (zero-phase).
  * Filtering done on continuous records (so no edge artefacts in windows), then
    10 s non-overlapping windows (1250 samples).
  * Windows dropped if they touch raw NaNs or have a flat channel.
  * Per-window z-score (stored) -- scaling is applied per window, never across patients.
  * Split by PATIENT (StratifiedGroupKFold, 5 folds). Fold 0 is the held-out test fold.
    MIT-BIH records 201 and 202 are the same person -> one group.
  * MIT-BIH labels: window AF if >=90% of window is inside an "(AFIB" rhythm,
    non-AF if 0%, otherwise dropped as ambiguous. Paced records 102,104,107,217 excluded.
  * PERform windows inherit the recording-level label (AF / non-AF).
"""
import argparse, glob, json, os, re, zipfile, warnings
import numpy as np
import pandas as pd
from scipy import signal
import pywt, wfdb
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
FS = 125
WIN = 10 * FS
SEED = 42
MITBIH_EXCLUDE = {"102", "104", "107", "217"}
AAMI = {**{c: "N" for c in "NLRej"}, **{c: "S" for c in "AaJS"},
        **{c: "V" for c in "VE"}, "F": "F", **{c: "Q" for c in "/fQ"}}


# ---------------------------------------------------------------- filters
def hp_ecg(x, fs=FS):
    sos = signal.butter(4, 0.3, "highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)

def wavelet_denoise(x, wavelet="sym5", level=6, n_fine=2):
    """Soft-threshold the n_fine finest detail levels (noise-dominated), universal threshold."""
    coeffs = pywt.wavedec(x, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))
    for i in range(len(coeffs) - n_fine, len(coeffs)):
        coeffs[i] = pywt.threshold(coeffs[i], thr, mode="soft")
    return pywt.waverec(coeffs, wavelet)[: len(x)]

def bp_ppg(x, fs=FS):
    sos = signal.butter(3, [0.5, 8.0], "bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)

def interp_nan(x):
    x = x.astype(float).copy()
    bad = np.isnan(x)
    if bad.all():
        return x, bad
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x, bad

def clean_ecg(x):
    x, bad = interp_nan(x)
    return wavelet_denoise(hp_ecg(x)), bad

def clean_ppg(x):
    x, bad = interp_nan(x)
    return bp_ppg(x), bad

def zscore(w):
    s = w.std()
    return (w - w.mean()) / (s if s > 1e-8 else 1.0)

def is_flat(w, tol=1e-6):
    return w.std() < tol


# ---------------------------------------------------------------- io
def unzip_all(root):
    for z in glob.glob(os.path.join(root, "**", "*.zip"), recursive=True):
        dest = os.path.splitext(z)[0] + "_unzipped"
        if not os.path.isdir(dest):
            print("extracting", z)
            with zipfile.ZipFile(z) as f:
                f.extractall(dest)

def find_headers(root):
    return [h for h in glob.glob(os.path.join(root, "**", "*.hea"), recursive=True)
            if "__MACOSX" not in h]

def pick(names, prefix):
    for i, n in enumerate(names):
        if n.upper().startswith(prefix):
            return i
    return None


# ---------------------------------------------------------------- MIT-BIH
def rhythm_mask(ann, n_samples):
    """Boolean per-sample mask: inside an (AFIB rhythm segment (original sample rate)."""
    mask = np.zeros(n_samples, bool)
    idx = [(s, (a or "").strip("\x00")) for s, a, sym in
           zip(ann.sample, ann.aux_note, ann.symbol) if sym == "+"]
    for k, (s, note) in enumerate(idx):
        e = idx[k + 1][0] if k + 1 < len(idx) else n_samples
        if note == "(AFIB":
            mask[s:e] = True
    return mask

def process_mitdb(hea):
    base = hea[:-4]
    rec_id = os.path.basename(base)
    if rec_id in MITBIH_EXCLUDE:
        return None
    rec = wfdb.rdrecord(base)
    ann = wfdb.rdann(base, "atr")
    ch = pick(rec.sig_name, "MLII")
    if ch is None:
        return None           # 3 records use V5 only; skipped for lead consistency
    x = rec.p_signal[:, ch]
    mask = rhythm_mask(ann, len(x))
    # AAMI beat counts
    beats = {k: 0 for k in "NSVFQ"}
    for sym in ann.symbol:
        if sym in AAMI:
            beats[AAMI[sym]] += 1
    # resample 360 -> 125
    xr = signal.resample_poly(x, 25, 72)
    mr = signal.resample_poly(mask.astype(float), 25, 72) > 0.5
    n = min(len(xr), len(mr))
    xr, mr = xr[:n], mr[:n]
    ecg, bad = clean_ecg(xr)
    W, L, kept, dropped = [], [], 0, 0
    for s in range(0, n - WIN + 1, WIN):
        w = ecg[s:s + WIN]
        frac = mr[s:s + WIN].mean()
        if bad[s:s + WIN].any() or is_flat(w):
            dropped += 1; continue
        if frac >= 0.9: lab = 1
        elif frac == 0: lab = 0
        else: dropped += 1; continue
        W.append(zscore(w)); L.append(lab); kept += 1
    group = "mitdb_201_202" if rec_id in ("201", "202") else f"mitdb_{rec_id}"
    return dict(rec=rec_id, group=group, ecg=np.array(W, np.float32),
                y=np.array(L, np.int8), beats=beats, dropped=dropped,
                raw=(xr[: 20 * FS], ecg[: 20 * FS]))


# ---------------------------------------------------------------- PERform
def process_perform(hea, label):
    base = hea[:-4]
    rec_id = os.path.basename(base)
    rec = wfdb.rdrecord(base)
    ci, pi = pick(rec.sig_name, "ECG"), pick(rec.sig_name, "PPG")
    if ci is None or pi is None:
        return None
    fs = int(round(rec.fs))
    e, p = rec.p_signal[:, ci], rec.p_signal[:, pi]
    if fs != FS:
        raise RuntimeError(f"{rec_id}: fs={fs}, expected {FS}")
    ecg, bad_e = clean_ecg(e)
    ppg, bad_p = clean_ppg(p)
    bad = bad_e | bad_p
    n = len(ecg)
    E, P, kept, dropped = [], [], 0, 0
    for s in range(0, n - WIN + 1, WIN):
        we, wp = ecg[s:s + WIN], ppg[s:s + WIN]
        if bad[s:s + WIN].any() or is_flat(we) or is_flat(wp):
            dropped += 1; continue
        E.append(zscore(we)); P.append(zscore(wp)); kept += 1
    return dict(rec=rec_id, group=f"perform_{rec_id}", ecg=np.array(E, np.float32),
                ppg=np.array(P, np.float32), y=np.full(kept, label, np.int8),
                dropped=dropped, raw=(np.nan_to_num(e[: 20 * FS]), ecg[: 20 * FS],
                                      np.nan_to_num(p[: 20 * FS]), ppg[: 20 * FS]))


# ---------------------------------------------------------------- splitting
def make_folds(groups, y_rec, k=5):
    """Patient-level stratified folds. One row per patient -> fold id."""
    df = pd.DataFrame({"g": groups, "y": y_rec})
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    fold = {}
    for f, (_, te) in enumerate(sgkf.split(df, df.y, groups=df.g)):
        for g in df.g.iloc[te]:
            fold[g] = f
    return fold

def assign(parts, k=5):
    # patient label = majority label (used for stratification only)
    gl = {}
    for r in parts:
        gl[r["group"]] = int(round(r["y"].mean())) if len(r["y"]) else 0
    groups = list(gl)
    fold = make_folds(groups, [gl[g] for g in groups], k)
    return np.concatenate([np.full(len(r["y"]), fold[r["group"]], np.int8) for r in parts]), fold


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="out")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    unzip_all(a.data_root)
    heas = sorted(find_headers(a.data_root))
    mit = [h for h in heas if re.fullmatch(r"\d{3}", os.path.basename(h)[:-4]) and "mit" in h.lower()]
    per_af = [h for h in heas if "mimic_perform_af_" in os.path.basename(h) and "non" not in h.lower()]
    per_non = [h for h in heas if "mimic_perform_non_af_" in os.path.basename(h)]
    print(f"headers: MIT-BIH={len(mit)}  PERform AF={len(per_af)}  non-AF={len(per_non)}")
    if not (mit and per_af and per_non):
        raise SystemExit(
            f"\nNo/incomplete data found under '{os.path.abspath(a.data_root)}'.\n"
            "Put the three zips (MIT-BIH, PERform AF wfdb, PERform non-AF wfdb) in that folder,\n"
            "or point --data-root at the folder that contains them (e.g. --data-root .).")

    # ---- MIT-BIH
    mp = [r for r in (process_mitdb(h) for h in mit) if r is not None and len(r["y"])]
    fold_m_arr, fold_m = assign(mp)
    mit_out = dict(
        ecg=np.concatenate([r["ecg"] for r in mp]),
        y=np.concatenate([r["y"] for r in mp]),
        fold=fold_m_arr,
        patient=np.concatenate([[r["group"]] * len(r["y"]) for r in mp]))
    np.savez_compressed(os.path.join(a.out_dir, "mitdb_windows.npz"), **mit_out)

    # ---- PERform
    pp = [r for r in (process_perform(h, 1) for h in per_af) if r is not None]
    pp += [r for r in (process_perform(h, 0) for h in per_non) if r is not None]
    pp = [r for r in pp if len(r["y"])]
    fold_p_arr, fold_p = assign(pp)
    per_out = dict(
        ecg=np.concatenate([r["ecg"] for r in pp]),
        ppg=np.concatenate([r["ppg"] for r in pp]),
        y=np.concatenate([r["y"] for r in pp]),
        fold=fold_p_arr,
        patient=np.concatenate([[r["group"]] * len(r["y"]) for r in pp]))
    np.savez_compressed(os.path.join(a.out_dir, "perform_windows.npz"), **per_out)

    # ---- integrity checks
    for name, d in (("mitdb", mit_out), ("perform", per_out)):
        for f in range(5):
            tr = set(d["patient"][d["fold"] != f]); te = set(d["patient"][d["fold"] == f])
            assert not (tr & te), f"{name}: patient overlap in fold {f}"
        assert np.isfinite(d["ecg"]).all()
    print("OK: no patient appears in both train and test for any fold.")

    # ---- summaries
    rows = []
    for r in mp:
        rows.append(dict(dataset="mitdb", patient=r["group"], fold=fold_m[r["group"]],
                         windows=len(r["y"]), af=int(r["y"].sum()), non_af=int((r["y"] == 0).sum()),
                         dropped=r["dropped"], **{f"beats_{k}": v for k, v in r["beats"].items()}))
    for r in pp:
        rows.append(dict(dataset="perform", patient=r["group"], fold=fold_p[r["group"]],
                         windows=len(r["y"]), af=int(r["y"].sum()), non_af=int((r["y"] == 0).sum()),
                         dropped=r["dropped"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "per_patient_summary.csv"), index=False)
    summ = {}
    for ds, d in (("mitdb", mit_out), ("perform", per_out)):
        summ[ds] = dict(
            patients=int(len(set(d["patient"]))), windows=int(len(d["y"])),
            af_windows=int(d["y"].sum()), non_af_windows=int((d["y"] == 0).sum()),
            test_fold0_patients=int(len(set(d["patient"][d["fold"] == 0]))),
            test_fold0_windows=int((d["fold"] == 0).sum()))
    json.dump(summ, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))

    # ---- plots
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(20 * FS) / FS
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    r = mp[0]["raw"]
    ax[0].plot(t[:len(r[0])], r[0], lw=.8, color="#888", label="raw (resampled)")
    ax[0].plot(t[:len(r[1])], r[1], lw=.8, color="#1f6feb", label="cleaned")
    ax[0].set_title(f"MIT-BIH {mp[0]['rec']}: ECG"); ax[0].legend(frameon=False)
    r = pp[0]["raw"]
    ax[1].plot(t[:len(r[2])], (r[2] - np.nanmean(r[2])) / (np.nanstd(r[2]) + 1e-9), lw=.8, color="#888", label="raw PPG")
    ax[1].plot(t[:len(r[3])], r[3] / (np.std(r[3]) + 1e-9), lw=.8, color="#d4570e", label="cleaned PPG")
    ax[1].set_title(f"PERform {pp[0]['rec']}: PPG"); ax[1].set_xlabel("seconds"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "raw_vs_cleaned.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for a_, (ds, d) in zip(ax, (("MIT-BIH", mit_out), ("PERform", per_out))):
        a_.bar(["non-AF", "AF"], [int((d["y"] == 0).sum()), int(d["y"].sum())], color=["#6b7280", "#1f6feb"])
        a_.set_title(f"{ds}: 10 s windows"); a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "class_counts.png"), dpi=150); plt.close(fig)
    print("saved to", a.out_dir)

if __name__ == "__main__":
    main()
