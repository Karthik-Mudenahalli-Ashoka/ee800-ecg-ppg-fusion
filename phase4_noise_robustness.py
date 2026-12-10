#!/usr/bin/env python3
"""
Phase 4: noise robustness of ECG-only, PPG-only and fused AF detection, and the fusion gate.

Put this file in the same folder as phase1_preprocess.py, phase2b_rhythm_features.py and
phase3_gated_fusion.py (it imports from them).  Run from your 'data' folder:

    python phase4_noise_robustness.py --windows out/perform_windows.npz --data-root . --out-dir results_4

Needs: torch numpy scipy pandas scikit-learn matplotlib wfdb  (takes roughly 10-20 minutes)

What it does
  * Trains every model on CLEAN training folds only (patient-level folds from Phase 1):
        ECG-only GB, PPG-only GB, fusion GB (feature concat), gated neural fusion (GMU, with modality dropout).
  * Corrupts only the HELD-OUT test windows, then re-runs the same cleaning pipeline and feature extraction:
        - ECG noise: REAL noise from the MIT-BIH Noise Stress Test DB (bw = baseline wander,
          em = electrode motion, ma = muscle artefact), scaled to SNR = 24, 18, 12, 6, 0, -6 dB.
        - PPG noise: wrist-motion artefact built from the 3-axis ACCELEROMETER channels of the
          IEEE SPC 2015 / TROIKA data (IEEEPPG_*.ts), band-limited to 0.5-8 Hz, randomly mixed across axes,
          scaled to the same SNR levels.  (My modelling choice: motion enters PPG additively via acceleration.)
        - BOTH: ECG electrode-motion noise + PPG motion noise at the same SNR.
  * Reports AUROC (mean +- std over 5 folds) per model and condition, and the mean ECG-gate value,
    where gate 1 = "trust ECG", 0 = "trust PPG".
  * Writes robustness_metrics.csv, robustness_summary.md and three PNG plots.
SNR here is signal variance / noise variance of the z-scored 10 s window (my definition).
"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
from scipy import signal
import torch, torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from phase1_preprocess import hp_ecg, wavelet_denoise, bp_ppg, zscore
from phase2b_rhythm_features import feats
from phase3_gated_fusion import GMU

warnings.filterwarnings("ignore")
FS, WIN, K = 125, 1250, 5
SNRS = [24, 18, 12, 6, 0, -6]


# ------------------------------------------------------------------ noise banks
def load_nstdb(root):
    import wfdb
    bank = {}
    for n in ("bw", "em", "ma"):
        hits = [h for h in glob.glob(os.path.join(root, "**", n + ".hea"), recursive=True)
                if "__MACOSX" not in h]
        if not hits:
            continue
        rec = wfdb.rdrecord(hits[0][:-4])
        x = signal.resample_poly(rec.p_signal[:, 0].astype(float), 25, 72)   # 360 -> 125 Hz
        bank[n] = x[np.isfinite(x)]
    return bank


def load_ts_accel(root, max_series=1500):
    hits = [h for h in glob.glob(os.path.join(root, "**", "IEEEPPG_TRAIN.ts"), recursive=True)
            if "__MACOSX" not in h]
    if not hits:
        return None
    acc, ppg = [], []
    with open(hits[0]) as f:
        started = False
        for line in f:
            if not started:
                started = line.strip().lower().startswith("@data"); continue
            parts = line.strip().split(":")
            if len(parts) < 5:
                continue
            dims = [np.array(p.split(","), float) for p in parts[:5]]   # dims 0-1 PPG, 2-4 accel
            ppg.append(dims[0]); acc.append(np.stack(dims[2:5]))
            if len(acc) >= max_series:
                break
    acc = np.stack(acc)                                                  # (N, 3, L)
    print(f"IEEEPPG: {len(acc)} series, length {acc.shape[2]}; "
          f"sanity: mean |PPG-ch0 corr with accel-x| = {abs(np.corrcoef(ppg[0], acc[0, 0])[0, 1]):.2f}")
    return acc


def scale_to_snr(noise, snr_db):
    noise = noise - noise.mean()
    sd = noise.std()
    target_sd = np.sqrt(1.0 / (10 ** (snr_db / 10)))        # clean windows are z-scored (variance 1)
    return noise / (sd if sd > 1e-9 else 1.0) * target_sd


def ecg_noise_window(rng, rec):
    s = rng.randint(0, len(rec) - WIN)
    return rec[s:s + WIN]

def ppg_noise_window(rng, acc):
    i = rng.randint(len(acc)); w = rng.randn(3)
    n = signal.sosfiltfilt(signal.butter(3, [0.5, 8], "bandpass", fs=FS, output="sos"),
                           (w[:, None] * acc[i]).sum(0))
    return np.concatenate([n, n[::-1]])[:WIN]               # mirror to reach 1250 samples


def corrupt_ecg(X, rec, snr, seed):
    rng = np.random.RandomState(seed); out = np.empty_like(X)
    for i, w in enumerate(X):
        z = w + scale_to_snr(ecg_noise_window(rng, rec), snr)
        out[i] = zscore(wavelet_denoise(hp_ecg(z))).astype(np.float32)   # same cleaning as Phase 1
    return out

def corrupt_ppg(X, acc, snr, seed):
    rng = np.random.RandomState(seed); out = np.empty_like(X)
    for i, w in enumerate(X):
        z = w + scale_to_snr(ppg_noise_window(rng, acc), snr)
        out[i] = zscore(bp_ppg(z)).astype(np.float32)
    return out


# ------------------------------------------------------------------ models
def fit_gmu(Fe, Fp, y, tr, va, seed, md=0.15):
    torch.manual_seed(seed); np.random.seed(seed)
    mu_e, sd_e = Fe[tr].mean(0), Fe[tr].std(0) + 1e-6
    mu_p, sd_p = Fp[tr].mean(0), Fp[tr].std(0) + 1e-6
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    ze, zp, yt = T((Fe - mu_e) / sd_e), T((Fp - mu_p) / sd_p), T(y)
    ones = torch.ones(len(y), 1)
    m = GMU(Fe.shape[1]); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2)
    pw = torch.tensor((y[tr] == 0).sum() / max(y[tr].sum(), 1), dtype=torch.float32)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw); tri = np.where(tr)[0]; best, bs, bad = 1e9, None, 0
    for ep in range(200):
        m.train(); perm = np.random.permutation(tri)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; d = torch.rand(len(b))
            de = (d < md).float().unsqueeze(1); dp = ((d >= md) & (d < 2 * md)).float().unsqueeze(1)
            me, mp = 1 - de, 1 - dp
            lg, _ = m(ze[b] * me, zp[b] * mp, me, mp)
            opt.zero_grad(); lf(lg, yt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            lv, _ = m(ze[va], zp[va], ones[va], ones[va])
            vl = nn.functional.binary_cross_entropy_with_logits(lv, yt[va], pos_weight=pw).item()
        if vl < best - 1e-4: best, bad = vl, 0; bs = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 15: break
    m.load_state_dict(bs); m.eval()
    def predict(Fe2, Fp2):
        with torch.no_grad():
            a, b = T((Fe2 - mu_e) / sd_e), T((Fp2 - mu_p) / sd_p); o = torch.ones(len(a), 1)
            lg, g = m(a, b, o, o)
        return torch.sigmoid(lg).numpy(), g.numpy()
    return predict


def gb(F, y, mask):
    w = np.where(y[mask] == 1, (y[mask] == 0).sum() / y[mask].sum(), 1.0)
    return GradientBoostingClassifier(n_estimators=150, max_depth=2, subsample=.8,
                                      random_state=0).fit(F[mask], y[mask], sample_weight=w)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz")
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--out-dir", default="results_4")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    W = np.load(a.windows)
    ecg, ppg = W["ecg"].astype(np.float32), W["ppg"].astype(np.float32)
    y, fold = W["y"].astype(np.float32), W["fold"]

    # unzip anything not yet extracted (NSTDB zip)
    import zipfile
    for z in glob.glob(os.path.join(a.data_root, "**", "*.zip"), recursive=True):
        if "noise" in os.path.basename(z).lower() or "nstdb" in os.path.basename(z).lower():
            dest = os.path.splitext(z)[0] + "_unzipped"
            if not os.path.isdir(dest):
                print("extracting", z); zipfile.ZipFile(z).extractall(dest)
    nst = load_nstdb(a.data_root); acc = load_ts_accel(a.data_root)
    print("NSTDB noise records found:", sorted(nst) or "NONE", "| accel bank:", "yes" if acc is not None else "NONE")
    conds = [("clean", "none", None)]
    for n in sorted(nst):
        conds += [(f"ECG noise: {n}", n, s) for s in SNRS]
    if acc is not None:
        conds += [("PPG motion", "motion", s) for s in SNRS]
    if acc is not None and "em" in nst:
        conds += [("BOTH: ECG em + PPG motion", "both", s) for s in SNRS]
    if len(conds) == 1:
        raise SystemExit("No noise data found under --data-root (need NSTDB zip and/or IEEEPPG_TRAIN.ts).")

    Fe0, Fp0 = feats(ecg, "ecg"), feats(ppg, "ppg")
    rows = []
    for f in range(K):
        te = fold == f; va = fold == (f + 1) % K; tr = ~(te | va); trv = ~te
        m_e, m_p = gb(Fe0, y, trv), gb(Fp0, y, trv)
        m_f = gb(np.hstack([Fe0, Fp0]), y, trv)
        gm = [fit_gmu(Fe0, Fp0, y, tr, va, 100 * f + s) for s in range(a.seeds)]
        Xe_t, Xp_t, yt = ecg[te], ppg[te], y[te]
        for ci, (name, kind, snr) in enumerate(conds):
            seed = 1000 * f + ci
            Xe, Xp = Xe_t, Xp_t
            if kind in nst: Xe = corrupt_ecg(Xe_t, nst[kind], snr, seed)
            if kind == "motion": Xp = corrupt_ppg(Xp_t, acc, snr, seed)
            if kind == "both":
                Xe = corrupt_ecg(Xe_t, nst["em"], snr, seed); Xp = corrupt_ppg(Xp_t, acc, snr, seed + 7)
            Fe = feats(Xe, "ecg") if Xe is not Xe_t else Fe0[te]
            Fp = feats(Xp, "ppg") if Xp is not Xp_t else Fp0[te]
            outs = {"ECG-only (GB)": m_e.predict_proba(Fe)[:, 1], "PPG-only (GB)": m_p.predict_proba(Fp)[:, 1],
                    "Fusion (GB)": m_f.predict_proba(np.hstack([Fe, Fp]))[:, 1]}
            pg = [g(Fe, Fp) for g in gm]
            outs["Gated fusion (NN)"] = np.mean([p for p, _ in pg], 0); gate = float(np.mean([g for _, g in pg]))
            for mname, p in outs.items():
                rows.append(dict(condition=name, snr_db=np.nan if snr is None else snr, fold=f, model=mname,
                                 auroc=roc_auc_score(yt, p),
                                 gate_ecg=gate if mname.startswith("Gated") else np.nan))
        print(f"fold {f} done", flush=True)

    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out_dir, "robustness_metrics.csv"), index=False)
    agg = df.groupby(["condition", "snr_db", "model"], dropna=False).agg(
        auroc=("auroc", "mean"), sd=("auroc", "std"), gate=("gate_ecg", "mean")).reset_index()
    L = ["| Condition | SNR dB | ECG-only | PPG-only | Fusion GB | Gated NN | ECG gate |", "|" + "---|" * 7]
    order = [c[0] for c in conds]
    for cname in dict.fromkeys(order):
        sub = agg[agg.condition == cname]
        for snr in sorted(sub.snr_db.unique(), key=lambda v: 0 if np.isnan(v) else -v):
            r = sub[sub.snr_db.isna()] if np.isnan(snr) else sub[sub.snr_db == snr]
            g = lambda m: r[r.model == m].iloc[0]
            L.append(f"| {cname} | {'-' if np.isnan(snr) else int(snr)} | "
                     + " | ".join(f"{g(m).auroc:.3f}" for m in ("ECG-only (GB)", "PPG-only (GB)", "Fusion (GB)", "Gated fusion (NN)"))
                     + f" | {g('Gated fusion (NN)').gate:.2f} |")
    open(os.path.join(a.out_dir, "robustness_summary.md"), "w").write("\n".join(L) + "\n"); print("\n" + "\n".join(L))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"ECG-only (GB)": "#0072B2", "PPG-only (GB)": "#D55E00", "Fusion (GB)": "#009E73", "Gated fusion (NN)": "#CC79A7"}
    clean = agg[agg.condition == "clean"].set_index("model").auroc
    for cname in dict.fromkeys(order):
        if cname == "clean": continue
        sub = agg[agg.condition == cname]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for m, c in col.items():
            s = sub[sub.model == m].sort_values("snr_db")
            ax[0].errorbar(s.snr_db, s.auroc, yerr=s.sd, color=c, marker="o", lw=1.8, capsize=2, label=m)
        ax[0].set_xlabel("SNR (dB)  <- noisier"); ax[0].set_ylabel("AUROC"); ax[0].set_title(cname)
        ax[0].legend(frameon=False, fontsize=8); ax[0].spines[["top", "right"]].set_visible(False)
        s = sub[sub.model == "Gated fusion (NN)"].sort_values("snr_db")
        ax[1].plot(s.snr_db, s.gate, color="#CC79A7", marker="o", lw=1.8)
        ax[1].axhline(0.5, color="#999", ls=":"); ax[1].set_ylim(0, 1)
        ax[1].set_xlabel("SNR (dB)"); ax[1].set_ylabel("gate  (1 = trust ECG, 0 = trust PPG)")
        ax[1].set_title("Where does the gate look?"); ax[1].spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "robustness_" + cname.replace(":", "").replace(" ", "_").replace("+", "plus") + ".png"), dpi=150)
        plt.close(fig)
    print("\nsaved to", a.out_dir)

if __name__ == "__main__":
    main()
