#!/usr/bin/env python3
"""
Phase 9: beat level fusion. ECG and PPG check each other beat by beat before we compute rhythm features.

Why: noise puts fake beats into each sensor, but at different moments. A real heartbeat shows up in the
ECG and then, a short and fairly steady delay later, as a pulse in the PPG. So for every ECG beat we look
for a PPG pulse at the usual delay of that window. Beats confirmed by both sensors are kept, the rest are
thrown out. The rhythm features computed from the confirmed beats can be cleaner than either sensor alone,
which is the one way fusion can beat the best single sensor.

New features per window (16):
  14 rhythm features computed from intervals between confirmed beats (same formulas as phase 2b)
  share of ECG beats that were confirmed
  share of PPG pulses that were used to confirm a beat

Two new models, decided BEFORE looking at any result:
  - Fusion GB + cross check   (main model: 28 old rhythm features + 16 new ones)
  - Cross check GB            (only the 16 new features, to see if the cleaned beats alone are better)

Everything else is the same as phase 5 and phase 8: same folds, same training noise and copies (seed 7),
same test noise seeds. Old models come from results_5b/predictions.npz, so the comparison is paired.
Nothing is tuned on the test results.

Put it in the same folder as the other phase files. Run from your 'data' folder:

    python phase9_crosschecked_beats.py --windows out/perform_windows.npz --data-root . \
        --pred results_5b/predictions.npz --out-dir results_9

Takes about as long as phase 8.
"""
import argparse, glob, os, warnings, zipfile
import numpy as np
from scipy.signal import find_peaks

from phase2b_rhythm_features import feats, detect_r_peaks, sample_entropy
from phase4_noise_robustness import load_nstdb, corrupt_ecg, corrupt_ppg, gb, SNRS, K
from phase4b_noise_aware import find, make_augmented, read_ts_accel
from phase5_final_evaluation import auc

warnings.filterwarnings("ignore")
FS = 125
TOL = 0.10        # a PPG pulse must be within 0.10 s of the usual gap of this window


def features_from_beats(beats):
    # same 14 rhythm features as phase 2b, but from a given list of beat times (in samples)
    # only intervals between two neighbouring confirmed beats are used
    f = np.zeros(14, np.float32)
    f[0] = len(beats)
    if len(beats) < 6:
        return f
    rr = np.diff(beats) / FS
    rr = rr[(rr > 0.25) & (rr < 2.0)]
    if len(rr) < 5:
        return f
    d = np.diff(rr); m = rr.mean(); sd = rr.std()
    sd1 = np.std(d) / np.sqrt(2); sd2 = np.sqrt(max(2 * sd ** 2 - sd1 ** 2, 0))
    t = ((rr[1:-1] > rr[:-2]) & (rr[1:-1] > rr[2:])) | ((rr[1:-1] < rr[:-2]) & (rr[1:-1] < rr[2:]))
    h, _ = np.histogram(rr / m, bins=np.linspace(0.4, 1.6, 13)); p = h / max(h.sum(), 1); p = p[p > 0]
    f[:] = [len(beats), m, sd / m, np.sqrt((d ** 2).mean()) / m, (np.abs(d) > 0.05).mean(),
            (np.abs(d) > 0.02).mean(), np.median(np.abs(rr - np.median(rr))) / np.median(rr),
            sd1 / m, sd1 / (sd2 + 1e-9), t.mean(), -(p * np.log(p)).sum(),
            sample_entropy(rr / m), (np.abs(d) / m > 0.15).mean(), 60.0 / m]
    return f


def cross_check(e, p):
    # returns 16 features for one window
    r = detect_r_peaks(e)
    s, _ = find_peaks(p, distance=int(.3 * FS), prominence=.4)
    out = np.zeros(16, np.float32)
    if len(r) < 4 or len(s) < 4:
        return out

    # the gap between an ECG beat and its PPG pulse is not known in advance (in MIMIC the two
    # channels can be shifted by a device delay), so we measure it in each window: look at every
    # ECG beat to PPG pulse gap between -1.5 and +1.5 s and take the most common one
    gaps = (s[None, :] - r[:, None]) / FS
    near = gaps[np.abs(gaps) < 1.5]
    if len(near) < 4:
        return out
    hist, edges = np.histogram(near, bins=np.arange(-1.5, 1.5001, 0.04))
    b = np.argmax(hist)
    usual = np.median(near[(near >= edges[b] - 0.04) & (near < edges[b + 1] + 0.04)])

    # for each ECG beat, the PPG pulse closest to the usual gap
    match = np.full(len(r), -1); delay = np.full(len(r), np.nan)
    for i, x in enumerate(r):
        j = np.argmin(np.abs((s - x) / FS - usual))
        match[i] = j; delay[i] = (s[j] - x) / FS
    ok = np.abs(delay - usual) < TOL

    # a PPG pulse may confirm only one ECG beat
    used = set()
    for i in range(len(r)):
        if ok[i]:
            if match[i] in used:
                ok[i] = False
            else:
                used.add(match[i])

    # keep runs of confirmed beats; intervals that jump over a removed beat are not used
    beats = r[ok]
    feats14 = np.zeros(14, np.float32)
    if ok.sum() >= 6:
        idx = np.where(ok)[0]
        rr_ok = np.diff(idx) == 1                       # neighbours in the original ECG beat list
        # rebuild a beat list where only clean neighbouring pairs give intervals
        keep_rr = np.diff(beats)[rr_ok]
        fake = np.concatenate([[0], np.cumsum(keep_rr)]) if len(keep_rr) else np.array([0])
        feats14 = features_from_beats(fake)
        feats14[0] = ok.sum()                           # number of confirmed beats
    out[:14] = feats14
    out[14] = ok.mean()                                 # share of ECG beats confirmed
    out[15] = len(used) / len(s)                        # share of PPG pulses used
    return out


def xfeats(E, P):
    return np.array([cross_check(e, p) for e, p in zip(E, P)], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz")
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--pred", default="results_5b/predictions.npz")
    ap.add_argument("--out-dir", default="results_9")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    W = np.load(a.windows)
    ecg, ppg = W["ecg"].astype(np.float32), W["ppg"].astype(np.float32)
    y, fold, pat = W["y"].astype(np.float32), W["fold"], W["patient"]
    yi = y.astype(int)
    N = len(y)

    # noise banks, same split as phase 5
    for z in glob.glob(os.path.join(a.data_root, "**", "*.zip"), recursive=True):
        if "noise" in os.path.basename(z).lower() or "nstdb" in os.path.basename(z).lower():
            dest = os.path.splitext(z)[0] + "_unzipped"
            if not os.path.isdir(dest):
                zipfile.ZipFile(z).extractall(dest)
    full = load_nstdb(a.data_root)
    assert set(full) == {"bw", "em", "ma"}, f"need bw/em/ma, found {sorted(full)}"
    nst_tr = {k: v[: int(.6 * len(v))] for k, v in full.items()}
    nst_te = {k: v[int(.6 * len(v)):] for k, v in full.items()}
    p_tr, p_te = find(a.data_root, "IEEEPPG_TRAIN.ts"), find(a.data_root, "IEEEPPG_TEST.ts")
    assert p_tr, "IEEEPPG_TRAIN.ts not found"
    acc_tr = read_ts_accel(p_tr)
    if p_te:
        acc_te = read_ts_accel(p_te)
    else:
        h = len(acc_tr) // 2
        acc_te, acc_tr = acc_tr[h:], acc_tr[:h]

    # same condition list and order as phase 5 (the seeds depend on the order)
    conds = [("clean", "none", None)]
    conds += [(f"ECG noise: {t}", t, s) for t in ("bw", "em", "ma") for s in SNRS]
    conds += [("PPG motion", "motion", s) for s in SNRS] + [("BOTH: ECG em + PPG motion", "both", s) for s in SNRS]
    NC = len(conds)

    old = np.load(a.pred, allow_pickle=True)
    old_preds = old["preds"]; names = list(old["models"])
    assert old_preds.shape[0] == NC and old_preds.shape[2] == N, "predictions.npz does not match these windows"
    assert np.array_equal(old["y"].astype(int), yi), "labels in predictions.npz do not match the windows file"
    i_f, i_g = names.index("Fusion GB (noise-aware)"), names.index("Gated NN softmax (noise-aware)")
    i_en, i_pn = names.index("ECG-only (noise-aware GB)"), names.index("PPG-only (noise-aware GB)")

    print("computing clean features ...", flush=True)
    Fe0, Fp0, X0 = feats(ecg, "ecg"), feats(ppg, "ppg"), xfeats(ecg, ppg)
    share = X0[:, 14].mean() * 100
    print(f"clean windows: on average {share:.0f}% of ECG beats confirmed by the PPG", flush=True)
    if share < 70:
        print("  WARNING: the cross check is not matching beats on clean data, results will not mean much")
    print("building corrupted training copies ...", flush=True)
    Ea, Pa = make_augmented(ecg, ppg, nst_tr, acc_tr, a.copies, seed=7)
    Fe_all = np.vstack([Fe0, feats(Ea, "ecg")])
    Fp_all = np.vstack([Fp0, feats(Pa, "ppg")])
    X_all = np.vstack([X0, xfeats(Ea, Pa)])
    y_all = np.tile(y, 1 + a.copies)
    fold_all = np.tile(fold, 1 + a.copies)

    NEW = ["Fusion GB + cross check", "Cross check GB"]
    preds = np.full((NC, 2, N), np.nan)
    confirmed = np.full((NC, N), np.nan)
    sanity = []

    for f in range(K):
        te = fold == f
        trv_a = fold_all != f
        m_main = gb(np.hstack([Fe_all, Fp_all, X_all]), y_all, trv_a)
        m_x = gb(X_all, y_all, trv_a)
        m_old = gb(np.hstack([Fe_all, Fp_all]), y_all, trv_a)      # old Fusion GB, only for the sanity check

        Xe_t, Xp_t = ecg[te], ppg[te]
        for ci, (name, kind, snr) in enumerate(conds):
            seed = 1000 * f + ci
            Xe, Xp = Xe_t, Xp_t
            if kind in nst_te:
                Xe = corrupt_ecg(Xe_t, nst_te[kind], snr, seed)
            if kind == "motion":
                Xp = corrupt_ppg(Xp_t, acc_te, snr, seed)
            if kind == "both":
                Xe = corrupt_ecg(Xe_t, nst_te["em"], snr, seed)
                Xp = corrupt_ppg(Xp_t, acc_te, snr, seed + 7)
            Fe = feats(Xe, "ecg") if Xe is not Xe_t else Fe0[te]
            Fp = feats(Xp, "ppg") if Xp is not Xp_t else Fp0[te]
            X = xfeats(Xe, Xp) if (Xe is not Xe_t or Xp is not Xp_t) else X0[te]

            preds[ci, 0, te] = m_main.predict_proba(np.hstack([Fe, Fp, X]))[:, 1]
            preds[ci, 1, te] = m_x.predict_proba(X)[:, 1]
            confirmed[ci, te] = X[:, 14]
            redo = m_old.predict_proba(np.hstack([Fe, Fp]))[:, 1]
            sanity.append(np.max(np.abs(redo - old_preds[ci, i_f, te])))
        print(f"fold {f} done", flush=True)

    np.savez_compressed(os.path.join(a.out_dir, "predictions_crosscheck.npz"), preds=preds, confirmed=confirmed,
                        models=np.array(NEW), y=y, fold=fold, patient=pat)

    allp = {"ECG only (noise aware)": old_preds[:, i_en], "PPG only (noise aware)": old_preds[:, i_pn],
            "Fusion GB": old_preds[:, i_f], "Gated NN": old_preds[:, i_g],
            NEW[0]: preds[:, 0], NEW[1]: preds[:, 1]}
    keys = list(allp)
    point = {k: np.array([auc(yi, allp[k][ci]) for ci in range(NC)]) for k in keys}

    pats = np.unique(pat)
    idxs = [np.where(pat == p)[0] for p in pats]
    rng = np.random.RandomState(1)
    boots = {k: np.full((a.boot, NC), np.nan) for k in keys}
    for r in range(a.boot):
        pick = rng.randint(len(pats), size=len(pats))
        ix = np.concatenate([idxs[i] for i in pick])
        for k in keys:
            for ci in range(NC):
                boots[k][r, ci] = auc(yi[ix], allp[k][ci][ix])

    def snr_txt(s):
        return "-" if s is None else str(s)

    L = [f"AUROC on held out patients with patient bootstrap 95% CI ({a.boot} resamples).", "",
         "| Condition | SNR | " + " | ".join(keys) + " | ECG beats confirmed % |", "|" + "---|" * (3 + len(keys))]
    for ci, (name, kind, snr) in enumerate(conds):
        cells = []
        for k in keys:
            lo, hi = np.nanpercentile(boots[k][:, ci], [2.5, 97.5])
            cells.append(f"{point[k][ci]:.3f} [{lo:.3f}, {hi:.3f}]")
        L.append(f"| {name} | {snr_txt(snr)} | " + " | ".join(cells) + f" | {np.nanmean(confirmed[ci]) * 100:.0f} |")
    open(os.path.join(a.out_dir, "auroc_crosscheck.md"), "w").write("\n".join(L) + "\n")

    best_b = np.maximum(boots[keys[0]], boots[keys[1]])
    best_p = np.maximum(point[keys[0]], point[keys[1]])
    comps = [(NEW[0] + "  minus  best noise aware single sensor", boots[NEW[0]] - best_b, point[NEW[0]] - best_p),
             (NEW[1] + "  minus  best noise aware single sensor", boots[NEW[1]] - best_b, point[NEW[1]] - best_p),
             (NEW[0] + "  minus  Fusion GB", boots[NEW[0]] - boots["Fusion GB"], point[NEW[0]] - point["Fusion GB"])]
    L = ["Paired patient bootstrap differences in AUROC. Positive means the first model is better.",
         "* = 95% CI above zero (clearly better), (worse) = 95% CI below zero.", ""]
    wins = {}
    for title, B, pt in comps:
        L += [f"### {title}", "", "| Condition | SNR | diff | 95% CI | P(diff>0) |", "|---|---|---|---|---|"]
        nb = nw = 0
        for ci, (name, kind, snr) in enumerate(conds):
            lo, hi = np.nanpercentile(B[:, ci], [2.5, 97.5])
            flag = ""
            if lo > 0:
                flag = " *"; nb += 1
            elif hi < 0:
                flag = " (worse)"; nw += 1
            L.append(f"| {name} | {snr_txt(snr)} | {pt[ci]:+.3f} | [{lo:+.3f}, {hi:+.3f}]{flag} | {np.nanmean(B[:, ci] > 0):.2f} |")
        L.append("")
        wins[title] = (nb, nw)
    open(os.path.join(a.out_dir, "paired_crosscheck.md"), "w").write("\n".join(L) + "\n")

    rows = [0] + [ci for ci, c in enumerate(conds) if c[2] in (6, 0, -6) and c[0] != "ECG noise: bw"]
    print("\nKey results (AUROC), last column = share of ECG beats confirmed by the PPG")
    print(f"{'condition':34s} " + " ".join(f"{k[:14]:>14s}" for k in keys) + "   confirmed")
    for ci in rows:
        name, kind, snr = conds[ci]
        print(f"{name + ' ' + snr_txt(snr):34s} " + " ".join(f"{point[k][ci]:14.3f}" for k in keys)
              + f"   {np.nanmean(confirmed[ci]) * 100:6.0f}%")
    print("\nOut of", NC, "conditions, clearly better / clearly worse:")
    for t, (b, w) in wins.items():
        print(f"  {t}: {b} better, {w} worse")
    worst = max(sanity)
    print(f"\nSanity check: largest gap between retrained and phase 5 Fusion GB predictions = {worst:.2e}")
    print("  OK: same test windows as phase 5." if worst <= 1e-6 else
          "  WARNING: the test windows do not match phase 5. Do not use these results, send me this output.")
    print("\nsaved to", a.out_dir)


if __name__ == "__main__":
    main()
