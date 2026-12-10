#!/usr/bin/env python3
"""
Phase 8: can fusion beat the best single sensor if it is told how good each signal is?

Idea: the gate and the fusion model only see rhythm features, so they have to guess which sensor is bad.
Here we also give them 5 simple signal quality numbers per window:
  1. beat count disagreement between ECG and PPG
  2. impossible beat count flag (fewer than 5 or more than 35 beats in 10 s)
  3. share of ECG beat gaps shorter than 0.3 s (noise counted as beats)
  4. share of PPG beat gaps shorter than 0.4 s
  5. share of ECG beats that have a PPG pulse 0.1 to 0.6 s after them

Two new models, decided BEFORE looking at any result:
  - Fusion GB + quality   (main model, 28 rhythm features + 5 quality numbers)
  - Gated NN + quality    (the quality numbers go into the gate as a third input)

Everything else is the same as phase 5: same folds, same training noise and copies (seed 7),
same test noise seeds, so the test windows are exactly the ones in results_5b. The old models are
read from results_5b/predictions.npz so the comparison is paired on the same windows.

Rule we follow: nothing here is tuned on the test results. Whatever comes out is what we report.

Put it in the same folder as the other phase files. Run from your 'data' folder:

    python phase8_quality_aware_fusion.py --windows out/perform_windows.npz --data-root . \
        --pred results_5b/predictions.npz --out-dir results_8

Takes about as long as phase 5 (roughly 40 to 90 minutes). It prints progress.
"""
import argparse, glob, os, warnings, zipfile
import numpy as np
from scipy.signal import find_peaks

from phase2b_rhythm_features import feats, detect_r_peaks
from phase4_noise_robustness import load_nstdb, corrupt_ecg, corrupt_ppg, gb, SNRS, K
from phase4b_noise_aware import find, make_augmented, read_ts_accel
from phase5_final_evaluation import Gated3, coupling, auc, MODELS

warnings.filterwarnings("ignore")
FS = 125


def quality(e, p):
    # 5 simple quality numbers for one 10 second window
    r = detect_r_peaks(e)
    s, _ = find_peaks(p, distance=int(.3 * FS), prominence=.4)
    nr, ns = len(r), len(s)
    disagree = abs(nr - ns) / max(nr, ns, 1)
    impossible = float(nr < 5 or nr > 35 or ns < 5 or ns > 35)
    short_e = float((np.diff(r) / FS < 0.3).mean()) if nr >= 2 else 1.0
    short_p = float((np.diff(s) / FS < 0.4).mean()) if ns >= 2 else 1.0
    matched = coupling(e, p)[0]          # share of ECG beats followed by a PPG pulse
    return [disagree, impossible, short_e, short_p, matched]


def qfeats(E, P):
    return np.array([quality(e, p) for e, p in zip(E, P)], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz")
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--pred", default="results_5b/predictions.npz")
    ap.add_argument("--out-dir", default="results_8")
    ap.add_argument("--seeds", type=int, default=3)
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
                print("extracting", z)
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

    # old predictions for the paired comparison
    old = np.load(a.pred, allow_pickle=True)
    old_preds = old["preds"]
    names = list(old["models"])
    assert old_preds.shape[0] == NC and old_preds.shape[2] == N, "predictions.npz does not match these windows"
    assert np.array_equal(old["y"].astype(int), yi), "labels in predictions.npz do not match the windows file"
    i_f, i_g = names.index("Fusion GB (noise-aware)"), names.index("Gated NN softmax (noise-aware)")
    i_en, i_pn = names.index("ECG-only (noise-aware GB)"), names.index("PPG-only (noise-aware GB)")

    # training features, clean plus corrupted copies (same seed as phase 5)
    print("computing clean features ...", flush=True)
    Fe0, Fp0, Q0 = feats(ecg, "ecg"), feats(ppg, "ppg"), qfeats(ecg, ppg)
    print("building corrupted training copies ...", flush=True)
    Ea, Pa = make_augmented(ecg, ppg, nst_tr, acc_tr, a.copies, seed=7)
    Fe_all = np.vstack([Fe0, feats(Ea, "ecg")])
    Fp_all = np.vstack([Fp0, feats(Pa, "ppg")])
    Q_all = np.vstack([Q0, qfeats(Ea, Pa)])
    y_all = np.tile(y, 1 + a.copies)
    fold_all = np.tile(fold, 1 + a.copies)

    NEW = ["Fusion GB + quality", "Gated NN + quality"]
    preds = np.full((NC, 2, N), np.nan)
    gates = np.full((NC, N, 3), np.nan)
    sanity = []

    for f in range(K):
        te = fold == f
        trv_a = fold_all != f
        tr_a = ~((fold_all == f) | (fold_all == (f + 1) % K))
        va_a = fold_all == (f + 1) % K

        gbq = gb(np.hstack([Fe_all, Fp_all, Q_all]), y_all, trv_a)
        gbf = gb(np.hstack([Fe_all, Fp_all]), y_all, trv_a)     # old Fusion GB, only for the sanity check
        gnq = [Gated3(Fe_all, Fp_all, Q_all, y_all, tr_a, va_a, 100 * f + s, use_cross=True) for s in range(a.seeds)]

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
            Q = qfeats(Xe, Xp) if (Xe is not Xe_t or Xp is not Xp_t) else Q0[te]

            preds[ci, 0, te] = gbq.predict_proba(np.hstack([Fe, Fp, Q]))[:, 1]
            outs = [g.predict(Fe, Fp, Q) for g in gnq]
            preds[ci, 1, te] = np.mean([p for p, _ in outs], 0)
            gates[ci, te] = np.mean([g for _, g in outs], 0)

            # sanity check: the old Fusion GB retrained here must give the same numbers as in phase 5,
            # otherwise the test windows are not the same and the comparison is not fair
            redo = gbf.predict_proba(np.hstack([Fe, Fp]))[:, 1]
            sanity.append(np.max(np.abs(redo - old_preds[ci, i_f, te])))
        print(f"fold {f} done", flush=True)

    np.savez_compressed(os.path.join(a.out_dir, "predictions_quality.npz"), preds=preds, gates=gates,
                        models=np.array(NEW), y=y, fold=fold, patient=pat)

    # all models we report, pooled point AUROC and patient bootstrap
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
         "| Condition | SNR | " + " | ".join(keys) + " |", "|" + "---|" * (2 + len(keys))]
    for ci, (name, kind, snr) in enumerate(conds):
        cells = []
        for k in keys:
            lo, hi = np.nanpercentile(boots[k][:, ci], [2.5, 97.5])
            cells.append(f"{point[k][ci]:.3f} [{lo:.3f}, {hi:.3f}]")
        L.append(f"| {name} | {snr_txt(snr)} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out_dir, "auroc_quality.md"), "w").write("\n".join(L) + "\n")

    # paired differences, the main question
    best_b = np.maximum(boots[keys[0]], boots[keys[1]])
    best_p = np.maximum(point[keys[0]], point[keys[1]])
    comps = [(NEW[0] + "  minus  best noise aware single sensor", boots[NEW[0]] - best_b, point[NEW[0]] - best_p),
             (NEW[1] + "  minus  best noise aware single sensor", boots[NEW[1]] - best_b, point[NEW[1]] - best_p),
             (NEW[0] + "  minus  Fusion GB", boots[NEW[0]] - boots["Fusion GB"], point[NEW[0]] - point["Fusion GB"]),
             (NEW[1] + "  minus  Gated NN", boots[NEW[1]] - boots["Gated NN"], point[NEW[1]] - point["Gated NN"])]
    L = ["Paired patient bootstrap differences in AUROC. Positive means the first model is better.",
         "* = 95% CI above zero (clearly better), (worse) = 95% CI below zero.", ""]
    wins = {}
    for title, B, pt in comps:
        L += [f"### {title}", "", "| Condition | SNR | diff | 95% CI | P(diff>0) |", "|---|---|---|---|---|"]
        n_better = n_worse = 0
        for ci, (name, kind, snr) in enumerate(conds):
            lo, hi = np.nanpercentile(B[:, ci], [2.5, 97.5])
            flag = ""
            if lo > 0:
                flag = " *"; n_better += 1
            elif hi < 0:
                flag = " (worse)"; n_worse += 1
            L.append(f"| {name} | {snr_txt(snr)} | {pt[ci]:+.3f} | [{lo:+.3f}, {hi:+.3f}]{flag} | {np.nanmean(B[:, ci] > 0):.2f} |")
        L.append("")
        wins[title] = (n_better, n_worse)
    open(os.path.join(a.out_dir, "paired_quality.md"), "w").write("\n".join(L) + "\n")

    # short summary for the terminal
    pick_rows = [0] + [ci for ci, c in enumerate(conds) if c[2] in (0, -6) and c[0] != "ECG noise: bw"]
    print("\nKey results (AUROC)")
    print(f"{'condition':34s} " + " ".join(f"{k[:14]:>14s}" for k in keys))
    for ci in pick_rows:
        name, kind, snr = conds[ci]
        print(f"{name + ' ' + snr_txt(snr):34s} " + " ".join(f"{point[k][ci]:14.3f}" for k in keys))
    print("\nOut of", NC, "conditions, clearly better / clearly worse:")
    for t, (b, w) in wins.items():
        print(f"  {t}: {b} better, {w} worse")
    worst = max(sanity)
    print(f"\nSanity check: largest gap between retrained and phase 5 Fusion GB predictions = {worst:.2e}")
    if worst > 1e-6:
        print("  WARNING: the test windows do not match phase 5. Do not use these results, send me this output.")
    else:
        print("  OK: same test windows as phase 5, the comparison is paired and fair.")
    print("\nsaved to", a.out_dir)


if __name__ == "__main__":
    main()
