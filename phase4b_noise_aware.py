#!/usr/bin/env python3
"""
Phase 4b: noise-aware training.  Same test as Phase 4, but the models ALSO see corrupted training windows.

Put in the same folder as phase1_preprocess.py, phase2b_rhythm_features.py, phase3_gated_fusion.py and
phase4_noise_robustness.py.  Run from your 'data' folder:

    python phase4b_noise_aware.py --windows out/perform_windows.npz --data-root . --out-dir results_4b

Needs the same packages as Phase 4; takes roughly 20-40 minutes.

No leakage between training noise and test noise:
    * NSTDB recordings: first 60% of each recording -> training noise, last 40% -> test noise.
    * Accelerometer motion: IEEEPPG_TRAIN.ts -> training noise, IEEEPPG_TEST.ts -> test noise
      (if the TEST file is missing, the TRAIN series are split in half instead).
Training augmentation (training folds only; patient-level folds unchanged): every training window gets
2 corrupted copies; each copy randomly corrupts ECG only, PPG only, or both, with random noise type and
SNR in {24,18,12,6,0,-6} dB. Test windows are corrupted exactly as in Phase 4 (using the TEST noise).

Compared: models trained on clean data only (as in Phase 4) vs noise-aware models.
"""
import argparse, glob, os, warnings, zipfile
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from phase2b_rhythm_features import feats
from phase4_noise_robustness import (load_nstdb, corrupt_ecg, corrupt_ppg, fit_gmu, gb, SNRS, K)

warnings.filterwarnings("ignore")


def read_ts_accel(path, max_series=1500):
    acc = []
    with open(path) as f:
        started = False
        for line in f:
            if not started:
                started = line.strip().lower().startswith("@data"); continue
            parts = line.strip().split(":")
            if len(parts) < 5: continue
            acc.append(np.stack([np.array(p.split(","), float) for p in parts[2:5]]))
            if len(acc) >= max_series: break
    return np.stack(acc)


def find(root, name):
    h = [p for p in glob.glob(os.path.join(root, "**", name), recursive=True) if "__MACOSX" not in p]
    return h[0] if h else None


def make_augmented(ecg, ppg, nst_tr, acc_tr, copies, seed):
    """Return corrupted copies of ALL windows (features only needed); corruption chosen at random per window."""
    rng = np.random.RandomState(seed)
    types = sorted(nst_tr)
    out_e, out_p, out_y_idx = [], [], []
    for c in range(copies):
        E, P = ecg.copy(), ppg.copy()
        kind = rng.choice(["ecg", "ppg", "both"], size=len(ecg))
        snr_e = rng.choice(SNRS, size=len(ecg)); snr_p = rng.choice(SNRS, size=len(ecg))
        ntype = rng.choice(types, size=len(ecg))
        for i in range(len(ecg)):
            sd = seed * 100003 + c * 7919 + i
            if kind[i] in ("ecg", "both"):
                E[i] = corrupt_ecg(ecg[i:i + 1], nst_tr[ntype[i]], int(snr_e[i]), sd)[0]
            if kind[i] in ("ppg", "both"):
                P[i] = corrupt_ppg(ppg[i:i + 1], acc_tr, int(snr_p[i]), sd + 1)[0]
        out_e.append(E); out_p.append(P)
    return np.concatenate(out_e), np.concatenate(out_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz")
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--out-dir", default="results_4b")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--copies", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    W = np.load(a.windows)
    ecg, ppg = W["ecg"].astype(np.float32), W["ppg"].astype(np.float32)
    y, fold = W["y"].astype(np.float32), W["fold"]; n = len(y)

    for z in glob.glob(os.path.join(a.data_root, "**", "*.zip"), recursive=True):
        if "noise" in os.path.basename(z).lower() or "nstdb" in os.path.basename(z).lower():
            dest = os.path.splitext(z)[0] + "_unzipped"
            if not os.path.isdir(dest):
                print("extracting", z); zipfile.ZipFile(z).extractall(dest)
    full = load_nstdb(a.data_root)
    assert set(full) == {"bw", "em", "ma"}, f"need bw, em, ma; found {sorted(full)}"
    nst_tr = {k: v[: int(0.6 * len(v))] for k, v in full.items()}
    nst_te = {k: v[int(0.6 * len(v)):] for k, v in full.items()}
    p_tr, p_te = find(a.data_root, "IEEEPPG_TRAIN.ts"), find(a.data_root, "IEEEPPG_TEST.ts")
    assert p_tr, "IEEEPPG_TRAIN.ts not found"
    acc_tr = read_ts_accel(p_tr)
    if p_te:
        acc_te = read_ts_accel(p_te)
    else:
        h = len(acc_tr) // 2; acc_te, acc_tr = acc_tr[h:], acc_tr[:h]
        print("IEEEPPG_TEST.ts not found -> splitting TRAIN series in half")
    print(f"noise banks: NSTDB train/test {len(nst_tr['em'])}/{len(nst_te['em'])} samples; "
          f"accel train/test {len(acc_tr)}/{len(acc_te)} series")

    conds = [("clean", "none", None)]
    conds += [(f"ECG noise: {t}", t, s) for t in ("bw", "em", "ma") for s in SNRS]
    conds += [("PPG motion", "motion", s) for s in SNRS]
    conds += [("BOTH: ECG em + PPG motion", "both", s) for s in SNRS]

    Fe0, Fp0 = feats(ecg, "ecg"), feats(ppg, "ppg")
    print("building corrupted training copies ...", flush=True)
    Ea, Pa = make_augmented(ecg, ppg, nst_tr, acc_tr, a.copies, seed=7)
    Fea, Fpa = feats(Ea, "ecg"), feats(Pa, "ppg")
    Fe_all = np.vstack([Fe0, Fea]); Fp_all = np.vstack([Fp0, Fpa])
    y_all = np.tile(y, 1 + a.copies); fold_all = np.tile(fold, 1 + a.copies)
    print("done; running folds", flush=True)

    rows = []
    for f in range(K):
        te = fold == f; va = fold == (f + 1) % K; tr = ~(te | va); trv = ~te
        # clean-trained (as Phase 4)
        c_e, c_p = gb(Fe0, y, trv), gb(Fp0, y, trv); c_f = gb(np.hstack([Fe0, Fp0]), y, trv)
        c_g = [fit_gmu(Fe0, Fp0, y, tr, va, 100 * f + s) for s in range(a.seeds)]
        # noise-aware
        trv_a = fold_all != f; tr_a = ~((fold_all == f) | (fold_all == (f + 1) % K)); va_a = fold_all == (f + 1) % K
        n_e, n_p = gb(Fe_all, y_all, trv_a), gb(Fp_all, y_all, trv_a)
        n_f = gb(np.hstack([Fe_all, Fp_all]), y_all, trv_a)
        n_g = [fit_gmu(Fe_all, Fp_all, y_all, tr_a, va_a, 100 * f + s) for s in range(a.seeds)]
        Xe_t, Xp_t, yt = ecg[te], ppg[te], y[te]
        for ci, (name, kind, snr) in enumerate(conds):
            seed = 1000 * f + ci
            Xe, Xp = Xe_t, Xp_t
            if kind in nst_te: Xe = corrupt_ecg(Xe_t, nst_te[kind], snr, seed)
            if kind == "motion": Xp = corrupt_ppg(Xp_t, acc_te, snr, seed)
            if kind == "both":
                Xe = corrupt_ecg(Xe_t, nst_te["em"], snr, seed); Xp = corrupt_ppg(Xp_t, acc_te, snr, seed + 7)
            Fe = feats(Xe, "ecg") if Xe is not Xe_t else Fe0[te]
            Fp = feats(Xp, "ppg") if Xp is not Xp_t else Fp0[te]
            H = np.hstack([Fe, Fp])
            outs = {"ECG-only (clean-trained)": c_e.predict_proba(Fe)[:, 1],
                    "PPG-only (clean-trained)": c_p.predict_proba(Fp)[:, 1],
                    "ECG-only (noise-aware)": n_e.predict_proba(Fe)[:, 1],
                    "PPG-only (noise-aware)": n_p.predict_proba(Fp)[:, 1],
                    "Fusion GB (clean-trained)": c_f.predict_proba(H)[:, 1],
                    "Fusion GB (noise-aware)": n_f.predict_proba(H)[:, 1]}
            for tag, gm in (("clean-trained", c_g), ("noise-aware", n_g)):
                pg = [g(Fe, Fp) for g in gm]
                outs[f"Gated NN ({tag})"] = np.mean([p for p, _ in pg], 0)
                gate = float(np.mean([g for _, g in pg]))
                rows.append(dict(condition=name, snr_db=np.nan if snr is None else snr, fold=f,
                                 model=f"Gated NN ({tag})", auroc=roc_auc_score(yt, outs[f"Gated NN ({tag})"]), gate_ecg=gate))
            for m, p in outs.items():
                if m.startswith("Gated"): continue
                rows.append(dict(condition=name, snr_db=np.nan if snr is None else snr, fold=f, model=m,
                                 auroc=roc_auc_score(yt, p), gate_ecg=np.nan))
        print(f"fold {f} done", flush=True)

    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out_dir, "robustness_metrics.csv"), index=False)
    agg = df.groupby(["condition", "snr_db", "model"], dropna=False).agg(
        auroc=("auroc", "mean"), sd=("auroc", "std"), gate=("gate_ecg", "mean")).reset_index()
    show = ["ECG-only (noise-aware)", "PPG-only (noise-aware)", "Fusion GB (clean-trained)", "Fusion GB (noise-aware)",
            "Gated NN (clean-trained)", "Gated NN (noise-aware)"]
    L = ["| Condition | SNR | ECG-only (NA) | PPG-only (NA) | Fusion GB (clean) | Fusion GB (NA) | Gated NN (clean) | Gated NN (NA) | gate ECG clean→NA |",
         "|" + "---|" * 9]
    for cname in dict.fromkeys(c[0] for c in conds):
        sub = agg[agg.condition == cname]
        for snr in sorted(sub.snr_db.unique(), key=lambda v: 0 if np.isnan(v) else -v):
            r = sub[sub.snr_db.isna()] if np.isnan(snr) else sub[sub.snr_db == snr]
            g = lambda m: r[r.model == m].iloc[0]
            L.append(f"| {cname} | {'-' if np.isnan(snr) else int(snr)} | " + " | ".join(f"{g(m).auroc:.3f}" for m in show)
                     + f" | {g('Gated NN (clean-trained)').gate:.2f} → {g('Gated NN (noise-aware)').gate:.2f} |")
    open(os.path.join(a.out_dir, "robustness_summary.md"), "w").write("\n".join(L) + "\n"); print("\n" + "\n".join(L))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"ECG-only (noise-aware)": "#0072B2", "PPG-only (noise-aware)": "#D55E00",
           "Gated NN (clean-trained)": "#999999", "Gated NN (noise-aware)": "#CC79A7"}
    for cname in dict.fromkeys(c[0] for c in conds):
        if cname == "clean": continue
        sub = agg[agg.condition == cname]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for m, c in col.items():
            s = sub[sub.model == m].sort_values("snr_db")
            ax[0].errorbar(s.snr_db, s.auroc, yerr=s.sd, color=c, marker="o", lw=1.8, capsize=2, label=m,
                           ls="--" if "clean" in m else "-")
        ax[0].set_xlabel("SNR (dB)  <- noisier"); ax[0].set_ylabel("AUROC"); ax[0].set_title(cname)
        ax[0].legend(frameon=False, fontsize=8); ax[0].spines[["top", "right"]].set_visible(False)
        for m, c, ls in (("Gated NN (clean-trained)", "#999999", "--"), ("Gated NN (noise-aware)", "#CC79A7", "-")):
            s = sub[sub.model == m].sort_values("snr_db")
            ax[1].plot(s.snr_db, s.gate, color=c, marker="o", lw=1.8, ls=ls, label=m)
        ax[1].axhline(0.5, color="#bbb", ls=":"); ax[1].set_ylim(0, 1); ax[1].legend(frameon=False, fontsize=8)
        ax[1].set_xlabel("SNR (dB)"); ax[1].set_ylabel("gate (1 = trust ECG, 0 = trust PPG)")
        ax[1].set_title("Where does the gate look?"); ax[1].spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "noise_aware_" + cname.replace(":", "").replace(" ", "_").replace("+", "plus") + ".png"), dpi=150)
        plt.close(fig)
    print("\nsaved to", a.out_dir)

if __name__ == "__main__":
    main()
