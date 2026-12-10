#!/usr/bin/env python3
"""
Train the final models for the live demo and save them.

Put this file in the same folder as the phase files (phase1 ... phase5). Run from your 'data' folder:

    python train_final.py --windows out/perform_windows.npz --data-root . --out-dir demo_assets

What it does
  1. Holds out fold 4 (whole patients). Everything is trained on the other folds only,
     so the demo windows are windows the models have never seen.
  2. Trains the same noise aware models as phase 5: ECG only GB, PPG only GB, fusion GB,
     and the gated network (softmax gate over ECG and PPG).
  3. Saves the models, a decision threshold, 80 held out example windows and the noise
     recordings the demo needs.

It takes a few minutes. It does not change any of your earlier results.
"""
import argparse, glob, os, warnings, zipfile
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score

from phase2b_rhythm_features import feats
from phase4_noise_robustness import load_nstdb, gb
from phase4b_noise_aware import find, make_augmented, read_ts_accel
from phase5_final_evaluation import cfeats, Gated3

warnings.filterwarnings("ignore")
HOLD, VAL = 4, 3     # fold 4 is only for the demo, fold 3 is for early stopping of the gated network


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz")
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--out-dir", default="demo_assets")
    ap.add_argument("--copies", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    W = np.load(a.windows)
    ecg, ppg = W["ecg"].astype(np.float32), W["ppg"].astype(np.float32)
    y, fold, pat = W["y"].astype(np.float32), W["fold"], W["patient"]

    # unzip the noise stress test database if it is still zipped
    for z in glob.glob(os.path.join(a.data_root, "**", "*.zip"), recursive=True):
        if "noise" in os.path.basename(z).lower() or "nstdb" in os.path.basename(z).lower():
            dest = os.path.splitext(z)[0] + "_unzipped"
            if not os.path.isdir(dest):
                print("extracting", z); zipfile.ZipFile(z).extractall(dest)
    full = load_nstdb(a.data_root)
    assert set(full) == {"bw", "em", "ma"}, f"need bw/em/ma, found {sorted(full)}"
    nst_tr = {k: v[: int(.6 * len(v))] for k, v in full.items()}    # noise for training
    nst_te = {k: v[int(.6 * len(v)):] for k, v in full.items()}     # different noise for the demo

    p_tr, p_te = find(a.data_root, "IEEEPPG_TRAIN.ts"), find(a.data_root, "IEEEPPG_TEST.ts")
    assert p_tr, "IEEEPPG_TRAIN.ts not found"
    acc_tr = read_ts_accel(p_tr)
    if p_te:
        acc_te = read_ts_accel(p_te)
    else:
        h = len(acc_tr) // 2
        acc_te, acc_tr = acc_tr[h:], acc_tr[:h]

    # training windows are everything except the held out fold
    train = fold != HOLD
    E, P, Y, F = ecg[train], ppg[train], y[train], fold[train]
    print(f"training windows {int(train.sum())}, held out windows {int((~train).sum())}")

    print("computing features for clean windows ...", flush=True)
    Fe0, Fp0, C0 = feats(E, "ecg"), feats(P, "ppg"), cfeats(E, P)
    print("making noisy training copies ...", flush=True)
    Ea, Pa = make_augmented(E, P, nst_tr, acc_tr, a.copies, seed=7)
    Fea, Fpa, Ca = feats(Ea, "ecg"), feats(Pa, "ppg"), cfeats(Ea, Pa)

    Fe_all, Fp_all, C_all = np.vstack([Fe0, Fea]), np.vstack([Fp0, Fpa]), np.vstack([C0, Ca])
    y_all = np.tile(Y, 1 + a.copies); fold_all = np.tile(F, 1 + a.copies)
    everything = np.ones(len(y_all), bool)

    print("training the models ...", flush=True)
    m_ecg = gb(Fe_all, y_all, everything)
    m_ppg = gb(Fp_all, y_all, everything)
    m_fus = gb(np.hstack([Fe_all, Fp_all]), y_all, everything)
    va = fold_all == VAL
    gate = Gated3(Fe_all, Fp_all, C_all, y_all, ~va, va, 0, use_cross=False)

    # quick check on the held out patients (clean windows)
    h = ~train
    He, Hp, Hc = feats(ecg[h], "ecg"), feats(ppg[h], "ppg"), cfeats(ecg[h], ppg[h])
    p_e = m_ecg.predict_proba(He)[:, 1]; p_p = m_ppg.predict_proba(Hp)[:, 1]
    p_f = m_fus.predict_proba(np.hstack([He, Hp]))[:, 1]
    p_g = gate.predict(He, Hp, Hc)[0]
    yh = y[h].astype(int)
    print("\nAUROC on the held out patients, clean windows (sanity check only):")
    for name, p in [("ECG only", p_e), ("PPG only", p_p), ("Fusion GB", p_f), ("Gated NN", p_g)]:
        print(f"  {name:10s} {roc_auc_score(yh, p):.3f}")

    # decision threshold for the fusion model: best sensitivity + specificity on the held out clean windows
    grid = np.linspace(0.02, 0.98, 97)
    youden = [((p_f >= t)[yh == 1].mean() + (p_f < t)[yh == 0].mean()) for t in grid]
    youden = np.array(youden)
    thr = float(np.mean(grid[youden >= youden.max() - 1e-9]))    # middle of the best thresholds if several tie
    print(f"decision threshold for the demo: {thr:.2f}")

    joblib.dump(dict(ecg=m_ecg, ppg=m_ppg, fusion=m_fus, gate=gate, thr=thr),
                os.path.join(a.out_dir, "final_models.joblib"))

    # example windows for the demo, taken only from the held out patients
    rng = np.random.RandomState(0)
    idx_af = np.where(h & (y == 1))[0]; idx_no = np.where(h & (y == 0))[0]
    pick = np.concatenate([rng.choice(idx_af, min(40, len(idx_af)), replace=False),
                           rng.choice(idx_no, min(40, len(idx_no)), replace=False)])
    keep_acc = acc_te[rng.choice(len(acc_te), min(300, len(acc_te)), replace=False)]
    np.savez_compressed(os.path.join(a.out_dir, "demo_assets.npz"),
                        ecg=ecg[pick], ppg=ppg[pick], y=y[pick].astype(int), patient=pat[pick],
                        bw=nst_te["bw"].astype(np.float32), em=nst_te["em"].astype(np.float32),
                        ma=nst_te["ma"].astype(np.float32), acc=keep_acc.astype(np.float32))
    print("\nsaved to", a.out_dir)
    print("now run:  streamlit run demo_app.py")


if __name__ == "__main__":
    main()
