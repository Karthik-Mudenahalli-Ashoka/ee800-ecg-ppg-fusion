#!/usr/bin/env python3
"""
Phase 2b: rhythm-feature models for ECG-only, PPG-only and ECG+PPG FUSION.

Run (folder that contains the Phase 1 'out' folder):
    python phase2b_rhythm_features.py --in-dir out --out-dir results_2b
Needs: numpy scipy scikit-learn pandas matplotlib   (no torch needed, runs in about 2-3 minutes)

Why this exists: in Phase 2 the raw-waveform PPG CNN failed to generalise across patients
(AUROC ~0.54) while simple interval features reached ~0.89.  AF is an irregular-RHYTHM problem,
so here each 10 s window is turned into 14 beat-to-beat rhythm features (detected beats ->
intervals -> variability / entropy / Poincare / turning-point measures), separately for ECG
(R peaks) and PPG (systolic peaks).  Models: logistic regression and gradient boosting.
FUSION = concatenating the ECG and PPG feature vectors (feature-level fusion).

Protocol: same patient-level folds as Phase 1 (train on the other 4 folds, test on the held-out
fold).  PERform: mean +- std over 5 folds.  MIT-BIH (ECG only): pooled out-of-fold only.
Peak-detection thresholds are my own fixed choices (prominence on z-scored windows).
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from scipy import signal
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             confusion_matrix)
warnings.filterwarnings("ignore")
FS = 125
NAMES = ["n_beats", "mean_rr", "cv_rr", "rmssd_norm", "pnn50ish", "pnn20ish", "mad_rr", "sd1_norm",
         "sd1_sd2", "turning_pt_ratio", "shannon_rr", "sample_entropy", "irregular_frac", "rate_bpm"]


def sample_entropy(x, m=2, r=0.2):
    x = np.asarray(x, float); n = len(x)
    if n < m + 3 or x.std() < 1e-9:
        return 0.0
    r *= x.std()
    def count(mm):
        T = np.array([x[i:i + mm] for i in range(n - m)])
        c = 0
        for i in range(len(T) - 1):
            c += (np.max(np.abs(T[i + 1:] - T[i]), axis=1) <= r).sum()
        return c
    A, B = count(m + 1), count(m)
    return float(-np.log(A / B)) if A > 0 and B > 0 else 0.0


_QRS_SOS = signal.butter(2, [5, 15], "bandpass", fs=FS, output="sos")

def detect_r_peaks(x, thr=0.3):
    """Pan-Tompkins-style QRS detector: 5-15 Hz band-pass -> derivative -> squaring -> 150 ms moving
    average -> peaks above 0.3 x the 98th percentile -> refined to the local extremum of the raw ECG.
    (v1 used plain find_peaks on the waveform, which counted T-waves as beats in many windows;
    this version agrees with the PPG heart rate to ~1 bpm on PERform.)"""
    b = signal.sosfiltfilt(_QRS_SOS, x)
    sq = np.diff(b, prepend=b[0]) ** 2
    n = int(0.15 * FS)
    integ = np.convolve(sq, np.ones(n) / n, "same")
    pk, _ = find_peaks(integ, distance=int(0.25 * FS), height=thr * np.percentile(integ, 98))
    out = []
    for p in pk:
        lo, hi = max(p - int(0.1 * FS), 0), min(p + int(0.1 * FS), len(x))
        out.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.unique(np.array(out, int))


def rhythm_features(w, kind):
    if kind == "ppg":
        pk, _ = find_peaks(w, distance=int(0.30 * FS), prominence=0.4)
    else:
        pk = detect_r_peaks(w)
    f = np.zeros(14, np.float32)
    if len(pk) < 6:
        f[0] = len(pk); return f
    rr = np.diff(pk) / FS
    rr = rr[(rr > 0.25) & (rr < 2.0)]
    if len(rr) < 5:
        f[0] = len(pk); return f
    d = np.diff(rr); m = rr.mean(); sd = rr.std()
    sd1 = np.std(d) / np.sqrt(2); sd2 = np.sqrt(max(2 * sd ** 2 - sd1 ** 2, 0))
    t = ((rr[1:-1] > rr[:-2]) & (rr[1:-1] > rr[2:])) | ((rr[1:-1] < rr[:-2]) & (rr[1:-1] < rr[2:]))
    h, _ = np.histogram(rr / m, bins=np.linspace(0.4, 1.6, 13)); p = h / h.sum(); p = p[p > 0]
    f[:] = [len(pk), m, sd / m, np.sqrt((d ** 2).mean()) / m, (np.abs(d) > 0.05).mean(),
            (np.abs(d) > 0.02).mean(), np.median(np.abs(rr - np.median(rr))) / np.median(rr),
            sd1 / m, sd1 / (sd2 + 1e-9), t.mean(), -(p * np.log(p)).sum(),
            sample_entropy(rr / m), (np.abs(d) / m > 0.15).mean(), 60.0 / m]
    return f


def feats(X, kind):
    return np.stack([rhythm_features(w, kind) for w in X])


def models():
    return {"LogReg": lambda: make_pipeline(StandardScaler(),
                                            LogisticRegression(class_weight="balanced", max_iter=3000)),
            "GradBoost": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2,
                                                            subsample=0.8, random_state=0)}


def metr(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    ok = 0 < y.sum() < len(y)
    return dict(auroc=roc_auc_score(y, p) if ok else np.nan,
                auprc=average_precision_score(y, p) if ok else np.nan,
                sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                f1=f1_score(y, yh, zero_division=0))


def cv(F, y, fold, mk, sw_balance):
    oof = np.zeros(len(y)); rows = []
    for f in range(5):
        te = fold == f; tr = ~te
        m = mk()
        if sw_balance:   # gradient boosting has no class_weight -> use sample weights
            w = np.where(y[tr] == 1, (y[tr] == 0).sum() / max(y[tr].sum(), 1), 1.0)
            m.fit(F[tr], y[tr], sample_weight=w)
        else:
            m.fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
        r = metr(y[te], oof[te]); r["fold"] = f; rows.append(r)
    return oof, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="out"); ap.add_argument("--out-dir", default="results_2b")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    per = np.load(os.path.join(a.in_dir, "perform_windows.npz"))
    mit = np.load(os.path.join(a.in_dir, "mitdb_windows.npz"))
    y = per["y"].astype(int); fold = per["fold"]; pat = per["patient"]
    print("extracting features ..."); Fp = feats(per["ppg"], "ppg"); Fe = feats(per["ecg"], "ecg")
    Fm = feats(mit["ecg"], "ecg")
    np.savez_compressed(os.path.join(a.out_dir, "rhythm_features.npz"), perform_ppg=Fp, perform_ecg=Fe,
                        mitdb_ecg=Fm, names=np.array(NAMES))
    sets = {"PPG-only": Fp, "ECG-only": Fe, "ECG+PPG fusion": np.hstack([Fe, Fp])}
    rows, oofs = [], {}
    for sname, F in sets.items():
        for mname, mk in models().items():
            oof, df = cv(F, y, fold, mk, sw_balance=(mname == "GradBoost"))
            oofs[(sname, mname)] = oof
            r = {"input": sname, "model": mname}
            for c in ("auroc", "auprc", "sensitivity", "specificity", "f1"):
                r[c] = f"{df[c].mean():.3f} ± {df[c].std():.3f}"
            r["per-fold AUROC"] = " ".join(f"{v:.2f}" for v in df.auroc)
            r["_auroc"] = df.auroc.mean(); rows.append(r)
            df.assign(input=sname, model=mname).to_csv(
                os.path.join(a.out_dir, f"folds_{sname.replace(' ', '_').replace('+', 'plus')}_{mname}.csv"), index=False)
    res = pd.DataFrame(rows)
    # MIT-BIH ECG, pooled OOF
    ym, fm = mit["y"].astype(int), mit["fold"]
    mrows = []
    for mname, mk in models().items():
        oof, _ = cv(Fm, ym, fm, mk, sw_balance=(mname == "GradBoost"))
        r = metr(ym, oof); r.update(input="MIT-BIH ECG-only (pooled OOF)", model=mname); mrows.append(r)
    mres = pd.DataFrame(mrows)

    cols = ["auroc", "auprc", "sensitivity", "specificity", "f1"]
    L = ["## PERform (35 patients, 5-fold patient-level CV, mean ± std over folds)", "",
         "| Input | Model | AUROC | AUPRC | Sensitivity | Specificity | F1 | per-fold AUROC |", "|" + "---|" * 8]
    for _, r in res.iterrows():
        L.append(f"| {r['input']} | {r['model']} | " + " | ".join(r[c] for c in cols) + f" | {r['per-fold AUROC']} |")
    L += ["", "## MIT-BIH ECG-only (pooled out-of-fold; per-fold numbers are not meaningful)", "",
          "| Model | AUROC | AUPRC | Sensitivity | Specificity | F1 |", "|" + "---|" * 6]
    for _, r in mres.iterrows():
        L.append(f"| {r['model']} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    open(os.path.join(a.out_dir, "summary_table.md"), "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L))

    # fusion vs single modality, paired by fold (GradBoost)
    print("\nFusion vs best single modality, per-fold AUROC (GradBoost):")
    pf = {s: pd.read_csv(os.path.join(a.out_dir, f"folds_{s.replace(' ', '_').replace('+', 'plus')}_GradBoost.csv")).auroc.values
          for s in sets}
    for s in sets: print(f"  {s:16s}", np.round(pf[s], 3))
    best = np.maximum(pf["ECG-only"], pf["PPG-only"])
    print("  fusion - best single:", np.round(pf["ECG+PPG fusion"] - best, 3),
          " (fusion wins in", int((pf["ECG+PPG fusion"] > best).sum()), "of 5 folds)")

    # feature importance of fused GB model (trained on all data -> descriptive only)
    F = sets["ECG+PPG fusion"]; g = GradientBoostingClassifier(n_estimators=150, max_depth=2, subsample=0.8, random_state=0)
    g.fit(F, y, sample_weight=np.where(y == 1, (y == 0).sum() / y.sum(), 1.0))
    names = [f"ECG_{n}" for n in NAMES] + [f"PPG_{n}" for n in NAMES]
    imp = pd.Series(g.feature_importances_, index=names).sort_values(ascending=False)
    imp.to_csv(os.path.join(a.out_dir, "fusion_feature_importance.csv"), header=["importance"])
    print("\nTop 8 fused-model features:\n", imp.head(8).round(3).to_string())

    pd.concat([pd.DataFrame(dict(input=k[0], model=k[1], patient=pat, fold=fold, y=y, p=v))
               for k, v in oofs.items()]).to_csv(os.path.join(a.out_dir, "oof_predictions.csv"), index=False)
    print("\nsaved to", a.out_dir)

if __name__ == "__main__":
    main()
