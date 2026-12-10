#!/usr/bin/env python3
"""
Phase 2: single-modality baselines on the Phase 1 windows.

Run (from the folder that holds the Phase 1 'out' folder):
    pip install torch scikit-learn scipy numpy pandas matplotlib
    python phase2_baselines.py --in-dir out --out-dir results

Tasks run:
    MIT-BIH  ECG-only   (pooled out-of-fold evaluation -- per-fold numbers are NOT meaningful here)
    PERform  ECG-only   (5 folds, mean +- std)
    PERform  PPG-only   (5 folds, mean +- std)
For each task two models are trained:
    * classical : rhythm-irregularity features (peak-to-peak interval statistics) + logistic regression
    * cnn       : small 1D CNN on the raw 10 s window

Protocol (all my own choices, say so in the report):
    * test fold f is held out; fold (f+1)%5 is the validation fold (early stopping only);
      remaining 3 folds train. Splits are by PATIENT (from Phase 1), so no leakage.
    * class imbalance handled with a weighted loss; no resampling/SMOTE.
    * decision threshold fixed at 0.5. AUROC/AUPRC are threshold-free and are the primary metrics.
    * CNN trained with time-stretch / gain / noise augmentation (training windows only).
    * fixed seeds.  Training uses only the training folds; test fold touched once per model.
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             recall_score, balanced_accuracy_score, confusion_matrix)
import torch, torch.nn as nn, torch.nn.functional as Fn

warnings.filterwarnings("ignore")
FS, SEED, K = 125, 42, 5


# ------------------------------------------------------------------ classical features
def rr_features(w, kind):
    """Interval-irregularity features from detected beats (R peaks for ECG, systolic peaks for PPG)."""
    x = w if kind == "ecg" else w
    dist = int(0.30 * FS)
    prom = 0.6 if kind == "ecg" else 0.3
    pk, _ = find_peaks(x, distance=dist, prominence=prom)
    if len(pk) < 4:
        return np.array([len(pk), 0, 0, 0, 0, 0, 0], np.float32)
    rr = np.diff(pk) / FS
    d = np.diff(rr)
    mean, sd = rr.mean(), rr.std()
    return np.array([len(pk), mean, sd, sd / mean, np.sqrt((d ** 2).mean()),
                     np.sqrt((d ** 2).mean()) / mean, (np.abs(d) > 0.05).mean()], np.float32)

def feats(X, kind):
    return np.stack([rr_features(w, kind) for w in X])


# ------------------------------------------------------------------ CNN
class Block(nn.Module):
    def __init__(s, i, o, k, p):
        super().__init__()
        s.c = nn.Conv1d(i, o, k, padding=k // 2)
        s.b = nn.BatchNorm1d(o); s.a = nn.ReLU(); s.p = nn.MaxPool1d(p)
    def forward(s, x): return s.p(s.a(s.b(s.c(x))))

class CNN(nn.Module):
    def __init__(s, in_ch=1):
        super().__init__()
        s.f = nn.Sequential(Block(in_ch, 16, 15, 2), Block(16, 32, 11, 2),
                            Block(32, 64, 7, 2), Block(64, 64, 5, 2))
        s.h = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(s, x): return s.h(s.f(x)).squeeze(-1)

def augment(xb):
    """Label-preserving augmentation (AF = irregular rhythm, independent of heart rate / gain / noise).
    Without it the CNN memorises each patient's waveform 'fingerprint' (train AUROC 1.0, test AUROC far
    below 0.5) because every window of a recording shares one label and there are only ~35 patients."""
    B, L = xb.shape[0], xb.shape[-1]
    out = torch.zeros_like(xb)
    for i in range(B):
        n = int(L * np.random.uniform(0.7, 1.4))          # time-stretch = heart-rate change
        z = Fn.interpolate(xb[i:i + 1], size=n, mode="linear", align_corners=False)
        if n >= L:
            o = np.random.randint(0, n - L + 1); out[i] = z[0, :, o:o + L]
        else:
            out[i, :, :n] = z[0]
    out = out * torch.empty(B, 1, 1, device=xb.device).uniform_(0.7, 1.3)
    out = out + 0.1 * torch.randn_like(out) * torch.empty(B, 1, 1, device=xb.device).uniform_(0, 1)
    return out

def get_device():
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"

def predict(m, X, dev, bs=512):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).unsqueeze(1).to(dev)
            out.append(torch.sigmoid(m(xb)).cpu().numpy())
    return np.concatenate(out)

def train_cnn(Xtr, ytr, Xva, yva, dev, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CNN().to(dev)
    pos = max(ytr.sum(), 1); neg = max((ytr == 0).sum(), 1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    best, best_state, bad = 1e9, None, 0
    n = len(Xtr)
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            xb = augment(torch.from_numpy(Xtr[idx]).unsqueeze(1).to(dev))
            yb = torch.from_numpy(ytr[idx].astype(np.float32)).to(dev)
            opt.zero_grad(); lossf(m(xb), yb).backward(); opt.step()
        # validation loss (plain BCE, unweighted prevalence-neutral: use weighted for consistency)
        p = predict(m, Xva, dev).clip(1e-6, 1 - 1e-6)
        w = np.where(yva == 1, neg / pos, 1.0)
        vl = float((-(yva * np.log(p) + (1 - yva) * np.log(1 - p)) * w).sum() / w.sum())
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 8: break
    m.load_state_dict(best_state)
    return m


# ------------------------------------------------------------------ metrics
def metrics(y, p, thr=0.5):
    out = dict(n=len(y), n_af=int(y.sum()))
    if 0 < y.sum() < len(y):
        out["auroc"] = roc_auc_score(y, p); out["auprc"] = average_precision_score(y, p)
    else:
        out["auroc"] = out["auprc"] = np.nan
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    out.update(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
               f1=f1_score(y, yh, zero_division=0), bal_acc=balanced_accuracy_score(y, yh))
    return out


# ------------------------------------------------------------------ runner
def run_task(name, X, y, fold, patient, kind, dev, epochs, pooled_only, out_dir):
    rows, preds = [], []
    t0 = time.time()
    F = feats(X, kind)
    for f in range(K):
        te = fold == f; va = fold == (f + 1) % K; tr = ~(te | va)
        # classical
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        clf.fit(F[tr], y[tr]); pc = clf.predict_proba(F[te])[:, 1]
        # cnn
        m = train_cnn(X[tr], y[tr], X[va], y[va], dev, epochs, SEED + f)
        pn = predict(m, X[te], dev)
        for mname, p in (("classical", pc), ("cnn", pn)):
            r = metrics(y[te], p); r.update(task=name, model=mname, fold=f); rows.append(r)
            preds.append(pd.DataFrame(dict(task=name, model=mname, fold=f, patient=patient[te],
                                           y=y[te], p=p)))
        print(f"  [{name}] fold {f}: classical AUROC={rows[-2]['auroc']:.3f}  cnn AUROC={rows[-1]['auroc']:.3f}"
              f"   ({time.time() - t0:.0f}s)", flush=True)
    P = pd.concat(preds)
    pooled = []
    for mname in ("classical", "cnn"):
        d = P[P.model == mname]
        r = metrics(d.y.values, d.p.values); r.update(task=name, model=mname, fold="pooled"); pooled.append(r)
    return pd.DataFrame(rows), pd.DataFrame(pooled), P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="out"); ap.add_argument("--out-dir", default="results")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--quick", action="store_true", help="3 epochs, for a fast smoke test")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    epochs = 3 if a.quick else a.epochs
    dev = get_device(); print("device:", dev, " epochs:", epochs)
    mit = np.load(os.path.join(a.in_dir, "mitdb_windows.npz"))
    per = np.load(os.path.join(a.in_dir, "perform_windows.npz"))
    tasks = [("MITBIH_ECG", mit["ecg"], mit["y"], mit["fold"], mit["patient"], "ecg", True),
             ("PERFORM_ECG", per["ecg"], per["y"], per["fold"], per["patient"], "ecg", False),
             ("PERFORM_PPG", per["ppg"], per["y"], per["fold"], per["patient"], "ppg", False)]
    perfold, pooled, allp = [], [], []
    for name, X, y, fold, pat, kind, pooled_only in tasks:
        print(f"== {name}  windows={len(y)}  AF={int(y.sum())}")
        pf, po, P = run_task(name, X, y.astype(int), fold, pat, kind, dev, epochs, pooled_only, a.out_dir)
        perfold.append(pf); pooled.append(po); allp.append(P)
    perfold = pd.concat(perfold); pooled = pd.concat(pooled); allp = pd.concat(allp)
    perfold.to_csv(os.path.join(a.out_dir, "per_fold_metrics.csv"), index=False)
    pooled.to_csv(os.path.join(a.out_dir, "pooled_metrics.csv"), index=False)
    allp.to_csv(os.path.join(a.out_dir, "oof_predictions.csv"), index=False)

    # summary table: MIT-BIH -> pooled only; PERform -> mean +- std over folds, plus pooled
    cols = ["auroc", "auprc", "sensitivity", "specificity", "f1"]
    lines = ["| Task | Model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for t, mname in [(t, m) for t in ("MITBIH_ECG", "PERFORM_ECG", "PERFORM_PPG") for m in ("classical", "cnn")]:
        if t.startswith("MITBIH"):
            r = pooled[(pooled.task == t) & (pooled.model == mname)].iloc[0]
            cells = [f"{r[c]:.3f}" for c in cols]; lab = f"{t} (pooled OOF)"
        else:
            d = perfold[(perfold.task == t) & (perfold.model == mname)]
            cells = [f"{d[c].mean():.3f} ± {d[c].std():.3f}" for c in cols]; lab = f"{t} (5-fold)"
        lines.append(f"| {lab} | {mname} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    open(os.path.join(a.out_dir, "summary_table.md"), "w").write(txt + "\n")
    print("\n" + txt)

    # per-patient view for MIT-BIH (only patients with AF are informative for sensitivity)
    d = allp[(allp.task == "MITBIH_ECG") & (allp.model == "cnn")]
    pp = d.groupby("patient").agg(windows=("y", "size"), af=("y", "sum"), mean_p=("p", "mean"),
                                  flagged=("p", lambda s: (s >= .5).mean())).reset_index()
    pp.to_csv(os.path.join(a.out_dir, "mitbih_per_patient_cnn.csv"), index=False)
    print("\nsaved to", a.out_dir)

if __name__ == "__main__":
    main()
