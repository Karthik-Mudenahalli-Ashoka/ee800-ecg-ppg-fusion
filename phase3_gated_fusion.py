#!/usr/bin/env python3
"""
Phase 3: gated multimodal fusion of ECG and PPG rhythm features (neural, interpretable gate).
Needs: torch numpy pandas scikit-learn   (about 2-4 minutes)

Model (gated multimodal unit, in the spirit of Ahmad et al. 2021 -- my implementation):
    h_ecg = tanh(W_e x_ecg),  h_ppg = tanh(W_p x_ppg)
    g     = sigmoid(W_g [x_ecg, x_ppg, m_ecg, m_ppg])   # one scalar per window = "how much to trust ECG"
    h     = g*h_ecg + (1-g)*h_ppg  ->  MLP -> P(AF)
  * m_* are availability flags; modality dropout during training randomly blanks one modality
    (flag=0, features=0) so the model learns to lean on the other sensor.
  * Gate g near 1 = ECG trusted, near 0 = PPG trusted.

Protocol identical to Phase 2: patient-level folds from Phase 1; fold f = test, fold (f+1)%5 = validation
(early stopping only), remaining 3 folds train; features standardised with TRAIN statistics only;
5 seeds averaged per fold; weighted loss for imbalance. Compared with the Phase 2b gradient-boosting fusion.
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix
from sklearn.ensemble import GradientBoostingClassifier
warnings.filterwarnings("ignore")
K, SEEDS = 5, 5


class GMU(nn.Module):
    def __init__(s, d=14, h=32, p=0.2):
        super().__init__()
        s.e = nn.Linear(d, h); s.p = nn.Linear(d, h)
        s.g = nn.Linear(2 * d + 2, 1)
        s.cls = nn.Sequential(nn.Dropout(p), nn.Linear(h, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(s, xe, xp, me, mp):
        he, hp = torch.tanh(s.e(xe)), torch.tanh(s.p(xp))
        g = torch.sigmoid(s.g(torch.cat([xe, xp, me, mp], 1)))
        return s.cls(g * he + (1 - g) * hp).squeeze(-1), g.squeeze(-1)


def run_fold(Xe, Xp, y, tr, va, te, seed, epochs=200, md=0.15):
    torch.manual_seed(seed); np.random.seed(seed)
    mu_e, sd_e = Xe[tr].mean(0), Xe[tr].std(0) + 1e-6
    mu_p, sd_p = Xp[tr].mean(0), Xp[tr].std(0) + 1e-6
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    ze, zp = T((Xe - mu_e) / sd_e), T((Xp - mu_p) / sd_p)
    yt = T(y)
    ones = torch.ones(len(y), 1)
    m = GMU(Xe.shape[1]); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2)
    pw = torch.tensor((y[tr] == 0).sum() / max(y[tr].sum(), 1), dtype=torch.float32)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    tri = np.where(tr)[0]; best, bs, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(tri)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; n = len(b)
            drop = torch.rand(n)
            de = (drop < md).float().unsqueeze(1); dp = ((drop >= md) & (drop < 2 * md)).float().unsqueeze(1)
            me, mp = 1 - de, 1 - dp
            logit, _ = m(ze[b] * me, zp[b] * mp, me, mp)
            opt.zero_grad(); lf(logit, yt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            lv, _ = m(ze[va], zp[va], ones[va], ones[va])
            vl = nn.functional.binary_cross_entropy_with_logits(lv, yt[va], pos_weight=pw).item()
        if vl < best - 1e-4:
            best, bad = vl, 0; bs = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 15: break
    m.load_state_dict(bs); m.eval()
    with torch.no_grad():
        lt, g = m(ze[te], zp[te], ones[te], ones[te])
    return torch.sigmoid(lt).numpy(), g.numpy()


def metr(y, p, thr=0.5):
    yh = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1), f1=f1_score(y, yh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="results_2b/rhythm_features.npz")
    ap.add_argument("--windows", default="out/perform_windows.npz")
    ap.add_argument("--out-dir", default="results_3")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    F = np.load(a.feat); W = np.load(a.windows)
    Xe, Xp = F["perform_ecg"].astype(np.float32), F["perform_ppg"].astype(np.float32)
    y = W["y"].astype(np.float32); fold = W["fold"]; pat = W["patient"]
    assert len(y) == len(Xe) == len(Xp)
    rows, oof_p, oof_b = [], np.zeros(len(y)), np.zeros(len(y))
    gate = np.zeros(len(y))
    for f in range(K):
        te = fold == f; va = fold == (f + 1) % K; tr = ~(te | va)
        ps, gs = zip(*[run_fold(Xe, Xp, y, tr, va, te, 100 * f + s) for s in range(SEEDS)])
        p, g = np.mean(ps, 0), np.mean(gs, 0); oof_p[te] = p; gate[te] = g
        trv = ~te; wgt = np.where(y[trv] == 1, (y[trv] == 0).sum() / y[trv].sum(), 1.0)
        gb = GradientBoostingClassifier(n_estimators=150, max_depth=2, subsample=.8, random_state=0)
        gb.fit(np.hstack([Xe, Xp])[trv], y[trv], sample_weight=wgt)
        oof_b[te] = gb.predict_proba(np.hstack([Xe, Xp])[te])[:, 1]
        for name, pp in (("GatedFusion (neural)", p), ("GradBoost fusion", oof_b[te])):
            r = metr(y[te], pp); r.update(model=name, fold=f); rows.append(r)
        print(f"fold {f}: gated AUROC={rows[-2]['auroc']:.3f}   gradboost AUROC={rows[-1]['auroc']:.3f}"
              f"   mean gate(ECG)={g.mean():.2f}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out_dir, "per_fold.csv"), index=False)
    L = ["| Model | AUROC | AUPRC | Sensitivity | Specificity | F1 |", "|---|---|---|---|---|---|"]
    for mname, d in df.groupby("model"):
        L.append(f"| {mname} | " + " | ".join(f"{d[c].mean():.3f} ± {d[c].std():.3f}" for c in
                 ("auroc", "auprc", "sensitivity", "specificity", "f1")) + " |")
    open(os.path.join(a.out_dir, "summary_table.md"), "w").write("\n".join(L) + "\n"); print("\n" + "\n".join(L))
    gd = pd.DataFrame(dict(patient=pat, y=y, gate_ecg=gate, p=oof_p, fold=fold))
    gd.to_csv(os.path.join(a.out_dir, "oof_gate_predictions.csv"), index=False)
    print("\nGate (1 = trust ECG, 0 = trust PPG), clean data:")
    print(gd.groupby("y").gate_ecg.agg(["mean", "std"]).rename(index={0: "non-AF", 1: "AF"}).round(3).to_string())
    print("\nsaved to", a.out_dir)

if __name__ == "__main__":
    main()