#!/usr/bin/env python3
"""
Phase 5: final, statistically rigorous evaluation.

Put in the same folder as phase1_preprocess.py, phase2b_rhythm_features.py, phase3_gated_fusion.py,
phase4_noise_robustness.py and phase4b_noise_aware.py.  Run from your 'data' folder:

    python phase5_final_evaluation.py --windows out/perform_windows.npz --data-root . --out-dir results_5

Needs the same packages as Phase 4 (+ scipy).  Expect roughly 40-90 minutes; it prints progress.

What is new compared with Phase 4b
  1. CROSS-MODAL COUPLING features: how well each ECG beat lines up with a PPG pulse (fraction of coupled
     beats, pulse-transit-time spread, beat-count disagreement).  Used in "Fusion+coupling GB" and in a
     3-branch gated network (ECG branch, PPG branch, cross-modal branch) whose gate is a softmax over the
     branches that are actually available (a missing/blanked modality gets weight 0).
  2. STATISTICS: patient-level bootstrap 95% confidence intervals for every AUROC, and PAIRED bootstrap
     differences (same resampled patients for both models) with P(difference > 0).
  3. GATE VALIDATION (faithfulness): (a) does the gate prefer ECG exactly on the windows where the
     ECG-only mode of the SAME network is more accurate than its PPG-only mode?  (b) perturbation test of
     feature attributions: permuting the top-k attributed features must hurt more than permuting k random ones.
  4. NOISE-MODEL CALIBRATION against REAL exercise data: heart-rate error (peak-counting AND spectral estimators) on
     the real wrist-PPG recordings in IEEEPPG_TEST.ts (label = true HR) versus our clean PPG windows corrupted by the
     simulated motion noise at each SNR.  The script says whether real error rises with motion (mapping valid) or not.
  5. NOISE-AWARE SINGLE-SENSOR CONTROLS: ECG-only and PPG-only GB trained on the same corrupted training copies as the
     fusion models, so any fusion advantage is not due to noise-aware training alone.

Protocol otherwise identical to Phase 4b (patient-level folds; noise-aware training with separate train/test noise;
single-sensor reference models are trained on clean data).
"""
import argparse, glob, os, warnings, zipfile
import numpy as np, pandas as pd
from scipy.signal import find_peaks
from scipy.stats import rankdata, spearmanr
import torch, torch.nn as nn

from phase1_preprocess import bp_ppg, zscore
from phase2b_rhythm_features import feats, detect_r_peaks
from phase4_noise_robustness import load_nstdb, corrupt_ecg, corrupt_ppg, gb, SNRS, K
from phase4b_noise_aware import find, make_augmented, read_ts_accel

warnings.filterwarnings("ignore")
FS = 125
MODELS = ["ECG-only (clean-trained GB)", "PPG-only (clean-trained GB)", "Fusion GB (noise-aware)",
          "Fusion+coupling GB (noise-aware)", "Gated NN (noise-aware)", "Gated NN softmax (noise-aware)",
          "Gated NN +coupling (noise-aware)", "ECG-only (noise-aware GB)", "PPG-only (noise-aware GB)"]
M_E, M_P, M_F, M_FC, M_G2, M_G3, M_G3C, M_EN, M_PN = range(9)
NF = 14 + 14          # attribution / perturbation are done over the 28 ECG+PPG rhythm features


# ------------------------------------------------------------------ coupling features
def coupling(e, p):
    r = detect_r_peaks(e)
    s, _ = find_peaks(p, distance=int(.3 * FS), prominence=.4)
    f = np.zeros(5, np.float32)
    if len(r) < 4 or len(s) < 4:
        return f
    ptt = []
    for x in r[:-1]:
        c = s[(s > x + int(.1 * FS)) & (s < x + int(.6 * FS))]
        if len(c): ptt.append((c[0] - x) / FS)
    ptt = np.array(ptt)
    f[0] = len(ptt) / (len(r) - 1); f[1] = abs(len(r) - len(s)) / max(len(r), len(s))
    if len(ptt) >= 3: f[2] = ptt.std(); f[3] = np.abs(np.diff(ptt)).mean()
    f[4] = min(len(r), len(s))
    return f

def cfeats(E, P):
    return np.stack([coupling(a, b) for a, b in zip(E, P)])


# ------------------------------------------------------------------ 3-branch gated network
class GMU3(nn.Module):
    def __init__(s, de=14, dp=14, dc=5, h=32, p=0.2, use_cross=True):
        super().__init__()
        s.use_cross = use_cross
        s.e, s.p, s.c = nn.Linear(de, h), nn.Linear(dp, h), nn.Linear(dc, h)
        s.g = nn.Linear(de + dp + dc + 3, 3)
        s.cls = nn.Sequential(nn.Dropout(p), nn.Linear(h, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(s, xe, xp, xc, me, mp):
        mc = me * mp if s.use_cross else torch.zeros_like(me)
        if not s.use_cross: xc = torch.zeros_like(xc)
        he, hp, hc = torch.tanh(s.e(xe)), torch.tanh(s.p(xp)), torch.tanh(s.c(xc))
        lg = s.g(torch.cat([xe, xp, xc, me, mp, mc], 1)).masked_fill(torch.cat([me, mp, mc], 1) < 0.5, -1e4)
        g = torch.softmax(lg, 1)
        return s.cls(g[:, :1] * he + g[:, 1:2] * hp + g[:, 2:3] * hc).squeeze(-1), g


class Gated3:
    def __init__(self, Fe, Fp, C, y, tr, va, seed, md=0.15, use_cross=True):
        torch.manual_seed(seed); np.random.seed(seed)
        X = np.hstack([Fe, Fp, C]); self.mu, self.sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        Z = T((X - self.mu) / self.sd); yt = T(y); ones = torch.ones(len(y), 1)
        sp = lambda z: (z[:, :14], z[:, 14:28], z[:, 28:])
        m = GMU3(use_cross=use_cross); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2)
        pw = torch.tensor((y[tr] == 0).sum() / max(y[tr].sum(), 1), dtype=torch.float32)
        lf = nn.BCEWithLogitsLoss(pos_weight=pw); tri = np.where(tr)[0]; best, bs, bad = 1e9, None, 0
        for ep in range(200):
            m.train(); perm = np.random.permutation(tri)
            for i in range(0, len(perm), 128):
                b = perm[i:i + 128]; d = torch.rand(len(b))
                de = (d < md).float().unsqueeze(1); dp = ((d >= md) & (d < 2 * md)).float().unsqueeze(1)
                me, mp = 1 - de, 1 - dp; xe, xp, xc = sp(Z[b])
                lg, _ = m(xe * me, xp * mp, xc * me * mp, me, mp)
                opt.zero_grad(); lf(lg, yt[b]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                xe, xp, xc = sp(Z[va]); lv, _ = m(xe, xp, xc, ones[va], ones[va])
                vl = nn.functional.binary_cross_entropy_with_logits(lv, yt[va], pos_weight=pw).item()
            if vl < best - 1e-4: best, bad = vl, 0; bs = {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 15: break
        m.load_state_dict(bs); m.eval(); self.m = m

    def _z(self, X):
        return torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)

    def predict(self, Fe, Fp, C, drop_e=False, drop_p=False):
        Z = self._z(np.hstack([Fe, Fp, C])); n = len(Z)
        me = torch.full((n, 1), 0.0 if drop_e else 1.0); mp = torch.full((n, 1), 0.0 if drop_p else 1.0)
        with torch.no_grad():
            lg, g = self.m(Z[:, :14] * me, Z[:, 14:28] * mp, Z[:, 28:] * me * mp, me, mp)
        return torch.sigmoid(lg).numpy(), g.numpy()

    def predict_raw(self, X):
        return self.predict(X[:, :14], X[:, 14:28], X[:, 28:])[0]

    def attribution(self, Fe, Fp, C):
        Z = self._z(np.hstack([Fe, Fp, C])).requires_grad_(True); n = len(Z); o = torch.ones(n, 1)
        lg, _ = self.m(Z[:, :14], Z[:, 14:28], Z[:, 28:], o, o); lg.sum().backward()
        return (Z.grad * Z.detach()).abs().mean(0).numpy()


def fit_gmu2(Fe, Fp, y, tr, va, seed):
    from phase4_noise_robustness import fit_gmu
    return fit_gmu(Fe, Fp, y, tr, va, seed)


# ------------------------------------------------------------------ stats helpers
def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

# ------------------------------------------------------------------ real-data HR calibration
def read_ts_full(path, max_series=1500):
    ppg, acc, lab = [], [], []
    with open(path) as f:
        started = False
        for line in f:
            if not started:
                started = line.strip().lower().startswith("@data"); continue
            parts = line.strip().split(":")
            if len(parts) < 5: continue
            d = [np.array(p.split(","), float) for p in parts[:5]]
            ppg.append(d[0]); acc.append(np.stack(d[2:5]))
            lab.append(float(parts[5]) if len(parts) > 5 and parts[5] else np.nan)
            if len(ppg) >= max_series: break
    return np.stack(ppg), np.stack(acc), np.array(lab)

def hr_from_ppg(x):
    z = zscore(bp_ppg(x)); pk, _ = find_peaks(z, distance=int(.3 * FS), prominence=.4)
    if len(pk) < 4: return np.nan
    rr = np.diff(pk) / FS; rr = rr[(rr > .25) & (rr < 2)]
    return 60.0 / np.median(rr) if len(rr) >= 3 else np.nan

def hr_from_ecg(x):
    pk = detect_r_peaks(x)
    if len(pk) < 4: return np.nan
    rr = np.diff(pk) / FS; rr = rr[(rr > .25) & (rr < 2)]
    return 60.0 / np.median(rr) if len(rr) >= 3 else np.nan

def hr_spectral(x):
    """Dominant spectral peak of the band-passed PPG in 0.7-3.5 Hz (42-210 bpm); not affected by dicrotic notches."""
    z = zscore(bp_ppg(x)); n = 1 << 14
    sp = np.abs(np.fft.rfft(z * np.hanning(len(z)), n)); fr = np.fft.rfftfreq(n, 1 / FS)
    m = (fr >= .7) & (fr <= 3.5)
    return 60.0 * fr[m][np.argmax(sp[m])] if sp[m].max() > 0 else np.nan

def err_stats(err):
    ok = np.isfinite(err)
    return dict(median_abs_err_bpm=float(np.nanmedian(err)), p90_abs_err_bpm=float(np.nanpercentile(err[ok], 90)),
                failure_rate=float(1 - ok.mean()))


def calibration(ecg, ppg, ts_test_path, acc_te, out_dir):
    ppg_r, acc_r, lab = read_ts_full(ts_test_path)
    keep = np.isfinite(lab); ppg_r, acc_r, lab = ppg_r[keep], acc_r[keep], lab[keep]
    inten = np.sqrt((acc_r - acc_r.mean(2, keepdims=True)).var(2).sum(1))
    t = np.quantile(inten, [1 / 3, 2 / 3])
    levels = (("REAL low motion", inten <= t[0]), ("REAL mid motion", (inten > t[0]) & (inten <= t[1])),
              ("REAL high motion", inten > t[1]))
    rng = np.random.RandomState(0); sel = rng.choice(len(ecg), min(800, len(ecg)), replace=False)
    hr_true = np.array([hr_from_ecg(w) for w in ecg[sel]]); ok = np.isfinite(hr_true)
    Xp = ppg[sel][ok]; hr_true = hr_true[ok]
    Xn_by = {snr: corrupt_ppg(Xp, acc_te, snr, 5) for snr in SNRS}
    print("(real mean label HR per motion tertile: " + ", ".join(
        f"{nm.split()[1]} {np.mean(lab[m]):.0f} bpm" for nm, m in levels) + ")")
    out = []
    for est_name, est in (("peak-counting estimator", hr_from_ppg), ("spectral estimator", hr_spectral)):
        err_real = np.array([abs(est(w) - l) for w, l in zip(ppg_r, lab)])
        rows = [dict(source="REAL exercise (all)", **err_stats(err_real))]
        for nm, msk in levels: rows.append(dict(source=nm, **err_stats(err_real[msk])))
        rows.append(dict(source="SIM clean PPG (no noise)", **err_stats(np.array([abs(est(w) - h) for w, h in zip(Xp, hr_true)]))))
        sim_med = {}
        for snr in SNRS:
            e = np.array([abs(est(w) - h) for w, h in zip(Xn_by[snr], hr_true)])
            rows.append(dict(source=f"SIM motion {snr} dB", **err_stats(e))); sim_med[snr] = np.nanmedian(e)
        df = pd.DataFrame(rows); df.insert(0, "estimator", est_name)
        L = [f"### HR estimator: {est_name}", "",
             "| Source | median abs HR error (bpm) | 90th pct (bpm) | beat-detection failure rate |", "|---|---|---|---|"]
        for _, r in df.iterrows():
            L.append(f"| {r.source} | {r.median_abs_err_bpm:.1f} | {r.p90_abs_err_bpm:.1f} | {r.failure_rate:.2f} |")
        mono = [float(df[df.source == nm].median_abs_err_bpm.iloc[0]) for nm, _ in levels]
        L += ["", "Closest simulated SNR (by median error) to each real motion level:"]
        for (nm, _), m in zip(levels, mono):
            s_ = min(sim_med, key=lambda k: abs(sim_med[k] - m)); L.append(f"- {nm}: median {m:.1f} bpm ~ simulated {s_} dB")
        L.append("- real error increases with motion (low < mid < high): " + ("YES - mapping is meaningful" if mono[0] < mono[1] < mono[2]
                 else "NO - mapping is NOT reliable for this estimator"))
        L.append(""); out.append(df); print("\n".join(L)); open(os.path.join(out_dir, "noise_calibration.md"), "a").write("\n".join(L) + "\n")
    pd.concat(out).to_csv(os.path.join(out_dir, "noise_calibration.csv"), index=False)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz"); ap.add_argument("--data-root", default=".")
    ap.add_argument("--out-dir", default="results_5"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--copies", type=int, default=2); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    W = np.load(a.windows)
    ecg, ppg = W["ecg"].astype(np.float32), W["ppg"].astype(np.float32)
    y, fold, pat = W["y"].astype(np.float32), W["fold"], W["patient"]; N = len(y)
    yi = y.astype(int)

    for z in glob.glob(os.path.join(a.data_root, "**", "*.zip"), recursive=True):
        if "noise" in os.path.basename(z).lower() or "nstdb" in os.path.basename(z).lower():
            dest = os.path.splitext(z)[0] + "_unzipped"
            if not os.path.isdir(dest): print("extracting", z); zipfile.ZipFile(z).extractall(dest)
    full = load_nstdb(a.data_root); assert set(full) == {"bw", "em", "ma"}, f"need bw/em/ma, found {sorted(full)}"
    nst_tr = {k: v[: int(.6 * len(v))] for k, v in full.items()}; nst_te = {k: v[int(.6 * len(v)):] for k, v in full.items()}
    p_tr, p_te = find(a.data_root, "IEEEPPG_TRAIN.ts"), find(a.data_root, "IEEEPPG_TEST.ts")
    assert p_tr, "IEEEPPG_TRAIN.ts not found"
    acc_tr = read_ts_accel(p_tr)
    if p_te: acc_te = read_ts_accel(p_te)
    else:
        h = len(acc_tr) // 2; acc_te, acc_tr = acc_tr[h:], acc_tr[:h]; print("IEEEPPG_TEST.ts not found -> splitting TRAIN")
    print(f"noise banks: NSTDB {len(nst_tr['em'])}/{len(nst_te['em'])}; accel {len(acc_tr)}/{len(acc_te)} series")

    conds = [("clean", "none", None)]
    conds += [(f"ECG noise: {t}", t, s) for t in ("bw", "em", "ma") for s in SNRS]
    conds += [("PPG motion", "motion", s) for s in SNRS] + [("BOTH: ECG em + PPG motion", "both", s) for s in SNRS]
    NC = len(conds)
    gate_conds = {("clean", None), ("ECG noise: em", 0), ("PPG motion", 0), ("BOTH: ECG em + PPG motion", 6)}
    perturb_conds = {("clean", None), ("BOTH: ECG em + PPG motion", 6)}

    Fe0, Fp0, C0 = feats(ecg, "ecg"), feats(ppg, "ppg"), cfeats(ecg, ppg)
    print("building corrupted training copies ...", flush=True)
    Ea, Pa = make_augmented(ecg, ppg, nst_tr, acc_tr, a.copies, seed=7)
    Fea, Fpa, Ca = feats(Ea, "ecg"), feats(Pa, "ppg"), cfeats(Ea, Pa)
    Fe_all, Fp_all, C_all = np.vstack([Fe0, Fea]), np.vstack([Fp0, Fpa]), np.vstack([C0, Ca])
    y_all = np.tile(y, 1 + a.copies); fold_all = np.tile(fold, 1 + a.copies)

    preds = np.full((NC, len(MODELS), N), np.nan); gate3 = np.full((NC, N, 3), np.nan); gate2 = np.full((NC, N), np.nan)
    mode_e = {}; mode_p = {}; perturb = []
    rng = np.random.RandomState(0)
    for f in range(K):
        te = fold == f; va = fold == (f + 1) % K; tr = ~(te | va); trv = ~te
        c_e, c_p = gb(Fe0, y, trv), gb(Fp0, y, trv)
        trv_a = fold_all != f; tr_a = ~((fold_all == f) | (fold_all == (f + 1) % K)); va_a = fold_all == (f + 1) % K
        H_all = np.hstack([Fe_all, Fp_all])
        n_e, n_p = gb(Fe_all, y_all, trv_a), gb(Fp_all, y_all, trv_a)   # noise-aware SINGLE-sensor controls
        n_f = gb(H_all, y_all, trv_a); n_fc = gb(np.hstack([H_all, C_all]), y_all, trv_a)
        g2 = [fit_gmu2(Fe_all, Fp_all, y_all, tr_a, va_a, 100 * f + s) for s in range(a.seeds)]
        g3 = [Gated3(Fe_all, Fp_all, C_all, y_all, tr_a, va_a, 100 * f + s, use_cross=False) for s in range(a.seeds)]
        g3c = [Gated3(Fe_all, Fp_all, C_all, y_all, tr_a, va_a, 100 * f + s, use_cross=True) for s in range(a.seeds)]
        # attributions from validation fold (clean val windows), first seed model
        attr = g3[0].attribution(Fe0[va], Fp0[va], C0[va])[:NF]; order = np.argsort(-attr)
        Xe_t, Xp_t = ecg[te], ppg[te]
        for ci, (name, kind, snr) in enumerate(conds):
            seed = 1000 * f + ci; Xe, Xp = Xe_t, Xp_t
            if kind in nst_te: Xe = corrupt_ecg(Xe_t, nst_te[kind], snr, seed)
            if kind == "motion": Xp = corrupt_ppg(Xp_t, acc_te, snr, seed)
            if kind == "both":
                Xe = corrupt_ecg(Xe_t, nst_te["em"], snr, seed); Xp = corrupt_ppg(Xp_t, acc_te, snr, seed + 7)
            Fe = feats(Xe, "ecg") if Xe is not Xe_t else Fe0[te]
            Fp = feats(Xp, "ppg") if Xp is not Xp_t else Fp0[te]
            C = cfeats(Xe, Xp) if (Xe is not Xe_t or Xp is not Xp_t) else C0[te]
            H = np.hstack([Fe, Fp])
            preds[ci, M_E, te] = c_e.predict_proba(Fe)[:, 1]; preds[ci, M_P, te] = c_p.predict_proba(Fp)[:, 1]
            preds[ci, M_EN, te] = n_e.predict_proba(Fe)[:, 1]; preds[ci, M_PN, te] = n_p.predict_proba(Fp)[:, 1]
            preds[ci, M_F, te] = n_f.predict_proba(H)[:, 1]; preds[ci, M_FC, te] = n_fc.predict_proba(np.hstack([H, C]))[:, 1]
            o2 = [g(Fe, Fp) for g in g2]; preds[ci, M_G2, te] = np.mean([p for p, _ in o2], 0); gate2[ci, te] = np.mean([g for _, g in o2], 0)
            o3 = [g.predict(Fe, Fp, C) for g in g3]; preds[ci, M_G3, te] = np.mean([p for p, _ in o3], 0)
            gate3[ci, te] = np.mean([g for _, g in o3], 0)
            preds[ci, M_G3C, te] = np.mean([g.predict(Fe, Fp, C)[0] for g in g3c], 0)
            key = (name, None if snr is None else snr)
            if key in gate_conds:
                pe = np.mean([g.predict(Fe, Fp, C, drop_p=True)[0] for g in g3], 0)
                pp = np.mean([g.predict(Fe, Fp, C, drop_e=True)[0] for g in g3], 0)
                mode_e.setdefault(ci, np.full(N, np.nan))[te] = pe; mode_p.setdefault(ci, np.full(N, np.nan))[te] = pp
            if key in perturb_conds:
                X = np.hstack([Fe, Fp, C]); base = auc(yi[te], g3[0].predict_raw(X))
                for k in (1, 2, 3, 4, 6, 8):
                    def drop(cols):
                        Xp_ = X.copy()
                        for c in cols: Xp_[:, c] = rng.permutation(Xp_[:, c])
                        return base - auc(yi[te], g3[0].predict_raw(Xp_))
                    d_top = np.mean([drop(order[:k]) for _ in range(5)])
                    d_rand = np.mean([drop(rng.choice(NF, k, replace=False)) for _ in range(20)])
                    perturb.append(dict(condition=name, snr_db=snr if snr is not None else np.nan, fold=f, k=k,
                                        drop_top=d_top, drop_random=d_rand))
        print(f"fold {f} done", flush=True)
    np.savez_compressed(os.path.join(a.out_dir, "predictions.npz"), preds=preds, gate3=gate3, gate2=gate2, y=y,
                        fold=fold, patient=pat, models=np.array(MODELS), conds=np.array([c[0] + "|" + str(c[2]) for c in conds]))

    # ---------------- bootstrap CIs (patient level)
    pats = np.unique(pat); idxs = [np.where(pat == p)[0] for p in pats]; R = a.boot
    brng = np.random.RandomState(1); boots = np.full((R, NC, len(MODELS)), np.nan)
    for r in range(R):
        pick = brng.randint(len(pats), size=len(pats)); ix = np.concatenate([idxs[i] for i in pick]); yb = yi[ix]
        for ci in range(NC):
            for mi in range(len(MODELS)):
                boots[r, ci, mi] = auc(yb, preds[ci, mi, ix])
    point = np.array([[auc(yi, preds[ci, mi]) for mi in range(len(MODELS))] for ci in range(NC)])
    L = ["AUROC pooled over all held-out windows, with patient-level bootstrap 95% CI "
         f"({R} resamples of the 35 patients).", "",
         "| Condition | SNR | " + " | ".join(MODELS) + " |",
         "|" + "---|" * (2 + len(MODELS))]
    for ci, (name, kind, snr) in enumerate(conds):
        cells = []
        for mi in range(len(MODELS)):
            lo, hi = np.nanpercentile(boots[:, ci, mi], [2.5, 97.5]); cells.append(f"{point[ci, mi]:.3f} [{lo:.3f}, {hi:.3f}]")
        L.append(f"| {name} | {'-' if snr is None else snr} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out_dir, "auroc_with_ci.md"), "w").write("\n".join(L) + "\n")

    best = np.maximum(boots[:, :, M_E], boots[:, :, M_P]); bp = np.maximum(point[:, M_E], point[:, M_P])
    best_na = np.maximum(boots[:, :, M_EN], boots[:, :, M_PN]); bpn = np.maximum(point[:, M_EN], point[:, M_PN])
    comps = [("Fusion GB  minus  ECG-only (noise-aware GB)", boots[:, :, M_F] - boots[:, :, M_EN], point[:, M_F] - point[:, M_EN]),
             ("Fusion GB  minus  PPG-only (noise-aware GB)", boots[:, :, M_F] - boots[:, :, M_PN], point[:, M_F] - point[:, M_PN]),
             ("Fusion GB  minus  best NOISE-AWARE single sensor", boots[:, :, M_F] - best_na, point[:, M_F] - bpn),
             ("Gated NN softmax  minus  best NOISE-AWARE single sensor", boots[:, :, M_G3] - best_na, point[:, M_G3] - bpn),
             ("Fusion+coupling GB  minus  Fusion GB", boots[:, :, M_FC] - boots[:, :, M_F], point[:, M_FC] - point[:, M_F]),
             ("Gated NN +coupling  minus  Gated NN softmax", boots[:, :, M_G3C] - boots[:, :, M_G3], point[:, M_G3C] - point[:, M_G3]),
             ("Gated NN softmax  minus  Gated NN", boots[:, :, M_G3] - boots[:, :, M_G2], point[:, M_G3] - point[:, M_G2]),
             ("Fusion GB  minus  best single sensor", boots[:, :, M_F] - best, point[:, M_F] - bp),
             ("Fusion+coupling GB  minus  best single sensor", boots[:, :, M_FC] - best, point[:, M_FC] - bp),
             ("Gated NN  minus  best single sensor", boots[:, :, M_G2] - best, point[:, M_G2] - bp),
             ("Gated NN softmax  minus  best single sensor", boots[:, :, M_G3] - best, point[:, M_G3] - bp)]
    L = ["Paired patient-level bootstrap differences in AUROC (positive = first model better). "
         "'Best single sensor' = the better of the two clean-trained single-sensor models in each resample.", ""]
    for title, B, pt in comps:
        L += [f"### {title}", "", "| Condition | SNR | diff | 95% CI | P(diff>0) |", "|---|---|---|---|---|"]
        for ci, (name, kind, snr) in enumerate(conds):
            lo, hi = np.nanpercentile(B[:, ci], [2.5, 97.5])
            flag = " *" if lo > 0 else (" (worse)" if hi < 0 else "")
            L.append(f"| {name} | {'-' if snr is None else snr} | {pt[ci]:+.3f} | [{lo:+.3f}, {hi:+.3f}]{flag} | {np.nanmean(B[:, ci] > 0):.2f} |")
        L.append("")
    L.append("* = 95% CI excludes zero in favour of the first model; (worse) = excludes zero against it.")
    open(os.path.join(a.out_dir, "paired_differences.md"), "w").write("\n".join(L) + "\n")

    # ---------------- gate faithfulness
    L = ["Does the gate prefer the modality that is actually more accurate for that window?",
         "Per window: error of the SAME Gated NN softmax model run in ECG-only mode vs PPG-only mode (the other modality blanked).",
         "Only windows where the two modes differ by > 0.1 in error are used.", "",
         "| Condition | SNR | mean ECG gate | mean PPG gate | windows used | AUROC(ECG gate -> ECG mode better) | Spearman(gate_ECG - gate_PPG, err_PPG - err_ECG) |",
         "|---|---|---|---|---|---|---|"]
    for ci, (name, kind, snr) in enumerate(conds):
        if ci not in mode_e: continue
        ee, ep = np.abs(yi - mode_e[ci]), np.abs(yi - mode_p[ci]); dif = ep - ee; use = np.abs(dif) > 0.1
        g = gate3[ci]; gd = g[:, 0] - g[:, 1]
        a_ = auc((dif[use] > 0).astype(int), g[use, 0]) if use.sum() > 20 else np.nan
        rho = spearmanr(gd[use], dif[use])[0] if use.sum() > 20 else np.nan
        L.append(f"| {name} | {'-' if snr is None else snr} | {np.nanmean(g[:, 0]):.2f} | {np.nanmean(g[:, 1]):.2f} | "
                 f"{int(use.sum())} | {a_:.3f} | {rho:+.2f} |")
    L += ["", "Reading guide: AUROC 0.5 = the gate carries no information about which sensor is better for a window; "
          "near 1.0 = the gate is a faithful sensor-reliability signal."]
    open(os.path.join(a.out_dir, "gate_faithfulness.md"), "w").write("\n".join(L) + "\n")

    # ---------------- perturbation validation
    pdf = pd.DataFrame(perturb); pdf.to_csv(os.path.join(a.out_dir, "perturbation_raw.csv"), index=False)
    L = ["Perturbation validation of the attribution (gradient x input, ranked on the validation fold):",
         "AUROC drop after permuting the top-k attributed features vs k random features (mean over 5 folds).", "",
         "| Condition | k | drop: top-k | drop: random-k | folds where top-k hurts more |", "|---|---|---|---|---|"]
    for (name, snr), g in pdf.groupby(["condition", "snr_db"], dropna=False):
        for k, h in g.groupby("k"):
            L.append(f"| {name}{'' if np.isnan(snr) else f' {int(snr)} dB'} | {k} | {h.drop_top.mean():.3f} | {h.drop_random.mean():.3f} | "
                     f"{int((h.drop_top > h.drop_random).sum())}/{len(h)} |")
    open(os.path.join(a.out_dir, "perturbation_validation.md"), "w").write("\n".join(L) + "\n")

    # ---------------- plots
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {M_E: "#0072B2", M_P: "#D55E00", M_EN: "#56B4E9", M_PN: "#E69F00", M_F: "#009E73", M_G3: "#CC79A7"}
    fams = [("ECG noise: em", "ECG electrode-motion noise"), ("ECG noise: ma", "ECG muscle noise"),
            ("PPG motion", "PPG wrist-motion noise"), ("BOTH: ECG em + PPG motion", "Both sensors noisy")]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for ax, (fam, title) in zip(axs, fams):
        ids = [ci for ci, c in enumerate(conds) if c[0] == fam]; xs = [conds[ci][2] for ci in ids]
        for mi, c in col.items():
            lo = [np.nanpercentile(boots[:, ci, mi], 2.5) for ci in ids]; hi = [np.nanpercentile(boots[:, ci, mi], 97.5) for ci in ids]
            ax.plot(xs, [point[ci, mi] for ci in ids], marker="o", color=c, lw=1.8, ls="--" if mi in (M_EN, M_PN) else "-", label=MODELS[mi])
            ax.fill_between(xs, lo, hi, color=c, alpha=.15)
        ax.set_title(title); ax.set_xlabel("SNR (dB)  <- noisier"); ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("AUROC (95% CI)"); axs[0].legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "robustness_with_ci.png"), dpi=150); plt.close(fig)

    # ---------------- calibration against real exercise data
    if p_te:
        print("\nNoise-model calibration against REAL exercise data:")
        open(os.path.join(a.out_dir, "noise_calibration.md"), "w").close()
        calibration(ecg, ppg, p_te, acc_te, a.out_dir)
    else:
        print("IEEEPPG_TEST.ts not found: skipping calibration")

    print("\n" + open(os.path.join(a.out_dir, "paired_differences.md")).read())
    print(open(os.path.join(a.out_dir, "gate_faithfulness.md")).read())
    print(open(os.path.join(a.out_dir, "perturbation_validation.md")).read())
    print("saved to", a.out_dir)

if __name__ == "__main__":
    main()
