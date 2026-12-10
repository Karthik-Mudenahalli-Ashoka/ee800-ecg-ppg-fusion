#!/usr/bin/env python3
"""
Phase 6: uncertainty aware predictions (abstention) and failure case analysis.

It does NOT retrain anything. It only reads the predictions saved by phase 5:

    python phase6_uncertainty_failures.py --pred results_5b/predictions.npz --out-dir results_6

It needs numpy, scipy and matplotlib only. It runs in a few seconds.

What it answers
  1. Can the model say "I am not sure" when the signal is noisy? (abstention)
  2. If it answers only when it is confident, does accuracy go up? (selective prediction)
  3. Are the probabilities well calibrated? (Brier score and ECE)
  4. Where does it fail? Misses or false alarms, which patients, and what the gate was doing.
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata


def auc(y, p):
    # rank based AUROC, returns nan if only one class is present
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def sens_spec(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return tp, fp, fn, tn, sens, spec


def bal_acc(y, pred):
    s = sens_spec(y, pred)
    return np.nanmean([s[4], s[5]])


def ece(y, p, bins=10):
    # expected calibration error with equal width bins
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            total += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return total


def model_index(models, start):
    for i, m in enumerate(models):
        if m.startswith(start):
            return i
    raise SystemExit(f"model starting with '{start}' not found in {models}")


def kept_auc(y, p, u, cov):
    # keep the cov fraction of windows with the LOWEST uncertainty
    k = int(round(cov * len(y)))
    keep = np.argsort(u, kind="stable")[:k]
    return auc(y[keep], p[keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results_5b/predictions.npz")
    ap.add_argument("--out-dir", default="results_6")
    ap.add_argument("--clean-abstain", type=float, default=0.10,
                    help="share of CLEAN windows the model is allowed to abstain on")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    d = np.load(a.pred, allow_pickle=True)
    preds, gate3 = d["preds"], d["gate3"]
    y = d["y"].astype(int); patient = d["patient"]
    models = [str(m) for m in d["models"]]; conds = [str(c) for c in d["conds"]]
    NC, N = preds.shape[0], len(y)

    # condition names and snr values, saved as "name|snr"
    names, snrs = [], []
    for c in conds:
        n, s = c.rsplit("|", 1)
        names.append(n); snrs.append(None if s == "None" else float(s))
    label = [n if s is None else f"{n} {s:g} dB" for n, s in zip(names, snrs)]

    # the two models used for uncertainty: fusion GB and the gated network
    i_gb = model_index(models, "Fusion GB")
    i_nn = model_index(models, "Gated NN softmax")
    p_gb, p_nn = preds[:, i_gb, :], preds[:, i_nn, :]
    p_ens = (p_gb + p_nn) / 2
    gate_ecg, gate_ppg = gate3[:, :, 0], gate3[:, :, 1]

    # decision threshold: best sensitivity + specificity on the clean windows
    ci_clean = names.index("clean")
    grid = np.linspace(0.02, 0.98, 97)
    youden = [sens_spec(y, (p_ens[ci_clean] >= t).astype(int))[4] + sens_spec(y, (p_ens[ci_clean] >= t).astype(int))[5] for t in grid]
    thr = float(grid[int(np.nanargmax(youden))])
    print(f"decision threshold chosen on clean windows: {thr:.2f}")

    # two uncertainty scores, bigger means less sure
    u_margin = -np.abs(p_ens - thr)          # close to the threshold means unsure
    u_disagree = np.abs(p_gb - p_nn)         # the two models disagree
    wrong = ((p_ens >= thr).astype(int) != y[None, :])

    # abstention rule: set the cut on clean data so only a small share abstains there
    cut_margin = np.percentile(u_margin[ci_clean], 100 * (1 - a.clean_abstain))
    cut_dis = np.percentile(u_disagree[ci_clean], 100 * (1 - a.clean_abstain))

    covs = [1.0, 0.9, 0.8, 0.7, 0.5]
    rows_sel_m, rows_sel_d, rows_abs, rows_cal = [], [], [], []
    for ci in range(NC):
        yi, pi = y, p_ens[ci]
        am = [kept_auc(yi, pi, u_margin[ci], c) for c in covs]
        ad = [kept_auc(yi, pi, u_disagree[ci], c) for c in covs]
        sn = "-" if snrs[ci] is None else f"{snrs[ci]:g}"
        rows_sel_m.append(f"| {names[ci]} | {sn} | " + " | ".join(f"{v:.3f}" for v in am) + " |")
        rows_sel_d.append(f"| {names[ci]} | {sn} | " + " | ".join(f"{v:.3f}" for v in ad) + " |")

        ab_m = u_margin[ci] > cut_margin; ab_d = u_disagree[ci] > cut_dis
        err_ans = wrong[ci][~ab_m].mean() * 100 if (~ab_m).any() else np.nan
        err_abs = wrong[ci][ab_m].mean() * 100 if ab_m.any() else np.nan
        rows_abs.append(f"| {names[ci]} | {sn} | {ab_m.mean()*100:.1f} | {wrong[ci].mean()*100:.1f} | "
                        f"{err_ans:.1f} | {err_abs:.1f} | {ab_d.mean()*100:.1f} |")
        rows_cal.append(f"| {names[ci]} | {sn} | {np.mean((pi - yi) ** 2):.3f} | {ece(yi, pi):.3f} |")

    head_c = "| Condition | SNR (dB) | " + " | ".join(f"{int(c*100)}% kept" for c in covs) + " |\n|---|---|" + "---|" * len(covs)
    L = [f"Selective prediction. AUROC of the ensemble (fusion GB + gated NN average) on the kept windows only.",
         "Windows are kept from most sure to least sure. 100% kept is the normal AUROC.", "",
         "### Score 1: distance from the decision threshold", "", head_c] + rows_sel_m + \
        ["", "### Score 2: disagreement between fusion GB and gated NN", "", head_c] + rows_sel_d
    open(os.path.join(a.out_dir, "selective_prediction.md"), "w").write("\n".join(L) + "\n")

    L = [f"Abstention. The cut is set on clean windows so that {a.clean_abstain*100:.0f}% of clean windows abstain.",
         f"Decision threshold {thr:.2f}. Errors are counted at that threshold. Numbers are percentages.", "",
         "| Condition | SNR (dB) | abstain % (margin) | error % all | error % answered | error % abstained | abstain % (disagree) |",
         "|---|---|---|---|---|---|---|"] + rows_abs
    open(os.path.join(a.out_dir, "abstention.md"), "w").write("\n".join(L) + "\n")

    L = ["Calibration of the ensemble probability. Lower is better for both.",
         "The models were trained with class weights, so raw probabilities are not expected to be perfectly calibrated.", "",
         "| Condition | SNR (dB) | Brier | ECE |", "|---|---|---|---|"] + rows_cal
    open(os.path.join(a.out_dir, "calibration.md"), "w").write("\n".join(L) + "\n")

    # ---------------------------------------------------------------- failure analysis
    L = [f"Confusion counts of the ensemble at threshold {thr:.2f}. Miss rate = 1 - sensitivity, false alarm rate = 1 - specificity.", "",
         "| Condition | SNR (dB) | TP | FP | FN | TN | miss rate % | false alarm rate % |", "|---|---|---|---|---|---|---|---|"]
    conf = []
    for ci in range(NC):
        tp, fp, fn, tn, se, sp = sens_spec(y, (p_ens[ci] >= thr).astype(int))
        conf.append((se, sp))
        sn = "-" if snrs[ci] is None else f"{snrs[ci]:g}"
        L.append(f"| {names[ci]} | {sn} | {tp} | {fp} | {fn} | {tn} | {(1-se)*100:.1f} | {(1-sp)*100:.1f} |")
    open(os.path.join(a.out_dir, "failure_confusion.md"), "w").write("\n".join(L) + "\n")

    # worst case condition per noise family (lowest snr)
    families = ["ECG noise: bw", "ECG noise: em", "ECG noise: ma", "PPG motion", "BOTH: ECG em + PPG motion"]
    worst = {}
    for fam in families:
        ids = [i for i in range(NC) if names[i] == fam]
        if ids:
            worst[fam] = min(ids, key=lambda i: snrs[i])

    # patients that fail most, in clean data and in the worst noise of each family
    L = ["Patients with the highest error rate (ensemble, threshold " + f"{thr:.2f}). Only patients with at least 20 windows.", ""]
    show = [("clean", ci_clean)] + [(f"{fam} at {snrs[i]:g} dB", i) for fam, i in worst.items()]
    for title, ci in show:
        L += [f"### {title}", "", "| patient | windows | AF windows | errors | error % | misses | false alarms |", "|---|---|---|---|---|---|---|"]
        out = []
        for p in np.unique(patient):
            m = patient == p
            if m.sum() < 20:
                continue
            pr = (p_ens[ci][m] >= thr).astype(int); yy = y[m]
            fn = int(((pr == 0) & (yy == 1)).sum()); fp = int(((pr == 1) & (yy == 0)).sum())
            out.append((p, int(m.sum()), int(yy.sum()), fn + fp, 100 * (fn + fp) / m.sum(), fn, fp))
        for r in sorted(out, key=lambda r: -r[4])[:6]:
            L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.1f} | {r[5]} | {r[6]} |")
        L.append("")
    open(os.path.join(a.out_dir, "failure_patients.md"), "w").write("\n".join(L) + "\n")

    # what was the gate doing on the windows that went wrong
    def entropy2(g1, g2):
        s = g1 + g2 + 1e-9; a1, a2 = g1 / s, g2 / s
        return -(a1 * np.log2(a1 + 1e-9) + a2 * np.log2(a2 + 1e-9))
    L = ["Gate behaviour on correct and wrong windows (gated NN softmax gate). Gate entropy is 0 when the gate fully trusts one sensor and 1 when it splits evenly.", "",
         "| Condition | SNR (dB) | ECG gate (correct) | ECG gate (wrong) | entropy (correct) | entropy (wrong) | wrong windows |", "|---|---|---|---|---|---|---|"]
    for ci in range(NC):
        if np.isnan(gate_ecg[ci]).all():
            continue
        w = wrong[ci]; ok = ~w
        ent = entropy2(gate_ecg[ci], gate_ppg[ci])
        sn = "-" if snrs[ci] is None else f"{snrs[ci]:g}"
        g_ok = np.nanmean(gate_ecg[ci][ok]) if ok.any() else np.nan
        g_w = np.nanmean(gate_ecg[ci][w]) if w.any() else np.nan
        e_ok = np.nanmean(ent[ok]) if ok.any() else np.nan
        e_w = np.nanmean(ent[w]) if w.any() else np.nan
        L.append(f"| {names[ci]} | {sn} | {g_ok:.2f} | {g_w:.2f} | {e_ok:.2f} | {e_w:.2f} | {int(w.sum())} |")
    open(os.path.join(a.out_dir, "failure_gate.md"), "w").write("\n".join(L) + "\n")

    # ---------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    col = {"clean": "#555555", "ECG noise: em": "#0072B2", "PPG motion": "#D55E00", "BOTH: ECG em + PPG motion": "#CC79A7"}
    nice = {"clean": "Clean", "ECG noise: em": "ECG electrode noise", "PPG motion": "PPG wrist motion", "BOTH: ECG em + PPG motion": "Both noisy"}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cg = np.linspace(0.3, 1.0, 15)
    pick = [("clean", ci_clean)] + [(f, worst[f]) for f in ("ECG noise: em", "PPG motion", "BOTH: ECG em + PPG motion") if f in worst]
    for key, ci in pick:
        ax[0].plot(cg * 100, [kept_auc(y, p_ens[ci], u_margin[ci], c) for c in cg], color=col[key], lw=2,
                   label=nice[key] + ("" if key == "clean" else f" ({snrs[ci]:g} dB)"))
    ax[0].set_xlabel("Share of windows the model answers (%)"); ax[0].set_ylabel("AUROC on answered windows")
    ax[0].set_title("Answering only when sure"); ax[0].invert_xaxis(); ax[0].legend(frameon=False, fontsize=8)
    for key in ("ECG noise: em", "PPG motion", "BOTH: ECG em + PPG motion"):
        ids = sorted([i for i in range(NC) if names[i] == key], key=lambda i: -snrs[i])
        if ids:
            ax[1].plot([snrs[i] for i in ids], [(u_margin[i] > cut_margin).mean() * 100 for i in ids], marker="o", color=col[key], lw=2, label=nice[key])
    ax[1].axhline(a.clean_abstain * 100, color="#555555", ls=":", lw=1)
    ax[1].set_xlabel("SNR (dB), noisier to the right"); ax[1].set_ylabel("Windows the model abstains on (%)")
    ax[1].set_title("Abstention grows with noise"); ax[1].invert_xaxis(); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "fig_uncertainty.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key in ("ECG noise: em", "PPG motion", "BOTH: ECG em + PPG motion"):
        ids = sorted([i for i in range(NC) if names[i] == key], key=lambda i: -snrs[i])
        if not ids:
            continue
        xs = [snrs[i] for i in ids]
        ax[0].plot(xs, [(1 - conf[i][0]) * 100 for i in ids], marker="o", color=col[key], lw=2, label=nice[key])
        ax[1].plot(xs, [(1 - conf[i][1]) * 100 for i in ids], marker="o", color=col[key], lw=2, label=nice[key])
    for k, t in enumerate(("Missed AF (miss rate %)", "False alarms (false alarm rate %)")):
        ax[k].set_title(t); ax[k].set_xlabel("SNR (dB), noisier to the right"); ax[k].invert_xaxis(); ax[k].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "fig_failures.png"), dpi=160); plt.close(fig)

    # short summary on screen
    print("\nKey results (ensemble):")
    print(f"{'condition':44s} {'AUROC':>6s} {'AUROC@80%':>10s} {'abstain%':>9s} {'err% ans':>9s} {'err% abs':>9s}")
    for key, ci in [("clean", ci_clean)] + [(f, worst[f]) for f in worst]:
        ab = u_margin[ci] > cut_margin
        print(f"{label[ci]:44s} {auc(y, p_ens[ci]):6.3f} {kept_auc(y, p_ens[ci], u_margin[ci], 0.8):10.3f} "
              f"{ab.mean()*100:9.1f} {wrong[ci][~ab].mean()*100:9.1f} {(wrong[ci][ab].mean()*100 if ab.any() else float('nan')):9.1f}")
    print("\nsaved to", a.out_dir)


if __name__ == "__main__":
    main()
