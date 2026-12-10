#!/usr/bin/env python3
"""
Phase 7: signal quality check for abstention.

Phase 6 showed that abstaining based on the model's own probability does not work when BOTH sensors are
noisy (the model is confidently wrong). This script tests a separate signal quality check that looks at
the raw windows instead of the model output:

  1. ECG and PPG should find about the same number of heartbeats in a 10 second window.
     If they disagree a lot, at least one signal is bad.
  2. A window with an impossible heart rate (under 30 or over 210 bpm) is flagged as bad.

It rebuilds the SAME corrupted test windows that phase 5 used (same noise banks, same seeds, same fold
order), computes the quality numbers on them, and then compares three abstention rules using the
predictions that phase 5 saved.

Put it in the same folder as the other phase files (and phase6_uncertainty_failures.py). Run from 'data':

    python phase7_signal_quality.py --windows out/perform_windows.npz --data-root . \
        --pred results_5b/predictions.npz --out-dir results_7

Use --reuse to skip the slow window rebuild if results_7/sqi.npz already exists.
"""
import argparse, glob, os, warnings, zipfile
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2b_rhythm_features import detect_r_peaks
from phase4_noise_robustness import load_nstdb, corrupt_ecg, corrupt_ppg, SNRS, K
from phase4b_noise_aware import find, read_ts_accel
from phase6_uncertainty_failures import auc, sens_spec, model_index

warnings.filterwarnings("ignore")
FS = 125


def quality_numbers(e, p):
    # simple quality numbers for one 10 second window
    r = detect_r_peaks(e)
    s, _ = find_peaks(p, distance=int(.3 * FS), prominence=.4)
    nr, ns = len(r), len(s)
    disagree = abs(nr - ns) / max(nr, ns, 1)
    impossible = float(nr < 5 or nr > 35 or ns < 5 or ns > 35)
    short_rr = float((np.diff(r) / FS < 0.3).mean()) if nr >= 2 else 0.0
    return [disagree, impossible, short_rr, nr, ns]


def build_quality(a):
    W = np.load(a.windows)
    ecg, ppg = W["ecg"].astype(np.float32), W["ppg"].astype(np.float32)
    fold = W["fold"]; N = len(ecg)

    for z in glob.glob(os.path.join(a.data_root, "**", "*.zip"), recursive=True):
        if "noise" in os.path.basename(z).lower() or "nstdb" in os.path.basename(z).lower():
            dest = os.path.splitext(z)[0] + "_unzipped"
            if not os.path.isdir(dest):
                print("extracting", z); zipfile.ZipFile(z).extractall(dest)
    full = load_nstdb(a.data_root)
    assert set(full) == {"bw", "em", "ma"}, f"need bw/em/ma, found {sorted(full)}"
    nst_te = {k: v[int(.6 * len(v)):] for k, v in full.items()}

    # same test noise bank split as phase 5
    p_tr, p_te = find(a.data_root, "IEEEPPG_TRAIN.ts"), find(a.data_root, "IEEEPPG_TEST.ts")
    assert p_tr, "IEEEPPG_TRAIN.ts not found"
    if p_te:
        acc_te = read_ts_accel(p_te)
    else:
        acc_tr = read_ts_accel(p_tr); acc_te = acc_tr[len(acc_tr) // 2:]
        print("IEEEPPG_TEST.ts not found -> using second half of TRAIN, same as phase 5")

    # same condition list and order as phase 5
    conds = [("clean", "none", None)]
    conds += [(f"ECG noise: {t}", t, s) for t in ("bw", "em", "ma") for s in SNRS]
    conds += [("PPG motion", "motion", s) for s in SNRS] + [("BOTH: ECG em + PPG motion", "both", s) for s in SNRS]
    NC = len(conds)
    sqi = np.full((NC, N, 5), np.nan, np.float32)

    for f in range(K):
        te = fold == f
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
            sqi[ci, te] = np.array([quality_numbers(e, p) for e, p in zip(Xe, Xp)], np.float32)
        print(f"fold {f} done", flush=True)
    return sqi, [c[0] + "|" + str(c[2]) for c in conds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="out/perform_windows.npz"); ap.add_argument("--data-root", default=".")
    ap.add_argument("--pred", default="results_5b/predictions.npz"); ap.add_argument("--out-dir", default="results_7")
    ap.add_argument("--reuse", action="store_true"); ap.add_argument("--clean-abstain", type=float, default=0.10)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)

    P = np.load(a.pred, allow_pickle=True)
    saved_conds = [str(c) for c in P["conds"]]
    cache = os.path.join(a.out_dir, "sqi.npz")
    if a.reuse and os.path.exists(cache):
        sqi = np.load(cache)["sqi"]; print("loaded", cache)
    else:
        sqi, mine = build_quality(a)
        assert mine == saved_conds, "condition list differs from the saved predictions"
        np.savez_compressed(cache, sqi=sqi)

    preds = P["preds"]; y = P["y"].astype(int); models = [str(m) for m in P["models"]]
    NC = preds.shape[0]
    names, snrs = [], []
    for c in saved_conds:
        n, s = c.rsplit("|", 1); names.append(n); snrs.append(None if s == "None" else float(s))
    ci0 = names.index("clean")

    i_gb, i_nn = model_index(models, "Fusion GB"), model_index(models, "Gated NN softmax")
    p_ens = (preds[:, i_gb, :] + preds[:, i_nn, :]) / 2
    grid = np.linspace(0.02, 0.98, 97)
    yo = [sum(sens_spec(y, (p_ens[ci0] >= t).astype(int))[4:6]) for t in grid]
    thr = float(grid[int(np.nanargmax(yo))])
    wrong = ((p_ens >= thr).astype(int) != y[None, :])

    u_model = -np.abs(p_ens - thr)                    # rule A: model not sure
    u_qual = sqi[:, :, 0] + sqi[:, :, 1]              # rule B: signal quality (beat count disagreement + impossible rate)

    def cut_for(u, share):
        return np.percentile(u[ci0], 100 * (1 - share))

    share = a.clean_abstain
    abst = {"A model confidence": u_model > cut_for(u_model, share),
            "B signal quality": u_qual > cut_for(u_qual, share),
            "A+B both rules": (u_model > cut_for(u_model, share / 2)) | (u_qual > cut_for(u_qual, share / 2))}

    def stats(ci, ab):
        keep = ~ab
        ea = wrong[ci][keep].mean() * 100 if keep.any() else np.nan
        eb = wrong[ci][ab].mean() * 100 if ab.any() else np.nan
        return ab.mean() * 100, ea, eb, auc(y[keep], p_ens[ci][keep]) if keep.any() else np.nan

    L = [f"Signal quality abstention. All rules are set on clean windows to abstain on about {share*100:.0f}% of clean data (A+B uses {share*50:.0f}% each).",
         f"Decision threshold {thr:.2f}. Error % uses that threshold. AUROC is on the answered windows only.", ""]
    for rule, ab in abst.items():
        L += [f"### Rule {rule}", "", "| Condition | SNR (dB) | AUROC all | abstain % | error % answered | error % abstained | AUROC answered |", "|---|---|---|---|---|---|---|"]
        for ci in range(NC):
            s = stats(ci, ab[ci]); sn = "-" if snrs[ci] is None else f"{snrs[ci]:g}"
            L.append(f"| {names[ci]} | {sn} | {auc(y, p_ens[ci]):.3f} | {s[0]:.1f} | {s[1]:.1f} | {s[2]:.1f} | {s[3]:.3f} |")
        L.append("")
    open(os.path.join(a.out_dir, "sqi_abstention.md"), "w").write("\n".join(L) + "\n")

    # does the quality score separate noisy windows from clean ones at all?
    L = ["Mean quality numbers per condition (beat count disagreement, share of impossible heart rates, share of very short RR gaps).", "",
         "| Condition | SNR (dB) | disagreement | impossible % | short RR % | ECG beats | PPG beats |", "|---|---|---|---|---|---|---|"]
    for ci in range(NC):
        m = np.nanmean(sqi[ci], 0); sn = "-" if snrs[ci] is None else f"{snrs[ci]:g}"
        L.append(f"| {names[ci]} | {sn} | {m[0]:.3f} | {m[1]*100:.1f} | {m[2]*100:.1f} | {m[3]:.1f} | {m[4]:.1f} |")
    open(os.path.join(a.out_dir, "sqi_numbers.md"), "w").write("\n".join(L) + "\n")

    # figure
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    col = {"A model confidence": "#0072B2", "B signal quality": "#D55E00", "A+B both rules": "#009E73"}
    fam = "BOTH: ECG em + PPG motion"
    ids = sorted([i for i in range(NC) if names[i] == fam], key=lambda i: -snrs[i])
    xs = [snrs[i] for i in ids]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for rule, ab in abst.items():
        ax[0].plot(xs, [ab[i].mean() * 100 for i in ids], marker="o", lw=2, color=col[rule], label=rule)
        ax[1].plot(xs, [stats(i, ab[i])[1] for i in ids], marker="o", lw=2, color=col[rule], label=rule)
    ax[1].plot(xs, [wrong[i].mean() * 100 for i in ids], marker="o", lw=2, color="#555555", ls="--", label="no abstention")
    ax[0].set_title("Share of windows the system abstains on"); ax[0].set_ylabel("%")
    ax[1].set_title("Error rate on windows it answers"); ax[1].set_ylabel("%")
    for k in (0, 1):
        ax[k].set_xlabel("SNR (dB), both sensors noisy, noisier to the right"); ax[k].invert_xaxis(); ax[k].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "fig_sqi.png"), dpi=160); plt.close(fig)

    keyc = [("clean", ci0)]
    for f in ("ECG noise: em", "ECG noise: ma", "PPG motion", "BOTH: ECG em + PPG motion"):
        ids_ = [i for i in range(NC) if names[i] == f]
        if ids_:
            keyc.append((f, min(ids_, key=lambda i: snrs[i])))
    print(f"\nKey results (threshold {thr:.2f}, about {share*100:.0f}% abstention on clean). Format: abstain% / error% answered / error% abstained")
    print(f"{'condition':40s} {'no abstention':>14s} " + " ".join(f"{r:>26s}" for r in abst))
    for f, ci in keyc:
        row = f"{f + ' ' + ('' if snrs[ci] is None else format(snrs[ci], 'g') + ' dB'):40s} {wrong[ci].mean()*100:13.1f}% "
        for rule, ab in abst.items():
            s = stats(ci, ab[ci]); row += f" {s[0]:6.1f} / {s[1]:5.1f} / {s[2]:5.1f}   "
        print(row)
    print("\nsaved to", a.out_dir)


if __name__ == "__main__":
    main()
