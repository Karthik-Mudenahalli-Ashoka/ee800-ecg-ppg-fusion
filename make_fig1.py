#!/usr/bin/env python3
"""Make Fig. 1 of the mid-stage report from the Phase 5 output.

Run from your data folder:
    python make_fig1.py --table results_5/auroc_with_ci.md --out fig1.png
Needs: matplotlib
"""
import argparse, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--table", default="results_5/auroc_with_ci.md"); ap.add_argument("--out", default="fig1.png")
a = ap.parse_args()

rows = [l for l in open(a.table) if l.startswith("|")]
header = [c.strip() for c in rows[0].strip("|\n").split("|")]
data = {}
for l in rows[2:]:
    c = [x.strip() for x in l.strip("|\n").split("|")]
    for name, cell in zip(header[2:], c[2:]):
        m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", cell)
        data[(c[0], c[1], name)] = tuple(float(v) for v in m.groups())

MODELS = {"ECG only": ("ECG-only (clean-trained GB)", "#0072B2", "s", "--"),
          "PPG only": ("PPG-only (clean-trained GB)", "#D55E00", "^", ":"),
          "Fusion": ("Fusion GB (noise-aware)", "#009E73", "o", "-")}
SNRS = ["24", "18", "12", "6", "0", "-6"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.6})
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True)
for ax, (cond, title) in zip(axs, [("PPG motion", "(a) PPG wrist motion"), ("ECG noise: em", "(b) ECG electrode motion")]):
    x = [int(s) for s in SNRS]
    for label, (col, colr, mk, ls) in MODELS.items():
        v = [data[(cond, s, col)] for s in SNRS]
        ax.plot(x, [p for p, _, _ in v], color=colr, marker=mk, ms=3, lw=1.1, ls=ls, label=label)
        ax.fill_between(x, [lo for _, lo, _ in v], [hi for _, _, hi in v], color=colr, alpha=.15, lw=0)
    ax.set_title(title, fontsize=7); ax.set_xlabel("SNR (dB)"); ax.invert_xaxis(); ax.set_xticks(x)
    ax.set_ylim(.38, 1.01); ax.grid(axis="y", lw=.3, alpha=.5); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("AUROC"); axs[0].legend(frameon=False, fontsize=6, loc="lower left")
fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(a.out, dpi=400)
print("saved", a.out)
