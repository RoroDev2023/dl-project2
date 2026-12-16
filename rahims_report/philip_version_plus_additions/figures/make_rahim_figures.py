"""Entropy and gradient-norm panels for the GRPO-dynamics addition.

Other rah_*.pdf figures are copied from rahims_report/figures (built by its make_figures.py).
Run from this folder:  python figures/make_rahim_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT.parent / "data"  # rahims_report/data
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
runs = [("MLP+QV-350 (no SFT)", "t4_mlpqv2_s42_log.jsonl", "#c2571a", "--"),
        ("SFT+GRPO-400", "cl_sftgrpo_s42_log.jsonl", "#1f5fa8", "-")]
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.8), layout="constrained")
for label, name, col, ls in runs:
    rows = [json.loads(l) for l in open(LOGS / name)]
    rows = [r for r in rows if "entropy" in r]
    st = [r["step"] for r in rows]
    for ax, key in zip(axes, ["entropy", "grad_norm"]):
        y = [float(r[key]) for r in rows]
        sm = [sum(y[max(0, i - 9):i + 1]) / len(y[max(0, i - 9):i + 1]) for i in range(len(y))]
        ax.plot(st, sm, color=col, ls=ls, lw=1.0, label=label)
axes[0].set_yscale("log")
axes[0].set_title("Token entropy", fontsize=8)
axes[1].set_title("Gradient norm", fontsize=8)
for ax in axes:
    ax.set_xlabel("GRPO step")
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6.5, frameon=False, loc="outside lower center", ncol=2)
fig.savefig(ROOT / "figures" / "rah_dynamics.pdf")
