"""Figures for the report. All numbers are from our evaluation logs (compare.py / audit_preds.py)
and the Kaggle submissions page. Run: python figures/make_figures.py"""
import json
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "legend.frameon": False, "legend.fontsize": 6.5})
C = {"sft": "#1f5fa8", "sft7": "#6fa3d9", "sft1234": "#a9c8ea", "x": "#c2571a", "dec": "#4d4d4d",
     "neg": "#2e8b57", "ref": "#999999"}

# ---------------- Figure 1: validation / train errors per checkpoint ----------------
runs = {
    # name: (color, style, {step: (val_wrong, train_wrong)})
    "SFT$\\to$GRPO s42": (C["sft"], "-o", {0: (5, 7), 100: (7, 16), 150: (5, 13), 200: (3, 12), 250: (2, 7),
                                           300: (3, 3), 350: (2, 4), 400: (2, 2)}),
    "SFT$\\to$GRPO s7": (C["sft7"], "-o", {0: (5, 7), 100: (3, 17), 150: (4, 9), 200: (5, 12), 250: (5, 3),
                                          300: (2, None), 400: (4, 3)}),
    "split3x SFT$\\to$GRPO": (C["x"], "-s", {0: (2, 9), 100: (7, 10), 150: (4, 7), 200: (6, 11), 250: (5, 3),
                                             300: (4, 7), 350: (6, 9), 400: (5, 2)}),
    "GRPO, LR decay s42": (C["dec"], "--^", {300: (3, 13), 325: (4, 12), 350: (4, 10), 375: (3, 9), 400: (4, 9)}),
    "GRPO, LR decay s7": (C["dec"], ":^", {300: (3, 15), 325: (1, 9), 350: (4, 18), 375: (3, 14), 400: (3, 11)}),
    "GRPO, neg. penalty s42": (C["neg"], "--v", {300: (3, 7), 325: (3, 7), 350: (6, 13), 375: (5, 13), 400: (4, 11)}),
    "GRPO, neg. penalty s7": (C["neg"], ":v", {300: (3, 16), 325: (3, 8), 350: (3, 9), 375: (3, 8), 400: (3, 10)}),
}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.15))
for name, (col, sty, pts) in runs.items():
    xs = sorted(pts)
    for k, ax in enumerate(axes):
        x = [s for s in xs if pts[s][k] is not None]
        y = [pts[s][k] for s in x]
        ax.plot(x, y, sty, color=col, ms=2.8, label=name)
for ax, ttl, ref in zip(axes, ["Validation errors (of 300)", "Training errors (of 1,800)"], [2, 10]):
    ax.axhline(ref, color=C["ref"], lw=0.8, ls="-", zorder=0)
    ax.text(405, ref + 0.2, "A-400", color=C["ref"], fontsize=6, ha="right", va="bottom")
    ax.set_xlabel("GRPO step (0 = after SFT)")
    ax.set_title(ttl, fontsize=7.5)
    ax.set_xlim(-10, 410)
axes[0].set_ylim(0, 8)
axes[1].set_ylim(0, 19)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), ncol=1)
fig.tight_layout()
fig.savefig(OUT / "checkpoints.pdf", bbox_inches="tight")

# ---------------- Figure 2: public vs private Kaggle score ----------------
subs = [  # (label, public, private, ours?)
    ("A-400", 0.98888, 0.99523, True), ("MLP+QV-350*", 0.98333, 0.99047, True),
    ("SFT$\\to$GRPO", 0.98333, 0.99761, True), ("Trace V4-50*", 0.98888, 0.98571, False),
    ("B-400 (G=16)", 0.97777, 0.99047, True), ("D-500", 0.96666, 0.99523, True),
    ("decay s7-325", 0.97777, 0.99047, True), ("r1-250", 0.97777, 0.98571, True),
    ("split3 frozen", 0.92222, 0.92857, True),
    ("", 0.98333, 0.99047, False), ("", 0.98333, 0.99047, False), ("", 0.98333, 0.98333, False),
    ("", 0.97222, 0.97619, False), ("", 0.97222, 0.98571, False), ("", 0.91111, 0.92857, False),
    ("", 0.98333, 0.99523, False), ("", 0.94444, 0.92857, False),
]
fig, ax = plt.subplots(figsize=(3.35, 2.3))
for lab, pub, priv, ours in subs:
    ax.scatter(pub * 180, priv * 420, s=14, color=C["sft"] if ours else "#bbbbbb",
               edgecolor="k" if "*" in lab else "none", linewidth=0.7, zorder=3)
offsets = {"A-400": (3, -2), "MLP+QV-350*": (4, -7), "SFT$\\to$GRPO": (4, -2), "Trace V4-50*": (-4, -9),
           "B-400 (G=16)": (-42, 4), "D-500": (3, -2), "r1-250": (3, -2)}
for lab, pub, priv, ours in subs:
    if lab in offsets:
        ax.annotate(lab, (pub * 180, priv * 420), xytext=offsets[lab], textcoords="offset points", fontsize=5.6)
ax.set_xlabel("Public split: correct of 180")
ax.set_ylabel("Private split: correct of 420")
ax.set_xlim(173.5, 178.6)
ax.set_ylim(411.5, 419.7)
ax.text(173.6, 411.8, "Not shown (below range): split3 frozen,\nthree early teammate runs", fontsize=5.2, color="#666666")
ax.annotate("+ decay s7-325", (176, 416), xytext=(-42, -4), textcoords="offset points", fontsize=5.6)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C["sft"], ms=3.5, label="Rahim's runs"),
                   Line2D([], [], marker="o", ls="", color="#bbbbbb", ms=3.5, label="teammates' runs"),
                   Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=4, label="selected (*)")],
          loc="upper center", fontsize=5.5, handletextpad=0.2)
fig.tight_layout()
fig.savefig(OUT / "public_private.pdf", bbox_inches="tight")

# ---------------- Figure 3: training reward (needs the run logs) ----------------
logs = {"A-config GRPO (MLP+QV, seed 42)": "data/t4_mlpqv2_s42_log.jsonl",
        "SFT$\\to$GRPO (seed 42)": "data/cl_sftgrpo_s42_log.jsonl"}
have = {k: v for k, v in logs.items() if Path(OUT.parent / v).exists()}
if have:
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.9), sharex=True)
    for (name, path), col in zip(have.items(), [C["dec"], C["sft"]]):
        rows = [json.loads(l) for l in open(OUT.parent / path)]
        rows = [r for r in rows if "frac_reward_zero_std" in r]
        steps = [r["step"] for r in rows]

        def sm(key, k=10):
            ys = [float(r.get(key, float("nan"))) for r in rows]
            return [sum(ys[max(0, i - k + 1):i + 1]) / len(ys[max(0, i - k + 1):i + 1]) for i in range(len(ys))]
        key = "rewards/reward_correct/mean" if "rewards/reward_correct/mean" in rows[0] else "reward"
        axes[0].plot(steps, sm(key), color=col, label=name)
        axes[1].plot(steps, sm("frac_reward_zero_std"), color=col)
    axes[0].set_title("Correct-answer reward", fontsize=6.8)
    axes[1].set_title("Zero-variance groups", fontsize=6.8)
    for ax in axes:
        ax.set_xlabel("GRPO step")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=5.6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "reward.pdf", bbox_inches="tight")
    print("reward plot from", list(have.values()))
else:
    print("no run logs in data/: reward plot skipped")
print("figures written")

# ---------------- Figure 4: training dynamics, 4 panels ----------------
if have:
    keys = [("rewards/reward_correct/mean", "Correct-answer reward", False),
            ("frac_reward_zero_std", "Zero-variance groups", False),
            ("entropy", "Token entropy (log)", True),
            ("grad_norm", "Gradient norm", False)]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75))
    for (name, path), col in zip(have.items(), [C["dec"], C["sft"]]):
        rows = [json.loads(l) for l in open(OUT.parent / path)]
        rows = [r for r in rows if "frac_reward_zero_std" in r]
        steps = [r["step"] for r in rows]
        for ax, (k, ttl, logy) in zip(axes, keys):
            ys = [float(r[k]) for r in rows]
            sm = [sum(ys[max(0, i - 9):i + 1]) / len(ys[max(0, i - 9):i + 1]) for i in range(len(ys))]
            ax.plot(steps, sm, color=col, label=name, lw=1.0)
            if logy:
                ax.set_yscale("log")
            ax.set_title(ttl, fontsize=7)
            ax.set_xlabel("GRPO step")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "dynamics.pdf", bbox_inches="tight")

# ---------------- Figure 5: gradient vs confidence ----------------
import numpy as np
p = np.linspace(0.5, 0.999, 400)
fig, ax = plt.subplots(figsize=(3.3, 1.55))
ax.plot(p, 1 - p, color=C["dec"], label="GRPO on the sampled wrong token: $1-p$")
ax.plot(p, p, color=C["sft"], label="SFT on the correct token: $\\approx p$")
for pv in (0.85, 0.99):
    ax.axvline(pv, color="#cccccc", lw=0.6, zorder=0)
ax.text(0.857, 0.40, "confidence of the\nremaining errors", fontsize=5.4, color="#666666")
ax.set_xlabel("model's probability $p$ of the wrong digit")
ax.set_ylabel("|d loss / d logit|")
ax.set_xlim(0.5, 1.0)
ax.legend(loc="upper left", fontsize=5.6)
ax.set_ylim(0, 1.05)
fig.tight_layout()
fig.savefig(OUT / "gradient.pdf", bbox_inches="tight")

# ---------------- Figure 6: near-boundary questions are rare and error-prone ----------------
import csv, re
gaps = {}
for sp in ["train", "validation", "test"]:
    g = []
    src = OUT.parent / f"data/{sp}.csv"
    if not src.exists():  # inside the repo: use the shared data/ folder
        src = OUT.parent.parent / f"data/{sp}.csv"
    for r in csv.DictReader(open(src)):
        m = re.fullmatch(r"(\d+) \* (\d+) - (\d+)", r["expression"])
        if m:
            a, b, c = map(int, m.groups())
            g.append(abs(a * b % 100 - c))
    gaps[sp] = g
fig, ax = plt.subplots(figsize=(3.3, 1.55))
allg = gaps["train"] + gaps["validation"] + gaps["test"]
ax.hist(allg, bins=range(0, 101, 5), color="#9db9d8", edgecolor="white", linewidth=0.5)
ax.set_ylim(0, 62)
# A-400 error rate per band on train+validation (margin.py analysis)
for lo, hi, col, txt in [(0, 5.5, C["x"], "22%\n8/36"), (5.5, 20.5, "#e8a33d", "3%\n3/96"),
                         (20.5, 100, None, "0%  (0/218)")]:
    if col:
        ax.axvspan(lo, hi, color=col, alpha=0.16, lw=0)
    x, yy = ((lo + hi) / 2, 53) if hi < 50 else (66, 36)
    ax.text(x, yy, txt, ha="center", va="center", fontsize=5.8,
            color=(col if col else "#555555"), fontweight="bold")
ax.text(68, 51, "A-400 error rate on train+val\n$a\\times b-c$ questions, by gap", ha="center",
        fontsize=5.6, color="#555555")
ax.set_xlabel("gap = |last two digits of $a\\times b$ $-$ $c$|")
ax.set_ylabel("questions (all splits)")
fig.tight_layout()
fig.savefig(OUT / "gaps.pdf", bbox_inches="tight")

# ---------------- Figure 7: prompt formats, frozen model ----------------
pf = [  # name, val frozen, a*b-c frozen, after GRPO (val) or None, written lines in hard exemplar
    ("rules (no exemplars)", 43.7, 0, None),
    ("fewshot (6 ex., every step split)", 53.0, 4, None),
    ("starter (course)", 69.0, 62, 95.3),
    ("lite (6 ex., products split)", 83.0, 0, None),
    ("split3s (+ split subtraction)", 89.3, 38, 98.33),
    ("split (6 ex., only 2d$\\times$2d split)", 91.3, 48, None),
    ("split3x (+ 2d$\\times$1d line)", 93.7, 64, None),
    ("split3 (3 ex., only 2d$\\times$2d split)", 95.7, 76, 99.33),
]
fig, ax = plt.subplots(figsize=(3.3, 2.05))
y = list(range(len(pf)))
ax.barh([i + 0.18 for i in y], [r[1] for r in pf], height=0.34, color="#9db9d8", label="all val (frozen)")
ax.barh([i - 0.18 for i in y], [r[2] for r in pf], height=0.34, color=C["x"], alpha=0.75,
        label="$a\\times b-c$ only (frozen)")
for i, r in enumerate(pf):
    if r[3]:
        ax.plot(r[3], i + 0.18, marker="D", ms=3.2, color="black", zorder=5)
        ax.annotate("", xy=(r[3], i + 0.18), xytext=(r[1], i + 0.18),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="black"))
ax.plot([], [], marker="D", ms=3.2, color="black", lw=0, label="after GRPO (val)")
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in pf], fontsize=5.8)
ax.set_xlim(0, 100)
ax.set_xlabel("validation accuracy (%)")
ax.legend(fontsize=5.4, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=3, frameon=False, handlelength=1.2, columnspacing=0.8)
fig.tight_layout()
fig.savefig(OUT / "prompts.pdf", bbox_inches="tight")

# ---------------- Figure 8: progress over the project ----------------
ms = [("starter\nfrozen", 93, "#bbbbbb"), ("course\nbaseline", 17, "#bbbbbb"),
      ("starter\n+GRPO", 14, "#bbbbbb"), ("split3\nfrozen", 13, "#9db9d8"),
      ("split3\n+GRPO r1", 4, "#6f97c4"), ("A-400", 2, C["dec"]),
      ("MLP+QV\n350", 1, C["dec"]), ("SFT\n+GRPO", 2, C["sft"])]
fig, ax = plt.subplots(figsize=(3.3, 1.6))
xs = range(len(ms))
ax.bar(xs, [m[1] for m in ms], color=[m[2] for m in ms], width=0.62)
ax.set_yscale("log")
ax.set_ylim(0.7, 160)
for x, m in zip(xs, ms):
    ax.text(x, m[1] * 1.18, str(m[1]), ha="center", va="bottom", fontsize=6)
ax.set_xticks(list(xs))
ax.set_xticklabels([m[0] for m in ms], fontsize=5.1)
ax.set_ylabel("val errors (of 300)")
ax.axvspan(-0.5, 2.5, color="#eeeeee", lw=0, zorder=0)
ax.text(1, 90, "starter prompt", ha="center", fontsize=5.6, color="#666666")
ax.text(5, 90, "split3 prompt", ha="center", fontsize=5.6, color="#666666")
fig.tight_layout()
fig.savefig(OUT / "progress.pdf", bbox_inches="tight")
print("extra figures written")
