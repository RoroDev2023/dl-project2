"""Build the paper's figures from the archived counts and training logs."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})

with (ROOT / "data" / "split3.csv").open() as source:
    windows = list(csv.DictReader(source))
steps = [int(row["step"]) for row in windows]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05))
fig.subplots_adjust(left=0.05, right=0.98, bottom=0.24, top=0.77, wspace=0.32)
for ax, metric, title in zip(axes, ("reward", "zero", "length"),
                             ("Mean reward", "Identical-reward groups", "Mean completion tokens")):
    for key, label, color, style in (("sft", "SFT+GRPO-400", "#126587", "o-"),
                                     ("mlp", "MLP+QV-350", "#b04719", "s--")):
        ax.plot(steps, [float(row[f"{key}_{metric}"]) for row in windows],
                style, label=label, color=color, lw=1.1, ms=3, markerfacecolor="white")
    ax.set_title(title, fontsize=9)
    ax.set(xticks=[25, 100, 200, 300, 400], xlabel="GRPO step")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.savefig(ROOT / "figures" / "split3.pdf")
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.05), sharex=True, layout="constrained")
for group, color, style in [(4, "#126587", "o-"), (8, "#b04719", "s--")]:
    with (ROOT / "data" / f"g{group}.csv").open() as source:
        rows = list(csv.DictReader(source))
    for ax, metric in zip(axes, ("reward_mean", "zero_var_group_frac")):
        ax.plot([int(r["step"]) for r in rows], [float(r[metric]) for r in rows],
                style, color=color, lw=1.1, ms=3, label=f"G = {group}")

for ax, title in zip(axes, ("Mean training reward", "Groups with identical rewards")):
    ax.set_title(title, loc="left", fontsize=9)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
axes[0].legend(loc="upper right", bbox_to_anchor=(1.04, 1.29), ncol=2,
               frameon=False, handlelength=1.5, columnspacing=1.0)
axes[1].set(ylim=(-0.04, 1.04), xticks=[5, 15, 30, 45, 60, 75], xlabel="Optimizer step")
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
fig.savefig(ROOT / "figures" / "reward.pdf")
plt.close(fig)

# The two policies were sampled at different temperatures. Keep the panels
# separate and show how many questions were in each outcome category.
with (ROOT / "data" / "sampling.csv").open() as source:
    samples = list(csv.DictReader(source))
fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.85))
fig.subplots_adjust(left=0.17, right=0.99, top=0.91, bottom=0.15, hspace=0.56)
for ax, model, temperature in zip(axes, ("Frozen", "Trace SFT"), (0.9, 1.3)):
    ax.set_title(f"{model}   ·   T = {temperature}", loc="left", fontsize=9)
    for i, row in enumerate(r for r in samples if r["model"] == model):
        left = 0
        for key, label, color in (("none", "0 correct", "#b04719"),
                                  ("mixed", "1–7 correct", "#d6e4ea"),
                                  ("all", "8 correct", "#126587")):
            n = int(row[key])
            ax.barh(i, n, left=left, height=0.8, color=color, label=label if i == 0 else None)
            if n >= 35:
                ax.text(left + n / 2, i, str(n), ha="center", va="center",
                        fontsize=7, color="#162a36" if key == "mixed" else "white")
            left += n
    ax.set(yticks=range(3), yticklabels=["Easy", "Medium", "Hard"], xticks=[], xlim=(0, 600))
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.43, 0), ncol=3,
               frameon=False, handlelength=1, columnspacing=1.15)
fig.savefig(ROOT / "figures" / "sampling.pdf")
plt.close(fig)

# Discrete bins retain the distinction between one and zero errors.
with (ROOT / "data" / "errors.csv").open() as source:
    rows = list(csv.reader(source))[1:]
counts = [list(map(int, row[1:])) for row in rows]
colors = ListedColormap(["#f3f5f6", "#c4dee8", "#83bacc", "#307790", "#123d54"])
fig, ax = plt.subplots(figsize=(3.35, 1.95), layout="constrained")
ax.imshow(list(zip(*counts)), cmap=colors, norm=BoundaryNorm([0, 1, 2, 6, 20, 51], colors.N),
          aspect="auto")
ax.set_xticks(range(4), ["Frozen", "One line", "Split Q/V", "Split attn."])
ax.set_yticks(range(6), [r"$a+b$", r"$a-b$", r"$a\times b$", r"$a+b\times c$",
                         r"$(a-b)\times c$", r"$a\times b-c$"])
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
for col, errors in enumerate(counts):
    for row, n in enumerate(errors):
        ax.text(col, row, str(n), ha="center", va="center", color="white" if n > 5 else "#162a36")
for y in (1.5, 3.5):
    ax.axhline(y, color="white", lw=2)
fig.savefig(ROOT / "figures" / "errors.pdf")
plt.close(fig)
