"""Build the paper's figures from the archived counts and training logs."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})

blue, rust, grey = "#126587", "#b04719", "#566974"


def data(name):
    with (ROOT / "data" / name).open() as source:
        return list(csv.DictReader(source))


def save(name):
    plt.savefig(ROOT / "figures" / f"{name}.pdf")
    plt.close()


# Disjoint windows match the comparisons in the text. Drop the runtime summary.
fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.98))
fig.subplots_adjust(left=0.052, right=0.981, bottom=0.24, top=0.76, wspace=0.43)
metrics = [("reward", "Mean reward"), ("frac_reward_zero_std", "Identical rewards"),
           ("entropy", "Token entropy"), ("grad_norm", "Gradient norm")]
for run, label, color, style in [("cl_sftgrpo_s42", "SFT+GRPO-400", blue, "o-"),
                                 ("t4_mlpqv2_s42", "MLP+QV-350", rust, "s--")]:
    with (ROOT.parent / "rahims_report" / "data" / f"{run}_log.jsonl").open() as source:
        rows = [r for r in map(json.loads, source) if "reward" in r]
    assert [r["step"] for r in rows] == list(range(1, 401))
    steps = range(25, 401, 25)
    for ax, (metric, title) in zip(axes, metrics):
        ax.plot(steps, [mean(r[metric] for r in rows[i-25:i]) for i in steps],
                style, label=label, color=color, lw=1, ms=2.5, markerfacecolor="white")
        ax.set_title(title, fontsize=8.5)
        ax.set(xticks=[25, 200, 400], xlabel="GRPO step")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.25)
axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
axes[2].set_yscale("log")
axes[3].set_ylim(bottom=0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
save("split3")

rows = data("prompts.csv")
fig, ax = plt.subplots(figsize=(3.35, 2.52), layout="constrained")
for offset, key, label, color, marker in [
    (0, "overall_pct", "All 300", blue, "o"), (1, "product_minus_pct", r"50 $a\times b-c$", rust, "s")
]:
    vals = [float(r[key]) for r in rows]
    ax.scatter(vals, range(len(rows)), color=color, s=18, marker=marker, label=label)
    if offset == 0:
        for i, v in enumerate(vals):
            ax.text(104, i, f"{v:.1f}%", va="center", fontsize=7, color=blue)
ax.set(yticks=range(len(rows)), yticklabels=[f"{r['prompt']}: {r['description']}" for r in rows],
       xlim=(-4, 130), ylim=(len(rows)-0.5, -0.5), xticks=range(0, 101, 25),
       xlabel="Validation accuracy (%)")
ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, handletextpad=0.2)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_bounds(0, 100)
ax.tick_params(axis="y", length=0, labelsize=7)
ax.grid(axis="x", alpha=0.25)
save("prompts")

# A schematic, not fitted data. Both derivatives refer to the SAME wrong logit.
fig, (groups, grad) = plt.subplots(2, 1, figsize=(3.35, 2.65), height_ratios=[1, 1.8],
                                  layout="constrained")
for i, (title, hits) in enumerate([("Mixed", 6), ("All correct", 8), ("All wrong", 0)]):
    groups.text(-1, i, title, va="center", ha="right")
    for start, end, marker, color in [(0, hits, "o", blue), (hits, 8, "x", rust)]:
        groups.scatter(range(start, end), [i] * (end - start), s=20, color=color, marker=marker)
    groups.text(8.2, i, "Unequal rewards" if i == 0 else "Equal rewards", va="center")
groups.set(xlim=(-6.6, 16.1), ylim=(2.5, -0.5))
groups.axis("off")
grad.plot([0.5, 1], [0.5, 1], color=blue)
grad.plot([0.5, 1], [0.5, 0], color=rust, ls="--")
grad.axvspan(0.85, 1, color=grey, alpha=0.09)
grad.text(0.52, 0.83, r"SFT: $p$", color=blue)
grad.text(0.52, 0.07, r"GRPO: $1-p$", color=rust)
grad.text(0.925, 0.5, "9 of 12\nerrors", ha="center", va="center", color=grey)
grad.set(xlim=(0.5, 1), ylim=(0, 1), xlabel=r"Probability $p$ of the wrong digit",
         ylabel="Magnitude", yticks=[0, 0.5, 1])
grad.spines[["top", "right"]].set_visible(False)
save("confidence")

fig, (hist, ax) = plt.subplots(2, 1, figsize=(3.35, 2.95), layout="constrained")
bins = data("gap_histogram.csv")
centers = [int(r["through"]) - 2.5 for r in bins]
train = [int(r["train"]) for r in bins]
validation = [int(r["validation"]) for r in bins]
hist.bar(centers, train, width=4.4, color=blue, label="Train")
hist.bar(centers, validation, bottom=train, width=4.4, color="#a6cddc", label="Validation")
hist.set(xlim=(0, 100), xticks=range(0, 101, 20), xlabel="Gap", ylabel="Questions")
hist.legend(loc="upper right", frameon=False, fontsize=7)
hist.spines[["top", "right"]].set_visible(False)
rows = data("gaps.csv")
rates = [int(r["errors"]) / int(r["questions"]) for r in rows]
ax.barh(range(3), rates, color=rust, height=0.56)
for i, (r, rate) in enumerate(zip(rows, rates)):
    ax.text(rate+0.006, i, f"{r['errors']}/{r['questions']}", va="center")
ax.set(yticks=range(3), yticklabels=[r["gap"] for r in rows], ylabel="Gap", xlim=(0, 0.28),
       xticks=[0, .05, .10, .15, .20, .25], xlabel="A-400 error rate")
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.spines[["top", "right"]].set_visible(False)
save("gaps")

fig, ax = plt.subplots(figsize=(3.35, 2.47), layout="constrained")
rows = data("leaderboard.csv")
points = [(int(r["public_correct"]), int(r["private_correct"])) for r in rows]
labels = {pt: r["label"] for pt, r in zip(points, rows) if r["label"]}
for (x, y), count in Counter(points).items():
    if x < 174:
        continue
    name = labels.get((x, y))
    color = rust if name == "SFT+GRPO-400" else blue if name else grey
    ax.scatter(x, y, s=105 if count > 1 else 30, color=color, zorder=3)
    if count > 1:
        ax.text(x, y, str(count), color="white", ha="center", va="center", fontsize=7)
    if name:
        dx, dy = {"MLP+QV-350": (0, 12), "Trace V4-50": (-7, 0),
                  "A-400": (-5, -8)}.get(name, (-7, 0))
        ax.annotate(name, (x, y), xytext=(dx, dy), ha="center" if dx == 0 else "right",
                    va="center", textcoords="offset points", fontsize=7.5, color=color)
ax.set(xticks=range(174, 179), xlim=(173.75, 178.3), ylim=(409.5, 419.8),
       xlabel="Public correct (of 180)", ylabel="Private correct (of 420)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.2)
save("leaderboard")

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
