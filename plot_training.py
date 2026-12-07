"""Training curves for the report. Overlay several runs for an ablation figure.

  python plot_training.py --runs runs/r1 runs/r1_binary --labels shaped binary --out figs/reward.png

Panels: correctness reward, fraction of zero-variance groups (no GRPO signal),
mean completion length, and KL (if beta > 0).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [
    ("rewards/reward_correct/mean", "accuracy reward (train samples)"),
    ("frac_reward_zero_std", "fraction of groups with zero reward std"),
    ("completions/mean_length", "mean completion length (tokens)"),
    ("kl", "KL to base model"),
]


def load(run: str) -> list[dict]:
    p = Path(run) / "log.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def smooth(y, k):
    out, acc = [], []
    for v in y:
        acc.append(v)
        acc = acc[-k:]
        out.append(sum(acc) / len(acc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--smooth", type=int, default=10)
    ap.add_argument("--out", default="figs/training.png")
    a = ap.parse_args()
    labels = a.labels or [Path(r).name for r in a.runs]

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for i, (run, lab) in enumerate(zip(a.runs, labels)):
        color = f"C{i}"
        logs = [l for l in load(run) if "frac_reward_zero_std" in l or "reward" in l]
        for ax, (key, title) in zip(axes.flat, PANELS):
            pts = [(l["step"], l[key]) for l in logs if key in l]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, alpha=0.25, color=color)
            ax.plot(xs, smooth(ys, a.smooth), label=lab, color=color)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("step")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
