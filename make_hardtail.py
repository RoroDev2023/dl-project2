"""Hard-tail training set for continuing GRPO from a strong adapter.

Uses the adapter's GREEDY predictions on train (from evaluate.py --split train):
  - every question it gets wrong greedily      (repeated --wrong_reps times)
  - every question of the hardest template      (a*b-c by default)
  - a small random slice of everything else     (keeps the other templates from drifting)

  python make_hardtail.py --pred runs/sweep_A_attn7/eval_train/checkpoint-400/predictions.csv \
      --out data/train_hardtail.csv
"""
import argparse
import csv
import random
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="N * N - N")
    ap.add_argument("--wrong_reps", type=int, default=4)
    ap.add_argument("--other_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    rows = list(csv.DictReader(open(a.pred)))
    out, why = [], Counter()
    for r in rows:
        if r["correct"] == "False":
            out += [r] * a.wrong_reps
            why["greedy_wrong"] += a.wrong_reps
        elif r["template"] == a.template:
            out.append(r)
            why["hard_template"] += 1
        elif rng.random() < a.other_frac:
            out.append(r)
            why["other"] += 1
    rng.shuffle(out)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "expression", "difficulty", "answer"], extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print(f"{len(rows)} train questions -> {len(out)} rows {dict(why)}")
    print("by template:", dict(Counter(r["template"] for r in out)))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
