"""Build the GRPO training set from a passrate.csv.

Keeps questions whose pass rate is strictly between 0 and 1 (these give a
non-zero GRPO gradient), plus a small share of solved / unsolved ones:
  - solved  (pass rate 1): keeps the format from drifting, cheap
  - unsolved(pass rate 0): may become learnable once neighbours improve

  python make_filtered.py --passrate runs/passrate_fewshot_base/passrate.csv \
      --out data/train_r1.csv --keep_solved 0.10 --keep_unsolved 0.5

Optional --upsample_hard repeats mixed questions with low pass rate so the
batch sees more of the hard tail.
"""
import argparse
import csv
import random
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passrate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep_solved", type=float, default=0.10, help="fraction of pass-rate-1 questions to keep")
    ap.add_argument("--keep_unsolved", type=float, default=0.5, help="fraction of pass-rate-0 questions to keep")
    ap.add_argument("--upsample_hard", type=int, default=1,
                    help="repeat mixed questions with pass rate <= 0.5 this many times")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = list(csv.DictReader(open(args.passrate)))
    out, why = [], Counter()
    for r in rows:
        p = float(r["passrate"])
        if 0 < p < 1:
            reps = args.upsample_hard if p <= 0.5 else 1
            out += [r] * reps
            why["mixed"] += reps
        elif p == 1 and rng.random() < args.keep_solved:
            out.append(r)
            why["solved"] += 1
        elif p == 0 and rng.random() < args.keep_unsolved:
            out.append(r)
            why["unsolved"] += 1
    rng.shuffle(out)

    cols = ["id", "expression", "difficulty", "answer", "passrate"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print(f"{len(rows)} questions -> {len(out)} training rows  {dict(why)}")
    print("by template:", dict(Counter(r["template"] for r in out)))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
