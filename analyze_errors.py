"""Which step broke? Classify every wrong answer from predictions.csv files.

ANALYSIS ONLY (reads saved completions + labels). Never used at inference.

  python analyze_errors.py runs/sweep_A_attn7/eval/checkpoint-400 runs/sweep_B_g16/eval/checkpoint-400 ...

For each wrong completion, finds the FIRST line whose arithmetic is false and labels it:
  times_tens   x * (multiple of 10), e.g. 57 * 70 = 4090
  mul_1digit   2-digit * 1-digit, e.g. 57 * 9 = 523
  mul_other    other multiplication
  add / sub    addition / subtraction slip (sub_4d2d = 4-digit minus 2-digit)
  split_line   wrong split, e.g. 57 * 79 = 57 * 80 - 57 done wrong
  swapped_sub  subtraction written backwards (c - x instead of x - c)
  no_slip      every line is true but final answer wrong (wrong plan / skipped step)
"""
import csv
from common import cmp_ok, strip_cmp, rev_ok, clean_line
import re
import sys
from collections import Counter
from pathlib import Path

NUM = r"-?\d+"


def ev(expr):
    if not re.fullmatch(r"[\d\s+\-*()]+", expr):
        return None
    try:
        return eval(expr, {"__builtins__": {}})
    except Exception:
        return None


def classify_line(line, question):
    if cmp_ok(line) is False:
        return "compare"
    if rev_ok(line) is False:
        return "flip"
    line = clean_line(line)
    parts = [p.strip() for p in line.split("=")]
    if len(parts) < 2:
        return None
    vals = [ev(p) for p in parts]
    if any(v is None for v in vals):
        return None
    for left, (lv, rv) in zip(parts, zip(vals, vals[1:])):
        if lv == rv:
            continue
        m = re.fullmatch(r"(\d+)\s*([+\-*])\s*(\d+)", left)
        if len(parts) > 2 and ("+" in parts[1] or "-" in parts[1]) and "*" in parts[1]:
            return "split_line"
        if not m:
            return "split_line" if "*" in left and ("+" in left or "-" in left) else "other"
        x, op, y = int(m.group(1)), m.group(2), int(m.group(3))
        if op == "*":
            if y % 10 == 0 or x % 10 == 0:
                return "times_tens"
            if min(x, y) < 10:
                return "mul_1digit"
            return "mul_other"
        if op == "-":
            qn = [int(n) for n in re.findall(r"\d+", question)]
            if x in qn[-1:] and x < y:
                return "swapped_sub"
            return "sub_4d2d" if x >= 1000 and y < 100 else "sub"
        return "add"
    return None


def main():
    dirs = sys.argv[1:]
    total = Counter()
    for d in dirs:
        rows = list(csv.DictReader(open(Path(d) / "predictions.csv")))
        wrong = [r for r in rows if r["correct"] == "False"]
        c = Counter()
        print(f"\n=== {d}: {len(wrong)} wrong / {len(rows)}")
        for r in wrong:
            kind = None
            for line in r["completion"].splitlines():
                if line.startswith("FINAL"):
                    break
                kind = classify_line(line, r["expression"])
                if kind:
                    break
            kind = kind or "no_slip"
            c[kind] += 1
            first = next((l for l in r["completion"].splitlines()
                          if classify_line(l, r["expression"])), "")
            print(f"  [{kind:<11}] {r['expression']:<14} = {r['answer']:<6} got {r['parsed']:<6} | {first}")
        print("  summary:", dict(c.most_common()))
        total += c
    if len(dirs) > 1:
        print("\nALL:", dict(total.most_common()))


if __name__ == "__main__":
    main()
