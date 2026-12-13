"""Robustness audit: does greedy output change with dtype / batch size / GPU?

Reads evaluate.py output folders (their predictions.csv) or Kaggle CSVs (id,answer).

  # answers that flip between conditions (first = reference)
  python audit_preds.py flips runs/cl_audit/A400_A100_bf16/test runs/cl_audit/A400_A100_bf16_bs1/test ...
  # accuracy overall + by difficulty, wrong ids, format fails, truncations, longest completion
  python audit_preds.py score runs/cl_audit/A400_A100_bf16/validation runs/cl_audit/A400_A100_fp32/validation
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


def _rows(path: str) -> list[dict]:
    p = Path(path)
    if p.is_dir():
        p = p / "predictions.csv"
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _pred(r: dict) -> str:
    """predictions.csv: 'parsed' is the model's answer ('answer' is the label); Kaggle CSV: 'answer'."""
    v = (r["parsed"] if "parsed" in r else r["answer"]) or ""
    v = v.strip()
    return "<none>" if v in ("", "-999999") else v     # evaluate.py writes -999999 when unparsed


def cmd_flips(paths: list[str]) -> None:
    ref = {r["id"]: r for r in _rows(paths[0])}
    print(f"reference: {paths[0]} ({len(ref)} rows)")
    unstable = set()
    for path in paths[1:]:
        other = {r["id"]: r for r in _rows(path)}
        flips = sorted(i for i in ref if i in other and _pred(ref[i]) != _pred(other[i]))
        missing = len(set(ref) ^ set(other))
        unstable.update(flips)
        print(f"  {path}: {len(flips)} answers differ" + (f", {missing} ids missing" if missing else ""))
        for i in flips[:12]:
            r, o = ref[i], other[i]
            lab = f" (label {r['answer']})" if "parsed" in r and r.get("answer") else ""
            print(f"     {i} {r.get('expression', '')}: {_pred(r)} -> {_pred(o)}{lab}")
    print(f"questions unstable under at least one condition: {len(unstable)}")


def cmd_score(paths: list[str]) -> None:
    for path in paths:
        rows = _rows(path)
        if "correct" not in rows[0]:
            sys.exit(f"{path}: needs an evaluate.py predictions.csv on a labelled split")
        by = defaultdict(lambda: [0, 0])
        wrong, fmt, trunc, longest = [], 0, 0, 0
        for r in rows:
            ok = r["correct"] == "True"
            by[r["difficulty"]][0] += ok
            by[r["difficulty"]][1] += 1
            if not ok:
                wrong.append(r["id"])
            fmt += r["parsed"] == ""
            trunc += r.get("truncated") == "True"
            longest = max(longest, int(r.get("n_tokens") or 0))
        n_ok = sum(c for c, _ in by.values())
        parts = "  ".join(f"{d} {c}/{n}" for d, (c, n) in sorted(by.items()))
        print(f"{path}: {n_ok}/{len(rows)} ({100 * n_ok / len(rows):.2f}%) | {parts} | "
              f"no FINAL {fmt} | truncated {trunc} | longest {longest} tok | wrong {wrong}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("flips").add_argument("paths", nargs="+")
    sub.add_parser("score").add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd == "flips":
        if len(a.paths) < 2:
            sys.exit("give at least two outputs to compare")
        cmd_flips(a.paths)
    else:
        cmd_score(a.paths)


if __name__ == "__main__":
    main()
