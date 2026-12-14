"""Scripted worked solutions for the TRAIN questions, in the split3 trace format (SFT warm start).

Approved by the course professor on Slack (Dec 13): SFT on script-written step-by-step solutions for
train questions, keeping a solution only if its final answer matches the train label. Train only;
nothing here touches validation or test, and nothing is used at inference.

Format = the 'split' family exemplars in prompts.py (what split3 shows the model):
  69 + 92        -> 69 + 92 = 161
  55 - 38        -> 55 - 38 = 17
  84 * 7         -> 84 * 7 = 588
  13 + 7 * 8     -> 7 * 8 = 56 / 13 + 56 = 69
  (36 - 17) * 4  -> 36 - 17 = 19 / 19 * 4 = 76
  76 * 92 - 36   -> 76 * 92 = 76 * 90 + 76 * 2 / 76 * 90 = 6840 / 76 * 2 = 152 / 6840 + 152 = 6992 / 6992 - 36 = 6956
                    (b ending in 0: 33 * 50 = 1650 / 1650 - 83 = 1567)
then 'FINAL: <answer>'. Output: jsonl with expression + completion, the input rft_sft.py expects.

  python make_sft_traces.py --out data/sft_split3.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter

EQ = re.compile(r"^\s*(\d+)\s*([-+*])\s*(\d+)\s*=\s*(\d+)\s*$")
OPS = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y}


def trace(expr: str, style: str = "split3") -> list[str]:
    """Lines of the worked solution (without FINAL).
    style 'split3x': every times-tens product goes through the 2d x 1d step first (76 * 9 = 684 / 76 * 90 = 6840),
    the format of FEWSHOT_SPLIT3X; the remaining errors of every model so far are times-tens products."""
    if m := re.fullmatch(r"(\d+) \* (\d+) - (\d+)", expr):
        a, b, c = map(int, m.groups())
        x = a * b
        tens = lambda t: ([f"{a} * {t // 10} = {a * (t // 10)}"] if style == "split3x" else []) + [f"{a} * {t} = {a * t}"]
        if b % 10 == 0:
            return tens(b) + [f"{x} - {c} = {x - c}"]
        t, o = b - b % 10, b % 10
        return [f"{a} * {b} = {a} * {t} + {a} * {o}"] + tens(t) + [f"{a} * {o} = {a * o}",
                f"{a * t} + {a * o} = {x}", f"{x} - {c} = {x - c}"]
    if m := re.fullmatch(r"(\d+) \+ (\d+) \* (\d+)", expr):
        a, b, c = map(int, m.groups())
        return [f"{b} * {c} = {b * c}", f"{a} + {b * c} = {a + b * c}"]
    if m := re.fullmatch(r"\((\d+) - (\d+)\) \* (\d+)", expr):
        a, b, c = map(int, m.groups())
        return [f"{a} - {b} = {a - b}", f"{a - b} * {c} = {(a - b) * c}"]
    if m := re.fullmatch(r"(\d+) ([-+*]) (\d+)", expr):
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        return [f"{a} {op} {b} = {OPS[op](a, b)}"]
    raise ValueError(f"unknown expression shape: {expr}")


def check(lines: list[str]) -> bool:
    """Every 'x op y = z' line is true arithmetic (the split line 'a * b = a * t + a * o' is checked too)."""
    for ln in lines:
        if m := EQ.match(ln):
            x, op, y, z = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            if OPS[op](x, y) != z:
                return False
        elif m := re.fullmatch(r"(\d+) \* (\d+) = (\d+) \* (\d+) \+ (\d+) \* (\d+)", ln):
            a, b, a1, t, a2, o = map(int, m.groups())
            if not (a == a1 == a2 and t + o == b):
                return False
        else:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="data/train.csv")
    ap.add_argument("--out", default="data/sft_split3.jsonl")
    ap.add_argument("--style", default="split3", choices=["split3", "split3x"],
                    help="trace format; must match the --prompt used for SFT, GRPO and evaluation")
    ap.add_argument("--repeat_hard", type=int, default=1,
                    help="write each 'a * b - c' trace this many times (upweights the template with most errors)")
    a = ap.parse_args()

    kept, dropped, shapes = [], Counter(), Counter()
    for r in csv.DictReader(open(a.train_csv)):
        lines = trace(r["expression"], a.style)
        final = int(lines[-1].split("=")[-1])
        if not check(lines):
            dropped["bad step"] += 1
            continue
        if final != int(r["answer"]):                      # keep only if it matches the train label
            dropped["final != label"] += 1
            continue
        shapes[re.sub(r"\d+", "N", r["expression"])] += 1
        kept.append({"id": r["id"], "expression": r["expression"],
                     "completion": "\n".join(lines + [f"FINAL: {final}"]), "answer": r["answer"]})

    n_rows = 0
    with open(a.out, "w") as f:
        for k in kept:
            reps = a.repeat_hard if re.fullmatch(r"\d+ \* \d+ - \d+", k["expression"]) else 1
            for _ in range(reps):
                f.write(json.dumps(k) + "\n")
                n_rows += 1
    print(f"kept {len(kept)} traces -> {a.out} ({n_rows} rows, a*b-c x{a.repeat_hard}) | dropped {dict(dropped) or 0}")
    print("by shape:", dict(shapes))
    hard = [k for k in kept if re.fullmatch(r"\d+ \* \d+ - \d+", k["expression"])]
    for k in [h for h in hard if not h["expression"].split(" * ")[1].split()[0].endswith("0")][:1] + \
             [h for h in hard if h["expression"].split(" * ")[1].split()[0].endswith("0")][:1]:
        print(f"--- {k['id']}: {k['expression']}\n{k['completion']}")


if __name__ == "__main__":
    main()
