"""WHY does the model fail? Digit-level diagnosis of a trained adapter (analysis only).

  python margin.py --adapter runs/sweep_A_attn7/checkpoint-400 \
      --preds runs/sweep_A_attn7/eval/checkpoint-400 runs/sweep_A_attn7/eval_train/checkpoint-400

Part 1 (no GPU): error rate of the final subtraction X - c by borrow situation:
   borrow needed?  (last two digits of X < c)   and how close (|last2 - c|)
Part 2 (GPU): for every WRONG answer, rebuild the exact prefix up to the first wrong digit and
   read the model's probabilities for the digits 0-9 there:
   p(model's digit) vs p(correct digit)  -> near-tie (fragile) or confident mistake?
Part 3 (GPU): for every CORRECT a*b-c answer, the probability of the correct hundreds digit in the
   final subtraction -> how many correct answers are only barely correct (fragile, can flip).
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import torch

from common import BASE_MODEL, cmp_ok, strip_cmp
from prompts import render


def ev(s):
    if not re.fullmatch(r"[\d\s+\-*()]+", s.strip()):
        return None
    try:
        return eval(s, {"__builtins__": {}})
    except Exception:
        return None


def first_wrong_digit(completion):
    """(char offset in completion of the first wrong digit, wrong digit, correct digit, line) or None."""
    off = 0
    for line in completion.split("\n"):
        if line.startswith("FINAL"):
            return None
        parts = line.replace(">=", ">~").split("=")
        if cmp_ok(line) is False:                          # wrong comparison: point at its first digit
            mm = re.search(r"\((\d)", line)
            return off + mm.start(1), "cmp", "cmp", line
        if len(parts) >= 2:
            pos = len(parts[0]) + 1                         # char index where parts[1] starts
            truth = ev(strip_cmp(parts[0].replace(">~", ">=")))
            for k in range(1, len(parts)):
                rhs = parts[k]
                val = ev(rhs)
                if truth is not None and val is not None and val != truth:
                    got, want = rhs.strip(), str(truth)
                    lead = len(rhs) - len(rhs.lstrip())
                    # only a pure number on the rhs can be compared digit by digit
                    if re.fullmatch(r"-?\d+", got) and len(got) == len(want):
                        for i, (g, w) in enumerate(zip(got, want)):
                            if g != w:
                                return off + pos + lead + i, g, w, line
                    return off + pos + lead, got[:1], want[:1], line
                pos += len(rhs) + 1
        off += len(line) + 1
    return None


def borrow_table(rows):
    """Final-subtraction error rate by borrow situation (a*b - c only)."""
    stats = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["template"] != "N * N - N":
            continue
        a, rest = r["expression"].split(" * ")
        b, c = rest.split(" - ")
        P, c = int(a) * int(b), int(c)
        last2 = P % 100
        borrow = "BORROW (last2<c)" if last2 < c else "no borrow"
        gap = abs(last2 - c)
        band = "gap<=5" if gap <= 5 else "gap 6-20" if gap <= 20 else "gap>20"
        key = (borrow, band)
        stats[key][1] += 1
        if r["correct"] == "False":
            stats[key][0] += 1
    print(f"\n{'final subtraction X - c':<32}{'wrong':>7}{'n':>6}{'error rate':>12}")
    for k in sorted(stats):
        w, n = stats[k]
        print(f"{k[0] + ', ' + k[1]:<32}{w:>7}{n:>6}{w / max(1, n):>12.3%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--preds", nargs="+", required=True, help="eval dirs with predictions.csv (val/train)")
    ap.add_argument("--prompt", default="split3")
    ap.add_argument("--no_gpu", action="store_true", help="only part 1")
    ap.add_argument("--base", default=BASE_MODEL)
    a = ap.parse_args()

    rows = []
    for d in a.preds:
        rows += list(csv.DictReader(open(Path(d) / "predictions.csv")))
    print(f"loaded {len(rows)} predictions from {len(a.preds)} files")
    borrow_table(rows)
    if a.no_gpu:
        return

    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from gen import load_tokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    model = PeftModel.from_pretrained(model, a.adapter).to(dev).eval()
    digit_ids = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    assert all(len(x) == 1 for x in digit_ids), "digits are not single tokens"
    digit_ids = [x[0] for x in digit_ids]

    @torch.no_grad()
    def digit_probs(prefix):
        ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        logits = model(ids).logits[0, -1].float()
        p = torch.softmax(logits, -1)
        return {d: float(p[digit_ids[d]]) for d in range(10)}

    # ---- part 2: wrong answers
    print("\n=== PART 2: at the FIRST WRONG DIGIT of each wrong answer (greedy picks the max) ===")
    print(f"{'question':<16}{'wrong line':<28}{'p(model digit)':>15}{'p(correct digit)':>17}  verdict")
    verdicts = defaultdict(int)
    for r in rows:
        if r["correct"] != "False":
            continue
        fw = first_wrong_digit(r["completion"])
        if not fw:
            print(f"{r['expression']:<16}(no single wrong digit found)")
            continue
        off, g, w, line = fw
        prefix = render(tok, r["expression"], a.prompt) + r["completion"][:off]
        p = digit_probs(prefix)
        pg, pw = p.get(int(g), 0.0) if g.isdigit() else 0.0, p.get(int(w), 0.0) if w.isdigit() else 0.0
        v = "NEAR-TIE (<2x)" if pw > 0 and pg / max(pw, 1e-9) < 2 else \
            "leaning wrong (2-10x)" if pw > 0 and pg / max(pw, 1e-9) < 10 else "CONFIDENT WRONG (>10x)"
        verdicts[v] += 1
        print(f"{r['expression']:<16}{line.strip()[:27]:<28}{pg:>15.3f}{pw:>17.3f}  {v}")
    print("summary:", dict(verdicts))

    # ---- part 3: correct a*b-c answers, hundreds digit of the final subtraction
    print("\n=== PART 3: CORRECT a*b-c answers: p(correct hundreds digit) in the final subtraction ===")
    probs = {"BORROW": [], "no borrow": []}
    for r in rows:
        if r["correct"] != "True" or r["template"] != "N * N - N":
            continue
        lines = r["completion"].split("\n")
        idx = next((i for i, l in enumerate(lines) if l.count("-") == 1 and "*" not in l and "=" in l), None)
        if idx is None:
            continue
        line = lines[idx]
        lhs, rhs = line.replace(">=", ">~").split("=")
        lhs = lhs.replace(">~", ">=")
        res = rhs.strip()
        if not re.fullmatch(r"\d{3,4}", res):
            continue
        h = len(res) - 3                                   # index of the hundreds digit
        off = sum(len(l) + 1 for l in lines[:idx]) + len(lhs) + 1 + (len(rhs) - len(rhs.lstrip())) + h
        p = digit_probs(render(tok, r["expression"], a.prompt) + r["completion"][:off])
        X, c = [int(x) for x in strip_cmp(lhs).split("-")]
        probs["BORROW" if X % 100 < c else "no borrow"].append(p[int(res[h])])
    for k, v in probs.items():
        if not v:
            continue
        v.sort()
        frag = sum(x < 0.9 for x in v)
        print(f"{k:<10} n={len(v):<4} median p={v[len(v)//2]:.3f}  p<0.9 (fragile): {frag} ({frag/len(v):.1%})  "
              f"min={v[0]:.3f}")


if __name__ == "__main__":
    main()
