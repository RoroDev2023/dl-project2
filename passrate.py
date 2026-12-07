"""Estimate per-question pass rate under the TRAINING sampling setup.

GRPO gets zero gradient from a question when all G samples get the same reward
(all right or all wrong). This script finds which train questions are still
"live" for the current model (base or adapter), so GRPO can train on those.

  python passrate.py --prompt fewshot --n 16 --temperature 1.0 --backend vllm
  python passrate.py --prompt fewshot --adapter runs/r1/final --out runs/passrate_r1

Outputs in --out:
  passrate.csv    id, expression, difficulty, template, answer, passrate, fmt_fail, trunc, mean_tokens
  correct.jsonl   one correct sample per question (shortest), for the optional RFT warm start
  summary.json    histogram of pass rates, per template
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import BASE_MODEL, MAX_NEW_TOKENS, load_split, parse_final, save_json
from gen import make_generator
from prompts import PROMPTS, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--prompt", default="fewshot", choices=PROMPTS)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--n", type=int, default=16, help="samples per question (use >= GRPO group size)")
    ap.add_argument("--temperature", type=float, default=1.0, help="match GRPO training temperature")
    ap.add_argument("--batch_size", type=int, default=256, help="sequences per HF batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--base", default=BASE_MODEL, help=argparse.SUPPRESS)  # testing only
    args = ap.parse_args()

    rows = load_split(args.split)
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out or f"runs/passrate_{args.prompt}_{Path(args.adapter).name if args.adapter else 'base'}")
    out.mkdir(parents=True, exist_ok=True)

    gen = make_generator(args.backend, args.adapter, args.dtype, seed=args.seed, base=args.base)
    prompts = [render(gen.tok, r["expression"], args.prompt) for r in rows]
    outs = gen.generate(prompts, n=args.n, temperature=args.temperature,
                        max_new_tokens=MAX_NEW_TOKENS, batch_size=args.batch_size, seed=args.seed)

    recs, kept = [], []
    for r, group in zip(rows, outs):
        parsed = [parse_final(g["text"]) for g in group]
        ok = [p == r["answer"] for p in parsed]
        recs.append({
            "id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"],
            "template": r["template"], "answer": r["answer"],
            "passrate": round(sum(ok) / len(ok), 4),
            "fmt_fail": sum(p is None for p in parsed),
            "trunc": sum(g["truncated"] for g in group),
            "mean_tokens": round(sum(g["n_tokens"] for g in group) / len(group), 1),
        })
        good = [g for g, k in zip(group, ok) if k]
        if good:
            best = min(good, key=lambda g: g["n_tokens"])
            kept.append({"id": r["id"], "expression": r["expression"], "answer": r["answer"],
                         "completion": best["text"]})

    with open(out / "passrate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)
    with open(out / "correct.jsonl", "w") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")

    def bucket(p):
        return "0" if p == 0 else "1" if p == 1 else "mixed"
    by_t = defaultdict(Counter)
    for rec in recs:
        by_t[rec["template"]][bucket(rec["passrate"])] += 1
    total = Counter(bucket(r["passrate"]) for r in recs)
    summ = {"n_questions": len(recs), "n_samples": args.n, "temperature": args.temperature,
            "prompt": args.prompt, "adapter": args.adapter,
            "mean_passrate": round(sum(r["passrate"] for r in recs) / len(recs), 4),
            "always_right": total["1"], "always_wrong": total["0"], "mixed (useful for GRPO)": total["mixed"],
            "by_template": {t: dict(c) for t, c in sorted(by_t.items())}}
    save_json(summ, out / "summary.json")
    print(json.dumps(summ, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
