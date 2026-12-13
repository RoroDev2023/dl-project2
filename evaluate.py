"""Evaluate (validation / train) or predict (test -> Kaggle CSV). This is the exact inference script.

Single greedy completion per question, <= 128 new tokens, fixed prompt template,
fixed parser. The prompt sees only the expression text.

Examples
  # frozen base model, validation
  python evaluate.py --split validation --prompt fewshot
  # trained adapter, validation + Kaggle submission (same settings!)
  python evaluate.py --split validation --prompt fewshot --adapter runs/final/adapter
  python evaluate.py --split test       --prompt fewshot --adapter runs/final/adapter
  # fast prompt search on train (frozen model never saw it): use vllm
  python evaluate.py --split train --prompt lite --backend vllm

Outputs in --out (default runs/eval/<split>_<prompt>_<adapter>):
  predictions.csv  per-row completion, parsed answer, correct, tokens, truncated
  summary.json     overall / per-difficulty / per-template accuracy, format fails, tokens
  submission.csv   (test split only) id,answer
"""
import argparse
import csv
import time
from pathlib import Path

from common import (BASE_MODEL, MAX_NEW_TOKENS, PARAM_CAP, count_adapter_params, load_split, parse_final,
                    print_summary, save_json, summarize)
from gen import describe_device, make_generator, pick_dtype
from prompts import PROMPTS, render

MISSING = -999999   # written when no FINAL answer could be parsed (counts as wrong)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", help="validation | train | test | path/to.csv")
    ap.add_argument("--prompt", default="fewshot", choices=PROMPTS)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit = frozen base model)")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                    help="pin this for the final submission (greedy can flip between bf16/fp16)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="only first N rows (debug)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--base", default=BASE_MODEL, help=argparse.SUPPRESS)  # testing only
    ap.add_argument("--show_errors", type=int, default=8)
    ap.add_argument("--skip_exemplars", action="store_true",
                    help="drop the train rows shown inside this prompt (for fair prompt screening on train)")
    args = ap.parse_args()

    rows = load_split(args.split)
    if args.skip_exemplars:
        from prompts import exemplar_ids
        ex = exemplar_ids(args.prompt)
        rows = [r for r in rows if r["id"] not in ex]
        print(f"skipping {len(ex)} exemplar rows -> {len(rows)} rows")
    if args.limit:
        rows = rows[:args.limit]
    tag = Path(args.adapter).name if args.adapter else "base"
    out = Path(args.out or f"runs/eval/{Path(args.split).stem}_{args.prompt}_{tag}")
    out.mkdir(parents=True, exist_ok=True)

    if args.adapter:
        n_params = count_adapter_params(args.adapter)
        print(f"trainable (LoRA) parameters in adapter: {n_params:,}  (cap {PARAM_CAP:,})")
        assert n_params <= PARAM_CAP, "adapter exceeds the 1M parameter cap!"
    else:
        n_params = 0
        print("frozen base model: 0 trainable parameters")

    gen = make_generator(args.backend, args.adapter, args.dtype, base=args.base)
    device = describe_device()
    print(f"device: {device} | dtype={args.dtype} -> {pick_dtype(args.dtype)} | batch_size={args.batch_size}")
    prompts = [render(gen.tok, r["expression"], args.prompt) for r in rows]
    t0 = time.time()
    outs = gen.generate(prompts, n=1, temperature=0.0, max_new_tokens=MAX_NEW_TOKENS,
                        batch_size=args.batch_size)
    secs = time.time() - t0

    preds = []
    for r, o in zip(rows, outs):
        c = o[0]
        p = parse_final(c["text"])
        preds.append({
            "id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"],
            "template": r["template"], "answer": r["answer"], "parsed": p,
            "correct": (r["answer"] is not None and p == r["answer"]),
            "n_tokens": c["n_tokens"], "truncated": c["truncated"], "completion": c["text"],
        })

    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
        w.writeheader()
        w.writerows(preds)

    if rows[0]["answer"] is None:           # test split -> Kaggle submission
        with open(out / "submission.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for p in preds:
                w.writerow([p["id"], p["parsed"] if p["parsed"] is not None else MISSING])
        n_fail = sum(p["parsed"] is None for p in preds)
        print(f"wrote {out/'submission.csv'}  ({len(preds)} rows, {n_fail} unparsed)  in {secs:.0f}s")
        return

    s = summarize(preds)
    s.update({"split": args.split, "prompt": args.prompt, "adapter": args.adapter,
              "trainable_params": n_params, "backend": args.backend, "dtype": args.dtype, "batch_size": args.batch_size, "device": device,
              "seconds": round(secs, 1)})
    save_json(s, out / "summary.json")
    print_summary(s, f"{args.split} | prompt={args.prompt} | adapter={tag} | {args.backend}")
    wrong = [p for p in preds if not p["correct"]]
    for p in wrong[:args.show_errors]:
        print(f"\n--- WRONG {p['id']} [{p['template']}] {p['expression']} = {p['answer']}  "
              f"(parsed {p['parsed']}, {p['n_tokens']} tok)\n{p['completion']}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
