"""One table for all candidates: val (held-out) and train (in-sample) accuracy.

  python compare.py                       # everything under runs/tier1 + the A/B references

Pick by VAL wrong first (held-out). Train wrong is in-sample: fine for comparing
variants of the SAME trained model (fp32 vs bf16, soup vs single ckpt), but it
rewards overfitting when comparing different training runs.
"""
import glob
import json
import os
import sys

# reference runs live in the MAIN checkout; agent worktrees elsewhere still find them
MAIN = os.environ.get("DLP2_MAIN", "/scratch/ra3716/dl-project2")
MAIN = MAIN if os.path.isdir(f"{MAIN}/runs") else "."
REFS = {  # name: (val summary, train summary) of already-evaluated bf16 references
    "A-400 bf16 (current best)": (f"{MAIN}/runs/sweep_A_attn7/eval/checkpoint-400/summary.json",
                                  f"{MAIN}/runs/sweep_A_attn7/eval_train/checkpoint-400/summary.json"),
    "B-400 bf16": (f"{MAIN}/runs/sweep_B_g16/eval/checkpoint-400/summary.json",
                   f"{MAIN}/runs/sweep_B_g16/eval_train/checkpoint-400/summary.json"),
}


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/tier1"
    rows = dict(REFS)
    for d in sorted(glob.glob(f"{root}/*/")):
        n = os.path.basename(d.rstrip("/"))
        rows[n] = (f"{d}val/summary.json", f"{d}train/summary.json")
    for run in sorted(set(glob.glob("runs/t[0-9]_*") + glob.glob("runs/*_*/")) ):
        run = run.rstrip("/")
        if not glob.glob(f"{run}/eval/checkpoint-*"):
            continue                      # tier-2 training runs
        for v in sorted(glob.glob(f"{run}/eval/checkpoint-*/summary.json"),
                        key=lambda p: int(p.split("-")[-1].split("/")[0])):
            ck = v.split("/")[-2]
            rows[f"{os.path.basename(run)}/{ck}"] = (v, f"{run}/eval_train/{ck}/summary.json")
    print(f"{'candidate':<34}{'VAL':>8}{'val wrong':>11}{'a*b-c':>7}{'TRAIN':>8}{'train wrong':>13}")
    for n, (pv, pt) in rows.items():
        v, t = load(pv), load(pt)
        if not v:
            continue
        tv = f"{t['overall']:>8.4f}{t['n_wrong']:>13}" if t else f"{'-':>8}{'-':>13}"
        print(f"{n:<34}{v['overall']:>8.4f}{v['n_wrong']:>11}{v['by_template'].get('N * N - N', 0):>7.3f}{tv}")


if __name__ == "__main__":
    main()
