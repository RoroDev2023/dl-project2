#!/usr/bin/env bash
# Greedy val accuracy for every checkpoint of a run -> pick the best by VAL, not by last step.
#   bash scripts/eval_checkpoints.sh runs/r1 fewshot
set -e
RUN=$1; PROMPT=${2:-fewshot}; BACKEND=${BACKEND:-hf}
for C in $(ls -d $RUN/checkpoint-* | sort -t- -k2 -n) $RUN/final; do
  python evaluate.py --split validation --prompt $PROMPT --adapter $C --backend $BACKEND \
      --show_errors 0 $EXTRA --out $RUN/eval/$(basename $C)
done
python - "$RUN" <<'PY'
import json, glob, sys
run = sys.argv[1]
print(f"\n{'checkpoint':<18}{'overall':>8}{'easy':>7}{'med':>7}{'hard':>7}{'fmt':>5}{'trunc':>6}")
for f in sorted(glob.glob(f"{run}/eval/*/summary.json"), key=lambda p: (p.split('/')[-2]=='final', int(p.split('-')[-1].split('/')[0]) if 'checkpoint-' in p else 0)):
    s = json.load(open(f)); d = s["by_difficulty"]
    print(f"{f.split('/')[-2]:<18}{s['overall']:>8.4f}{d.get('easy',0):>7.3f}{d.get('medium',0):>7.3f}{d.get('hard',0):>7.3f}"
          f"{s['n_format_fail']:>5}{s['n_truncated']:>6}")
PY
