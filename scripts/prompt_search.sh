#!/usr/bin/env bash
# Phase 1: frozen base model, every prompt variant.
# Choose the prompt on TRAIN (frozen model never trained on it, 1800 q = more signal),
# then confirm on VALIDATION. Use BACKEND=vllm for speed if installed.
set -e
BACKEND=${BACKEND:-hf}   # EXTRA="..." passes extra flags to evaluate.py
for P in starter rules lite fewshot; do
  python evaluate.py --split train      --prompt $P --backend $BACKEND --show_errors 0 $EXTRA
  python evaluate.py --split validation --prompt $P --backend $BACKEND --show_errors 0 $EXTRA
done
python - <<'PY'
import json, glob
print(f"\n{'run':<34}{'overall':>8}{'easy':>7}{'med':>7}{'hard':>7}{'fmt':>5}{'trunc':>6}{'tok':>6}")
for f in sorted(glob.glob("runs/eval/*_base/summary.json")):
    s = json.load(open(f)); d = s["by_difficulty"]
    print(f"{f.split('/')[2]:<34}{s['overall']:>8.4f}{d.get('easy',0):>7.3f}{d.get('medium',0):>7.3f}"
          f"{d.get('hard',0):>7.3f}{s['n_format_fail']:>5}{s['n_truncated']:>6}{s['mean_tokens']:>6}")
PY
