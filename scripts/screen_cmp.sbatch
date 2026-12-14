#!/bin/bash
# Frozen screen of the comparison-format prompts on TRAIN (exemplar rows skipped; val untouched).
#SBATCH --job-name=dlp2-scrcmp
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
PS="split3 e_both c_one c_both c_near c_near3 c_near_norule"
for P in $PS; do
  python evaluate.py --split train --prompt $P --skip_exemplars --show_errors 0 --out runs/screen_cmp/$P
done
echo; echo "========== FROZEN SCREEN: comparison format (train, exemplar rows skipped) =========="
python - $PS <<'PY'
import json, csv, sys, re
from common import cmp_ok, CMP_RE
print(f"{'prompt':<14}{'overall':>8}{'wrong':>6}{'easy':>6}{'med':>6}{'a*b-c':>7}{'near(<=5)':>11}{'far(>20)':>10}{'writes cmp':>11}{'cmp right':>10}{'max tok':>8}")
for p in sys.argv[1:]:
    s=json.load(open(f"runs/screen_cmp/{p}/summary.json")); d=s["by_difficulty"]
    rows=[r for r in csv.DictReader(open(f"runs/screen_cmp/{p}/predictions.csv")) if r["template"]=="N * N - N"]
    near=[0,0]; far=[0,0]; wc=0; cr=0
    for r in rows:
        a,rest=r["expression"].split(" * "); b,c=rest.split(" - "); P=int(a)*int(b); g=abs(P%100-int(c))
        bucket = near if g<=5 else far if g>20 else None
        if bucket is not None:
            bucket[1]+=1; bucket[0]+= r["correct"]=="False"
        lines=[l for l in r["completion"].splitlines() if CMP_RE.search(l)]
        if lines:
            wc+=1; cr+= all(cmp_ok(l) for l in lines)
    f=lambda x: f"{x[0]}/{x[1]}"
    print(f"{p:<14}{s['overall']:>8.4f}{s['n_wrong']:>6}{d['easy']:>6.3f}{d['medium']:>6.3f}{s['by_template']['N * N - N']:>7.3f}"
          f"{f(near):>11}{f(far):>10}{wc/len(rows):>11.0%}{(cr/wc if wc else 0):>10.0%}{s['max_tokens']:>8}")
PY
