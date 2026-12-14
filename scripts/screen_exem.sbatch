#!/bin/bash
# Step 1: frozen screen of exemplar variants on TRAIN (exemplar rows skipped). Val stays untouched.
#SBATCH --job-name=dlp2-screen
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
for P in split3 e_b1 e_b2 e_both e_both2 e_rule e_both_rule; do
  python evaluate.py --split train --prompt $P --skip_exemplars --show_errors 0 --out runs/screen/$P
done
echo; echo "========== FROZEN SCREEN (train, exemplar rows skipped) =========="
python - <<'PY'
import json, csv, re
from collections import Counter
print(f"{'prompt':<13}{'overall':>8}{'wrong':>7}{'easy':>7}{'med':>7}{'a*b-c':>8}{'(a-b)*c':>9}  a*b-c hundreds-digit errors")
for p in ["split3","e_b1","e_b2","e_both","e_both2","e_rule","e_both_rule"]:
    s=json.load(open(f"runs/screen/{p}/summary.json")); d=s["by_difficulty"]; t=s["by_template"]
    rows=[r for r in csv.DictReader(open(f"runs/screen/{p}/predictions.csv")) if r["correct"]=="False" and r["template"]=="N * N - N" and r["parsed"] not in ("","None")]
    h=sum(1 for r in rows if abs(int(r["parsed"])-int(r["answer"])) in (100,200))
    print(f"{p:<13}{s['overall']:>8.4f}{s['n_wrong']:>7}{d['easy']:>7.3f}{d['medium']:>7.3f}{t['N * N - N']:>8.3f}{t['(N - N) * N']:>9.3f}  {h}/{len(rows)}")
PY
