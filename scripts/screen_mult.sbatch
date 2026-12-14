#!/bin/bash
# Frozen screen: swap-split (s_swap) and reversed digits (r_rev, r_rev_both) vs split3 / e_both. TRAIN only.
#SBATCH --job-name=dlp2-scrmul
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
PS="split3 e_both s_swap r_rev r_rev_both"
for P in $PS; do
  python evaluate.py --split train --prompt $P --skip_exemplars --show_errors 0 --out runs/screen_mult/$P
done
echo; echo "========== FROZEN SCREEN: multiplication / reversed formats (train, exemplar rows skipped) =========="
python - $PS <<'PY'
import json, csv, sys, re
from collections import Counter
from common import rev_ok
from analyze_errors import classify_line
print(f"{'prompt':<12}{'overall':>8}{'wrong':>6}{'easy':>6}{'med':>6}{'a*b-c':>7}{'max tok':>8}{'uses fmt':>9}{'fmt ok':>7}   a*b-c errors by broken step")
for p in sys.argv[1:]:
    s=json.load(open(f"runs/screen_mult/{p}/summary.json")); d=s["by_difficulty"]
    rows=[r for r in csv.DictReader(open(f"runs/screen_mult/{p}/predictions.csv")) if r["template"]=="N * N - N"]
    use=ok=0; kinds=Counter()
    for r in rows:
        L=r["completion"].splitlines()
        if p.startswith("r_"):
            R=[l for l in L if "~" in l]
            if R: use+=1; ok+=all(rev_ok(l) for l in R)
        elif p.startswith("s_"):
            m=re.match(r"(\d+) \* (\d+) = (\d+) \* (\d+) \+ \3 \* (\d+)", L[0] if L else "")
            a,b=[int(x) for x in r["expression"].split(" - ")[0].split(" * ")]
            if m:
                use+=1
                kept=int(m.group(3))                       # the number that was NOT split
                want_split = a if a%10 < b%10 else b
                ok += (kept == (b if want_split==a else a))
        if r["correct"]=="False":
            k=next((c for c in (classify_line(l, r["expression"]) for l in L if not l.startswith("FINAL")) if c), "no_slip")
            kinds[k]+=1
    fmt = f"{use/len(rows):>9.0%}{(ok/use if use else 0):>7.0%}" if p[:2] in ("r_","s_") else f"{'-':>9}{'-':>7}"
    print(f"{p:<12}{s['overall']:>8.4f}{s['n_wrong']:>6}{d['easy']:>6.3f}{d['medium']:>6.3f}{s['by_template']['N * N - N']:>7.3f}{s['max_tokens']:>8}{fmt}   {dict(kinds.most_common(4))}")
PY
