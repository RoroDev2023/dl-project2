#!/bin/bash
# Step 2: GRPO with A's exact config, only the prompt differs.
#   sbatch --job-name=dlp2-g-<p> --export=ALL,PROMPT=e_both,SEED=42 scripts/exem_grpo.sbatch
#   comparison prompts (longer final line): add SOFT=112 so the length penalty doesn't punish the comparison
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
set -e
LORA=${LORA:-attn_r7}
OUT=runs/t5_${PROMPT}_${LORA}_s${SEED}
python train_grpo.py --train_csv train --prompt $PROMPT --lora $LORA --G 8 --temperature 1.0 --seed $SEED \
  --reward shaped --soft_len ${SOFT:-96} --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 50 --out $OUT
for C in $(ls -d $OUT/checkpoint-* | sort -t- -k2 -n); do
  python evaluate.py --split validation --prompt $PROMPT --adapter $C --show_errors 0 --out $OUT/eval/$(basename $C)
  python evaluate.py --split train      --prompt $PROMPT --adapter $C --show_errors 0 --out $OUT/eval_train/$(basename $C)
done
