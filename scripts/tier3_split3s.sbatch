#!/bin/bash
# split3s: final subtraction split into tens then ones. Frozen check, then A's exact GRPO config.
#SBATCH --job-name=dlp2-s3s
#SBATCH --time=06:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
source scripts/_tier2_common.sh
set -e
# 1) frozen model with the new prompt (compare to split3 frozen: val 95.7%, a*b-c 76%)
python evaluate.py --split validation --prompt split3s --show_errors 6 --out runs/eval/validation_split3s_base
# 2) exact A config (attn_r7, G=8, T=1.0, 400 steps, seed 42), only the prompt differs
OUT=runs/t3_split3s_A
python train_grpo.py --train_csv train --prompt split3s --lora attn_r7 --G 8 --temperature 1.0 --seed 42 \
  --reward shaped --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 50 --out $OUT
# eval_all in _tier2_common.sh uses --prompt split3; use split3s here
for C in $(ls -d $OUT/checkpoint-* | sort -t- -k2 -n) ; do
  python evaluate.py --split validation --prompt split3s --adapter $C --show_errors 0 --out $OUT/eval/$(basename $C)
  python evaluate.py --split train      --prompt split3s --adapter $C --show_errors 0 --out $OUT/eval_train/$(basename $C)
done
