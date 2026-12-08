#!/bin/bash
# S: exact A config, different seed (variance estimate + extra candidate)
#SBATCH --job-name=dlp2-S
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
OUT=runs/t2_S_seed7
python train_grpo.py --train_csv train --prompt split3 --lora attn_r7 --G 8 --temperature 1.0 --seed 7 \
  --reward shaped --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 50 --out $OUT
eval_all
