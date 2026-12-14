#!/bin/bash
#SBATCH --job-name=dlp2-nofilt
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
set -e
python train_grpo.py --train_csv train --prompt split3 --lora mlp_r2_qv_r1 \
  --reward shaped --G 8 --max_completion_length 128 --lr 5e-5 --max_steps 300 --save_steps 50 \
  --out runs/s3_nofilter
bash scripts/eval_checkpoints.sh runs/s3_nofilter split3
