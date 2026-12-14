#!/bin/bash
#SBATCH --job-name=dlp2-evalD
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
for K in 500 550; do
  python evaluate.py --split train --prompt split3 --adapter runs/sweep_D_attn7_g16/checkpoint-$K \
    --show_errors 0 --out runs/sweep_D_attn7_g16/eval_train/checkpoint-$K
done
