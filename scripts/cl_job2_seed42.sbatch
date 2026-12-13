#!/bin/bash
# Exp 2 (neg_lam 0.2 + decay) and Exp 1b (decay only), seed 42, A config otherwise. ~2 x 50 min.
#SBATCH --job-name=dlp2-cl-s42
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
set -e
cl_train runs/cl_neg02_s42 --seed 42 --decay_steps 100 --neg_lam 0.2
cl_train runs/cl_decay_s42 --seed 42 --decay_steps 100
python compare.py | grep -E "candidate|A-400|cl_"
