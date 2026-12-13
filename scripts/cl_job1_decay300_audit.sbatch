#!/bin/bash
# Exp 1a: resume A-300 (optimizer + scheduler + step) and decay the LR linearly to ~0 over steps 301-400.
#         With warmup 10 + decay 100 the schedule is identical to run A up to step 300.
# Then the robustness audit of both Kaggle finals on A100 (bf16 / bf16 batch 1 / fp32).
#SBATCH --job-name=dlp2-cl-decay300
#SBATCH --time=03:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
A300=runs/sweep_A_attn7/checkpoint-300
if [ -f $A300/optimizer.pt ]; then
  cl_train runs/cl_decay300 --seed 42 --decay_steps 100 --resume_from $A300
else
  echo "SKIP Exp 1a: $A300/optimizer.pt missing (adapter-only checkpoint)"
fi
cl_audit A400   final_adapters/A_attn7_400
cl_audit s42350 final_adapters/mlpqv2_s42_350
