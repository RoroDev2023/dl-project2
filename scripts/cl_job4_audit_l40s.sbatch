#!/bin/bash
# Same audit of both finals on L40S (the other GPU the TAs might use). Submit when a slot frees.
#SBATCH --job-name=dlp2-cl-audit-l40s
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
cl_audit A400   final_adapters/A_attn7_400
cl_audit s42350 final_adapters/mlpqv2_s42_350
# cross-GPU: same adapter, A100 vs L40S
for N in A400 s42350; do
  python audit_preds.py flips runs/cl_audit/${N}_A100_bf16/test runs/cl_audit/${N}_L40S_bf16/test
done
