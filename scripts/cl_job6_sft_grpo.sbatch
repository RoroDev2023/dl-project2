#!/bin/bash
# GRPO (exact A config) starting from the SFT adapter.  sbatch ... scripts/cl_job6_sft_grpo.sbatch SEED
# One change vs A: the warm start. Evaluated from checkpoint 100 to see where GRPO helps after SFT.
#SBATCH --job-name=dlp2-cl-sftgrpo
#SBATCH --time=02:30:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
set -e
SEED=${1:?usage: sbatch scripts/cl_job6_sft_grpo.sbatch SEED}
[ -f runs/cl_sft/final/adapter_model.safetensors ] || { echo "no SFT adapter: run cl_job5_sft first"; exit 1; }
EVAL_FROM=100 cl_train runs/cl_sftgrpo_s$SEED --seed $SEED --init_adapter runs/cl_sft/final --save_steps 50
python compare.py | grep -E "candidate|A-400|cl_sft"
