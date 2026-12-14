#!/bin/bash
#SBATCH --job-name=dlp2-margin
#SBATCH --time=00:40:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
python margin.py --adapter runs/sweep_A_attn7/checkpoint-400 \
  --preds runs/sweep_A_attn7/eval/checkpoint-400 runs/sweep_A_attn7/eval_train/checkpoint-400
