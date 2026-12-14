#!/bin/bash
#SBATCH --job-name=dlp2-s3r1
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
set -e

python passrate.py --prompt split3 --backend hf --n 16 --temperature 1.0 --out runs/pr_split3_base
python make_filtered.py --passrate runs/pr_split3_base/passrate.csv --out data/train_s3r1.csv \
  --keep_solved 0.05 --keep_unsolved 0.5 --upsample_hard 2

python train_grpo.py --train_csv data/train_s3r1.csv --prompt split3 --lora mlp_r2_qv_r1 \
  --reward shaped --G 8 --max_completion_length 128 --lr 5e-5 --max_steps 300 --save_steps 50 \
  --out runs/s3_r1
bash scripts/eval_checkpoints.sh runs/s3_r1 split3
