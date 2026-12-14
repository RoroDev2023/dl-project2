#!/bin/bash
#SBATCH --job-name=dlp2-s3r2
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
BEST=runs/s3_r1/checkpoint-250

python evaluate.py --split test --prompt split3 --adapter $BEST --dtype bf16 --out runs/sub_s3r1_250

python passrate.py --prompt split3 --adapter $BEST --backend hf --n 16 --temperature 1.0 --out runs/pr_s3r1
python make_filtered.py --passrate runs/pr_s3r1/passrate.csv --out data/train_s3r2.csv \
  --keep_solved 0.05 --keep_unsolved 0.5 --upsample_hard 2
python train_grpo.py --train_csv data/train_s3r2.csv --prompt split3 --init_adapter $BEST \
  --reward shaped --G 8 --max_completion_length 128 --lr 2e-5 --max_steps 300 --save_steps 50 \
  --out runs/s3_r2
bash scripts/eval_checkpoints.sh runs/s3_r2 split3
