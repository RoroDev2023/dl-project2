#!/bin/bash
#SBATCH --job-name=dlp2-r1
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
set -e

python passrate.py --prompt starter --adapter runs/baseline/final --backend hf \
  --n 16 --temperature 1.0 --out runs/pr_baseline
python make_filtered.py --passrate runs/pr_baseline/passrate.csv --out data/train_r1.csv \
  --keep_solved 0.05 --keep_unsolved 0.5 --upsample_hard 2

python train_grpo.py --train_csv data/train_r1.csv --prompt starter --init_adapter runs/baseline/final \
  --reward shaped --G 8 --max_completion_length 128 --lr 5e-5 --max_steps 300 --save_steps 50 \
  --out runs/r1_starter
bash scripts/eval_checkpoints.sh runs/r1_starter starter
