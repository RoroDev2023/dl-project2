#!/bin/bash
# H: continue A-400 on a*b-c + greedy-wrong train questions; big groups, hot sampling, low LR
#SBATCH --job-name=dlp2-H
#SBATCH --time=06:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
source scripts/_tier2_common.sh
set -e
OUT=runs/t2_H_hardtail
python make_hardtail.py --pred runs/sweep_A_attn7/eval_train/checkpoint-400/predictions.csv --out data/train_hardtail.csv
python train_grpo.py --train_csv data/train_hardtail.csv --prompt split3 --init_adapter runs/sweep_A_attn7/checkpoint-400 \
  --reward shaped --G 32 --temperature 1.2 --prompts_per_step 8 --micro_bs 32 \
  --max_completion_length 128 --lr 1e-5 --warmup_steps 5 --max_steps 200 --save_steps 25 --out $OUT
eval_all
