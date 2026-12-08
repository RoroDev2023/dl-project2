#!/bin/bash
# Tier-1 "free accuracy" checks on the trained models (no new training):
#   1) fp32 inference instead of bf16       2) checkpoint soups (SVD-averaged LoRA)
#   3) error analysis of every wrong answer
#SBATCH --job-name=dlp2-tier1
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
A=runs/sweep_A_attn7
B=runs/sweep_B_g16
T=runs/tier1

# --- build soups (CPU, seconds)
python soup.py --ckpts $A/checkpoint-300 $A/checkpoint-350 $A/checkpoint-400 --out $T/adapters/soupA_300-400 --mode svd
python soup.py --ckpts $A/checkpoint-350 $A/checkpoint-400 --out $T/adapters/soupA_350-400 --mode svd
python soup.py --ckpts $B/checkpoint-350 $B/checkpoint-400 --out $T/adapters/soupB_350-400 --mode svd

# --- evaluate: name | adapter | dtype
run() {
  python evaluate.py --split validation --prompt split3 --adapter $2 --dtype $3 --show_errors 0 --out $T/$1/val
  python evaluate.py --split train      --prompt split3 --adapter $2 --dtype $3 --show_errors 0 --out $T/$1/train
}
run A400_fp32          $A/checkpoint-400          fp32
run B400_fp32          $B/checkpoint-400          fp32
run soupA_300-400_bf16 $T/adapters/soupA_300-400  bf16
run soupA_350-400_bf16 $T/adapters/soupA_350-400  bf16
run soupB_350-400_bf16 $T/adapters/soupB_350-400  bf16
run soupA_300-400_fp32 $T/adapters/soupA_300-400  fp32

echo; echo "================ COMPARISON ================"
python compare.py $T
echo; echo "================ WHICH STEP BREAKS (val + train, A-400 bf16) ================"
python analyze_errors.py $A/eval/checkpoint-400 $A/eval_train/checkpoint-400 | tail -n 40
