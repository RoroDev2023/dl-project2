#!/bin/bash
#SBATCH --job-name=dlp2-subf
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
for C in sweep_A_attn7 sweep_B_g16; do
  python evaluate.py --split test --prompt split3 --adapter runs/$C/checkpoint-400 --dtype bf16 --out runs/sub_$C
done
