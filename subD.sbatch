#!/bin/bash
#SBATCH --job-name=dlp2-subD
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
python evaluate.py --split test --prompt split3 --adapter runs/sweep_D_attn7_g16/checkpoint-500 --dtype bf16 --out runs/sub_sweep_D_500
mkdir -p final_adapters
for P in "sweep_A_attn7/checkpoint-400 A_attn7_400" "sweep_B_g16/checkpoint-400 B_g16_400" "sweep_D_attn7_g16/checkpoint-500 D_attn7_g16_500"; do
  set -- $P; mkdir -p final_adapters/$2
  cp runs/$1/adapter_model.safetensors runs/$1/adapter_config.json final_adapters/$2/
done
ls final_adapters/*
