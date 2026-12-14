#!/bin/bash
#SBATCH --job-name=dlp2-submlp
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
python evaluate.py --split test --prompt split3 --adapter runs/t4_mlpqv2_s42/checkpoint-350 --dtype bf16 --out runs/sub_t4_s42_350
mkdir -p final_adapters/mlpqv2_s42_350
cp runs/t4_mlpqv2_s42/checkpoint-350/adapter_model.safetensors runs/t4_mlpqv2_s42/checkpoint-350/adapter_config.json final_adapters/mlpqv2_s42_350/
