#!/bin/bash
#SBATCH --job-name=dlp2-s3x
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
python evaluate.py --split validation --prompt split3x --show_errors 6
python evaluate.py --split train --prompt split3x --limit 600 --show_errors 0
