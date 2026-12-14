#!/bin/bash
#SBATCH --job-name=dlp2-split
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
for P in split split3; do
  python evaluate.py --split validation --prompt $P --show_errors 4
  python evaluate.py --split train --prompt $P --limit 600 --show_errors 0
done
