#!/bin/bash
#SBATCH --job-name=dlp2-hoteval
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
for K in 25 50 75; do
  C=runs/t6_hotA400_T16_s42/checkpoint-$K
  python evaluate.py --split validation --prompt split3 --adapter $C --dtype bf16 --show_errors 0 --out runs/a100eval/hotA400_$K/val
  python evaluate.py --split train      --prompt split3 --adapter $C --dtype bf16 --show_errors 0 --out runs/a100eval/hotA400_$K/train
  python evaluate.py --split test       --prompt split3 --adapter $C --dtype bf16 --out runs/a100eval/hotA400_$K/test
done
python compare.py runs/a100eval
