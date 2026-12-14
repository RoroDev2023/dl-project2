#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
source scripts/_tier2_common.sh
set -e
OUT=runs/t4_mlpqv2_s$SEED
python train_grpo.py --train_csv train --prompt split3 --lora mlp_r2_qv_r2 --G 8 --temperature 1.0 --seed $SEED \
  --reward shaped --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 50 --out $OUT
eval_all
