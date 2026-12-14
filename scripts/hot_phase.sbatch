#!/bin/bash
# GRPO "hot phase": revive exploration after entropy collapse.
#   continue from a checkpoint:  --export=ALL,NAME=hotA300_T13,INIT=runs/sweep_A_attn7/checkpoint-300,TEMP=1.3,G=16,STEPS=150,LR=3e-5,SEED=42
#   or from scratch (INIT empty): --export=ALL,NAME=scratch_T13,INIT=,TEMP=1.3,G=16,STEPS=400,LR=5e-5,SEED=42
#SBATCH --time=05:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
set -e
OUT=runs/t6_${NAME}_s${SEED}
if [ -n "$INIT" ]; then SRC="--init_adapter $INIT"; else SRC="--lora attn_r7"; fi
python train_grpo.py --train_csv train --prompt split3 $SRC --G $G --temperature $TEMP --seed $SEED \
  --reward shaped --max_completion_length 128 --lr $LR --warmup_steps 5 --max_steps $STEPS --save_steps 25 --out $OUT
for C in $(ls -d $OUT/checkpoint-* | sort -t- -k2 -n); do
  python evaluate.py --split validation --prompt split3 --adapter $C --show_errors 0 --out $OUT/eval/$(basename $C)
  python evaluate.py --split train      --prompt split3 --adapter $C --show_errors 0 --out $OUT/eval_train/$(basename $C)
done
