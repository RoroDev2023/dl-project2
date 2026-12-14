#!/bin/bash
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
set -e
OUT=runs/sweep_$NAME
python train_grpo.py --train_csv train --prompt split3 --lora $LORA --G $G --seed $SEED \
  --reward shaped --max_completion_length 128 --lr 5e-5 --max_steps ${STEPS:-400} --save_steps 50 --out $OUT
bash scripts/eval_checkpoints.sh $OUT split3
for C in $OUT/$(ls -d $OUT/checkpoint-* | sort -t- -k2 -n | tail -5); do
  python evaluate.py --split train --prompt split3 --adapter $C --show_errors 0 --out $OUT/eval_train/$(basename $C)
done
