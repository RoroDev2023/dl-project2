#!/bin/bash
# split3x taught by SFT. Every model's remaining val errors are times-tens products near a round hundred
# (57 * 70 = 4090, 78 * 90 = 6820) while 2d x 1d is ~100%. split3x writes 57 * 7 = 399 before 57 * 70 = 3990;
# as a prompt-only change it "moved the slip" because the model copies new shapes poorly from 3 exemplars.
# Here SFT teaches the shape on all 1800 train questions (scripted traces, professor-approved), then GRPO.
# One run, ~1 h: SFT (2 epochs, as cl_sft) -> SFT-only eval -> GRPO seed 42 (A config) -> eval ckpts 100-400.
# --soft_len 112: split3x traces are ~10 tokens longer (max ~94), keep the correct format off the length penalty.
#SBATCH --job-name=dlp2-cl-sft3x
#SBATCH --time=02:30:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
set -e
python make_sft_traces.py --style split3x --out data/sft_split3x.jsonl
python rft_sft.py --samples data/sft_split3x.jsonl --prompt split3x --lora attn_r7 --epochs 2 --lr 1e-4 --bs 16 --seed 42 --out runs/cl_sft3x
python evaluate.py --split validation --prompt split3x --adapter runs/cl_sft3x/final --show_errors 0 --out runs/cl_sft3x/eval/final
python evaluate.py --split train      --prompt split3x --adapter runs/cl_sft3x/final --show_errors 0 --out runs/cl_sft3x/eval_train/final
python audit_preds.py score runs/cl_sft/eval/final runs/cl_sft3x/eval/final
EVAL_FROM=100 EVAL_PROMPT=split3x cl_train runs/cl_sft3xgrpo_s42 --seed 42 --prompt split3x --soft_len 112 \
  --init_adapter runs/cl_sft3x/final --save_steps 50
python compare.py | grep -E "candidate|A-400|cl_sftgrpo_s42/checkpoint-400|cl_sft3x"
