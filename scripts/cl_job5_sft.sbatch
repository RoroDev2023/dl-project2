#!/bin/bash
# SFT warm start on scripted split3 traces for the 1800 TRAIN questions (approved by the professor on
# Slack, Dec 13). Then the SFT-only eval the spec requires ("report its contribution separately").
#SBATCH --job-name=dlp2-cl-sft
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
set -e
python make_sft_traces.py --out data/sft_split3.jsonl
python rft_sft.py --samples data/sft_split3.jsonl --prompt split3 --lora attn_r7 --epochs 2 --lr 1e-4 --bs 16 --seed 42 --out runs/cl_sft
python evaluate.py --split validation --prompt split3 --adapter runs/cl_sft/final --show_errors 0 --out runs/cl_sft/eval/final
python evaluate.py --split train      --prompt split3 --adapter runs/cl_sft/final --show_errors 0 --out runs/cl_sft/eval_train/final
