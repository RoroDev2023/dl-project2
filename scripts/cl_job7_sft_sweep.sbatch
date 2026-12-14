#!/bin/bash
# SFT sweep: SFT-only errors are mostly borrows in the final subtraction at gaps up to ~25 (GRPO-only: gap <=5),
# so SFT looks undertrained. Two variants, each scored on val + train. ~25 min.
#   v4   : 4 epochs (vs 2 in cl_sft)
#   v4h3 : 4 epochs, every 'a * b - c' trace repeated 3x (same train questions, more weight)
#SBATCH --job-name=dlp2-cl-sftsweep
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
source scripts/_cl_common.sh
set -e
python make_sft_traces.py --out data/sft_split3.jsonl
python make_sft_traces.py --out data/sft_split3_h3.jsonl --repeat_hard 3
for V in "v4 data/sft_split3.jsonl" "v4h3 data/sft_split3_h3.jsonl"; do
  set -- $V
  python rft_sft.py --samples $2 --prompt split3 --lora attn_r7 --epochs 4 --lr 1e-4 --bs 16 --seed 42 --out runs/cl_sft_$1
  python evaluate.py --split validation --prompt split3 --adapter runs/cl_sft_$1/final --show_errors 0 --out runs/cl_sft_$1/eval/final
  python evaluate.py --split train      --prompt split3 --adapter runs/cl_sft_$1/final --show_errors 0 --out runs/cl_sft_$1/eval_train/final
done
python audit_preds.py score runs/cl_sft/eval/final runs/cl_sft_v4/eval/final runs/cl_sft_v4h3/eval/final
python audit_preds.py score runs/cl_sft/eval_train/final runs/cl_sft_v4/eval_train/final runs/cl_sft_v4h3/eval_train/final
