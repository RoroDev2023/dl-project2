#!/bin/bash
#SBATCH --job-name=dlp2-phase1
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch;print('cuda ok:',torch.cuda.is_available(),torch.cuda.get_device_name(0))" || exit 1
python selfcheck.py || exit 1
python evaluate.py --split validation --prompt fewshot --limit 20 --out runs/eval/smoke || exit 1

bash scripts/prompt_search.sh
python train_grpo.py --train_csv train --prompt starter --lora qv_r8 --reward starter \
  --G 4 --max_completion_length 64 --beta 0.04 --max_steps 300 --out runs/baseline
python evaluate.py --split validation --prompt starter --adapter runs/baseline/final
