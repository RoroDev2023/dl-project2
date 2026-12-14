#!/bin/bash
#SBATCH --job-name=dlp2-tprobe
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd ${SLURM_SUBMIT_DIR:-$SCRATCH/dl-project2}
for T in 1.0 1.3 1.6; do
  python passrate.py --prompt split3 --adapter runs/sweep_A_attn7/checkpoint-400 --backend hf \
    --n 16 --temperature $T --out runs/pr_A400_T$T
done
echo "=========== TEMPERATURE PROBE (A-400, train, 16 samples) ==========="
python - <<'PY'
import json
for T in ["1.0","1.3","1.6"]:
    s=json.load(open(f"runs/pr_A400_T{T}/summary.json"))
    abc=s["by_template"].get("N * N - N",{})
    print(f"T={T}: mean pass {s['mean_passrate']:.3f} | mixed {s['mixed (useful for GRPO)']:>4} | "
          f"all-right {s['always_right']:>4} | all-wrong {s['always_wrong']:>3} | a*b-c mixed {abc.get('mixed',0)}")
PY
