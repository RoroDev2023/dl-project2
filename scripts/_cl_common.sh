# Shared by scripts/cl_*.sbatch (agent tag "cl", branch claude/neg-group-lr-decay).
# Exp 1 = LR decay (--decay_steps), Exp 2 = negative-group penalty (--neg_lam). One change vs A each.
source $SCRATCH/dlp2env/bin/activate
export HF_HOME=$SCRATCH/hf_cache
cd $SCRATCH/dl-project2
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# exact A config (AGENTS.md section 4); each run adds its one change + seed
A_FLAGS="--train_csv train --prompt split3 --lora attn_r7 --G 8 --temperature 1.0 --reward shaped \
 --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 25"

# val + train for checkpoints >= EVAL_FROM (default 300), prompt EVAL_PROMPT (default split3), same layout as tier2/3 -> compare.py
cl_eval() {
  local OUT=$1
  for C in $(ls -d $OUT/checkpoint-* | sort -t- -k2 -n); do
    [ "${C##*-}" -ge "${EVAL_FROM:-300}" ] || continue
    python evaluate.py --split validation --prompt ${EVAL_PROMPT:-split3} --adapter $C --show_errors 0 --out $OUT/eval/$(basename $C)
    python evaluate.py --split train      --prompt ${EVAL_PROMPT:-split3} --adapter $C --show_errors 0 --out $OUT/eval_train/$(basename $C)
  done
}

# cl_train OUT [flags...]   (skips training if OUT already has checkpoint-400, e.g. after a requeue)
cl_train() {
  local OUT=$1; shift
  if [ -d "$OUT/checkpoint-400" ]; then echo "$OUT already trained"; else
    python train_grpo.py $A_FLAGS --out $OUT "$@"
  fi
  cl_eval $OUT
}

# cl_audit NAME ADAPTER : val + test under bf16 (batch 64), bf16 batch 1, fp32, on this job's GPU
cl_audit() {
  local NAME=$1 AD=$2
  local GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -oE 'A100|L40S|H100|H200|T4|V100' | head -1)
  local R=runs/cl_audit/${NAME}_${GPU:-gpu}
  [ -d "$AD" ] || { echo "SKIP audit: $AD not found"; return 0; }
  for S in validation test; do
    python evaluate.py --split $S --prompt split3 --adapter $AD --dtype bf16 --show_errors 0 --out ${R}_bf16/$S
    python evaluate.py --split $S --prompt split3 --adapter $AD --dtype bf16 --batch_size 1 --show_errors 0 --out ${R}_bf16_bs1/$S
    python evaluate.py --split $S --prompt split3 --adapter $AD --dtype fp32 --show_errors 0 --out ${R}_fp32/$S
  done
  python audit_preds.py score ${R}_bf16/validation ${R}_bf16_bs1/validation ${R}_fp32/validation
  python audit_preds.py flips ${R}_bf16/test ${R}_bf16_bs1/test ${R}_fp32/test
}
