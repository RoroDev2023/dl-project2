#!/bin/bash
# SFT job, then two GRPO seeds that start automatically when SFT succeeds (3 jobs = the AGENTS.md cap).
#   bash scripts/cl_submit_sft.sh          (from $SCRATCH/dl-project2)
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
RUNNING=$(squeue -u ra3716 -h -o %j | grep -c '^dlp2' || true)
if [ "$RUNNING" -gt 0 ]; then
  echo "$RUNNING dlp2 job(s) already queued/running; this needs 3 free slots. Wait or scancel first:"; squeue -u ra3716; exit 1
fi
J=$(sbatch --parsable scripts/cl_job5_sft.sbatch); echo "SFT            -> $J"
for S in 42 7; do
  echo "SFT+GRPO s$S   -> $(sbatch --parsable --dependency=afterok:$J scripts/cl_job6_sft_grpo.sbatch $S)  (waits for $J)"
done
echo "watch: squeue -u ra3716   |   SFT-only result: tail -3 logs/dlp2-cl-sft_${J}.out"
