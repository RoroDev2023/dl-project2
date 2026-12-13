#!/bin/bash
# Submit cl_job1-3, respecting AGENTS.md: max 3 dlp2 jobs queued/running across all agents.
#   bash scripts/cl_submit.sh          (from $SCRATCH/dl-project2)
# cl_job4_audit_l40s.sbatch: submit by hand when a slot frees.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
RUNNING=$(squeue -u ra3716 -h -o %j | grep -c '^dlp2' || true)
FREE=$((3 - RUNNING))
echo "dlp2 jobs queued/running: $RUNNING -> free slots: $FREE"
for J in cl_job1_decay300_audit cl_job2_seed42 cl_job3_seed7; do
  if [ $FREE -le 0 ]; then echo "no slot left, submit later: sbatch scripts/$J.sbatch"; continue; fi
  echo "$J -> $(sbatch --parsable scripts/$J.sbatch)"; FREE=$((FREE - 1))
done
echo "later: sbatch scripts/cl_job4_audit_l40s.sbatch   |   watch: squeue -u ra3716"
