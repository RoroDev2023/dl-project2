# shared by tier2_*.sbatch: evaluate every checkpoint of $OUT on val AND train
eval_all() {
  for C in $(ls -d $OUT/checkpoint-* | sort -t- -k2 -n) ; do
    python evaluate.py --split validation --prompt split3 --adapter $C --show_errors 0 --out $OUT/eval/$(basename $C)
    python evaluate.py --split train      --prompt split3 --adapter $C --show_errors 0 --out $OUT/eval_train/$(basename $C)
  done
}
