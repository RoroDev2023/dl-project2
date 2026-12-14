#!/usr/bin/env python3
#SBATCH --job-name=dlp2-reweight
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=dlp2-reweight-%j.log
"""Optional fresh GRPO run. Upload next to dlp2_score.py in the project root.

    source "$SCRATCH/dlp2env/bin/activate"
    python dlp2_reweight.py --check
    sbatch dlp2_reweight.py

Only use as a separate experiment if the schedule permits. No automatic upload.
The ONLY sampling change is extra copies of existing train rows. All 1,800
original examples remain. No examples, labels or traces are generated.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
sys.path.insert(0, str(ROOT))
import common as C
import dlp2_score as S

COLUMNS = ("id", "expression", "difficulty", "answer")
# Safe arguments from the project's run_config.json. Input/output paths and
# initial weights are intentionally supplied separately.
COPY_FLAGS = ("alpha_mult", "beta", "loss_type", "scale_rewards", "epsilon", "epsilon_high",
              "scheduler", "warmup_steps", "prompts_per_step", "micro_bs", "vllm_mem", "logging_steps")
BOOL_FLAGS = ("mask_truncated", "gradient_checkpointing", "use_vllm")
BASELINE = {"prompt":"split3", "lora":"attn_r7", "reward":"shaped", "G":8, "temperature":1.0,
            "lr":5e-5, "max_steps":400, "max_completion_length":128, "order":"random"}


def boundary(row):
    """Training-only grouping by the provided answer and the final subtrahend."""
    if row["template"] != S.HARD or row["answer"] < 1000:
        return None
    c = int(row["expression"].rsplit(" - ", 1)[1])
    suffix = row["answer"] % 100
    # An observed ending of 00..09 can follow a non-borrowing subtraction.
    # An observed ending of 91..99 can follow a subtraction across a hundred.
    # Use the actual subtrahend to distinguish the two even at the extremes.
    gap = suffix if suffix + c < 100 else suffix - 100
    if 0 <= gap <= 9:
        return "keep"
    if -9 <= gap < 0:
        return "borrow"
    return None


def weighted_train(seed):
    rows = C.load_split("train")
    if len(rows) != 1800 or len({r["id"] for r in rows}) != 1800:
        raise ValueError("Expected the original 1800 training rows")
    groups = {r["id"]: boundary(r) for r in rows}
    counts = Counter(groups.values())
    if (counts["keep"], counts["borrow"]) != (23, 21):
        raise ValueError(f"Unexpected train distribution: {counts}. Check train.csv.")
    selected = [r for r in rows if groups[r["id"]] is not None]
    weighted = rows + selected + selected
    # Fixed order on disk, then TRL shuffles as usual during training.
    random.Random(seed).shuffle(weighted)
    originals = {tuple(row[k] for k in COLUMNS) for row in rows}
    frequencies = Counter(tuple(row[k] for k in COLUMNS) for row in weighted)
    if set(frequencies) != originals or any(n != (3 if groups[k[0]] else 1) for k,n in frequencies.items()):
        raise ValueError("Unexpected row modification")
    print("1,800 unique training questions | 23 keep + 21 borrow get 3x weight | 1,888 draws per epoch")
    return weighted, groups


def settings(adapter):
    path = adapter.parent / "run_config.json"
    if not path.is_file():
        print("No A run_config.json. Using the recorded A hyperparameters plus train_grpo.py defaults.")
        return {}, None
    info = json.loads(path.read_text())
    args = info["args"]
    if args.get("init_adapter") or args.get("base", C.BASE_MODEL) != C.BASE_MODEL:
        raise ValueError("Expected a fresh run starting with the specified base model")
    mismatch = {k: v for k,v in BASELINE.items() if k in args and args[k] != v}
    if mismatch:
        raise ValueError("That is not the recorded A configuration. Expected " + repr(mismatch))
    print("A source:",path,"| original data:",args.get("train_csv"),"| A minutes:",info.get("train_minutes"))
    print("This experiment always uses the complete train split with reweighting.")
    extra = {k:args[k] for k in COPY_FLAGS+BOOL_FLAGS if args.get(k) is not None}
    return extra, info.get("train_minutes")


def command(out, seed, extra):
    cfg = {**BASELINE, **extra, "save_steps":400, "seed":seed}
    cmd = [sys.executable,"-u","train_grpo.py","--train_csv",str(out / "weighted.csv"),
           "--out",str(out / "training")]
    for k, v in cfg.items():
        if k in BOOL_FLAGS:
            if v:
                cmd.append("--"+k)
        else:
            cmd.extend(["--"+k, str(v)])
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify data and flags only. Does not load any model.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adapter", type=Path, help="A-400 checkpoint directory, for the control only")
    p.add_argument("--no-test", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    train, groups = weighted_train(args.seed)
    if args.check:
        try:
            control = S.locate(args.adapter)
        except FileNotFoundError:
            print("A-400 is absent here. Supply --adapter when launching on Torch.")
            return
        _, minutes = settings(control)
        if minutes:
            print(f"Allow time for training and evaluation. A took {minutes} minutes on its recorded GPU.")
        print("OK. No model loaded.")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        p.error("Run this on Torch with sbatch, never on the login node.")
    sys.stdout.reconfigure(line_buffering=True)
    os.environ["HF_HOME"] = str(Path(os.environ["SCRATCH"]) / "hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    control = S.locate(args.adapter)
    extra, minutes = settings(control)
    if C.count_adapter_params(str(control)) != 946176:
        raise ValueError("Wrong A-400 reference adapter")
    out = Path("runs") / ("reweight_" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "weighted.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(train)
    C.save_json({k:v for k,v in groups.items() if v},out / "reweighted_train_ids.json")
    cmd = command(out, args.seed, extra)
    C.save_json(cmd, out / "command.json")
    print("Starting from the frozen base. A-400 is used only for comparison.")
    print(" ".join(cmd))
    start = time.monotonic()
    subprocess.run(cmd, cwd=ROOT, check=True)
    adapter = out / "training/final"
    params = C.count_adapter_params(str(adapter))
    if params != 946176 or params > C.PARAM_CAP:
        raise ValueError("Unexpected parameter count")
    # The prompt was fixed before training. No checkpoint search on validation.
    S.export_fixed(out / "fixed", S.prefix("control", S.BASE_SHOTS))
    a = S.run_evaluation(out, control, "validation", control=True)
    b = S.run_evaluation(out, adapter, "validation")
    passed = S.qualifies(a,b)
    C.save_json({"control":a,"candidate":b,"qualified":passed,"adapter":str(adapter),
                 "adapter_sha256":S.digest(adapter / "adapter_model.safetensors"),
                 "minutes_to_decision":round((time.monotonic()-start)/60,2),
                 "original_minutes":minutes, "seed":args.seed, "params":params,
                 "fixed":sorted(set(a["errors"])-set(b["errors"])),
                 "introduced":sorted(set(b["errors"])-set(a["errors"]))}, out / "decision.json")
    print(f"VAL: A-400 {300-a['n_wrong']}/300 | reweighted {300-b['n_wrong']}/300")
    if not passed:
        print("KEEP A-400 + B-400. No test inference.")
        return
    if args.no_test:
        print("QUALIFIED. Test disabled.")
        return
    verified = S.run_evaluation(out, adapter, "test")
    C.save_json(verified, out / "test_verified.json")


if __name__ == "__main__":
    main()
