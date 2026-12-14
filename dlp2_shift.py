#!/usr/bin/env python3
#SBATCH --job-name=dlp2-shift
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=dlp2-shift-%j.log
"""Single controlled GRPO experiment. Run from the dl-project2 repository.

    source "$SCRATCH/dlp2env/bin/activate"
    python dlp2_shift.py --check
    sbatch dlp2_shift.py

Needs the existing dlp2_score.py and dlp2_reweight.py beside this script.
This job uses A's original unweighted train split and fresh base weights.
Only the fixed format of the tens product changes. No automatic upload.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
sys.path.insert(0, str(ROOT))
import common as C
import prompts as P
import dlp2_score as S
import dlp2_reweight as W

# The hard example is still train_0005. Its first partial product is also
# supplied as train_0160. This is prompt text, not a training target.
TRACE = """76 * 92 = (76 * 9) * 10 + 76 * 2
76 * 9 = 684
76 * 2 = 152
6840 + 152 = 6992
6992 - 36 = 6956
FINAL: 6956"""


def checked_prefix():
    rows = C.load_split("train")
    table = {row["id"]: row for row in rows}
    if len(rows) != 1800 or len(table) != len(rows):
        raise ValueError("Expected the 1,800 original training questions")
    if C.BASE_MODEL != "Qwen/Qwen2.5-0.5B-Instruct" or C.MAX_NEW_TOKENS != 128:
        raise ValueError("Unexpected project constants")
    easy, medium, hard = P.FEWSHOT_SPLIT3
    if (hard[0], hard[1]) != ("train_0005", "76 * 92 - 36"):
        raise ValueError("Unexpected split3 example")
    for ident, expr, trace in (easy, medium, (hard[0], hard[1], TRACE)):
        row = table[ident]
        if expr != row["expression"] or C.parse_final(trace) != row["answer"]:
            raise ValueError("Example differs from train.csv: " + ident)
    partial = table["train_0160"]
    if TRACE.splitlines()[1] != f"{partial['expression']} = {partial['answer']}":
        raise ValueError("Training example train_0160 changed")
    if len(TRACE.splitlines()) != len(hard[2].splitlines()) or TRACE.splitlines()[2:] != hard[2].splitlines()[2:]:
        raise ValueError("Only the first two lines of the hard example should change")
    original = S.prefix("control", (easy, medium, hard))
    messages = S.prefix("control", (easy, medium, (hard[0], hard[1], TRACE)))
    anchor = ", then compute each part and add."
    if messages[0]["content"].count(anchor) != 1:
        raise ValueError("Unexpected split3 system prompt")
    messages[0]["content"] = messages[0]["content"].replace(
        anchor, ". Compute both single-digit products.\n"
        "  Append a zero to the tens product when writing the addition.")
    if messages[1:-1] != original[1:-1] or "76 * 90" in str(messages):
        raise ValueError("Unexpected changes in the fixed prompt")
    for row in rows:
        expr = row["expression"]
        if S.build(original, expr) != P.build_messages(expr, "split3"):
            raise ValueError("Control mismatch")
        if S.build(messages, expr)[-1] != S.build(original, expr)[-1]:
            raise ValueError("The input must be unchanged")
    return messages


def train_command(out, seed, extra):
    # Reuse only the CLI builder, not the weighting logic.
    cmd = W.command(out, seed, extra)
    cmd[2] = str(out / "fixed/train_grpo.py")
    cmd[cmd.index("--train_csv") + 1] = "data/train.csv"
    cmd[cmd.index("--prompt") + 1] = "fixed"
    if "--init_adapter" in cmd or "--base" in cmd or any("weighted.csv" in x for x in cmd):
        raise ValueError("The experiment must start fresh and use the unweighted split")
    return cmd


def reference(adapter):
    cfg_path = adapter.parent / "run_config.json"
    cfg = json.loads(cfg_path.read_text())["args"]
    if cfg["train_csv"] not in ("train", "data/train.csv", str(ROOT / "data/train.csv")):
        raise ValueError("A-400 did not use the full training split")
    if cfg.get("init_adapter") or cfg.get("base", C.BASE_MODEL) != C.BASE_MODEL:
        raise ValueError("A fresh run with the specified base model is required")
    for k, v in W.BASELINE.items():
        if cfg.get(k, v) != v:
            raise ValueError(f"Reference is not A-400: unexpected value for {k}")
    print(f"Reference: {cfg_path}. Using all original 1,800 training rows once each.")
    return {k: cfg[k] for k in W.COPY_FLAGS + W.BOOL_FLAGS if cfg.get(k) is not None}


def run_train_check(out, adapter):
    # In-sample diagnostic only. Do not pick checkpoints using training accuracy.
    dest = out / "train_candidate"
    cmd = [sys.executable, "-u", str(out / "fixed/evaluate.py"), "--split", "data/train.csv",
           "--prompt", "fixed", "--adapter", str(adapter), "--backend", "hf", "--dtype", "bf16",
           "--batch_size", str(S.BATCH), "--out", str(dest)]
    C.save_json(cmd, out / "train_candidate_command.json")
    subprocess.run(cmd, cwd=ROOT, check=True)
    result = json.loads((dest / "summary.json").read_text())
    if result["n"] != 1800:
        raise ValueError("Incomplete training diagnostic")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Check the template on train.csv without a model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-test", action="store_true", help="Stop before generating the test CSV")
    args = p.parse_args()
    os.chdir(ROOT)
    messages = checked_prefix()
    print("Passed: all 1,800 query strings unchanged. Hard trace still six lines.")
    if args.check:
        print(TRACE)
        print("No model loaded. No validation or test data read.")
        return
    if not os.getenv("SLURM_JOB_ID"):
        p.error("Submit with sbatch. The login node is only for --check.")
    sys.stdout.reconfigure(line_buffering=True)
    os.environ["HF_HOME"] = str(Path(os.environ["SCRATCH"]) / "hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    control = S.locate(None)
    extra = reference(control)
    if C.count_adapter_params(str(control)) != 946176:
        raise ValueError("Expected the A-400 reference checkpoint")
    out = Path("runs") / ("shift_" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=False)
    S.export_fixed(out / "fixed", messages)
    shutil.copyfile(ROOT / "train_grpo.py", out / "fixed/train_grpo.py")
    cmd = train_command(out, args.seed, extra)
    prompt_hash = S.digest(out / "fixed/prompts.py")
    C.save_json({"command": cmd, "prompt_sha256": prompt_hash,
                 "train_sha256": S.digest("data/train.csv"), "seed": args.seed}, out / "recipe.json")
    print("Training from base:", shlex.join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    candidate = out / "training/final"
    count = C.count_adapter_params(str(candidate))
    if count != 946176 or count > C.PARAM_CAP:
        raise ValueError("Unexpected LoRA parameter count")
    if S.digest(out / "fixed/prompts.py") != prompt_hash:
        raise RuntimeError("The training and evaluation prompts must match")
    a = S.run_evaluation(out, control, "validation", control=True)
    b = S.run_evaluation(out, candidate, "validation")
    decision = {"control":a, "candidate":b, "adapter":str(candidate),
                "adapter_sha256":S.digest(candidate / "adapter_model.safetensors"),
                "fixed":sorted(set(a["errors"])-set(b["errors"])),
                "introduced":sorted(set(b["errors"])-set(a["errors"])),
                "validation_pass":S.qualifies(a,b)}
    C.save_json(decision, out / "decision.json")
    print(f"VAL A-400 {300-a['n_wrong']}/300 | shift {300-b['n_wrong']}/300")
    print("Fixed:",decision["fixed"],"New:",decision["introduced"])
    if not decision["validation_pass"]:
        print("KEEP A-400 + B-400. No test inference.")
        return
    train = run_train_check(out, candidate)
    decision["train"] = train
    C.save_json(decision, out / "decision.json")
    print(f"Train diagnostic: {train['n_wrong']} errors on 1,800 questions")
    if args.no_test or train["n_wrong"] > 10 or a["n_wrong"] != 2:
        print("Review decision.json. No test inference.")
        return
    if S.digest(out / "fixed/prompts.py") != prompt_hash:
        raise RuntimeError("Fixed prompt changed since validation")
    verified = S.run_evaluation(out, candidate, "test")
    C.save_json(verified, out / "test_verified.json")


if __name__ == "__main__":
    main()
