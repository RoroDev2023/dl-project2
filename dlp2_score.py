#!/usr/bin/env python3
#SBATCH --job-name=dlp2-borrow
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=dlp2-score-%j.log
"""Test fixed three-example prompts on A-400. Run from the dl-project2 root.

    source "$SCRATCH/dlp2env/bin/activate"
    python dlp2_score.py --check          # offline, no model imports
    sbatch dlp2_score.py                  # GPU job, no Kaggle upload

Use --no-test to stop after validation. Use --adapter DIR to set the checkpoint.
The search uses TRAIN ONLY. The embedded training demonstrations are constants.
Exported code includes an unchanged evaluate.py, common.py and gen.py, plus one
static prompts.py. No prompt search code is needed to run the final predictor.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from pprint import pformat
import re
import shutil
import subprocess
import sys
import time

# Slurm copies this script to its spool. Import the submitted project's modules.
ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
sys.path.insert(0, str(ROOT))
import common as C
import prompts as P

BATCH = 64
HARD = "N * N - N"
WATCH = ("train_0055", "train_0387", "train_0177")
BASE_SHOTS = tuple(P.FEWSHOT_SPLIT3)
EASY = ("train_0704", "27 - 23", "27 - 23 = 4\nFINAL: 4")
# Every question and final answer is present in the supplied train.csv.
# Matched pair: identical multiplication and different subtraction.
KEEP = ("train_1456", "58 * 61 - 32",
        "58 * 61 = 58 * 60 + 58 * 1\n58 * 60 = 3480\n58 * 1 = 58\n"
        "3480 + 58 = 3538\n3538 - 32 = 3506\nFINAL: 3506")
BORROW = ("train_0603", "58 * 61 - 93",
          "58 * 61 = 58 * 60 + 58 * 1\n58 * 60 = 3480\n58 * 1 = 58\n"
          "3480 + 58 = 3538\n3538 - 93 = 3445\nFINAL: 3445")
NEAR = ("train_1010", "34 * 67 - 76",
        "34 * 67 = 34 * 60 + 34 * 7\n34 * 60 = 2040\n34 * 7 = 238\n"
        "2040 + 238 = 2278\n2278 - 76 = 2202\nFINAL: 2202")
UNITS = ("train_1269", "41 * 73 - 89",
         "41 * 73 = 41 * 70 + 41 * 3\n41 * 70 = 2870\n41 * 3 = 123\n"
         "2870 + 123 = 2993\n2993 - 89 = 2904\nFINAL: 2904")
EQUAL = ("train_0033", "43 * 73 - 39",
         "43 * 73 = 43 * 70 + 43 * 3\n43 * 70 = 3010\n43 * 3 = 129\n"
         "3010 + 129 = 3139\n3139 - 39 = 3100\nFINAL: 3100")
RULE = ("- When subtracting a two-digit number, borrow from the hundreds only "
        "if the last two digits are smaller than that number.\n")


def recipes():
    # Preserve the three-shot format. Keep the example in the system prompt
    # synchronized with the product in the final worked demonstration.
    easy, medium, base = BASE_SHOTS
    return {
        "control": (easy, medium, base),
        "near": (easy, medium, NEAR),
        "units": (easy, medium, UNITS),
        "keep": (easy, medium, KEEP),
        "equal": (easy, medium, EQUAL),
        "borrow": (easy, medium, BORROW),
        "easy": (EASY, medium, base),
        "both": (EASY, medium, NEAR),
        "paired": (medium, BORROW, KEEP),
        "rule": (easy, medium, base),
    }


def prefix(name, shots):
    first = lambda demo: demo[2].splitlines()[0]
    old = first(BASE_SHOTS[-1])
    if P.SPLIT_SYSTEM.count(old) != 1:
        raise ValueError("The project's SPLIT_SYSTEM changed. Check prompts.py.")
    system = P.SPLIT_SYSTEM.replace(old, first(shots[-1]))
    if name == "rule":
        system = system.replace("- The last line", RULE + "- The last line")
    messages = [dict(role="system", content=system)]
    for _, expr, trace in shots:
        messages += [dict(role="user", content=P.USER_TMPL.format(expr=expr)),
                     dict(role="assistant", content=trace)]
    return messages


def build(prefix_messages, expression):
    query = P.USER_TMPL.format(expr=expression.strip())
    return prefix_messages + [dict(role="user", content=query)]


def check_train():
    if (C.BASE_MODEL, C.MAX_NEW_TOKENS, C.PARAM_CAP) != ("Qwen/Qwen2.5-0.5B-Instruct", 128, 1000000):
        raise ValueError("Unexpected model or competition limits in common.py.")
    train = C.load_split("train")
    lookup = {row["id"]: row for row in train}
    if len(train) != 1800 or len(lookup) != 1800:
        raise ValueError("Expected 1,800 distinct training IDs")
    demos, variants = set(), {}
    for name, shots in recipes().items():
        for i, expr, text in shots:
            row = lookup[i]
            if row["expression"] != expr or C.parse_final(text) != row["answer"]:
                raise ValueError(f"Training example or label mismatch for {i}")
            demos.add(expr)
        variants[name] = prefix(name, shots)
    if len({json.dumps(x) for x in variants.values()}) != len(variants):
        raise ValueError("Duplicate candidate templates")
    # Check byte-equivalent chat messages for ALL 1,800 control inputs.
    for r in train:
        x = r["expression"]
        if build(variants["control"], x) != P.build_messages(x, "split3"):
            raise ValueError("The control no longer matches split3")
    pool = [r for r in train if r["expression"] not in demos]
    focus = [r for r in pool if r["template"] == HARD]
    other = [r for r in pool if r["template"] != HARD]
    if not set(WATCH).issubset({r["id"] for r in focus}):
        raise ValueError("Keep all three recorded failures out of the demonstrations")
    print(f"{len(variants)-1} alternatives + exact split3 | {len(demos)} training examples excluded")
    print(f"Shared train comparison: {len(focus)} products with subtraction, {len(other)} other rows")
    return variants, focus, other


def locate(path):
    if path:
        if not (path / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(path / "adapter_model.safetensors")
        return path
    for candidate in ("runs/sweep_A_attn7/checkpoint-400", "runs/tier1/sweep_A_attn7/checkpoint-400",
                      "final_adapters/A_attn7_400"):
        if (Path(candidate) / "adapter_model.safetensors").is_file():
            return Path(candidate)
    raise FileNotFoundError("Pass --adapter /path/to/sweep_A_attn7/checkpoint-400")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export_fixed(folder, messages):
    """Create a self-contained, single-template version of the project's evaluator."""
    folder.mkdir(exist_ok=False)
    for part in ("evaluate.py", "common.py", "gen.py"):
        shutil.copyfile(ROOT / part, folder / part)
    code = ('"""Fixed prompt. Only the query expression varies."""\n'
            'PROMPTS = ("fixed",)\n'
            f'USER_TMPL = {P.USER_TMPL!r}\n'
            f'PREFIX = {pformat(messages, width=94, sort_dicts=False)}\n\n'
            'def build_messages(expr, prompt="fixed"):\n'
            '    if prompt != "fixed":\n'
            '        raise ValueError(prompt)\n'
            '    return PREFIX + [dict(role="user", content=USER_TMPL.format(expr=expr.strip()))]\n\n'
            'def render(tokenizer, expr, prompt):\n'
            '    return tokenizer.apply_chat_template(build_messages(expr, prompt),\n'
            '                                         tokenize=False, add_generation_prompt=True)\n')
    (folder / "prompts.py").write_text(code, encoding="utf-8")


def score(gen, rows, messages, out, label, reference=None):
    texts = [gen.tok.apply_chat_template(build(messages, r["expression"]),
             tokenize=False, add_generation_prompt=True) for r in rows]
    results = gen.generate(texts, n=1, temperature=0.0, max_new_tokens=C.MAX_NEW_TOKENS,
                           batch_size=BATCH)
    errors, bad, invalid = [], set(), 0
    for r, group in zip(rows, results, strict=True):
        (completion,) = group
        txt = completion["text"]
        pred = C.parse_final(txt)
        valid = bool(re.search(r"(?:^|\n)FINAL: -?[0-9]+\s*\Z", txt))
        invalid += int(not valid or completion["truncated"])
        if pred != r["answer"]:
            bad.add(r["id"])
        if pred != r["answer"] or not valid or completion["truncated"]:
            errors.append(dict(r, parsed=pred, **completion))
    result = {"n": len(rows), "wrong": len(bad), "invalid_or_truncated": invalid,
              "watch_wrong": sorted(set(WATCH) & bad)}
    delta = ""
    if reference is not None:
        result.update(fixed=sorted(reference - bad), introduced=sorted(bad - reference))
        delta = f" | fixed {len(result['fixed'])}, introduced {len(result['introduced'])}"
    print(f"{label:<20} {len(bad):>3}/{len(rows)} wrong | invalid/truncated {invalid}{delta}"
          f" | tracked misses {result['watch_wrong']}", flush=True)
    C.save_json(dict(result, errors=errors), out / (label + ".json"))
    return result, bad


def shortlist(board):
    # Do not optimize for the three known mistakes in isolation.
    names = [k for k, r in board.items() if k != "control"
             and not r["invalid_or_truncated"] and r["wrong"] <= board["control"]["wrong"]]
    return sorted(names, key=lambda k: (board[k]["wrong"], len(board[k]["introduced"])))


def select(gen, out, variants, focus, other):
    board = {}
    original = variants["control"]
    board["control"], wrong = score(gen, focus, original, out, "hard_control")
    for name, messages in variants.items():
        if name != "control":
            board[name], _ = score(gen, focus, messages, out, "hard_" + name, wrong)
    ranked = shortlist(board)
    C.save_json({"hard_train": board, "ranking": ranked}, out / "screen.json")
    if not ranked:
        print("No alternative matched the control on the hard train questions.")
        return None
    baseline, misses = score(gen, other, original, out, "rest_control")
    for name in ranked[:2]:
        r, _ = score(gen, other, variants[name], out, "rest_" + name, misses)
        if r["wrong"] <= baseline["wrong"] and not r["invalid_or_truncated"]:
            return name
    print("The alternatives regressed on the other five train templates.")
    return None


def run_evaluation(out, adapter, split, control=False):
    """Run the unmodified evaluator from a fresh process for each fixed model."""
    if control and split != "validation":
        raise ValueError("Control is validation-only")
    src = ROOT if control else out / "fixed"
    destination = out / ("val_control" if control else "val_candidate" if split=="validation" else "test")
    destination.mkdir(exist_ok=False)
    cmd = [sys.executable, "-u", str(src / "evaluate.py"), "--split", f"data/{split}.csv",
           "--prompt", "split3" if control else "fixed", "--adapter", str(adapter),
           "--backend", "hf", "--dtype", "bf16", "--batch_size", str(BATCH), "--out", str(destination)]
    C.save_json(cmd, out / f"{destination.name}_command.json")
    subprocess.run(cmd, cwd=ROOT, check=True)
    with (destination / "predictions.csv").open(newline="") as f:
        predictions = list(csv.DictReader(f))
    expected = 300 if split == "validation" else 600
    original_ids = [r["id"] for r in C.load_split(split)]
    if ([p["id"] for p in predictions] != original_ids or len(set(original_ids)) != expected
            or len(predictions) != expected):
        raise RuntimeError("Prediction IDs or row count do not match the full split")
    invalid = [p["id"] for p in predictions if p["truncated"] != "False" or
               not re.search(r"(?:^|\n)FINAL: -?[0-9]+\s*\Z", p["completion"])]
    if split == "validation":
        s = json.loads((destination / "summary.json").read_text())
        s["invalid_or_truncated"] = len(invalid)
        s["errors"] = [p["id"] for p in predictions if p["correct"] != "True"]
        if len(s["errors"]) != s["n_wrong"] or s["n"] != 300:
            raise RuntimeError("Summary disagrees with predictions")
        return s
    csv_file = destination / "submission.csv"
    with csv_file.open(newline="") as f:
        reader = csv.DictReader(f)
        submitted = list(reader)
        columns = reader.fieldnames
    if (invalid or columns != ["id", "answer"] or len(submitted) != 600 or
            any(s["id"] != p["id"] or s["answer"] != p["parsed"]
                for s, p in zip(submitted, predictions, strict=True))):
        csv_file.rename(destination / "unverified.csv")
        raise RuntimeError("Unverified CSV. Do not submit. No retries or corrections were made.")
    # Expose the CSV at the top level only after all checks pass.
    shutil.copyfile(csv_file, out / "submission.csv")
    print(f"READY  {out / 'submission.csv'}  (600 predictions, no upload)", flush=True)
    return {"sha256": digest(csv_file), "n": len(submitted)}


def qualifies(control, candidate):
    return (control["n"] == candidate["n"] == 300 and candidate["n_wrong"] <= 1
            and candidate["n_wrong"] < control["n_wrong"]
            and not candidate["invalid_or_truncated"] and not candidate["n_format_fail"]
            and not candidate["n_truncated"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify all train demonstrations without a GPU")
    parser.add_argument("--no-test", action="store_true", help="Stop after the validation comparison")
    args = parser.parse_args()
    os.chdir(ROOT)
    variants, focus, other = check_train()
    if args.check:
        print("OK. No model loaded. No validation or test data read.")
        return
    if "SLURM_JOB_ID" not in os.environ:
        parser.error("Use sbatch dlp2_score.py from the repository root, never the login node.")
    os.environ["HF_HOME"] = str(Path(os.environ["SCRATCH"]) / "hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.monotonic()
    adapter = locate(args.adapter)
    n = C.count_adapter_params(str(adapter))
    if n != C.LORA_PRESETS["attn_r7"]["expect"] or n > C.PARAM_CAP:
        raise ValueError(f"Expected A-400 with 946,176 LoRA parameters. Found {n:,}")
    out = Path("runs") / ("borrow_" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=False)
    print(f"{adapter} | {n:,} adapter parameters | results in {out}")
    import torch
    from gen import make_generator
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need a bf16 GPU")
    gen = make_generator("hf", str(adapter), "bf16")
    info = {"adapter": str(adapter), "n_params": n, "gpu": torch.cuda.get_device_name(0),
            "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
            "train_sha256": digest("data/train.csv"), "batch_size": BATCH,
            "examples": {name: [shot[0] for shot in shots] for name, shots in recipes().items()}}
    C.save_json(info, out / "settings.json")
    name = select(gen, out, variants, focus, other)
    del gen
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    if name is None:
        print("KEEP A-400 + B-400. No validation or test run.")
        return
    export_fixed(out / "fixed", variants[name])
    lock = {"choice": name, "prompt_sha256": digest(out / "fixed/prompts.py")}
    C.save_json(lock, out / "locked.json")
    print(f"Train choice locked: {name}. Running validation.")
    a = run_evaluation(out, adapter, "validation", control=True)
    b = run_evaluation(out, adapter, "validation")
    passed = qualifies(a, b)
    decision = {**lock, "control": a, "candidate": b, "qualified": passed,
                "fixed": sorted(set(a["errors"]) - set(b["errors"])),
                "introduced": sorted(set(b["errors"]) - set(a["errors"])),
                "minutes_to_decision": round((time.monotonic()-t0)/60, 2)}
    C.save_json(decision, out / "decision.json")
    print(f"VAL: A-400 {300-a['n_wrong']}/300 | {name} {300-b['n_wrong']}/300")
    print("Fixed:",decision["fixed"],"New errors:",decision["introduced"])
    if a["n_wrong"] != 2:
        print("CAUTION: control differs from the previous 298/300. Check weights and GPU settings.")
    if not passed:
        print("KEEP A-400 + B-400. No test inference.")
        return
    if args.no_test:
        print(f"QUALIFIED. Test disabled. Fixed inference files: {out}/fixed")
        return
    if (digest(out / "fixed/prompts.py") != lock["prompt_sha256"] or
            digest(adapter / "adapter_model.safetensors") != info["adapter_sha256"]):
        raise RuntimeError("Prompt or checkpoint changed after validation")
    test = run_evaluation(out, adapter, "test")
    C.save_json(test, out / "test_verified.json")


if __name__ == "__main__":
    main()
