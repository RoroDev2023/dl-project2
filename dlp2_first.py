#!/usr/bin/env python3
#SBATCH --job-name=dlp2-first
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=dlp2-first-%j.log
"""Split the first factor in the fixed worked example. One controlled GRPO run.

From the dl-project2 root, in the activated project environment:
    python dlp2_first.py --check     # CPU. Train split and existing train logs only
    sbatch dlp2_first.py             # GPU. Fresh GRPO, matched control, validation

Only the prompt changes from the s42-350 recipe. The trainer still uses the
project's shaped reward. The audit functions below never run as rewards or as
part of the predictor. There is no test prediction or Kaggle upload in this job.
Outputs go to a new runs/first_<jobid> directory. Existing files are untouched.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from pprint import pformat
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
sys.path.insert(0, str(ROOT))
import common as C
import prompts as P

HARD = "N * N - N"
REF = Path("runs/t4_mlpqv2_s42")
PRESET = "mlp_r2_qv_r2"
PARAMS = 964608
FILES = ("common.py", "train_grpo.py", "gen.py", "evaluate.py")
TRACE = """76 * 92 = 92 * 70 + 92 * 6
92 * 70 = 6440
92 * 6 = 552
6440 + 552 = 6992
6992 - 36 = 6956
FINAL: 6956"""
BASE = dict(lora=PRESET, G=8, temperature=1.0, lr=5e-5, reward="shaped",
            max_completion_length=128, order="random", seed=42, beta=0.0,
            scheduler="constant_with_warmup", warmup_steps=10,
            prompts_per_step=16, micro_bs=32, alpha_mult=2.0, loss_type="dapo",
            scale_rewards="group", epsilon=0.2, logging_steps=1)
OPTIONS = ("mask_truncated", "gradient_checkpointing", "use_vllm")
FORMAT = re.compile(r"(?:^|\n)FINAL: -?[0-9]+\s*\Z")
CMP = re.compile(r"\(\s*(\d+)\s*(>=|≥|<|>|==|=)\s*(\d+)\s*\)")
LINE = re.compile(r"^\s*([\d,]+)\s*-\s*(\d+)\s*(?:\([^()]*\)\s*)?=\s*(-?[\d,]+)\s*$")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_rows(split):
    n = {"train": 1800, "validation": 300}[split]
    rows = C.load_split(str(ROOT / "data" / (split + ".csv")))
    require(len(rows) == len({r["id"] for r in rows}) == n, f"Check {split} IDs")
    require(all(r["id"].startswith(split + "_") and type(r["answer"]) is int
                for r in rows), f"Check {split} labels")
    return rows


def factors(row):
    return tuple(map(int, re.fullmatch(r"(\d+) \* (\d+) - (\d+)", row["expression"]).groups()))


def hard_rows(rows):
    return [r for r in rows if r["template"] == HARD]


def static_prompt(rows):
    """The example is fixed text from train_0005. No query rewriting."""
    require(C.BASE_MODEL == "Qwen/Qwen2.5-0.5B-Instruct"
            and C.MAX_NEW_TOKENS == 128 and C.PARAM_CAP == 1_000_000,
            "Unexpected model or limits")
    lookup = {r["id"]: r for r in rows}
    old = P.build_messages(rows[0]["expression"], "split3")[:-1]
    shots = P.FEWSHOT_SPLIT3
    require(len(shots) == 3 and len(old) == 7 and shots[-1][:2] == ("train_0005", "76 * 92 - 36"),
            "Expected the original three split3 demonstrations")
    for j, (key, expr, answer) in enumerate(shots):
        require(lookup[key]["expression"] == expr and C.parse_final(answer) == lookup[key]["answer"]
                and old[2*j + 1]["content"] == P.USER_TMPL.format(expr=expr)
                and old[2*j + 2]["content"] == answer, "Changed demonstration " + key)
    require(TRACE.splitlines()[-2:] == shots[-1][2].splitlines()[-2:] and
            C.parse_final(TRACE) == lookup["train_0005"]["answer"], "Example answer mismatch")
    require(92*70 == 6440 and 92*6 == 552 and 6440+552 == 6992 and 6992-36 == 6956,
            "Invalid static example")
    first = [m.copy() for m in old]
    first[-1]["content"] = TRACE
    before = shots[-1][2].splitlines()[0]
    require(first[0]["content"].count(before) == 1 and
            first[0]["content"].count("split the second number") == 1, "Unexpected split3 system text")
    first[0]["content"] = first[0]["content"].replace(
        "split the second number", "split the first number").replace(before, TRACE.splitlines()[0])
    return old, first


def prompt_module(prefix):
    # This is the entire inference prompt module. Only the expression is substituted.
    return ('"""One fixed prompt for every row. The worked examples come from train.csv."""\n'
            'PROMPTS = ("fixed",)\n'
            f'USER_TMPL = {P.USER_TMPL!r}\n'
            f'PREFIX = {pformat(prefix, width=95, sort_dicts=False)}\n\n'
            'def build_messages(expr, prompt="fixed"):\n'
            '    if prompt != "fixed":\n'
            '        raise ValueError(prompt)\n'
            '    return PREFIX + [dict(role="user", content=USER_TMPL.format(expr=expr.strip()))]\n\n'
            'def render(tokenizer, expr, prompt):\n'
            '    return tokenizer.apply_chat_template(build_messages(expr, prompt),\n'
            '                                         tokenize=False, add_generation_prompt=True)\n')


def export(folder, prefix):
    folder.mkdir()
    for name in FILES:
        shutil.copyfile(ROOT / name, folder / name)
    # Earlier copies of the starter do not have the later s42 preset.
    if PRESET not in C.LORA_PRESETS:
        with (folder / "common.py").open("a", encoding="utf8") as f:
            f.write('\nLORA_PRESETS["mlp_r2_qv_r2"] = dict(r=2, targets=MLP + '
                    '["q_proj", "v_proj"], ranks={}, expect=964608)\n')
    (folder / "prompts.py").write_text(prompt_module(prefix), encoding="utf8")
    for f in folder.glob("*.py"):
        compile(f.read_text(encoding="utf8"), str(f), "exec")


def check_training():
    rows = load_rows("train")
    old, new = static_prompt(rows)
    if PRESET in C.LORA_PRESETS:
        p = C.LORA_PRESETS[PRESET]
        require(p["r"] == 2 and not p.get("ranks") and set(p["targets"]) ==
                {"gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"}
                and p.get("expect", PARAMS) == PARAMS, "Check mlp_r2_qv_r2 definition")
    require(24 * 2 * (3*5760 + 1792 + 1024) == PARAMS <= C.PARAM_CAP, "LoRA cap")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "fixed"
        export(target, new)
        module = {}
        exec(compile((target / "prompts.py").read_text(), "prompts.py", "exec"), module)
        for row in rows:
            x = row["expression"]
            control = P.build_messages(x, "split3")
            candidate = module["build_messages"](x)
            require(control[:-1] == old and candidate == new + [control[-1]],
                    "The input changed for " + row["id"])
    pairs = [factors(r) for r in hard_rows(rows)]
    require(len(pairs) == 300, "Expected 300 multiply-subtract training questions")
    print(f"CHECK passed | {len(rows)} unchanged queries | {PARAMS:,} LoRA parameters planned")
    print(f"TRAIN a<=b {sum(a<=b for a,b,c in pairs)}/300 | tens digits 7-9 "
          f"{sum(b//10>=7 for a,b,c in pairs)} -> {sum(a//10>=7 for a,b,c in pairs)}")
    print(TRACE)
    return rows, old, new


def read_saved(path, rows):
    with path.open(newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    saved = {r["id"]: r for r in raw}
    require(len(raw) == len(saved) == len(rows) and set(saved) == {x["id"] for x in rows},
            f"Incomplete or mismatched predictions in {path}")
    for r in rows:
        p = saved[r["id"]]
        require(r["expression"] == p["expression"] and r["answer"] == int(p["answer"]),
                f"Changed input or label in {path}")
        p["ok"] = C.parse_final(p["completion"]) == r["answer"]
        require(p["correct"].lower() == str(p["ok"]).lower(), "Parser mismatch " + r["id"])
    return saved


def comparison_stats(rows, saved):
    """Offline train audit. Separate copying two operands from choosing a relation.

    Score the operator against the actual problem, even if the copied numbers are
    wrong. Require one parseable comparison on one correct subtraction input.
    An earlier product mistake is counted in overall errors but excluded from
    the clean subtraction denominator.
    """
    near = near_wrong = clean = subwrong = eligible = operands = sign = both = 0
    for row in hard_rows(rows):
        a, b, c = factors(row)
        product = a*b
        tail = product % 100
        close = abs(tail-c) <= 5
        pred = saved[row["id"]]
        near += int(close)
        near_wrong += int(close and not pred["ok"])
        matches = [(m, line) for line in pred["completion"].splitlines()
                   if (m := LINE.fullmatch(line))]
        if len(matches) != 1:
            continue
        m, line = matches[0]
        if int(m[1].replace(",", "")) != product or int(m[2]) != c:
            continue
        clean += int(close)
        subwrong += int(close and int(m[3].replace(",", "")) != row["answer"])
        cmps = CMP.findall(line.replace(",", ""))
        if len(cmps) != 1:
            continue
        left, op, right = cmps[0]
        eligible += 1
        copied = int(left) == tail and int(right) == c
        op_ok = {"<": tail < c, ">": tail > c, ">=": tail >= c, "≥": tail >= c,
                 "==": tail == c, "=": tail == c}[op]
        operands += int(copied)
        sign += int(op_ok)
        both += int(copied and op_ok)
    return dict(near=near, near_wrong=near_wrong, clean=clean, subwrong=subwrong,
                eligible=eligible, operands=operands, sign=sign, both=both)


def audit(rows):
    print("TRAIN AUDIT | close = last two product digits within 5 of the subtrahend")
    print("The sign and copied operands are scored separately on parseable comparisons with correct subtraction inputs.")
    pairs = [("A-400", Path("runs/sweep_A_attn7/eval_train/checkpoint-400")),
             ("s42-350", REF/"eval_train/checkpoint-350")]
    for name in ("near", "both"):
        for path in sorted(Path("runs").glob(f"t5_c_{name}_*/eval_train/checkpoint-*/predictions.csv")):
            pairs.append((path.parts[1] + "/" + path.parts[-2], path.parent))
    count = 0
    for name, folder in pairs:
        path = folder/"predictions.csv"
        if not path.is_file():
            continue
        try:
            saved = read_saved(path, rows)
            st = comparison_stats(rows, saved)
        except (ValueError, KeyError, csv.Error) as e:
            print(f"Skipping {name}: {e}")
            continue
        count += 1
        print(f"{name} | all wrong {sum(not p['ok'] for p in saved.values())}/1800 | "
              f"close final wrong {st['near_wrong']}/{st['near']} | "
              f"close subtraction wrong {st['subwrong']}/{st['clean']} | "
              f"copied {st['operands']} sign {st['sign']} both {st['both']} of {st['eligible']}")
    if not count:
        print("No prior saved training predictions available. Audit skipped.")


def training_args():
    params = dict(BASE)
    config = REF / "run_config.json"
    if config.is_file():
        old = json.loads(config.read_text())["args"]
        require(old.get("base", C.BASE_MODEL) == C.BASE_MODEL and not old.get("init_adapter"),
                "Reference must start at the specified base model")
        require(old.get("train_csv") in ("train", "data/train.csv", str(ROOT/"data/train.csv"))
                and old.get("prompt") == "split3", "Check the s42 reference data or prompt")
        for k in ("lora", "seed", "G", "reward", "lr", "temperature", "max_completion_length"):
            require(old.get(k) == BASE[k], "Unexpected s42 config " + k)
        for k in (*BASE, *OPTIONS, "epsilon_high", "vllm_mem"):
            if old.get(k) is not None:
                params[k] = old[k]
        require(params["scheduler"] == "constant_with_warmup" and old["max_steps"] >= 350,
                "350-step truncation assumes the s42 constant learning rate schedule")
    else:
        print("No s42 run_config.json found. Using the documented s42 defaults.")
    # The original ran to 400 with a constant schedule. Stop at the chosen step.
    args = ["--train_csv", "data/train.csv", "--prompt", "fixed",
            "--max_steps", "350", "--save_steps", "350"]
    for key, value in params.items():
        if key in OPTIONS:
            if value:
                args.append("--" + key)
        else:
            args += ["--" + key, str(value)]
    return args


def locate_control():
    for folder in (REF/"checkpoint-350", Path("final_adapters/mlpqv2_s42_350")):
        if (folder/"adapter_model.safetensors").is_file() and (folder/"adapter_config.json").is_file():
            return folder
    raise FileNotFoundError("Expected runs/t4_mlpqv2_s42/checkpoint-350 or final_adapters/mlpqv2_s42_350")


def describe_run(tag, results, rows):
    wrong = sorted(k for k, r in results.items() if not r["ok"])
    bad = sum(not FORMAT.search(r["completion"]) or r["truncated"].lower() != "false"
              or int(r["n_tokens"]) > 128 for r in results.values())
    tally = dict(first=0, second=0, other=0)
    for row in hard_rows(rows):
        a, b, c = factors(row)
        if a == b:
            continue
        text = re.sub(r"[\s,]", "", results[row["id"]]["completion"].strip().split("\n")[0])
        first = f"{b}*{a//10*10}+{b}*{a%10}"
        second = f"{a}*{b//10*10}+{a}*{b%10}"
        key = "other"
        if "=" in text:
            rhs = text.split("=", 1)[1]
            if rhs == first:
                key = "first"
            elif rhs == second:
                key = "second"
        tally[key] += 1
    print(f"RESULT {tag} {len(rows)-len(wrong)}/{len(rows)} | format/truncation {bad} "
          f"| split pattern on unequal factors {tally} | wrong {wrong}")
    return dict(wrong=wrong, invalid=bad, split_pattern=tally)


def paired(name, ref, trial):
    before, after = map(lambda d: set(d["wrong"]), (ref, trial))
    diff = dict(fixed=sorted(before-after), lost=sorted(after-before))
    print(f"PAIRED {name} | fixed {diff['fixed']} | new errors {diff['lost']}")
    return diff


def run_job(rows, old, new, args):
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need the requested bf16 GPU")
    ref = locate_control()
    require(C.count_adapter_params(str(ref)) == PARAMS, "Unexpected control adapter")
    out = Path("runs") / ("first_" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=False)
    export(out/"control", old)
    export(out/"fixed", new)
    shutil.copyfile(Path(__file__), out/"dlp2_first.py")
    job = dict(gpu=torch.cuda.get_device_name(0), control=str(ref), seed=42,
               train_sha256=sha("data/train.csv"),
               code={str(f): sha(f) for k in ("control", "fixed") for f in (out/k).glob("*.py")},
               reference_sha256=sha(ref/"adapter_model.safetensors"), commands=[])
    def execute(cmd):
        cmd = list(map(str, cmd))
        job["commands"].append(cmd)
        C.save_json(job, out/"recipe.json")
        print("RUN", shlex.join(cmd))
        subprocess.run(cmd, cwd=ROOT, check=True)
    def evaluate(folder, adapter, split, tag):
        require(split in ("train", "validation"), "Labeled splits only")
        path = out/tag
        execute([sys.executable, "-u", out/folder/"evaluate.py", "--prompt", "fixed",
                 "--split", f"data/{split}.csv", "--adapter", adapter, "--backend", "hf",
                 "--dtype", "bf16", "--batch_size", 64, "--out", path, "--show_errors", 4])
        return read_saved(path/"predictions.csv", rows if split == "train" else val)
    execute([sys.executable, "-u", out/"fixed/train_grpo.py", *args, "--out", out/"training"])
    trained = out/"training/checkpoint-350"
    require(C.count_adapter_params(str(trained)) == PARAMS, "Unexpected trained adapter")
    require(sha("data/train.csv") == job["train_sha256"] and
            all(sha(path) == digest for path, digest in job["code"].items()), "Data or code changed")
    job["trained_sha256"] = sha(trained/"adapter_model.safetensors")
    val = load_rows("validation")
    decisions = {}
    for split, items in (("validation", val), ("train", rows)):
        stats = {}
        for folder, adapter in (("control", ref), ("fixed", trained)):
            tag = folder + "_" + split
            predictions = evaluate(folder, adapter, split, tag)
            stats[folder] = describe_run(tag, predictions, items)
            stats[folder]["audit"] = comparison_stats(items, predictions)
        stats["difference"] = paired(split, stats["control"], stats["fixed"])
        decisions[split] = stats
        C.save_json(decisions, out/"results.json")
    v = decisions["validation"]
    cached = REF/"eval/checkpoint-350/predictions.csv"
    control_changed = len(v["control"]["wrong"]) != 1 or v["control"]["invalid"] != 0
    if cached.is_file():
        previous = read_saved(cached, val)
        control_changed |= sorted(k for k, r in previous.items() if not r["ok"]) != v["control"]["wrong"]
    if control_changed:
        print("DECISION Review the control discrepancy. The saved s42 result did not reproduce.")
    elif not v["fixed"]["wrong"] and not v["fixed"]["invalid"]:
        print("DECISION 300/300 vs 299/300. Check replication before changing any finalist.")
    else:
        print("DECISION No clean validation improvement over s42-350. Keep the existing candidates.")
    print(f"DONE {out}/results.json | no test inference or submission")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Offline checks and prior train audit only")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.stdout.reconfigure(line_buffering=True)
    rows, old, new = check_training()
    cmd = training_args()
    if args.check:
        audit(rows)
        try:
            print("Control adapter located at", locate_control())
        except FileNotFoundError as e:
            print("GPU job needs this adapter before training:", e)
        print("CPU audit finished. No model loaded, no validation or test data used.")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run python dlp2_first.py --check here, then use sbatch dlp2_first.py for the GPU.")
    os.environ["HF_HOME"] = str(Path(os.environ["SCRATCH"]) / "hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["SOFT"] = "96"
    run_job(rows, old, new, cmd)


if __name__ == "__main__":
    main()
