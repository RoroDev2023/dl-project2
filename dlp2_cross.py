#!/usr/bin/env python3
#SBATCH --job-name=dlp2-cross
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:40:00
#SBATCH --output=dlp2-cross-%j.log
"""Read run 26501901, then isolate two prompt changes without any training.

In the activated environment at the repository root:
    python dlp2_cross.py --check     # saved responses only
    sbatch dlp2_cross.py             # GPU evaluations, no training or test data

Use both saved adapters with four constant prompts on the same training rows.
Exclude worked examples from ranking. Compare at most one challenger with s42
on validation. Save independent candidate outputs, never combine predictions.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
RUN = ROOT/"runs/first_26501901"
sys.path[:0] = [str(ROOT), str(RUN)]
import dlp2_first as F
from dlp2_first import C, P, require

REF = ("s42", "second_keep")
DEMOS = {row[0] for row in P.FEWSHOT_SPLIT3}
# All four are layouts of train_0005. The query itself is never changed.
LEFT = """76 * 92 = 70 * 92 + 6 * 92
70 * 92 = 6440
6 * 92 = 552
6440 + 552 = 6992
6992 - 36 = 6956
FINAL: 6956"""
RIGHT = """76 * 92 = 90 * 76 + 2 * 76
90 * 76 = 6840
2 * 76 = 152
6840 + 152 = 6992
6992 - 36 = 6956
FINAL: 6956"""


def layouts(rows):
    old, new = F.static_prompt(rows)
    def reorder(prefix, trace):
        copy = [m.copy() for m in prefix]
        before = copy[-1]["content"].splitlines()[0]
        require(copy[0]["content"].count(before) == 1, "Split example mismatch")
        copy[0]["content"] = copy[0]["content"].replace(before, trace.splitlines()[0])
        copy[-1]["content"] = trace
        return copy
    variants = {"second_keep":old, "second_flip":reorder(old, RIGHT),
                "first_keep":reorder(new, LEFT), "first_flip":new}
    demo = next(x for x in rows if x["id"] == "train_0005")
    for key, prefix in variants.items():
        trace = prefix[-1]["content"]
        require(len(trace.splitlines()) == 6 and C.parse_final(trace) == demo["answer"],
                "Changed demonstration answer")
        require(prefix[1:-1] == old[1:-1] and style(demo, trace) == key, "Prompt variation mismatch")
        require("split the " + key.split("_")[0] + " number" in prefix[0]["content"],
                "Instruction does not match example")
    return variants


def style(row, completion):
    """Post-hoc trace description only. No output is changed."""
    a, b, _ = F.factors(row)
    line = next((s for s in completion.splitlines() if s.strip()), "")
    clean = re.sub(r"[\s,()]", "", line.replace("×","*"))
    lhs, sep, rhs = clean.partition("=")
    if not sep or lhs not in (f"{a}*{b}", f"{b}*{a}"):
        return "other"
    if re.fullmatch(r"-?\d+",rhs):
        return "direct"
    if a == b:
        return "equal"
    for name, parts in (
        ("first_keep", (f"{a//10*10}*{b}", f"{a%10}*{b}")),
        ("first_flip", (f"{b}*{a//10*10}", f"{b}*{a%10}")),
        ("second_keep", (f"{a}*{b//10*10}", f"{a}*{b%10}")),
        ("second_flip", (f"{b//10*10}*{a}", f"{b%10}*{a}"))):
        if rhs.split("+") == list(parts) or rhs.split("+") == list(reversed(parts)):
            return name
    return "other"


def summarize(rows, pred, exclude=False):
    pool = [r for r in rows if not exclude or r["id"] not in DEMOS]
    hard = F.hard_rows(pool)
    bad = sorted(r["id"] for r in pool if not pred[r["id"]]["ok"])
    lost = set(bad)
    types = Counter()
    direct_bad = 0
    for r in hard:
        p = pred[r["id"]]
        kind = style(r, p["completion"])
        types[kind] += 1
        direct_bad += int(kind == "direct" and not p["ok"])
    invalid = sum(not F.FORMAT.search(p["completion"]) or int(p["n_tokens"])>128
                  or p["truncated"].lower()!="false" for p in pred.values())
    return dict(n=len(pool), wrong=bad, errors=len(bad), invalid=invalid,
                product_n=len(hard), product_errors=sum(r["id"] in lost for r in hard),
                style=dict(types), direct_bad=direct_bad)


def show(tag, s):
    print(f"{tag} | correct {s['n']-s['errors']}/{s['n']} | "
          f"multiply-subtract wrong {s['product_errors']}/{s['product_n']} | "
          f"first lines {s['style']} | wrong among direct {s['direct_bad']} | "
          f"format/truncation {s['invalid']}")


def saved_audit(train):
    for split, rows in (("validation", F.load_rows("validation")), ("train", train)):
        for name in ("control","fixed"):
            saved = F.read_saved(RUN/f"{name}_{split}"/"predictions.csv", rows)
            stats = summarize(rows, saved)
            show(f"SAVED {name} {split}", stats)
            if split=="validation":
                print("  wrong IDs", stats["wrong"])


def choose(table):
    anchor = table[REF]
    if anchor["invalid"]:
        return None
    eligible = [k for k,s in table.items() if not s["invalid"] and s["errors"] < anchor["errors"]]
    # Resolve ties using the existing adapter first, then an unchanged factor order.
    return min(eligible, key=lambda k:(table[k]["errors"], k[0]!="s42",
                                      k[1].endswith("_flip"), k[1]), default=None)


def run(train, variants):
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need a bf16 GPU")
    adapters = {"s42": F.locate_control(), "first350": RUN/"training/checkpoint-350"}
    recipe = json.loads((RUN/"recipe.json").read_text())
    require(F.sha("data/train.csv")==recipe["train_sha256"], "Training CSV changed")
    for key, adapter in adapters.items():
        fingerprint = "reference_sha256" if key=="s42" else "trained_sha256"
        require(F.sha(adapter/"adapter_model.safetensors")==recipe[fingerprint],
                f"Different adapter for {key}")
        require(C.count_adapter_params(str(adapter))==F.PARAMS, f"Unexpected size for {key}")
    out = Path("runs") / ("cross_" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),out/"dlp2_cross.py")
    shutil.copyfile(F.__file__,out/"dlp2_first.py")
    # Use exactly the evaluator, parser and generator from the previous job.
    code = {}
    for variant, prefix in variants.items():
        folder = out/variant
        folder.mkdir()
        for name in ("common.py","gen.py","evaluate.py"):
            source = RUN/"control"/name
            require(F.sha(source)==F.sha(RUN/"fixed"/name), f"Evaluator mismatch in {name}")
            shutil.copyfile(source,folder/name)
        text = F.prompt_module(prefix)
        if variant in ("second_keep","first_flip"):
            before = "control" if variant=="second_keep" else "fixed"
            require(text==(RUN/before/"prompts.py").read_text(), "Saved prompt mismatch")
        (folder/"prompts.py").write_text(text)
        code[variant] = folder
    hard = F.hard_rows(train)
    require(len(hard)==300 and len([r for r in hard if r["id"] not in DEMOS])==299,
            "Unexpected training slice")
    focus = out/"train_products.csv"
    with focus.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id","expression","difficulty","answer"], extrasaction="ignore")
        w.writeheader()
        w.writerows(hard)
    info = {"gpu":torch.cuda.get_device_name(0),"commands":[],"scores":{},"source":str(RUN)}
    def record():
        C.save_json(info,out/"report.json")
    def evaluate(key, stage, rows):
        model, layout = key
        tag = f"{stage}_{model}_{layout}"
        data = {"screen":focus,"train":"data/train.csv","validation":"data/validation.csv"}[stage]
        dest = out/tag
        cmd = list(map(str,[sys.executable,"-u",code[layout]/"evaluate.py",
              "--prompt","fixed","--split",data,"--adapter",adapters[model],
              "--dtype","bf16","--backend","hf","--batch_size","64","--show_errors","0","--out",dest]))
        info["commands"].append(shlex.join(cmd))
        record()
        with (out/(tag+".log")).open("x") as log:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print((out/(tag+".log")).read_text()[-1500:])
            raise RuntimeError(f"Evaluation failed for {tag}")
        pred = F.read_saved(dest/"predictions.csv", rows)
        stats = summarize(rows,pred,exclude=stage!="validation")
        info["scores"][tag] = stats
        show(tag, stats)
        record()
        return stats
    print("Screen excludes the worked example from scoring. Each adapter and prompt is evaluated separately.")
    table = {(model, layout): evaluate((model, layout),"screen",hard)
             for model in adapters for layout in variants}
    candidate = choose(table)
    info["challenger"] = candidate
    record()
    if candidate is None:
        print("STOP No clean improvement over s42 on training products. No new validation runs.")
        return out
    print("CHALLENGER",candidate)
    ref = evaluate(REF,"train",train)
    trial = evaluate(candidate,"train",train)
    if (ref["invalid"] or trial["invalid"] or trial["errors"]>ref["errors"]
            or trial["product_errors"]>=ref["product_errors"]):
        print("STOP Improvement did not hold on the full training comparison. No new validation runs.")
        return out
    val = F.load_rows("validation")
    ref = evaluate(REF,"validation",val)
    trial = evaluate(candidate,"validation",val)
    info["difference"] = F.paired("validation", ref, trial)
    record()
    cached = F.read_saved(RUN/"control_validation/predictions.csv",val)
    if ref["wrong"] != summarize(val,cached)["wrong"] or ref["invalid"]:
        print("STOP Control changed. Check reproducibility.")
    elif trial["errors"] < ref["errors"] and not trial["invalid"]:
        print("REVIEW Better validation. Replicate before changing finalists.")
    else:
        print("STOP No clean validation improvement. Keep the current finalists.")
    return out


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check",action="store_true", help="Audit saved results only, no GPU")
    args = arg.parse_args()
    os.chdir(ROOT)
    sys.stdout.reconfigure(line_buffering=True)
    train = F.load_rows("train")
    variants = layouts(train)
    if args.check:
        saved_audit(train)
        print("All four fixed prompts checked. No model loaded.")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        arg.error("Use --check here or submit the GPU job with sbatch dlp2_cross.py")
    os.environ["HF_HOME"] = str(Path(os.environ["SCRATCH"])/"hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    out = run(train, variants)
    print(f"DONE {out}/report.json | no training, test inference or submission")


if __name__ == "__main__":
    main()
