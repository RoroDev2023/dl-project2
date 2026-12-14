#!/usr/bin/env python3
#SBATCH --job-name=dlp2-mixed
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=dlp2-mixed-%j.log
"""Run from the same project root as the previous reward experiment.

python dlp2_mixed.py --check          Read-only CPU replay, no model
sbatch dlp2_mixed.py --train          Optional weighted exact-answer run
sbatch dlp2_mixed.py --train --flat   Matched ablation with no extra weight

Uses the existing dlp2_reward.py utilities. The previous reward is not added.
Training only uses the supplied train labels and parsed FINAL values. All 8
answers in a group receive scores whose mean equals the group accuracy. The
centered scores are standardized exact-match indicators, multiplied by a
single group weight. No arithmetic question is solved by this code.

For multiply-subtract groups with at least one correct and one wrong answer,
count wrong final answers whose absolute error is a digit followed by zeros
(10, 20, 100, 200, 1000, etc). This is a proxy, not a carry diagnosis. Give
those groups a weight of 1 + 0.5 * count/7. All other weights are one.
No reward difference within all-wrong or all-correct groups. Disable TRL's
second standardization because it would cancel this multiplier. The --flat
arm isolates weighting from the switch away from the previous shaped reward.
Both arms keep split3, s42 LoRA settings, seed 42, G=8, and 350 steps.

The replay checks applicability, not accuracy gains. Only a new run can
measure accuracy. No test data, no submissions and no modified checkpoints.
If used in the course report, credit OpenAI ChatGPT (Codex) for assistance
with code and experimental design.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
PREVIOUS = ROOT/"runs/reward_labels_26506538"
HERE = Path(__file__).resolve().parent
WORKER = sys.argv[1:2] == ["_fit"]
sys.path[:0] = [str(HERE if WORKER else ROOT), str(PREVIOUS/"code")]
import dlp2_reward as R
from dlp2_reward import C, G, HARD, require


def place_gap(prediction, answer):
    return (type(prediction) is int and prediction >= 0 and
            re.fullmatch(r"[1-9]0+", str(abs(prediction-answer))) is not None)


def group(values, answer, target=True, flat=False):
    """Return one score per sample. TRL will subtract the group mean."""
    require(len(values)==G==8, "Expected one group of eight answers")
    require(all(p is None or type(p) is int for p in values), "Unexpected parsed value")
    hits = [int(p==answer) for p in values]
    k = sum(hits)
    p = k/G
    counts = Counter(groups=1)
    if k==0 or k==G:
        counts["all_correct" if k else "all_wrong"] = 1
        return [p]*G, counts
    counts["mixed"] = 1
    n = sum(place_gap(v,answer) for v in values) if target else 0
    counts["matching_errors"] = n
    counts["eligible"] = int(n>0)
    if n:
        counts["groups_with_"+str(n)] = 1
    weight = 1.0 if flat else 1.0 + 0.5*n/(G-1)
    sd = math.sqrt(k*(G-k)/(G*(G-1)))
    scores = [p+weight*(h-p)/(sd+1e-4) for h in hits]
    mean = sum(scores)/G
    require(abs(mean-p)<1e-8 and 1<=weight<=1.5, "Weight/mean check failed")
    require(all((s>mean if h else s<mean) for s,h in zip(scores,hits)), "Wrong advantage sign")
    counts["boosted"] = int(weight>1)
    return scores, counts


def report(tag, c):
    n=c["mixed"]
    extra=100*0.5*c["matching_errors"]/((G-1)*max(1,n))
    print(f"{tag} groups={c['groups']} all_correct={c['all_correct']} all_wrong={c['all_wrong']} "
          f"mixed={n} eligible={c['eligible']} boosted={c['boosted']}")
    print(f"{tag} mean extra weight on mixed groups={extra if c['boosted'] else 0:.2f}% "
          f"| boosted groups by number of matching errors "
          f"{[c['groups_with_'+str(j)] if c['boosted'] else 0 for j in range(1,G)]} (1 to 7)")


def replay(rows, flat):
    """Reuse the pilot outputs. Never combine predictions or read validation here."""
    meta=json.loads((PREVIOUS/"recipe.json").read_text())
    require(meta["mode"]=="labels" and meta["group"]==G, "Wrong pilot settings")
    require(R.digest(ROOT/"data/train.csv")==meta["train_sha256"],"Training data changed")
    demos={i for i,_,_ in R.P.FEWSHOT_SPLIT3}
    lookup={r["id"]:r["answer"] for r in rows if r["template"]==HARD and r["id"] not in demos}
    require(len(lookup)==299,"Unexpected train subset")
    stats=Counter()
    seen=set()
    for line in (PREVIOUS/"pilot.jsonl").read_text().splitlines():
        rec=json.loads(line)
        key=rec["qid"]
        require(key in lookup and key not in seen, "Unknown/duplicate training question")
        seen.add(key)
        values=rec["parsed"]
        scores,counts=group(values,lookup[key],True,flat)
        require(counts["all_wrong"]==rec["scores"]["all_wrong"] and
                counts["all_correct"]==rec["scores"]["all_correct"],"Pilot label mismatch")
        stats.update(counts)
        stats["old_activations"]+=rec["scores"]["activated"]
    require(seen==set(lookup),"Incomplete saved pilot")
    report("PILOT",stats)
    print("PILOT old partial-credit activations",stats["old_activations"],
          "| new all-wrong activations 0")
    counts=json.loads((PREVIOUS/"training_signal.json").read_text())
    print("PRIOR TRAIN mixed groups", counts["groups"]-counts["all_wrong"]-counts["all_correct"],
          "| previously changed mixed", counts["changed_mixed"])
    return stats


def reward_function(rows, flat, log):
    lookup={r["id"]:r for r in rows}
    require(len(lookup)==1800 and all(i.startswith("train_") for i in lookup),"Training only")
    def mixed_exact(prompts,completions,answer,qid,**kw):
        texts=C._texts(completions)
        require(len(texts)==len(qid)==len(answer)==len(prompts) and len(qid)%G==0, "Incomplete groups")
        scores=[]
        stats=Counter()
        for j in range(0,len(qid),G):
            sl=slice(j,j+G)
            require(len(set(qid[sl]))==1,"Group is not aligned by question")
            row=lookup[qid[j]]
            require(all(int(y)==row["answer"] for y in answer[sl]),"Training label mismatch")
            target=row["template"]==HARD
            part,counts=group([C.parse_final(t) for t in texts[sl]],row["answer"],target,flat)
            scores.extend(part)
            if target:
                stats.update(counts)
        if stats:
            with log.open("a") as stream:
                stream.write(json.dumps(dict(step=getattr(kw.get("trainer_state"),"global_step",None),
                                             counts=stats))+"\n")
        return scores
    return mixed_exact


def fit(out,flat):
    import train_grpo as T
    require(HERE==out/"code" and os.environ.get("SLURM_JOB_ID"), "Use sbatch from the project root")
    args=json.loads((out/"recipe.json").read_text())["flags"]
    require(args==flags(), "Training flags differ from the frozen recipe")
    fn=reward_function(R.data("train"),flat,out/"groups.jsonl")
    make=T.make_config
    def checked_config(**kw):
        cfg=make(**kw)
        require(getattr(cfg,"scale_rewards",None) in ("none",False) and cfg.num_generations==G,
                "Installed trainer must support scale_rewards=none with eight samples")
        return cfg
    T.make_config=checked_config
    def build(name,*a,**kw):
        require(name=="binary", "Unexpected base reward")
        return [fn]
    T.build_reward_funcs=build
    sys.argv=["train_grpo.py",*args,"--out",str(out/"training")]
    T.main()
    counts=Counter()
    for line in (out/"groups.jsonl").read_text().splitlines():
        counts.update(json.loads(line)["counts"])
    report("TRAIN",counts)
    C.save_json(counts,out/"training_signal.json")
    path=out/"training/run_config.json"
    info=json.loads(path.read_text())
    info["effective_reward"]="mixed exact, "+("flat" if flat else "decimal weighted")
    C.save_json(info,path)


def flags():
    args=R.settings()
    args[args.index("--reward")+1]="binary"
    args[args.index("--scale_rewards")+1]="none"
    require(args[args.index("--train_csv")+1]=="data/train.csv" and
            args[args.index("--prompt")+1]=="split3" and "--init_adapter" not in args and
            "--base" not in args,"Unexpected training settings")
    return args


def run(rows,stats,flat):
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"Need a bf16 GPU")
    ref=R.locate()
    require(C.count_adapter_params(str(ref))==R.PARAMS,"Expected the s42 reference")
    out=ROOT/"runs"/("mixed_"+("flat_" if flat else "weighted_")+os.environ["SLURM_JOB_ID"])
    out.mkdir(exist_ok=False,parents=True)
    code=out/"code"
    R.prepare(code,rows)
    shutil.copyfile(__file__,code/"dlp2_mixed.py")
    hashes={p.name:R.digest(p) for p in code.glob("*.py")}
    info=dict(flags=flags(),flat=flat,group=G,pilot=dict(stats),sources=hashes,seed=42,
              gpu=torch.cuda.get_device_name(0),train_sha256=R.digest("data/train.csv"),
              control_sha256=R.digest(ref/"adapter_model.safetensors"),commands=[])
    def execute(cmd):
        cmd=list(map(str,cmd))
        info["commands"].append(cmd)
        C.save_json(info,out/"recipe.json")
        print("RUN", shlex.join(cmd))
        subprocess.run(cmd,cwd=ROOT,check=True)
    execute([sys.executable,"-u",code/"dlp2_mixed.py","_fit",out,str(int(flat))])
    trial=out/"training/checkpoint-350"
    require(C.count_adapter_params(str(trial))==R.PARAMS<=C.PARAM_CAP,"Wrong adapter size")
    require(all(R.digest(code/k)==v for k,v in hashes.items()) and
            R.digest("data/train.csv")==info["train_sha256"] and
            R.digest(ref/"adapter_model.safetensors")==info["control_sha256"], "Files changed during run")
    info["candidate_sha256"]=R.digest(trial/"adapter_model.safetensors")
    results={}
    for split in ("validation","train"):
        results[split]=R.evaluate(out,code,execute,split,ref,trial)
        C.save_json(results,out/"results.json")
    v=results["validation"]
    if len(v["s42"]["wrong"])!=1 or v["s42"]["format_or_truncation"]:
        print("REVIEW Control did not reproduce 299/300 cleanly.")
    elif v["candidate"]["wrong"] or v["candidate"]["format_or_truncation"]:
        print("KEEP existing finalists. No clean validation win.")
    else:
        print("REVIEW 300/300. Replicate before changing finalists.")
    print("DONE",out,"| no test inference or submission")


def main():
    if WORKER:
        require(os.getenv("SLURM_JOB_ID"),"Use sbatch")
        fit(Path(sys.argv[2]).resolve(),bool(int(sys.argv[3])))
        return
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="CPU replay only (default)")
    mode.add_argument("--train",action="store_true",help="Run 350 steps only under Slurm")
    ap.add_argument("--flat",action="store_true",help="Exact-match control without group weighting")
    args=ap.parse_args()
    if args.train and not os.environ.get("SLURM_JOB_ID"):
        ap.error("Submit with sbatch dlp2_mixed.py --train")
    rows=R.data("train")
    stats=replay(rows,args.flat)
    if not args.train:
        print("CHECK replay only. No GPU or validation/test data used. No files written by the replay.")
        return
    if not args.flat and not stats["boosted"]:
        print("STOP The saved pilot contains no eligible mixed groups. No training.")
        return
    os.environ.update(HF_HOME=str(Path(os.environ["SCRATCH"])/"hf_cache"),
                      HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",SOFT="96")
    run(rows,stats,args.flat)


if __name__=="__main__":
    os.chdir(ROOT)
    sys.stdout.reconfigure(line_buffering=True)
    main()
