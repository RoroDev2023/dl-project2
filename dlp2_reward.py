#!/usr/bin/env python3
#SBATCH --job-name=dlp2-reward
#SBATCH --account=torch_pr_1374_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=dlp2-reward-%j.log
"""Controlled split3 reward experiment. Launch from the dl-project2 root.

  python dlp2_reward.py --check        # CPU checks on the training split
  sbatch dlp2_reward.py                # label-only pilot, then GRPO if informative
  sbatch dlp2_reward.py --probe-only   # pilot only, no optimizer
  sbatch dlp2_reward.py --mode linked  # optional train-label cross-check of partial products
  sbatch dlp2_reward.py --mode steps   # optional training-time arithmetic verification

Only break ties in all-wrong, previously uniform groups of eight. If any
sample succeeds, use the baseline rewards for the entire group. The score
before length penalties is 0.1 + at most 0.2 for a formatted wrong answer.
Default labels mode only uses supplied final answers to score numbers. Reserve
the two other modes for cases where course staff permit intermediate rewards.
All modes leave split3, greedy inference, the parser and the data unchanged.
The job trains from the base model, never from the high-confidence finalist.
No test split, no submission, no rewriting of project files.

The following reward definitions apply only to previously tied, all-wrong
multiply-subtract groups, and require a single well-formed FINAL line.
  p = 1/2 * (leading-digit fraction + distance band)
  leading-digit fraction = matching prefix / (answer width - 1) for equal
      widths, or zero for a width mismatch. A one-digit miss has no prefix.
  distance band = fraction of thresholds 1, 10, 100, 1000 covering |error|.
  labels: add 0.20*p. No intermediate equation checks.
  linked: add 0.10*p + 0.10*fraction of applicable training facts matched.
      Fall back to labels if neither partial product can be checked.
  steps: add 0.10*p + 0.10*fraction of the three consecutive verified
      product/product/sum steps before the first error. Training only.
The last two modes require a connected split3 trace for process credit.
The scoring scale is a design choice. GRPO normalizes rewards within groups.
PILOT and TRAIN log how many previously uniform groups now have a preference.
Training is skipped when the pilot activates zero groups.

For reporting, cite use of OpenAI ChatGPT (Codex) for reward design,
implementation and offline tests. Report GPU metrics from the actual run.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(os.environ.get("SLURM_SUBMIT_DIR", os.getcwd())).resolve()
HERE = Path(__file__).resolve().parent
INTERNAL = len(sys.argv)>1 and sys.argv[1] in ("_probe","_fit")
sys.path.insert(0, str(HERE if INTERNAL else ROOT))
import common as C
import prompts as P

HARD = "N * N - N"
MODES = ("labels", "linked", "steps")
PRESET = "mlp_r2_qv_r2"
PARAMS = 964608
REF = Path("runs/t4_mlpqv2_s42")
G = 8
STRICT = re.compile(r"(?:^|\n)[ \t]*FINAL:[ \t]*(0|[1-9][0-9]{0,5})[ \t]*\Z")
MULT = re.compile(r"([0-9]{2}) \* ([0-9])")
EXPR = re.compile(r"([0-9]{2}) \* ([0-9]{2}) - ([0-9]{2})")
NUM = r"(0|[1-9][0-9]{0,5})"
SOURCES = ("common.py","gen.py","prompts.py","train_grpo.py","evaluate.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data(split):
    size = {"train":1800, "validation":300}[split]
    rows = C.load_split(str(ROOT/"data"/(split+".csv")))
    require(len(rows)==len({r["id"] for r in rows})==size, "Unexpected split size or duplicate IDs")
    require(all(r["id"].startswith(split+"_") and type(r["answer"]) is int for r in rows),
            "Missing labels or wrong split")
    return rows


def outcome(guess, gold):
    """[0,1] for unequal nonnegative integers. Only the provided answer is used."""
    if guess == gold:
        return 1.0
    a,b = str(guess), str(gold)
    prefix = 0
    if len(a)==len(b):
        for x,y in zip(a,b):
            if x != y:
                break
            prefix += 1
    # At most n-1 leading digits can match a wrong n-digit answer.
    p = prefix / max(1,len(b)-1)
    gap = abs(guess-gold)
    band = sum(gap <= limit for limit in (1,10,100,1000)) / 4
    return 0.5*(p+band)


def chain(text, operands, guess):
    """Strict structural check. No eval, no credit for unrelated or repeated equations."""
    a,b,c = operands
    ten, one = b[0]+"0", b[1]
    lines = [re.sub(r"[ \t]+","",line.strip()) for line in text.strip().splitlines() if line.strip()]
    if len(lines)!=6 or lines[0]!=f"{a}*{b}={a}*{ten}+{a}*{one}":
        return None
    def rhs(line,left):
        m = re.fullmatch(re.escape(left+"=")+NUM,line)
        return None if m is None else m[1]
    high = rhs(lines[1],a+"*"+ten)
    low = rhs(lines[2],a+"*"+one)
    if high is None or low is None:
        return None
    total = rhs(lines[3],high+"+"+low)
    if total is None or rhs(lines[4],total+"-"+c)!=str(guess) or lines[5]!=f"FINAL:{guess}":
        return None
    return high,low,total


class Partial:
    def __init__(self, rows, mode):
        require(mode in MODES, "Unknown reward")
        self.mode = mode
        self.by_id = {}
        self.facts = {}
        for row in rows:
            key = row["id"]
            require(key.startswith("train_") and key not in self.by_id, "Only unique training rows allowed")
            self.by_id[key] = row
            m = MULT.fullmatch(row["expression"])
            if m:
                self.facts[m.groups()] = str(row["answer"])
        self.hard = {}
        for key,r in self.by_id.items():
            if r["template"] != HARD:
                continue
            a,b,c = EXPR.fullmatch(r["expression"]).groups()
            self.hard[key] = ((a,b,c),self.facts.get((a,b[0])),self.facts.get((a,b[1])))

    def bonus(self, qid, text, answer):
        # No intermediate result is computed in the default path.
        r = self.by_id[qid]
        gold = r["answer"]
        require(int(answer)==gold, "Reward label mismatch")
        if qid not in self.hard or text.count("FINAL:")!=1:
            return 0.0
        m = STRICT.search(text.rstrip())
        if not m:
            return 0.0
        guess = int(m[1])
        if guess==gold or C.parse_final(text)!=guess:
            return 0.0
        p = outcome(guess,gold)
        if self.mode=="labels":
            return 0.20*p
        operands,hi_label,lo_label = self.hard[qid]
        if self.mode=="linked" and hi_label is None and lo_label is None:
            return 0.20*p
        parsed = chain(text,operands,guess)
        progress = 0.0
        if parsed:
            h,l,total = parsed
            if self.mode=="linked":
                # Compare text only to existing training labels. A tens product
                # must end in zero and its preceding digits must match a label.
                hits = []
                if hi_label is not None:
                    hits.append(h.endswith("0") and h[:-1]==hi_label)
                if lo_label is not None:
                    hits.append(l==lo_label)
                progress = sum(hits)/len(hits)
            else:
                # Training only. Verify in dependency order, stopping at the
                # first error. The final subtraction is scored by the gold label.
                a,b,_ = operands
                checks = (int(h)==int(a)*int(b[0]+"0"), int(l)==int(a)*int(b[1]),
                          int(total)==int(h)+int(l))
                for i,ok in enumerate(checks,1):
                    if not ok:
                        break
                    progress = i/3
        return 0.10*p + 0.10*progress


def signal(before, after, correct):
    """Compare centered reward vectors on the SAME set of G rollouts.

    Pure shifts and positive rescalings carry no new relative preference under
    group scaling. Compare unit directions, ignoring TRL's small stabilizer.
    """
    def direction(x):
        mean = statistics.fmean(x)
        z = [t-mean for t in x]
        norm = math.sqrt(sum(t*t for t in z))
        return [0.0]*len(z) if norm < 1e-7 else [t/norm for t in z]
    a,b = direction(before),direction(after)
    old,new = any(a),any(b)
    changed = max(abs(u-v) for u,v in zip(a,b)) > 1e-5
    return Counter(groups=1, all_wrong=int(not any(correct)), all_correct=int(all(correct)),
                   old_active=int(old), new_active=int(new), activated=int(new and not old),
                   lost=int(old and not new), changed=int(changed and new),
                   changed_all_wrong=int(changed and new and not any(correct)),
                   changed_mixed=int(changed and new and any(correct) and not all(correct)))


def break_ties(ids, old, raw, correct, reward):
    """Protect every group for which the existing reward already gives a preference.

    TRL standardizes rewards within each group. A small raw bonus can therefore
    have a full-sized effect, so never perturb the signal in a successful group.
    Use qids only to align training rows. Never add them to the model's input.
    """
    require(len(ids)==len(old)==len(raw)==len(correct), "Misaligned rewards")
    extra = [0.0]*len(ids)
    counts = Counter()
    for start in range(0,len(ids),G):
        group = slice(start,start+G)
        batch = ids[group]
        if len(batch)!=G or len(set(batch))!=1:
            counts["unverified_groups"]+=1
            continue
        if batch[0] not in reward.hard:
            continue
        before = old[group]
        if not any(correct[group]) and max(before)-min(before)<1e-8:
            counts["tied_all_wrong"]+=1
            if max(raw[group])-min(raw[group]) > 1e-7:
                extra[group]=raw[group]
        after = [s+b for s,b in zip(before,extra[group])]
        counts.update(signal(before,after,correct[group]))
    return extra,counts


def scored(base, reward, prompts, completions, answer, qid, **kwargs):
    texts = C._texts(completions)
    bonus = [reward.bonus(i,t,a) for i,t,a in zip(qid,texts,answer,strict=True)]
    scores = [fn(prompts=prompts,completions=completions,answer=answer,qid=qid,**kwargs) for fn in base]
    old = [sum(parts) for parts in zip(*scores,strict=True)]
    correct = [C.parse_final(t)==int(a) for t,a in zip(texts,answer,strict=True)]
    return break_ties(qid,old,bonus,correct,reward)


def check(rows, mode):
    require((C.BASE_MODEL,C.MAX_NEW_TOKENS,C.PARAM_CAP)==("Qwen/Qwen2.5-0.5B-Instruct",128,1_000_000),
            "Unexpected model or limits")
    require("split3" in P.PROMPTS and 24*2*(3*5760+1792+1024)==PARAMS<=C.PARAM_CAP, "Wrong settings")
    reward = Partial(rows,mode)
    require(len(reward.hard)==300, "Expected 300 multiply-subtract questions")
    coverage = Counter(int(h is not None)+int(l is not None) for _,h,l in reward.hard.values())
    require(coverage==Counter({0:115,1:134,2:51}), "Different training data from original split")
    for i,x,t in P.FEWSHOT_SPLIT3:
        r=reward.by_id[i]
        require(x==r["expression"] and C.parse_final(t)==r["answer"], "Unrecognized demonstration")
    # Recorded incorrect predictions from training. No new questions are made.
    key="train_0328"
    require(reward.by_id[key]["expression"]=="42 * 73 - 50", "Expected original training IDs")
    gold=reward.by_id[key]["answer"]
    label_reward = Partial(rows,"labels")
    bad = ["FINAL: 2566","FINAL: 2916"]
    base = C.build_reward_funcs("shaped")
    prompts = [""]*G
    def trial(texts):
        return scored(base,label_reward,prompts,texts,[gold]*G,[key]*G,completion_ids=[[0]*35]*G)
    plus,stats = trial(bad*4)
    require(0 < plus[0] < plus[1] <= .20 and stats["activated"]==1, "Failed ranking check")
    require(trial([bad[0]]*G)[1]["activated"]==0, "Identical outputs must stay tied")
    require(not any(trial(bad*3+[bad[0],f"FINAL: {gold}"])[0]),"Mixed group changed")
    require(not any(trial(bad*3+[bad[0],"invalid"])[0]),"Non-tied group changed")
    for r in rows:
        y=r["answer"]
        require(reward.bonus(r["id"],f"FINAL: {y}",y)==0, "Exact rewards must stay unchanged")
    for bad_text in ("","FINAL: 2916 extra","FINAL: 2566\nFINAL: 2916","FINAL: 2,916","FINAL: -5"):
        require(reward.bonus(key,bad_text,gold)==0,"Malformed answer got partial credit")
    require(reward.bonus("train_0001","FINAL: 120",reward.by_id["train_0001"]["answer"])==0,
            "Unrelated template got a bonus")
    if mode!="labels":
        # Offline fixture using the logged wrong subtraction, never passed to GRPO.
        trace=("26 * 86 = 26 * 80 + 26 * 6\n26 * 80 = 2080\n26 * 6 = 156\n"
               "2080 + 156 = 2236\n2236 - 32 = 2104\nFINAL: 2104")
        def test_score(s):
            return reward.bonus("train_0055",s,2204)
        require(test_score(trace)>test_score(trace.replace("2080","3080")),
                "The wrong first product should earn less credit")
        require(test_score(trace)>test_score(trace.replace("2080 +","2081 +")),
                "Broken trace linkage should earn less credit")
        if mode=="steps":
            require(test_score(trace)>test_score(trace.replace("2236","2256")),
                    "The wrong sum should earn less credit")
    print(f"CHECK {mode} | 1800 exact labels protected | 300 target questions | linked labels {dict(coverage)}")
    print(f"CHECK labels, before penalties | 2566={.1+plus[0]:.3f} 2916={.1+plus[1]:.3f} {gold}=1.000")
    print("CHECK all-wrong ties can gain signal. Identical samples and groups with a correct answer are protected.")


def report(tag,counts):
    print(f"{tag} hard groups {counts.get('groups',0)} | active {counts.get('old_active',0)} -> "
          f"{counts.get('new_active',0)} | newly active {counts.get('activated',0)} | "
          f"lost {counts.get('lost',0)} | tied all-wrong {counts.get('tied_all_wrong',0)} | "
          f"changed mixed {counts.get('changed_mixed',0)} | unverified {counts.get('unverified_groups',0)}")


def probe(out,mode):
    from gen import make_generator
    rows = data("train")
    reward = Partial(rows,mode)
    demo = {i for i,_,_ in P.FEWSHOT_SPLIT3}
    pool = [r for r in rows if r["id"] in reward.hard and r["id"] not in demo]
    require(len(pool)==299,"Check split3 examples")
    gen = make_generator("hf",None,"bf16")
    prompts = [P.render(gen.tok,r["expression"],"split3") for r in pool]
    groups = gen.generate(prompts,n=G,temperature=1.0,max_new_tokens=128,batch_size=32,seed=42)
    stats=Counter()
    base=C.build_reward_funcs("shaped")
    with (out/"pilot.jsonl").open("x") as stream:
        for r,query,group in zip(pool,prompts,groups,strict=True):
            require(len(group)==G,"Incomplete sample group")
            texts = [o["text"] for o in group]
            # The project's length penalty reads only the token counts.
            lengths = [[0]*o["n_tokens"] for o in group]
            bonus,summary = scored(base,reward,[query]*G,texts,[r["answer"]]*G,
                                   [r["id"]]*G,completion_ids=lengths)
            stats.update(summary)
            stats["identical_text"] += int(len(set(texts))==1)
            stream.write(json.dumps(dict(qid=r["id"],scores=summary,bonus=bonus,
                                         parsed=[C.parse_final(t) for t in texts],
                                         tokens=[o["n_tokens"] for o in group]))+"\n")
    require(stats["groups"]==299 and not stats["unverified_groups"],"Invalid pilot grouping")
    report("PILOT",stats)
    C.save_json(stats,out/"pilot.json")


def fit(out,mode,flags):
    import train_grpo as trainer
    reward = Partial(data("train"),mode)
    require(flags[flags.index("--train_csv")+1]=="data/train.csv" and
            flags[flags.index("--prompt")+1]=="split3" and "--init_adapter" not in flags
            and "--base" not in flags,"Unexpected training configuration")
    original = trainer.build_reward_funcs
    def extended(name,*args,**options):
        require(name=="shaped","Expected the existing shaped reward")
        base=list(original(name,*args,**options))
        def partial_credit(prompts,completions,answer,qid,**kwargs):
            bonus,counts=scored(base,reward,prompts,completions,answer,qid,**kwargs)
            require(not counts["unverified_groups"],"Rollouts are not aligned in groups of eight. Stopping before this update.")
            require(not counts["changed_mixed"] and not counts["lost"],"A protected group changed")
            state = kwargs.get("trainer_state")
            if counts:
                with (out/"groups.jsonl").open("a") as f:
                    f.write(json.dumps({"step":getattr(state,"global_step",None),"counts":counts})+"\n")
            return bonus
        partial_credit.__name__="partial_"+mode
        return base+[partial_credit]
    # This hook exists only in the training subprocess.
    trainer.build_reward_funcs = extended
    sys.argv = ["train_grpo.py",*flags,"--out",str(out/"training")]
    trainer.main()
    require((out/"groups.jsonl").is_file(),"No reward telemetry was recorded")
    stats=Counter()
    for line in (out/"groups.jsonl").read_text().splitlines():
        stats.update(json.loads(line)["counts"])
    report("TRAIN",stats)
    C.save_json(stats,out/"training_signal.json")
    config_path = out/"training/run_config.json"
    info=json.loads(config_path.read_text())
    info["effective_reward"]="shaped + partial_"+mode
    C.save_json(info,config_path)


def prepare(folder,train):
    # The subprocess directory contains exact copies of the project files.
    folder.mkdir()
    for name in SOURCES:
        shutil.copyfile(ROOT/name,folder/name)
    if PRESET not in C.LORA_PRESETS:
        # The original archive predates the s42 preset on Torch.
        with (folder/"common.py").open("a") as f:
            f.write('\nLORA_PRESETS["mlp_r2_qv_r2"] = dict(r=2, targets=MLP + '
                    '["q_proj", "v_proj"], ranks={}, expect=964608)\n')
    else:
        p=C.LORA_PRESETS[PRESET]
        require(p["r"]==2 and not p.get("ranks") and set(p["targets"])==
                {"gate_proj","up_proj","down_proj","q_proj","v_proj"}, "s42 LoRA preset mismatch")
    shutil.copyfile(__file__,folder/"dlp2_reward.py")
    for f in folder.glob("*.py"):
        compile(f.read_text(),str(f),"exec")
    require(digest(folder/"prompts.py")==digest(ROOT/"prompts.py"),"Prompt code changed")
    # Check the static prefix against the previous s42 evaluation, when available.
    saved=ROOT/"runs/first_26501901/control/prompts.py"
    if saved.is_file():
        import ast
        fields={}
        for item in ast.parse(saved.read_text()).body:
            if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name):
                if item.targets[0].id in ("PREFIX","USER_TMPL"):
                    fields[item.targets[0].id]=ast.literal_eval(item.value)
        for r in train:
            x=r["expression"]
            messages=fields["PREFIX"]+[dict(role="user",content=fields["USER_TMPL"].format(expr=x.strip()))]
            require(P.build_messages(x,"split3")==messages, "split3 changed since the s42 control")
        print("CHECK split3 matches the previous control on all 1800 training queries")


def settings():
    cfg = dict(prompt="split3",lora=PRESET,G=G,temperature=1.0,seed=42,reward="shaped",
               max_completion_length=128,lr=5e-5,beta=0.0,order="random",scheduler="constant_with_warmup",
               warmup_steps=10,prompts_per_step=16,micro_bs=32,alpha_mult=2.0,loss_type="dapo",
               scale_rewards="group",epsilon=.2,logging_steps=1)
    old=REF/"run_config.json"
    if old.is_file():
        raw=json.loads(old.read_text())["args"]
        require(raw.get("train_csv") in ("train","data/train.csv",str(ROOT/"data/train.csv"))
                and raw.get("base",C.BASE_MODEL)==C.BASE_MODEL and not raw.get("init_adapter"),
                "Expected full train split and a fresh base-model run")
        require(raw.get("max_steps",0)>=350,"Incomplete s42 reference")
        for key,value in cfg.items():
            require(raw.get(key,value)==value,"Different s42 setting: "+key)
        for k in ("epsilon_high","mask_truncated","gradient_checkpointing","use_vllm","vllm_mem"):
            if raw.get(k) is not None:
                cfg[k]=raw[k]
    else:
        print("Using documented s42 settings. No s42 run_config.json was found.")
    args = ["--train_csv","data/train.csv","--max_steps","350","--save_steps","350"]
    for k,v in cfg.items():
        if isinstance(v,bool):
            if v:
                args.append("--"+k)
        else:
            args.extend(["--"+k,str(v)])
    return args


def locate():
    for path in (REF/"checkpoint-350",Path("final_adapters/mlpqv2_s42_350")):
        if all((path/k).is_file() for k in ("adapter_model.safetensors","adapter_config.json")):
            return path.resolve()
    raise FileNotFoundError("Need s42 checkpoint-350 or final_adapters/mlpqv2_s42_350 for the control")


def evaluate(out,code,execute,split,ref,trial):
    rows=data(split)
    expected={r["id"]:r for r in rows}
    scores={}
    for name,model in (("s42",ref),("candidate",trial)):
        dest=out/(split+"_"+name)
        execute([sys.executable,"-u",code/"evaluate.py","--split",f"data/{split}.csv",
                 "--adapter",model,"--prompt","split3","--backend","hf","--dtype","bf16",
                 "--batch_size","64","--out",dest,"--show_errors","3"])
        with (dest/"predictions.csv").open(newline="") as f:
            saved=list(csv.DictReader(f))
        require(len(saved)==len(rows) and {r["id"] for r in saved}==set(expected),"Prediction mismatch")
        wrong=set()
        bad=0
        direct=0
        for p in saved:
            src=expected[p["id"]]
            require(src["expression"]==p["expression"] and src["answer"]==int(p["answer"]),"Row mismatch")
            text=p["completion"]
            ok=C.parse_final(text)==src["answer"]
            require(str(ok).lower()==p["correct"].lower(),"Parser changed")
            if not ok:
                wrong.add(p["id"])
            bad+=int(p["truncated"].lower()!="false" or int(p["n_tokens"])>128
                     or text.count("FINAL:")!=1 or not STRICT.search(text.rstrip()))
            if src["template"]==HARD:
                head=text.strip().split("\n")[0].replace(" ","").replace(",","")
                direct+=int(bool(re.fullmatch(r"\d+\*\d+=\d+",head)))
        product=sum(expected[k]["template"]==HARD for k in wrong)
        scores[name]=dict(wrong=sorted(wrong),format_or_truncation=bad,product_wrong=product,direct=direct)
        print(f"RESULT {split} {name} {len(rows)-len(wrong)}/{len(rows)} | "
              f"multiply-subtract errors {product} | direct products {direct} | bad format {bad}")
    a,b=[set(v["wrong"]) for v in scores.values()]
    scores["fixed"]=sorted(a-b)
    scores["introduced"]=sorted(b-a)
    print(f"PAIRED {split} fixed {scores['fixed']} | new {scores['introduced']}")
    return scores


def main():
    if INTERNAL:
        phase,folder,mode,*args=sys.argv[1:]
        out=Path(folder).resolve()
        require(HERE==out/"code" and os.getenv("SLURM_JOB_ID") and mode in MODES,"Use sbatch")
        if phase=="_probe":
            probe(out,mode)
        else:
            fit(out,mode,args)
        return
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",choices=MODES,default="labels")
    cli.add_argument("--check",action="store_true",help="No GPU, no validation, no model")
    cli.add_argument("--probe-only",action="store_true",help="Stop after the frozen training pilot")
    args=cli.parse_args()
    train=data("train")
    check(train,args.mode)
    flags=settings()
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            prepare(Path(tmp)/"code",train)
        try:
            print("CHECK control",locate())
        except FileNotFoundError as e:
            print("CHECK full run needs a control:",e)
        print("CHECK completed offline. No model loaded. No validation or test split opened.")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        cli.error("Use --check on the login node and sbatch for GPU work.")
    os.environ.update(HF_HOME=str(Path(os.environ["SCRATCH"])/"hf_cache"),
                      HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",SOFT="96")
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Expected bf16 GPU")
    ref=None if args.probe_only else locate()
    if ref:
        require(C.count_adapter_params(str(ref))==PARAMS,"Control parameter count mismatch")
    out=ROOT/"runs"/("reward_"+args.mode+"_"+os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True,exist_ok=False)
    code=out/"code"
    prepare(code,train)
    hashes={p.name:digest(p) for p in code.glob("*.py")}
    meta=dict(mode=args.mode,seed=42,group=G,train_sha256=digest("data/train.csv"),sources=hashes,
              gpu=torch.cuda.get_device_name(0),control=str(ref) if ref else None,commands=[])
    if ref:
        meta["control_sha256"]=digest(ref/"adapter_model.safetensors")
    def execute(cmd):
        cmd=list(map(str,cmd))
        meta["commands"].append(cmd)
        C.save_json(meta,out/"recipe.json")
        print("RUN",shlex.join(cmd))
        subprocess.run(cmd,cwd=ROOT,check=True)
    runner=[sys.executable,"-u",code/"dlp2_reward.py"]
    execute(runner+["_probe",out,args.mode])
    pilot=json.loads((out/"pilot.json").read_text())
    require(not pilot["lost"] and not pilot["changed_mixed"],"A protected pilot group changed")
    if args.probe_only or not pilot["activated"]:
        reason="requested pilot only" if args.probe_only else "no previously tied groups activated"
        print(f"STOP {reason}. No training. {out}")
        return
    require(digest("data/train.csv")==meta["train_sha256"],"Data changed during pilot")
    print("FIT Fresh GRPO from base, shaped + partial_"+args.mode+" | 350 steps | split3")
    execute(runner+["_fit",out,args.mode,*flags])
    trial=out/"training/checkpoint-350"
    require(C.count_adapter_params(str(trial))==PARAMS<=C.PARAM_CAP,"Candidate size mismatch")
    require(digest("data/train.csv")==meta["train_sha256"] and
            all(digest(code/name)==h for name,h in hashes.items()),"Data or source changed")
    require(digest(ref/"adapter_model.safetensors")==meta["control_sha256"],"Reference changed")
    meta["candidate_sha256"]=digest(trial/"adapter_model.safetensors")
    results={}
    for split in ("validation","train"):
        results[split]=evaluate(out,code,execute,split,ref,trial)
        C.save_json(results,out/"results.json")
    v=results["validation"]
    if len(v["s42"]["wrong"])!=1 or v["s42"]["format_or_truncation"]:
        print("DECISION Control did not reproduce 299/300 cleanly. Inspect paired outputs.")
    elif v["candidate"]["wrong"] or v["candidate"]["format_or_truncation"]:
        print("DECISION Keep existing finalists. No clean validation win.")
    else:
        print("DECISION 300/300 vs 299/300. Replicate before any selection change.")
    print("DONE",out,"| no test inference or submission")


if __name__=="__main__":
    os.chdir(ROOT)
    sys.stdout.reconfigure(line_buffering=True)
    main()
