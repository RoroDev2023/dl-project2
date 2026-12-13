"""GRPO + LoRA training (TRL GRPOTrainer).

Prompts are pre-rendered with the SAME template + chat format as evaluate.py,
so training rollouts and the final greedy inference see byte-identical prompts.

Typical rounds
  # round 1: base model, filtered questions
  python train_grpo.py --train_csv data/train_r1.csv --lora mlp_r2_qv_r1 --out runs/r1
  # round 2: continue from round-1 adapter on re-filtered questions
  python train_grpo.py --train_csv data/train_r2.csv --init_adapter runs/r1/final --out runs/r2

Starter-like baseline for the report
  python train_grpo.py --train_csv data/train.csv --prompt starter --lora qv_r8 --reward starter \
      --G 4 --max_completion_length 64 --beta 0.04 --out runs/baseline

Outputs in --out: checkpoint-*/ (adapters), final/ (adapter), train_log.csv,
run_config.json (all args, trainable params, GPU, wall time, library versions).
"""
import argparse
import csv
import dataclasses
import json
import time
from pathlib import Path

import torch

from common import (BASE_MODEL, LORA_PRESETS, MAX_NEW_TOKENS, PARAM_CAP, build_lora_config,
                    build_reward_funcs, count_trainable, load_split, save_json)
from gen import load_tokenizer
from prompts import PROMPTS, render

DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2}


def parse_args():
    ap = argparse.ArgumentParser()
    # data / prompt
    ap.add_argument("--train_csv", default="train", help="'train' or a filtered CSV from make_filtered.py")
    ap.add_argument("--prompt", default="fewshot", choices=PROMPTS)
    ap.add_argument("--order", default="random", choices=["random", "easy_first", "hard_first"],
                    help="curriculum: easy_first sorts by difficulty (or pass rate if present)")
    # LoRA
    ap.add_argument("--lora", default="mlp_r2_qv_r1", choices=list(LORA_PRESETS))
    ap.add_argument("--alpha_mult", type=float, default=2.0, help="lora_alpha = alpha_mult * r")
    ap.add_argument("--init_adapter", default=None, help="continue training from this adapter dir")
    # GRPO
    ap.add_argument("--reward", default="shaped", choices=["starter", "binary", "shaped"])
    ap.add_argument("--G", type=int, default=8, help="group size (completions per question)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coef vs. base model (0 = off)")
    ap.add_argument("--loss_type", default="dapo", help="grpo | bnpo | dr_grpo | dapo ... (TRL)")
    ap.add_argument("--scale_rewards", default="group", help="group | batch | none")
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--epsilon_high", type=float, default=None, help="DAPO clip-higher, e.g. 0.28")
    ap.add_argument("--max_completion_length", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--soft_len", type=int, default=96, help="'shaped' reward: length penalty starts here")
    ap.add_argument("--mask_truncated", action="store_true", help="drop truncated completions from the loss")
    ap.add_argument("--neg_lam", type=float, default=0.0,
                    help="all-wrong groups: extra advantage -neg_lam*conf on each wrong completion "
                         "(neg_group_grpo.py; 0 = plain GRPO)")
    # optimisation
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--scheduler", default="constant_with_warmup")
    ap.add_argument("--warmup_steps", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--decay_steps", type=int, default=0,
                    help="warmup -> constant -> linear decay to 0 over the last N steps (0 = use --scheduler). "
                         "With --warmup_steps 10 it matches the A run exactly until max_steps - N")
    ap.add_argument("--resume_from", default=None,
                    help="resume a Trainer checkpoint (adapter + optimizer + scheduler + step), "
                         "e.g. runs/sweep_A_attn7/checkpoint-300; build flags must match that run")
    ap.add_argument("--prompts_per_step", type=int, default=16, help="questions per optimizer step")
    ap.add_argument("--micro_bs", type=int, default=32, help="completions per forward pass (lower if OOM)")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--use_vllm", action="store_true", help="vLLM colocate generation (A100: much faster)")
    ap.add_argument("--vllm_mem", type=float, default=0.3)
    # misc
    ap.add_argument("--save_steps", type=int, default=25)
    ap.add_argument("--logging_steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--base", default=BASE_MODEL, help=argparse.SUPPRESS)  # testing only
    return ap.parse_args()


def make_config(**kw):
    """Build GRPOConfig, dropping keys this TRL version doesn't know (prints them)."""
    from trl import GRPOConfig
    known = {f.name for f in dataclasses.fields(GRPOConfig)}
    dropped = {k: v for k, v in kw.items() if k not in known}
    if dropped:
        print("[make_config] not supported by this TRL version, ignored:", dropped)
    return GRPOConfig(**{k: v for k, v in kw.items() if k in known})


class LogToFile:
    """Append every log dict to log.jsonl as training goes (survives crashes / Colab timeouts)."""
    def __new__(cls, path):
        from transformers import TrainerCallback

        class _CB(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                if logs:
                    with open(path, "a") as f:
                        f.write(json.dumps({"step": state.global_step, **logs}) + "\n")
        return _CB()


def main():
    a = parse_args()
    from datasets import Dataset
    from peft import PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    from trl import GRPOTrainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)

    # ---- model + LoRA
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16 if bf16 else torch.float32)
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, build_lora_config(a.lora, a.alpha_mult))
    n_train = count_trainable(model)
    print(f"\ntrainable parameters: {n_train:,}  (cap {PARAM_CAP:,})")
    assert n_train <= PARAM_CAP, "over the 1M trainable parameter cap!"

    # ---- data: pre-rendered prompt strings (identical to evaluate.py)
    tok = load_tokenizer(a.base)
    tok.padding_side = "left"
    rows = load_split(a.train_csv)
    recs = [{"prompt": render(tok, r["expression"], a.prompt), "answer": int(r["answer"]),
             "difficulty": r["difficulty"], "qid": r["id"],
             "passrate": float(r.get("passrate") or -1)} for r in rows]
    shuffle = a.order == "random"
    if a.order != "random":
        key = (lambda r: (-r["passrate"], DIFF_ORDER[r["difficulty"]])) if recs[0]["passrate"] >= 0 \
            else (lambda r: DIFF_ORDER[r["difficulty"]])
        recs.sort(key=key, reverse=(a.order == "hard_first"))
    ds = Dataset.from_list(recs)
    print(f"training questions: {len(ds)}  order={a.order}")

    # ---- config
    grad_accum = max(1, a.prompts_per_step * a.G // a.micro_bs)
    if a.decay_steps > 0:
        from neg_group_grpo import wsd_schedule_args
        sched = wsd_schedule_args(a.max_steps, warmup_steps=a.warmup_steps, decay_steps=a.decay_steps)
    else:
        sched = dict(lr_scheduler_type=a.scheduler, warmup_steps=a.warmup_steps, max_steps=a.max_steps)
    cfg = make_config(
        output_dir=str(out), seed=a.seed, report_to="none",
        learning_rate=a.lr, **sched, per_device_train_batch_size=a.micro_bs,
        gradient_accumulation_steps=grad_accum, max_grad_norm=1.0, weight_decay=0.0,
        num_generations=a.G, max_completion_length=a.max_completion_length,
        temperature=a.temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
        beta=a.beta, loss_type=a.loss_type, scale_rewards=a.scale_rewards,
        epsilon=a.epsilon, epsilon_high=a.epsilon_high,
        mask_truncated_completions=a.mask_truncated,
        shuffle_dataset=shuffle, disable_dropout=True,
        bf16=bf16, fp16=(torch.cuda.is_available() and not bf16),
        gradient_checkpointing=a.gradient_checkpointing,
        use_vllm=a.use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
        logging_steps=a.logging_steps, save_steps=a.save_steps, save_strategy="steps",
        log_completions=True, num_completions_to_print=2,
    )

    trainer_cls, extra = GRPOTrainer, {}
    if a.neg_lam > 0:
        from neg_group_grpo import NegGroupGRPOTrainer
        trainer_cls, extra = NegGroupGRPOTrainer, {"neg_lam": a.neg_lam, "correct_threshold": 0.5}
    trainer = trainer_cls(model=model, reward_funcs=build_reward_funcs(a.reward, a.soft_len), args=cfg,
                          train_dataset=ds, processing_class=tok,
                          callbacks=[LogToFile(out / "log.jsonl")], **extra)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"GPU: {gpu} | G={a.G} prompts/step={a.prompts_per_step} micro_bs={a.micro_bs} "
          f"grad_accum={grad_accum} lr={a.lr} beta={a.beta} reward={a.reward} "
          f"decay_steps={a.decay_steps} neg_lam={a.neg_lam} resume_from={a.resume_from}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=a.resume_from)
    wall = time.time() - t0

    trainer.save_model(str(out / "final"))
    hist = [h for h in trainer.state.log_history if "loss" in h or "reward" in h]
    if hist:
        cols = sorted({k for h in hist for k in h})
        with open(out / "train_log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(hist)
    import peft
    import transformers
    import trl
    save_json({"args": vars(a), "trainable_params": n_train, "gpu": gpu,
               "train_minutes": round(wall / 60, 1), "train_questions": len(ds),
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "peft": peft.__version__, "trl": trl.__version__}},
              out / "run_config.json")
    print(f"\ndone in {wall/60:.1f} min -> {out/'final'}  (trainable params {n_train:,})")


if __name__ == "__main__":
    main()
