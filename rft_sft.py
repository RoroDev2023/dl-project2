"""OPTIONAL warm start: rejection-sampling fine-tuning (RFT / STaR-style).

Fine-tunes the LoRA on the model's OWN sampled traces whose FINAL answer matched
the train label (from passrate.py -> correct.jsonl). Uses only provided train
questions + answers; no external data, no programmatic traces.
>>> Confirm with the TAs that this counts as the allowed "SFT warm start". <<<
GRPO must still be run after it, and the report must show SFT-only results too.

  python rft_sft.py --samples runs/passrate_fewshot_base/correct.jsonl --out runs/rft
  python evaluate.py --split validation --adapter runs/rft/final          # SFT-only result
  python train_grpo.py --init_adapter runs/rft/final --train_csv data/train_r1.csv --out runs/rft_grpo
"""
import argparse
import json
from pathlib import Path

import torch

from common import BASE_MODEL, LORA_PRESETS, PARAM_CAP, build_lora_config, count_trainable, save_json
from gen import load_tokenizer
from prompts import PROMPTS, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="correct.jsonl from passrate.py")
    ap.add_argument("--prompt", default="fewshot", choices=PROMPTS, help="must match passrate/eval prompt")
    ap.add_argument("--lora", default="mlp_r2_qv_r1", choices=list(LORA_PRESETS))
    ap.add_argument("--alpha_mult", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/rft")
    ap.add_argument("--base", default=BASE_MODEL, help=argparse.SUPPRESS)
    a = ap.parse_args()

    from datasets import Dataset
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    tok = load_tokenizer(a.base)
    tok.padding_side = "right"
    recs = [json.loads(l) for l in open(a.samples)]
    ds = Dataset.from_list([{"prompt": render(tok, r["expression"], a.prompt),
                             "completion": r["completion"].strip()} for r in recs])
    print(f"RFT examples: {len(ds)}")

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16 if bf16 else torch.float32)
    model = get_peft_model(model, build_lora_config(a.lora, a.alpha_mult))
    n = count_trainable(model)
    print(f"trainable parameters: {n:,}")
    assert n <= PARAM_CAP

    cfg = SFTConfig(output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs,
                    per_device_train_batch_size=a.bs, lr_scheduler_type="cosine", warmup_steps=10,
                    completion_only_loss=True, max_length=1024, logging_steps=5, save_strategy="no",
                    bf16=bf16, fp16=(torch.cuda.is_available() and not bf16), seed=a.seed, report_to="none")
    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    tr.train()
    tr.save_model(str(Path(a.out) / "final"))
    save_json({"args": vars(a), "trainable_params": n, "examples": len(ds),
               "log": tr.state.log_history}, Path(a.out) / "run_config.json")
    print(f"saved -> {a.out}/final")


if __name__ == "__main__":
    main()
