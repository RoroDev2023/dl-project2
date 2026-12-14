# DL Project 2 — GRPO + LoRA on Qwen2.5-0.5B-Instruct (arithmetic)

Teach `Qwen/Qwen2.5-0.5B-Instruct` integer arithmetic with GRPO (RLVR) through a LoRA adapter
of **≤ 1M trainable parameters**. Single greedy completion, ≤128 new tokens, answer on a
`FINAL: <int>` line.

## Final Kaggle submissions (reproduce these)

| Kaggle file (selected) | Adapter | LoRA preset, trainable params | Val (300) | Public (180) |
|---|---|---|---|---|
| `submission.csv` = **A-400** | `final_adapters/A_attn7_400` | `attn_r7` (q,k,v,o r=7), 946,176 | 298 | 178 (0.98888) |
| `sub_mlpqv2_s42_350.csv` | `final_adapters/mlpqv2_s42_350` | `mlp_r2_qv_r2`, 964,608 | 299 | 177 (0.98333) |

The exact files we uploaded are in `submissions/`. Regenerate them with the exact inference script
(single greedy completion, max 128 new tokens, fixed `split3` prompt):

```bash
python evaluate.py --split test --prompt split3 --adapter final_adapters/A_attn7_400    --dtype bf16 --out runs/repro_A400
python evaluate.py --split test --prompt split3 --adapter final_adapters/mlpqv2_s42_350 --dtype bf16 --out runs/repro_s42_350
# runs/repro_*/submission.csv == submissions/*.csv ; same commands with --split validation give 298/300 and 299/300
```

- **Hardware.** bf16 on an Ampere-or-newer GPU (A100, L40S). On A100 we checked that batch size 1 vs 64 and
  fp32 change **0 of 600** test answers for A-400 (`audit_preds.py`). On GPUs without native bf16 (T4, V100)
  `--dtype auto` uses fp32; expect up to ~2/300 validation answers to differ.
- **Training** (one A100, ~36 min each). GRPO sampling is not bit-reproducible across GPUs, so a retrain lands
  within about +/-2 validation questions; the committed adapters are the exact submitted models.

```bash
python train_grpo.py --train_csv train --prompt split3 --lora attn_r7 --G 8 --temperature 1.0 --seed 42 \
  --reward shaped --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 50 --out runs/sweep_A_attn7      # -> checkpoint-400
python train_grpo.py --train_csv train --prompt split3 --lora mlp_r2_qv_r2 --G 8 --temperature 1.0 --seed 42 \
  --reward shaped --max_completion_length 128 --lr 5e-5 --max_steps 400 --save_steps 50 --out runs/t4_mlpqv2_s42      # -> checkpoint-350
```

## Plan in one paragraph
The public LB is 180 questions, and the top teams are 0–2 questions apart, so we target ≥99% on
**validation**, not the public score. At that accuracy most GRPO groups are all-correct, so
reward std = 0 and the gradient is zero. So: (1) make the frozen model strong with a fixed
step-by-step prompt, (2) measure each train question's pass rate under training sampling and keep
only the "live" ones (0 < pass rate < 1), (3) GRPO on those, re-filter, repeat, (4) pick the
checkpoint by val accuracy.

## Files
| file | what |
|---|---|
| `common.py` | data loading, **answer parser**, reward functions, scoring, LoRA presets (+ exact param counts) |
| `prompts.py` | fixed prompt variants: `starter`, `rules`, `lite`, `fewshot` (exemplars from train only) |
| `gen.py` | generation backends: `hf` (portable, used for final numbers) and `vllm` (fast) |
| `evaluate.py` | **exact inference script**: val/train accuracy (overall, per difficulty, per template) or Kaggle `submission.csv` |
| `passrate.py` | sample G completions per train question → pass rates + correct samples |
| `make_filtered.py` | build GRPO training CSV from pass rates (keep live questions) |
| `train_grpo.py` | GRPO + LoRA training (TRL `GRPOTrainer`), logs, checkpoints, run config |
| `rft_sft.py` | optional warm start: SFT on the model's own correct samples (ask TA first) |
| `plot_training.py` | reward / zero-std fraction / length / KL curves, overlay runs for ablations |
| `selfcheck.py` | offline checks: exemplars correct, no id/difficulty leakage, parser+rewards, LoRA counts |
| `scripts/` | `prompt_search.sh`, `eval_checkpoints.sh` |
| `run_colab.ipynb` | driver notebook (run it, keep the outputs for grading) |

## LoRA presets (all verified with `selfcheck.py`)
| preset | adapted matrices | trainable params |
|---|---|---|
| `qv_r8` (starter baseline) | q, v @ r=8 | 540,672 |
| `attn_r7` | q, k, v, o @ r=7 | 946,176 |
| `mlp_r2` | gate, up, down @ r=2 | 829,440 |
| `mlp_r2_qv_r1` (default) | MLP @ r=2 + q, v @ r=1 | 897,024 |
| `attn_r3_mlp_r1` | attn @ r=3 + MLP @ r=1 | 820,224 |
| `all_r1` | all 7 @ r=1 | 549,888 |

## Commands, by phase
```bash
pip install -r requirements.txt
python selfcheck.py

# Phase 1 - baselines + prompt search (frozen model)
bash scripts/prompt_search.sh                       # BACKEND=vllm for speed
python train_grpo.py --train_csv train --prompt starter --lora qv_r8 --reward starter \
    --G 4 --max_completion_length 64 --beta 0.04 --out runs/baseline   # starter-like GRPO baseline
python evaluate.py --split validation --prompt starter --adapter runs/baseline/final

# Phase 2 - which questions still give GRPO signal?
python passrate.py --prompt fewshot --n 16 --temperature 1.0 --backend vllm --out runs/pr0
python make_filtered.py --passrate runs/pr0/passrate.csv --out data/train_r1.csv

# Phase 3 - GRPO rounds (short test first: --max_steps 5)
python train_grpo.py --train_csv data/train_r1.csv --prompt fewshot --lora mlp_r2_qv_r1 --out runs/r1
bash scripts/eval_checkpoints.sh runs/r1 fewshot
python passrate.py --prompt fewshot --adapter runs/r1/checkpoint-XXX --out runs/pr1
python make_filtered.py --passrate runs/pr1/passrate.csv --out data/train_r2.csv
python train_grpo.py --train_csv data/train_r2.csv --init_adapter runs/r1/checkpoint-XXX --out runs/r2

# Phase 4 - final: see "Final Kaggle submissions" at the top (split3 prompt, bf16, same script for val and test)
python plot_training.py --runs runs/r1 runs/r2 --labels round1 round2 --out figs/training.png
```

## Ablations (one change at a time)
- **Data filtering vs none** (`train.csv` vs `train_r1.csv`): the main story, shows why zero-std groups matter
- reward: `starter` vs `binary` vs `shaped`
- LoRA placement: `qv_r8` vs `attn_r7` vs `mlp_r2_qv_r1`
- KL: `--beta 0` vs `--beta 0.04`; group size `--G 4/8/16`; curriculum `--order easy_first`

## Gotchas we handle
- **Repetition penalty.** Qwen2.5-0.5B-Instruct's `generation_config.json` sets
  `repetition_penalty=1.1` (plus sampling defaults). A plain `model.generate(do_sample=False)` still
  applies it, which hurts answers with repeated digits and doesn't match the TRL rollouts (1.0).
  `gen.py` always passes `repetition_penalty=1.0` → true greedy.
- **Identical prompts.** `train_grpo.py` feeds pre-rendered prompt strings from the same `render()` used by `evaluate.py`.
- **dtype.** Greedy answers can flip between bf16 and fp16. Pin `--dtype` for the final run and write it in the report.
- **Backend.** vLLM and HF greedy can differ slightly. Use one backend (we use `hf`) for every reported number + the submission.
- **Length.** `fewshot` hard traces are ~90 tokens. Watch `n_truncated` / `max_tokens` in the summaries; switch to `lite` if truncation shows up.
- **Parser.** `parse_final` = last `FINAL: <int>`. If the course's official parser differs, swap its body in `common.py`.

## Compliance
Base model only, LoRA ≤1M (asserted in code), no external data, no generated problems, exemplars
and RFT samples from **train** only, no val/test training, no calculator/tools at inference,
single greedy sample, ≤128 tokens, fixed template, prompt depends only on the expression text.
