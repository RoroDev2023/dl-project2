# AGENTS.md: read this fully before doing anything

You are working on **NYU DL Fall 2026, Project 2**: teach `Qwen/Qwen2.5-0.5B-Instruct` integer
arithmetic with **GRPO + LoRA**, scored by a Kaggle competition. Owner: Rahim (ra3716).
Kaggle closes **Tue Dec 15, 11:59pm ET** (extended by 2 days). Report due Tue Dec 15.

## 1. Competition rules: HARD constraints (breaking one = disqualification)
- Base model `Qwen/Qwen2.5-0.5B-Instruct` only. No other model, teacher, or external data.
- Trainable params ≤ **1,000,000** (LoRA). `train_grpo.py` asserts this; never remove the assert.
- Main method must be **GRPO / RLVR**. Optional SFT warm start only on provided train Q+A (ask Rahim first).
- **Never** generate extra labeled arithmetic problems. Train only on `data/train.csv` (+ filtered subsets of it).
- **Never** train on `data/validation.csv` or `data/test.csv`. Validation is for selection only.
- Inference: **one greedy completion per question**, ≤128 new tokens, fixed prompt template, answer on
  a `FINAL: <int>` line. **No calculator, Python eval, tools, voting, retries or answer rewriting at inference.**
- The prompt may depend **only on the expression text**, never on row id or difficulty label.
- Few-shot examples in prompts must come from **train.csv** (selfcheck.py verifies this).
- Do not compute test answers by any means other than the trained model.
- **Approved by the professor on Slack (Dec 13)**: script-written worked solutions for TRAIN questions
  (kept only if the final answer matches the train label), used for SFT and in the GRPO reward. Rahim
  OK'd SFT on them (`make_sft_traces.py` -> `rft_sft.py` -> `train_grpo.py --init_adapter`). Report the
  SFT-only result separately; GRPO must still run after SFT. RFT on the model's own samples: still ask.

## 2. Operational rules for agents
- **Never submit to Kaggle.** Rahim submits and picks finals by hand (daily limit, final selection).
- **Never tune on the public leaderboard.** Select by validation (see §5).
- Torch HPC: account `torch_pr_1374_tandon_advanced`. Use **only** partitions `a100_tandon`
  (`--gres=gpu:a100:1`) or `l40s_public` (`--gres=gpu:l40s:1`). One GPU per job.
  **Max 3 of your jobs queued/running at once across all agents.** Check `squeue -u ra3716` first.
- **Do not touch** Rahim's research jobs (names `ink2-*`) or anything outside `$SCRATCH/dl-project2*`.
  Never `scancel` a job you did not submit.
- Env: `source $SCRATCH/dlp2env/bin/activate` and `export HF_HOME=$SCRATCH/hf_cache`.
- Each agent writes only under its own `runs/<agent-tag>_*` folders and its own git branch.
  Never delete or overwrite existing `runs/`, `final_adapters/`, or other agents' outputs.
- Never commit secrets, tokens, `runs/` checkpoints, or HF cache.
- Run `python selfcheck.py` after any change to prompts.py / common.py. It must pass.

## 3. Code map
| file | role |
|---|---|
| `common.py` | parser `parse_final`, rewards (`starter`/`binary`/`shaped`), LoRA presets + exact param counts |
| `prompts.py` | prompt variants; **`split3` is the production prompt** |
| `gen.py` | HF / vLLM generation (repetition_penalty forced to 1.0: Qwen ships 1.1) |
| `evaluate.py` | THE inference script (val/train accuracy, or `--split test` → submission.csv) |
| `train_grpo.py` | TRL GRPOTrainer + LoRA; `--init_adapter` to continue a run |
| `passrate.py`, `make_filtered.py`, `make_hardtail.py` | data selection for GRPO |
| `soup.py` | SVD checkpoint averaging |
| `analyze_errors.py` | classifies which step broke in wrong answers |
| `compare.py` | one table: val wrong / train wrong for all candidates |
| `scripts/*.sbatch` | job templates (copy, change job-name/OUT, keep the header) |

## 4. Where we are (as of Dec 9)
**Best model: A-400** = `runs/sweep_A_attn7/checkpoint-400` (backup `final_adapters/A_attn7_400`)
- prompt `split3`, LoRA `attn_r7` (q,k,v,o r=7, **946,176 params**), G=8, T=1.0, lr 5e-5, 400 steps,
  reward `shaped`, full train set, seed 42, A100.
- **val 99.33% (2 wrong / 300), public LB 0.98888 (2 wrong / 180).** Kaggle finals: A-400 + B-400.
- Top of public LB: 1.000 / 0.994. We are ~1 question behind.

Key results so far (val accuracy, 300 q):
| what | val | note |
|---|---|---|
| starter prompt, frozen | 69.0% | |
| `split3` prompt, frozen | 95.7% | prompt design = biggest win |
| starter + GRPO (rounds 1-2) | 95.3% | plateaus; can't learn 2d×2d mental mult |
| `split3` + GRPO r1 (mlp_r2_qv_r1) | 98.67% | |
| no pass-rate filtering | 98.67% | filtering irrelevant at round 1 |
| round 2 (continue, filtered) | 98.0% | only 39 "mixed" questions left → no signal |
| **A: attn_r7, 400 steps** | **99.33%** | best |
| B: G=16, 400 steps | 99.0% | best on train |
| D: attn_r7+G16, 500 steps | 99.0% | public 0.967: overfits train |
| fp32 inference | worse | keep bf16 |
| SVD soups | 99.0% | no gain |
| hard-tail continuation (G32, T1.2) | 98.67% | overfits train (train 4 wrong, val 4) |
| temp 0.8 rollouts | 99.33% | ties A |
| seed 7 of A config | 99.0% (swings 97-99) | **seed noise ≈ ±2 val questions** |
| prompts `fewshot`/`lite`/`split`/`split3x`/`split3s` frozen | 53/83/91/94/89% | more written steps = more slips for a 0.5B |

**Remaining errors of A (val+train):** 9 of 12 are the FINAL subtraction in `a*b - c`, usually
off by exactly 100 (`2236 - 32 = 2104`, `3588 - 84 = 3404`): wrong borrow into the hundreds.
Multiplication is basically solved. `split3s` (final subtraction split into tens then ones) was
89% frozen, training run `runs/t3_split3s_A` in progress.

## 4b. Dec 13 additions (agent `cl`, branch `claude/neg-group-lr-decay`)
New `train_grpo.py` flags, all off by default (old commands unchanged):
- `--decay_steps N`: warmup -> constant -> linear decay to 0 over the last N steps. With `--warmup_steps 10
  --decay_steps 100 --max_steps 400` the LR matches run A exactly up to step 300.
- `--resume_from DIR`: resume a Trainer checkpoint (adapter + optimizer + scheduler + step).
- `--neg_lam L`: all-wrong groups give zero GRPO signal; with L > 0 each wrong completion in such a group gets
  an extra advantage `-L * conf` (conf = geometric-mean token prob), so confident mistakes are pushed down
  hardest. Answer-only reward, no step checking (`neg_group_grpo.py`, simplified LENS / RL-ZVP).
`gen.pick_dtype("auto")` now gives fp32 (not fp16) on GPUs without native bf16 (T4/V100); `evaluate.py`
records device, dtype and batch size in summary.json. `audit_preds.py` scores eval folders and counts answers
that flip between dtype / batch size / GPU. Jobs: `bash scripts/cl_submit.sh` (respects the 3-job limit),
`scripts/cl_job4_audit_l40s.sbatch` when a slot frees. Test: `python tests/test_neg_group.py` (CPU).
SFT warm start: `bash scripts/cl_submit_sft.sh` (SFT job + 2 GRPO seeds that wait for it).

## 5. How to judge a result (important, we got burned once)
- Primary metric: **val wrong** (held-out, 300 q). Train accuracy is IN-SAMPLE: it only breaks ties
  between variants of the *same* trained model; across runs it rewards overfitting (run D proved it).
- Seed noise is ±2 val questions. A claimed improvement over A-400 (2 wrong) needs
  **≤1 val wrong AND a second seed that is also ≤2**. Otherwise it's noise.
- Always report the full checkpoint table (`python compare.py runs/tier1`), not a cherry-picked number.
- Every experiment changes ONE thing vs the A config and says what in its run name.

## 6. Experiment template
```bash
cp scripts/tier3_split3s.sbatch scripts/<tag>.sbatch   # edit job-name, OUT, the one changed flag
sbatch scripts/<tag>.sbatch
# when done:
python compare.py runs/tier1 | grep -E "candidate|A-400|<tag>"
python analyze_errors.py runs/<tag>/eval/checkpoint-<best>
```
Frozen prompt checks are cheap (2 min): `python evaluate.py --split train --prompt <p> --limit 600`.
Select prompts on **train** (frozen model never trained on it), confirm on val.

## 7. Write-up duty
Append every finished experiment to `EXPERIMENTS.md`: date, agent, run name, the one change,
best val wrong (checkpoint), train wrong, verdict, one-line insight. Negative results count;
they go in the report.
