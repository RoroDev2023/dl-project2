# Orca task prompts (paste one per agent)

Every agent: one worktree/branch, tag your runs, obey AGENTS.md. Max 3 Slurm jobs total across agents,
so run at most **3 workers at once**. Agent 1 and 2 first (highest value), 3 and 4 when a slot frees.

---

## Agent 1: `sub`: fix the final-subtraction errors via prompt format
```
Read AGENTS.md fully. Your tag is "sub". Goal: reduce A-400's dominant error, the final
4-digit-minus-2-digit subtraction in "a*b - c" (wrong borrow into the hundreds, e.g. 2236 - 32 = 2104).

1. Run analyze_errors.py on runs/sweep_A_attn7/eval/checkpoint-400 and eval_train/checkpoint-400 and
   confirm the pattern.
2. Design 3-5 NEW prompt variants in prompts.py (keep split3 untouched; exemplars only from train.csv;
   keep the easy exemplar one line; every extra written step costs accuracy for a 0.5B, so prefer
   formats that ADD no lines or REORDER work). Ideas: subtract c from the larger partial product before
   adding; choose the hard exemplar so its final subtraction shows the exact borrow case; ones-first
   split. Do NOT reuse split3x/split3s (already failed frozen).
3. Frozen-test each on train --limit 600 (2 min each). Keep only variants with a*b-c >= split3's
   frozen 76% and easy = 100%.
4. For the best 1-2 variants: GRPO with the exact A config (copy scripts/tier3_split3s.sbatch, change
   only --prompt and OUT=runs/sub_<variant>). If one gets <=1 val wrong, run a second seed.
5. Log everything in EXPERIMENTS.md. Report a comparison table vs A-400. Do not submit to Kaggle.
```

## Agent 2: `exem`: few-shot exemplar search on train
```
Read AGENTS.md fully. Your tag is "exem". split3 uses 3 exemplars (train_0045, train_0014, train_0005).
The choice of exemplars was never searched and the frozen model is very sensitive to them.

1. Write scripts/exemplar_search.py: keep split3's system prompt and trace style, and swap ONLY the
   a*b-c exemplar (and optionally the other two) with other train.csv questions, traces written in the
   exact split3 style. Verify every exemplar step with selfcheck-style checks (test code only).
2. Evaluate frozen on a FIXED train subset (e.g. 600 rows, excluding the exemplar rows themselves),
   never on val. Use --backend vllm if installed, else hf. Rank by a*b-c accuracy, then overall.
3. Take the top 2 exemplar sets, register them in prompts.py as split3_e1/split3_e2, run selfcheck.
4. GRPO with the exact A config on each (OUT=runs/exem_<name>). Second seed if <=1 val wrong.
5. Log in EXPERIMENTS.md. Do not submit to Kaggle.
```

## Agent 3: `hp`: GRPO hyper-parameters with seeds
```
Read AGENTS.md fully. Your tag is "hp". Find whether any single GRPO setting beats the A config
reliably (seed noise is +-2 val questions, so every claim needs 2 seeds).
Candidates, one change each vs A: lr 3e-5 and 8e-5; beta 0.02 (KL to base, protects easy templates);
--loss_type grpo vs dapo (default); --epsilon_high 0.28; lora preset mlp_r2_qv_r1 at 400 steps;
cosine scheduler. Run 2 seeds (42, 7) only for settings whose first seed gets <=2 val wrong.
Prioritise by expected value; max 3 Slurm jobs at once. Log in EXPERIMENTS.md with a table
(setting x seed -> best val wrong, ckpt, train wrong). Do not submit to Kaggle.
```

## Agent 4: `rep`: report + repo (no GPU needed)
```
Read AGENTS.md and EXPERIMENTS.md. Draft REPORT.md for the course report (max ~6 pages):
approach and motivation; prompt design story (frozen 53% -> 95.7%); GRPO setup (reward, G, LoRA,
lr, steps, filtering); results table (base model, starter GRPO baseline, ours) with per-difficulty
val accuracy and trainable params; training time + GPU (A100); ablations: prompt variants, filtering
vs none, round-2 zero-signal, LoRA placement, G, temperature, soups, fp32, seed variance;
successes/failures with real traces from runs/*/eval/*/predictions.csv; lessons (frozen accuracy vs
trained, train accuracy overfits, selection by held-out error). Also produce figs with
plot_training.py. Clean README.md: exact commands to reproduce A-400 and the submission.
Do not run training jobs. Do not submit to Kaggle.
```

---
## Coordinator checklist (you / Rahim)
- Before Dec 13: compare every candidate with `python compare.py runs/tier1`; a new model replaces
  A-400 only with <=1 val wrong AND a confirming second seed. Then one Kaggle upload, decide on
  val + public combined, tick 2 finals.
- Freeze experiments by **Sat Dec 12 evening**: Sunday is only for final submissions.
