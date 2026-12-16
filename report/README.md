# Team J.P.R. — Project 2 report

## Report and best submission

**Upload [jpr_report_v3.pdf](jpr_report_v3.pdf)** for the combined team report.
The original [v1](jpr_report_v1.pdf) (`9683b0f`) and [v2](jpr_report_v2.pdf)
(`bd4e8cc`) are archived PDFs. The build only targets v3.

[main.tex](main.tex) contains the title, authors and abstract. Edit the body
in [sections/](sections/) and citations in [references.bib](references.bib).

**SFT+GRPO-400** scored 419/420 (0.99761) on the private split. We uploaded
it on time and intended to include it among our two final entries. A
miscommunication about the filename led us to omit it from the final Kaggle
selection. The best entry marked final scored 416/420 (0.99047).

From the repository root, reproduce the best run using the committed adapter:

```bash
python evaluate.py --split validation --prompt split3 --dtype bf16 --adapter final_adapters/sftgrpo_s42_400 --out runs/repro_sftgrpo_val
python evaluate.py --split test --prompt split3 --dtype bf16 --adapter final_adapters/sftgrpo_s42_400 --out runs/repro_sftgrpo_test
```

Compare `runs/repro_sftgrpo_test/submission.csv` with
[`submissions/sftgrpo_s42_400.csv`](../submissions/sftgrpo_s42_400.csv).
For the SFT-only evaluation use `final_adapters/sft_split3_2ep` and a separate output directory.

## Building the PDF

Run `make` here or `make -C report` at the repository root. This builds
`jpr_report_v3.pdf`. Requires GNU Make 4.3+, latexmk, pdfLaTeX, BibTeX, Python 3 and Matplotlib.
Use `make PYTHON=/path/to/python` to choose a Python environment.

- `make figures` updates all plots from the archived CSVs and JSONL logs.
- `make watch` recompiles LaTeX edits; open `jpr_report_v3.pdf` in a PDF viewer.
- `make clean` removes temporary TeX files and generated figure PDFs and keeps the three report PDFs.
- `make rebuild` regenerates the figures and PDF from scratch.

## Data sources

All figure inputs are in [data/](data/) and [the two GRPO logs](../rahims_report/data/).
The `results/` paths below refer to the original trace-study experiment archive,
which is not needed to build.

### Added in v3

- [Rahim's revision](../rahims_report/philip_version_plus_additions/) supplies the
  worked first-error table and the frozen `fewshot` failure (`validation_0000`).
  Prompt descriptions follow [prompts.py](../prompts.py).
- [The SFT sweep](../scripts/cl_job7_sft_sweep.sbatch) repeats each `a*b-c`
  trace three times in `v4h3`. The validation error IDs in
  [the experiment summary](../rahims_report/main.tex) change from
  `0095, 0108, 0170` to `0095, 0106, 0108` compared with four epochs of `v4`.
- [Gap histogram](data/gap_histogram.csv) counts `a*b-c` rows in the supplied
  training and validation splits by the gap `abs(((answer + c) % 100) - c)`,
  using the provided labels for analysis. Each row includes its upper bound:
  0–5, 6–10, …, 96–100. The three pooled bands match [gaps.csv](data/gaps.csv).
- The seed-7 decay checkpoint sequence is in
  [the checkpoint plot data](../rahims_report/figures/make_figures.py).
  Step 325 corresponds to Kaggle submission `59842295`.

### Added in v2

- [Frozen prompts](data/prompts.csv) and [borrow gaps](data/gaps.csv) use the
  aggregate results from [Rahim's figure script](../rahims_report/figures/make_figures.py).
  The gap counts pool train and validation; the denominator is 350, excluding test.
  The two pipelines use different instructions called `starter` and different
  repetition penalties. The 94.3% modified baseline is the 300-step run in
  [phase1.sbatch](../phase1.sbatch) and [EXPERIMENTS.md](../EXPERIMENTS.md).
- The warm-start, temperature and first-error tables, negative results and
  digit-confidence counts come from [the team's experiment summaries](../rahims_report/main.tex),
  not the two training logs. The confidence curves illustrate analytic derivatives
  on the same wrong logit. See [margin.py](../margin.py) for the prefix analysis.
- [Leaderboard counts](data/leaderboard.csv) cover all 17 uploads. We rounded
  Kaggle's public and private scores times 180 and 420, respectively, to the
  nearest integer. The plot zooms in on the 14 entries with at least 174 public
  matches. A-400 is a GRPO-only comparison, separate from the three main entries.

### Experiment archives

`data/sampling.csv` groups `n_correct` into 0, 1–7 and 8 for each difficulty
in `results/diagnostics/pass_rates_train_{base,v3_t13_g8}.csv`.
`data/errors.csv` counts incorrect answers by expression type from
`results/preds/{base-val,sft-traces-val,sft-v3-val,sft_v3_qkvo_val}.jsonl`.
The worked examples are validation rows `0279`, `0095` and `0211`.
The test disagreement counts compare all three CSVs by ID, using the Trace V4-50
bundle's `submission.csv` and the MLP+QV-350 and SFT+GRPO-400 files in `submissions/`.

`data/g4.csv` and `data/g8.csv` are copies of `metrics.csv` from
`results/runs/grpo_v3_qkvo_near_miss_g4/` and
`results/runs/grpo_v3_qkvo_near_miss/`, respectively. These are the
controlled comparison, separate from the Kaggle models below.

| Report label | Kaggle file | ID | Marked final on Kaggle |
|---|---|---|---|
| MLP+QV-350 | `sub_mlpqv2_s42_350.csv` | `59795496` | Yes |
| Trace V4-50 | `submission.csv` | `59782921` | Yes |
| SFT+GRPO-400 | `sftgrpo_s42_400.csv` | `59845400` | No |

The `split3` experiments use `scripts/final_mlp.sbatch` (MLP+QV-350)
and `scripts/cl_job5_sft.sbatch`, `scripts/cl_job6_sft_grpo.sbatch` and
`scripts/_cl_common.sh` (SFT+GRPO-400). The v2 training figure computes
non-overlapping 25-step means of `reward`, `frac_reward_zero_std`, `entropy`
and `grad_norm` directly from `cl_sftgrpo_s42_log.jsonl` and
`t4_mlpqv2_s42_log.jsonl` in `../rahims_report/data/`. Both logs cover all
400 steps. [The v1 summary](data/split3.csv) also records completion length.
Times and validation counts come from `handoff/SUMMARY.md`.

`final_bundle.zip` identifies `59782921` as `V4_trace_e3`, `work_ex`,
checkpoint 50. Its CSV and the Kaggle download are byte-identical (SHA-256
`a5c9be384318a6c01fc8e159c02a559e60979b0770386f0c16578c1f944636a5`).
Use `train_config.json`, `train_stats.json` and `val_best.json` over the
preliminary write-up: this was the original trace recipe, not `trace_fine`.
`V4_trace_e3.zip` is identical to `final_bundle.zip`. The selected checkpoint's
only validation miss is `validation_0106`.

The separate `results.json` supplies both `V4_trace_e3[sft_only]` and
`V4_trace_e3` with the same inference settings. [Trace V4 checkpoints](data/v4_checkpoints.csv)
uses the SFT-only result at step 0 and `val_history.json` thereafter. Reward and
zero-standard-deviation fractions are means over the preceding 25 GRPO steps,
including the checkpoint step. No GRPO metrics exist at step 0.
[Cross-validation errors](data/v4_cv.csv) are `300 - errors.correct` for
each `CV_<recipe>_f0` through `f5` in `results.json`. Those folds use only
training questions and are distinct from the 300-question validation set.
