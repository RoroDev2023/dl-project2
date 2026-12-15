# Team J.P.R. — Project 2 report

## Editing the draft

[main.tex](main.tex) contains the title, authors and abstract. Edit the body
in [sections/](sections/) and citations in [references.bib](references.bib).
Search the section files for `TODO` to find the remaining results:

- **MLP+QV-350:** add validation counts by difficulty for checkpoint 350.
- **SFT+GRPO-400:** add validation overall and by difficulty for both
  `cl_sft` and `cl_sftgrpo_s42/checkpoint-400`, plus GPU and training times.

Update the [results](sections/03_results.tex) and any related
[limitations](sections/04_discussion.tex) together. Keep the two selected
entries distinct from the unselected SFT+GRPO-400 comparison.

## Building the PDF

Run `make` here or `make -C report` at the repository root. The only upload
is `main.pdf`. Requires GNU Make 4.3+, latexmk, pdfLaTeX, BibTeX, Python 3 and Matplotlib.
Use `make PYTHON=/path/to/python` to choose a Python environment.

- `make figures` updates all plots from the archived CSVs.
- `make watch` recompiles LaTeX edits; open `main.pdf` in a PDF viewer.
- `make clean` removes temporary TeX files and keeps the PDF.
- `make rebuild` regenerates the figures and PDF from scratch.

## Data sources

All figure inputs are included in [data/](data/). The `results/` paths below
refer to the original trace-study experiment archive, which is not needed to build.

`data/sampling.csv` groups `n_correct` into 0, 1–7 and 8 for each difficulty
in `results/diagnostics/pass_rates_train_{base,v3_t13_g8}.csv`.
`data/errors.csv` counts incorrect answers by expression type from
`results/preds/{base-val,sft-traces-val,sft-v3-val,sft_v3_qkvo_val}.jsonl`.
The worked examples are validation rows `0279`, `0095` and `0211`.
The test disagreement counts compare the Trace V4-50 bundle's `submission.csv`
to [mlpqv2_s42_350.csv](../submissions/mlpqv2_s42_350.csv).

`data/g4.csv` and `data/g8.csv` are copies of `metrics.csv` from
`results/runs/grpo_v3_qkvo_near_miss_g4/` and
`results/runs/grpo_v3_qkvo_near_miss/`, respectively. These are the
controlled comparison, separate from the Kaggle models below.

| Report label | Kaggle file | ID | Selected |
|---|---|---|---|
| MLP+QV-350 | `sub_mlpqv2_s42_350.csv` | `59795496` | Yes |
| Trace V4-50 | `submission.csv` | `59782921` | Yes |
| SFT+GRPO-400 | `sftgrpo_s42_400.csv` | `59845400` | No |

The [training repo at 0dfde08](https://github.com/RoroDev2023/dl-project2/tree/0dfde08)
contains the MLP+QV-350 adapter and `scripts/final_mlp.sbatch`. The later
run corresponds to `scripts/cl_job5_sft.sbatch`, `scripts/cl_job6_sft_grpo.sbatch`
and `scripts/_cl_common.sh` (`cl_sftgrpo_s42/checkpoint-400`); its adapter
and evaluation logs are absent from that revision. The A-400
CSV differs from Kaggle `59782921` on 10 of 600 IDs.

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

Before uploading, verify the public code links and check that the PDF is
at most eight pages including references.
