# Philip's report + Rahim's additions

A copy of the team report in `report/` (Philip's version as of commit 9683b0f) with Rahim's additions,
kept here so `report/` stays untouched. Compiles to 8 pages (`jpr_report.pdf`).

Added on top of Philip's text:
- Introduction: related work (6 new references)
- Method: software versions of the Kaggle models; definition of the GRPO-only reference A-400
- Results: "Why Did GRPO Add So Little?" (entropy and gradient norm, confident errors, sampling temperature),
  "How Much SFT Before GRPO?" (SFT recipe table), "Which Prompt Format?" (eight prompt formats)
- Error analysis: error rate by borrow gap, first wrong line of each trace
- Discussion: note on the learning-rate schedule of the no-SFT comparison runs; "How precise are these comparisons?"
  with the public vs private plot; coding-assistance note updated

Build: `make` (Philip's figures from `data/`; `figures/make_rahim_figures.py` rebuilds `rah_dynamics.pdf`
from `../data`; the other `rah_*.pdf` come from `../figures/make_figures.py`).
