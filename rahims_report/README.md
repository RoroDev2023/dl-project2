# Rahim's report

Rahim Askarov's write-up of DL Project 2 (team J.P.R.). It is separate from the team report in `report/`.

- `rahim_report.pdf`: the compiled report (8 pages including references)
- `main.tex`: LaTeX source
- `figures/make_figures.py`: rebuilds every plot in `figures/` from the two run logs in `data/` and the question CSVs in the repo's `data/` folder
- `data/`: GRPO training logs of the MLP+QV (seed 42) and SFT→GRPO (seed 42) runs

Rebuild from this folder:

```
python figures/make_figures.py
latexmk -pdf main.tex
```
