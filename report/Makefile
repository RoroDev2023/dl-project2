PYTHON ?= python3
JOB = jpr_report_v3
LATEXMK = latexmk -pdf -jobname=$(JOB) -interaction=nonstopmode -halt-on-error -file-line-error
PLOTS = figures/reward.pdf figures/sampling.pdf figures/errors.pdf figures/split3.pdf \
	figures/confidence.pdf figures/prompts.pdf figures/leaderboard.pdf figures/gaps.pdf
LOGS = ../rahims_report/data/cl_sftgrpo_s42_log.jsonl ../rahims_report/data/t4_mlpqv2_s42_log.jsonl

.PHONY: all figures clean rebuild watch
all: $(JOB).pdf

$(JOB).pdf: main.tex aaai2026.sty references.bib $(wildcard sections/*.tex) $(PLOTS)
	$(LATEXMK) main.tex

figures: $(PLOTS)

$(PLOTS) &: figures/make_figures.py $(wildcard data/*.csv) $(LOGS)
	$(PYTHON) $<

AUX = *.aux *.bbl *.blg *.fdb_latexmk *.fls *.log *.out *.synctex.gz *.toc

clean:
	latexmk -c -jobname=$(JOB) main.tex
	$(RM) $(AUX) $(PLOTS)

rebuild: clean
	$(RM) $(PLOTS) $(JOB).pdf
	$(MAKE) all

watch: figures
	$(LATEXMK) -pvc -view=none main.tex
