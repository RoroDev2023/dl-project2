PYTHON ?= python3
LATEXMK = latexmk -pdf -jobname=jpr_report -interaction=nonstopmode -halt-on-error -file-line-error
PLOTS = figures/reward.pdf figures/sampling.pdf figures/errors.pdf figures/split3.pdf

.PHONY: all figures clean rebuild watch
all: jpr_report.pdf

jpr_report.pdf: main.tex aaai2026.sty references.bib $(wildcard sections/*.tex) $(PLOTS)
	$(LATEXMK) main.tex

figures: $(PLOTS)

$(PLOTS) &: figures/make_figures.py $(wildcard data/*.csv)
	$(PYTHON) $<

clean:
	latexmk -c -jobname=jpr_report main.tex
	$(RM) jpr_report.bbl

rebuild: clean
	$(RM) $(PLOTS) jpr_report.pdf
	$(MAKE) all

watch: figures
	$(LATEXMK) -pvc -view=none main.tex
