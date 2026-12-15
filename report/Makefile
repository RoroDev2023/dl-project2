PYTHON ?= python3
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
PLOTS = figures/reward.pdf figures/sampling.pdf figures/errors.pdf figures/split3.pdf

.PHONY: all figures clean rebuild watch
all: main.pdf

main.pdf: main.tex aaai2026.sty references.bib $(wildcard sections/*.tex) $(PLOTS)
	$(LATEXMK) main.tex

figures: $(PLOTS)

$(PLOTS) &: figures/make_figures.py $(wildcard data/*.csv)
	$(PYTHON) $<

clean:
	latexmk -c main.tex
	$(RM) main.bbl

rebuild: clean
	$(RM) $(PLOTS) main.pdf
	$(MAKE) all

watch: figures
	$(LATEXMK) -pvc -view=none main.tex
