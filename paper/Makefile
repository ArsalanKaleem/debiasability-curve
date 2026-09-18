main.pdf: main.tex sections/*.tex appendix/*.tex refs.bib
	pdflatex -interaction=nonstopmode main.tex
	-bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

figures:
	cd .. && python scripts/make_figures.py

clean:
	rm -f *.aux *.log *.bbl *.blg *.out *.toc

.PHONY: figures clean
