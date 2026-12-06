# Research Proposal Sources (`proposal/`)

Unpacked ICLR 2027 LaTeX sources of the original DATA 8014 research proposal (*What Governs the Training Dynamics of Diffusion Models?*, 8 November 2026):

- `main.tex` — Submitted 3-page proposal (also preserves detailed commented experimental blueprint on lines 48–88).
- `references.bib` — 17 prepared references (merge with `../docs/additional_references.bib` for the final report).
- `README.txt` — Original build & scope notes.
- `iclr2027_conference.sty` / `iclr2027_conference.bst` — Official ICLR 2027 template files.

Build locally:
```bash
pdflatex -no-shell-escape main.tex && bibtex main && pdflatex -no-shell-escape main.tex && pdflatex -no-shell-escape main.tex
```
