# Final Course Project Report (`paper/`)

ICLR 2027 LaTeX scaffold for the DATA 8014 (Fall 2026) final report (*What Governs the Training Dynamics of Diffusion Models?*). `proposal/` remains untouched as the original Nov. 8 archive.

- `main.tex` — Final report source (`graphicx`, `booktabs`, `url`, fixed `DATA 8014` metadata, post-`\maketitle` running header, Rev. 3 notation, mandatory `Member Contributions` & `Use of AI Tools`, `\appendix` placeholders for `A+/B+/C+`).
- `references.bib` — Merged 24-key bibliography (`proposal/references.bib` + `docs/additional_references.bib` + updated JMLR/TMLR/NeurIPS metadata).
- `iclr2027_conference.sty` / `iclr2027_conference.bst` — Official ICLR 2027 style files.
- `figs/` — Final vector PDF figures directory.

Build: `pdflatex -no-shell-escape main.tex && bibtex main && pdflatex -no-shell-escape main.tex && pdflatex -no-shell-escape main.tex` (main text strictly <= 9 pages before `\clearpage\bibliography{references}`).
