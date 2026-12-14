# DATA 8014 report

[Read the compiled draft](main.pdf) or [open the source](main.tex). The Dec. 14 build has seven main pages, two pages of references and seven appendix pages. The contributor record and AI disclosure await joint review. The report uses the included ICLR 2027 style for the course project.

## Rebuild from the repository root

Install the project Python dependencies and Tectonic. Keep the source tree intact so the supplementary figure in `results/figs_shift_a` resolves. These commands use the tracked CSVs and do not open any test examples.

```bash
python -m pytest -q
python scripts/confirmation_tables.py
python scripts/confirmation_figures.py
tectonic -X compile paper/main.tex --keep-logs
```

The table generator writes `forecast_table.tex`, `paired_tables.tex`, `gap_table.tex`, `image_results.tex` and `image_appendix.tex`. The discussion in `image_commentary.tex` is edited separately. The four vector graphics are copied from `results/figs` to `paper/figs` by the figure generator. The first Tectonic build may need network access for TeX packages.

Check `paper/main.log` for undefined references and overfull boxes. In this build the bibliography starts on page 8. [Results and eligibility](../docs/RESULTS_SUMMARY.md#4-confirmation-results), [test protocol](../docs/SHIFT_C_PROTOCOL.md) and [presentation notes](../docs/PRESENTATION.md) document the supporting evidence.
