# Technical report

`report.tex` is a short technical report on this repository's results: sensor sync, data
loading, scenario mining, the labeling-budget experiment, the failure-analysis fix and
tracking on top of the detector.
`report.pdf` is the built copy.

## Build

```bash
make report          # -> docs/report/report.pdf
```

`make report` uses [Tectonic](https://tectonic-typesetting.github.io), a single-binary
LaTeX engine that fetches the packages it needs on the first run (needs internet once).
To install it without sudo:

```bash
curl -sSL https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz | tar xz -C ~/.local/bin
```

Any TeX Live install works too: `pdflatex report && bibtex report && pdflatex report && pdflatex report`.

## Where the numbers come from

Every number in `report.tex` has a `% src:` comment naming the file it came from, almost
always a generated report in `docs/results/`. Two files were generated for the report:

- `report_numbers.md` (`uv run python docs/report/report_numbers.py`): how far ego poses get
  from the map origin, and what the hybrid search's filter already guarantees.
- `../results/m5_budget_multiplicity.md` (`scripts/paired_multiplicity.py`): the budget
  experiment's 21 paired comparisons under Holm and Benjamini–Hochberg correction.

## Figures

`figures/*.pdf` are committed. `make report-figures` redraws them from `bench/results/`,
`docs/results/` and, for `ap_by_head.pdf`, the trainval detector runs in `$DATA_OUT`.
The pipeline and sync diagrams are TikZ, inside `report.tex`.
