# Paper (LaTeX)

- `main.tex` – the whole paper in one file: preamble, the reference list (written out to `refs.bib` when compiled), and all sections.
  Generic two-column `article` class for now; switch to the journal template later.
- Current content: title, Introduction and Related Work only (no abstract yet).
- Scope (DECISIONS.md D62): RL for vertex splitting in **overlapping clustering** – CEVS, 2-club clustering with splitting, split-only clustering.
  Planarization by splitting is future work; do not claim "vertex splitting in general".
- Result numbers in the contributions are preliminary (D51, D59, D61); replace them after the final Phase 4 run.

Build: upload `main.tex` alone to Overleaf, or `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
