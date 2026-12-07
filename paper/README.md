# Paper draft (Nature Computational Science format)

- `main.pdf`: compiled draft. `main.tex`: manuscript (abstract of at most 150 words, unheaded introduction,
  Results, Discussion, Methods, statements, references, Extended Data tables).
  Compile with `tectonic -X compile main.tex`, `pdflatex` (twice), or upload this folder to Overleaf.
- `figures.py`: regenerates `fig1.pdf` ... `fig5.pdf` (and PNG previews) from the files in `results/`
  (`python3 paper/figures.py` from the repository root). No number in the figures is typed by hand.
  Fig. 1b,c come from `results/example_patient_s3000.json` (`experiments/exp_example_patient.py`, simulated
  patient, exploratory seed).
- `review/`: editor's review (brief, figure review, writing review) that led to this structure.

The story and objective are in `docs/PAPER.md`; every number in the text is in `RESULTS.md`.
Still to do before submission: acknowledgements, author contributions, archived release (DOI), deposit of the
preregistration with a timestamp, journal limits checked against the official guide.
