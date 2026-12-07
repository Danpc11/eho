# Reference check (7 December 2026)

The manuscript cites 50 references, numbered in order of first citation. That is 13 from the first draft
plus 37 added for context: digital twins, glucose simulators, inter-individual glycaemic responses,
neural operators, uncertainty quantification, meta-learning, conformal and risk-control methods,
dataset shift, selective prediction, Kalman filtering, experimental design, preregistration and software.

How each reference was checked:
- **References with a DOI:** resolved against Crossref. Title, first author, year, journal, volume and pages
  match the reference. No retraction or expression of concern is recorded.
- **Correction notice:** Berry et al. 2020 (Nat. Med.) has a publisher correction (10.1038/s41591-020-1130-y).
  The manuscript cites the paper only for context and reports no number from it.
- **arXiv and conference papers without a Crossref DOI:** the arXiv record was checked for title, authors
  and year. These are Finn 2017, Garnelo 2018 (CNP), Lakshminarayanan 2017, Ovadia 2019, Angelopoulos 2024
  (CRC), Tibshirani 2019, Rabanser 2019, Geifman 2017, Kingma 2015, Ramsauer 2021, Paszke 2019, and
  Kovachki 2023 (JMLR; journal_ref from arXiv).
- **Wrong DOI found and corrected:** one candidate DOI for Kovatchev 2009 resolved to a different paper
  (Dalla Man 2009, physical activity). The correct DOI is 10.1177/193229680900300106.

**Not read in full:** all 37 added references were cited without reading the full text, for context only.
No result of the paper depends on them. Each one carries a `% not read in full` comment in `main.tex`.
Before submission, check that each citing sentence matches what the paper shows. Pay most attention to:
- Kovatchev 2009 and Dalla Man 2014: their use in preclinical testing of insulin algorithms.
- Harrison 2020: Bayesian regression on meta-learned features.
- Bates 2023: conformal outlier p-values, the basis of the sentinel.
- Tibshirani 2019: the exchangeability assumption.
