# Families of particles on the Cayley plane

**Start here: [Indices of chiral families on the Cayley plane and the selection of the internal space](cayley-families-article.pdf)**
(22 pages), a short article with the main theorems and their proofs.

The full account is [Chiral fermion families on the Cayley plane](cayley-plane.pdf) (100 pages). The article cites it as its supplement [S].
It has the long calculations, further models and the description of the check programs. This repository also holds the LaTeX source of both,
the data of the figures and tables, and the programs.

## What it is about

The papers ask why the same pattern of quark and lepton charges occurs three times. They take a model with sixteen hidden dimensions,
shaped as the Cayley plane, let the bundle that couples to the fermions vary, and calculate which net numbers of families can occur.
They then ask what gravity, flux, quantum energy and symmetry breaking do to the alternatives.

Main results of the article:

- Exactly 24 of the 840 residue classes modulo 840 occur as family numbers. Below 21 in absolute value only 0 and 3 are possible. This needs
  the group Spin(9). With the larger group Spin(16) every whole number occurs.
- For a stated range of one coupling, the field equations of a simple action leave only 0 and 3.
- Several geometric conditions single out the Cayley plane, or the plane and one other space that has six families.

**What they do not claim.** Nothing here explains why nature has three families and not zero. All results hold for the matter, bundles and
actions stated in the papers. They make no claim of priority and no experimental prediction. They are preprints and have not been peer reviewed. No external endorsement is implied.

## Contents

| Path | What it is |
|---|---|
| `cayley-families-article.pdf` | The short article, 22 pages |
| `cayley-plane.pdf` | The full account, 100 pages |
| `article/` | LaTeX source of the short article, with `build.sh` |
| `source/` | LaTeX source of the full account: `main.tex`, the style `cayley.sty`, one file per section in `sec/`, the figures in `figures/`, `build.sh` |
| `figures/` | The thirteen figures as single PDF files |
| `data/` | The numbers behind the figures and some of the tables, as CSV files |
| `checks/` | The check programs, their data (`data/`) and what they printed (`output/`) |
| `CITATION.cff` | How to cite this work |
| `LICENSE`, `LICENSE-CODE` | Terms for the paper and data, and for the programs |

In `source/sec/`, Section 29 is `s28b.tex`, Sections 30 to 32 are `s29.tex` to `s31.tex`, Section 33 is `who.tex`. The other numbers agree
with the file names.

In `data/`, a file name starts with the figure or table it belongs to. `fig05_markers.csv` holds the marked points of Figure 5, for
example. Tables without a file are printed in full in the paper.

## Building the papers

You need a TeX system with pdfLaTeX (TeX Live or MiKTeX) and a POSIX shell.

    cd article
    sh build.sh               # build/article-owner.pdf, cayley-families-article.pdf in this repository

    cd source
    sh build.sh               # build/cayley-owner.pdf, cayley-plane.pdf in this repository
    sh build.sh submission    # build/cayley-submission.pdf
    sh build.sh figures       # build/fig01.pdf to build/fig13.pdf

The two versions have the same content. The first names three contributors on the title page. The second names one author and cites the two
AI programs as software in its reference list, because journals do not accept a program as an author.

The figures are pgfplots code with the plotted numbers in it or in `.dat` files next to it. A separate drawing program wrote this code from
the files in `data/`. That program is not part of this repository and is not needed to build the paper.

## Running the checks

You need Python 3.10 or later with NumPy, SciPy, SymPy and mpmath.

    cd checks
    python run_all.py                  # all programs, one after the other
    python run_all.py check_index      # only the named ones

`run_all.py` compares what each program prints, and the tables it writes in `checks/data/`, with the published ones and reports

- `ok`: the program ended without an error and everything agrees,
- `DIFFERENT`: it ended without an error, but a word, a number or a table is not the published one,
- `FAILED`: it stopped with an error.

The new text goes to `checks/rerun/`. The published text in `checks/output/` stays as it is. If you start a program on its own, compare
what it prints yourself: many programs print their results and do not stop at a wrong one.

Most programs take seconds. The slowest are `check_second_continuation` (about three and a
half minutes), `check_sharp_constants` (about two minutes) and `one_loop_energy` (about one minute). Do not use the option `-O` of Python:
some programs rely on assertions.

Table 31 of the full account says which program tests which statement. Three files are shared modules: `clifford16.py`, `albert_algebra.py` and
`cayley_harmonics.py`.

Elapsed seconds, rounding errors below `1e-9` and one number in `check_product` that depends on the choice of a basis change from one
run or computer to the next. They are not compared.

## Methods

- **Exact arithmetic.** Index formulas, residues, multiplicities, anomaly polynomials, the certificates and the thresholds use integers,
  fractions or symbolic algebra. The first line of each program says what it tests and mostly how.
- **Linear algebra in double precision.** Spectra, ranks and Hessians are also formed from explicit matrices, without the formulas of the
  paper, and compared with them.
- **High precision.** The one-loop energies use mpmath with 90 digits and two independent analytic continuations.
- **Random tests.** Inequalities are tried on random fields with fixed seeds. Such a test can refute an inequality. It cannot prove one.

The word `ok` says that the published numbers come out again. The published text is not independent evidence for them.
A program confirms identities and numbers. It does not confirm the topological input, the derivation of
the field equations, the completeness of the physical conditions or that the model describes nature.

## Version record

| Item | Version |
|---|---|
| Both papers and the programs | 30 December 2026, first public version |
| Python | 3.14.2 |
| NumPy, SciPy | 2.4.2, 1.17.1 |
| SymPy, mpmath | 1.14.0, 1.3.0 |
| TeX | MiKTeX, pdfTeX 1.40.28 |

These versions made the PDF files and the printed output in this repository.

## Who did what

- **Joe Churchwell** asked the questions, chose the direction and takes responsibility for the content.
- **ChatGPT** (gpt-6.3-astra, OpenAI) wrote the derivations and the drafts, and the programs `Jordan_Index_Verification.py`, `audit_holonomy.py`,
  `cayley_certificates.py` and `check_zero_and_rigidity.py`.
- **Claude** (Opus 5.6, Claude Code, Anthropic) checked the derivations with separate programs, corrected some, added a few results, and wrote
  the other programs.

The text and the software were prepared with AI assistance.

## Licence

Copyright (c) 2026 Joe Churchwell. You may use, share and change everything here, also commercially, if you give credit.

- **Both papers, LaTeX source, figures and data:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
  (CC BY 4.0), full text in `LICENSE`. Name the author, link to the licence and say what you changed.
- **Programs in `checks/` and the two `build.sh` files:** MIT License, full text in `LICENSE-CODE`. Keep the copyright notice in every copy.

A credit that is enough:

> Based on "Indices of chiral families on the Cayley plane" by Joe Churchwell (2026), https://github.com/jchurchwell/cayley-plane-families, CC BY 4.0. Changes: ...

If you use the results or the programs in your own research, please also cite the article. `CITATION.cff` has the entry.
