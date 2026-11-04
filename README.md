# Before the Answer: Predicting Small Language Model Failures with Sparse Autoencoder Features

CIS 5300 Fall 2026 term project by Ricky Gong, Eric Gu, Allan Meng, and Jerry Li.

We study whether sparse autoencoder features from prompt activations can predict Gemma 3 4B IT failures before answer generation, and help route questions to Gemma 3 12B IT. GSM8K is the main benchmark and SVAMP is the transfer evaluation set.

## Milestones

| Milestone | Status | Materials |
| --- | --- | --- |
| Milestone 1 | Report and data prepared | [Submission files and LaTeX](milestones/milestone1/) |

Future milestone deliverables will be added under `milestones/` as they are prepared. Shared implementation lives under `src/`.

## Milestone 1

### Submit

| Deliverable | Location |
| --- | --- |
| Two-page report, including references | [report.pdf](milestones/milestone1/report.pdf) |
| Data sources, format, example, and split counts | [data.md](milestones/milestone1/data.md) |
| Complete training, development, test, and transfer data | [data.tar.gz on Drive](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view) |

Download these three files for Gradescope. The archive contains all four complete JSONL splits, source licenses, and a provenance manifest. The full data are stored on Drive.

[Overleaf writeup](https://www.overleaf.com/project/6aeba2d2101bae6c7ee2954b) · [Team Drive folder](https://drive.google.com/drive/folders/1ty8y78ChJFCK8uVoRE5EUXBuuNA1Ivaf)

### Data splits

| Dataset | Split | Items | Use |
| --- | --- | ---: | --- |
| GSM8K | Train | 6,726 | Fit probes |
| GSM8K | Dev | 747 | Tune probes and routing thresholds |
| GSM8K | Test | 1,319 | Final held-out evaluation |
| SVAMP | Transfer | 1,000 | Transfer evaluation without retuning |

Seed 5300 determines the train/dev split of the official GSM8K training data. Official test membership is preserved. See data.md for exact normalization, source revisions, and checks. Model-specific failure labels will be generated during later experiments.

### Reproduce data

From the repository root, using Python 3 and its standard library, run

```bash
python3 src/data/prepare_data.py /tmp/cis5300-m1/data
```

The command downloads pinned author sources, validates records and train/dev/test overlaps, and writes `/tmp/cis5300-m1/data.tar.gz`. On a macOS Python installation missing default CA certificates, use the system trust store with `SSL_CERT_FILE=/etc/ssl/cert.pem` before the command. Keep certificate verification enabled.

### Compile the report

```bash
cd milestones/milestone1
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

This creates `main.pdf`. The verified submission artifact is `report.pdf`, compiled through Overleaf.

## Code and deliverable layout

```text
milestones/
  milestone1/
    report.pdf
    data.md
    main.tex
    references.bib
    acl_natbib.bst
src/
  data/
    prepare_data.py
```

Shared data preparation remains available for later milestones. Each milestone folder holds its own submission files and LaTeX sources.
