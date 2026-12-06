# Before the Answer: Predicting Small Language Model Failures with Sparse Autoencoder Features

## Introduction

CIS 5300 Fall 2026 term project by Ricky Gong, Eric Gu, Allan Meng, and Jerry Li.

We study whether sparse autoencoder features extracted from prompt activations can predict Gemma 3 1B IT failures before answer generation, and whether these predictions improve the accuracy–cost trade-off of routing questions to Gemma 3 4B IT. We compare SAE-based probes with raw hidden-state probes and simple baselines, using GSM8K for the main task and SVAMP for transfer evaluation.

The main experiment uses the 1B-IT layer-13 residual SAE with 16,384 features and target L0 60. See [experiment configuration](docs/experiment.md) for verified checkpoint details, activation extraction, and preflight checks.

## Milestones

| Milestone | Content | Materials |
| --- | --- | --- |
| Milestone&nbsp;1 | Literature review of three papers and collection of training, development, test, and transfer data. | [Submission files and LaTeX](milestones/milestone1/) · [Overleaf report](https://www.overleaf.com/project/6aeba2d2101bae6c7ee2954b) |
| Milestone&nbsp;2 | Evaluation code, simple baseline, and published baseline; due November 18. Experiments not yet run. | [Execution plan](docs/milestone2-plan.md) |
| Milestone&nbsp;3 | Extended probe designs, balanced training, and five-seed GSM8K evaluation. | [Code, report, and reproduction guide](milestones/milestone3/) · [Submission ZIP](https://drive.google.com/file/d/1rv_aOCFz7rIpHif7DvqJhkWd8TQYU5HY/view) |

## Data

| Dataset | Split | Items | Use |
| --- | --- | ---: | --- |
| GSM8K | Train | 6,726 | Fit probes |
| GSM8K | Dev | 747 | Tune probes and routing thresholds |
| GSM8K | Test | 1,319 | Final held-out evaluation |
| SVAMP | Transfer | 1,000 | Transfer evaluation without retuning |

The official GSM8K training set is split into train and dev with seed 5300, preserving the official test set. Normalized-question checks find no overlap between the four splits. Each UTF-8 JSONL record contains a stable ID, source, question, and numeric gold answer.

[Download the complete data archive](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view) · [Data format, sources, and collection details](milestones/milestone1/data.md) · [Team Drive folder](https://drive.google.com/drive/folders/1ty8y78ChJFCK8uVoRE5EUXBuuNA1Ivaf)

To reproduce the data from pinned sources, run from the repository root

```bash
python3 src/data/prepare_data.py /tmp/cis5300-m1/data
```

This uses Python's standard library and CPU, validates the records and train/dev/test overlaps, and creates `/tmp/cis5300-m1/data.tar.gz`. On macOS installations missing Python's default CA certificates, prefix the command with `SSL_CERT_FILE=/etc/ssl/cert.pem` to use the system trust store.
