# Milestone 3 handoff for Spruce

Complete the remaining M2 probe configurations, then evaluate the corresponding task-fine-tuned SAE configurations, then compare routing policies on GSM8K. Start generating or locating 4B answers while the probe work runs. Keep a complete, reproducible extension ready for the M3 submission even if the wider matrix takes longer.

## Course deliverables

M3 is due December 7, 2026 and is worth 5%. Deliver one implemented extension with empirical evaluation in a report of at most one page, the extension code with a Markdown usage guide, and a link to a Google Slides draft with presenter notes. Schedule the next mentor meeting. The slides should start with an illustrative example before formalizing the task, explain the motivation, and connect the work and lessons to the course. The official checklist's “2-3 explanation” omits a unit. Follow the explicit one-page cap and use a compact explanation plus results. Confirm the submission time and any clarifications in Gradescope or Ed. [Official course project instructions](https://www.cis.upenn.edu/~myatskar/teaching/cis5300_fa26/term-project.html#milestone-3)

Yihao asked to put AUROC, failure AP, Brier, and probe accuracy at threshold 0.5 in the report itself. Use the completed routing comparison as the M3 extension if available. A completed and evaluated probe extension can fill that role if routing runs longer. The full matrix is the project plan.

## Get started on Spruce

Use the local SSH alias `Spruce` with that capitalization. The December 4 read-only check saw ten NVIDIA A100 80 GB PCIe GPUs, all at 0% utilization and 4 MiB used, driver 555.42.02. Recheck occupancy when launching. No `srun`, `sinfo`, `sbatch`, or `qsub` was on PATH. Use the lab's allocation conventions. The host has `git`, authenticated `gh`, `uv`, `tmux`, and Codex CLI. System Python is 3.10.12. Use an isolated environment, preferably Python 3.12 to match M2, and verify PyTorch CUDA before production. There is no `/scratch`; check quota and use a persistent project directory for caches and run artifacts.

```sh
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
gh repo clone Ricky-S-Gong/cis5300-term-project
cd cis5300-term-project
git log -1 --oneline
```

The authenticated Spruce GitHub CLI could read the private repo and its `main` commit. For an existing checkout, use `git status --short --branch` and `git pull --ff-only` instead of cloning. Continue in the existing chat via SSH, or start Codex in the Spruce project directory. A suitable first message for a new chat is “Read docs/milestone3-handoff.md and execute the experiment plan on Spruce. Use existing artifacts and continue through validation, results, and reproducibility notes.”

### Data and artifacts

- [Team Drive](https://drive.google.com/drive/folders/1ty8y78ChJFCK8uVoRE5EUXBuuNA1Ivaf) and [M1 GSM8K/SVAMP prompts and gold answers](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view).
- [M2 data-prep.zip](https://drive.google.com/file/d/1M5vX78v6BFayLd7-CJeyHr_KNW_jWXWX/view). It is the input expected by the M2 baseline code. Inspect the member list before extracting. M2 expects split-specific IDs, labels, and raw/SAE Last and Mean32 feature files. Check the team folder for ordered raw activations, masks, answer generation and parser code, and cached 4B outputs. An averaged vector cannot recover a token sequence.
- Frozen artifacts for [last-token logistic](https://drive.google.com/drive/folders/1tQ-cBLBg2_bCfbzQIkpGTejiITlsyDvQ), [Mean32 logistic](https://drive.google.com/drive/folders/1X4TE7YFrfrXkYBWwSFpCWCfeBnKJI4xG), and [last-token MLP](https://drive.google.com/drive/folders/1RsK9QVysWk-jsh1LW9qTRcvPsJDq28AP). Each learned probe needs its matching preprocessing.
- Spruce reached Drive over HTTPS. An unauthenticated archive request redirected to Google sign-in. Use your existing authenticated Drive workflow or download via your signed-in browser and transfer with `scp`. Verify that the result is a ZIP before processing. Keep archives, model weights, and credentials outside Git.
- [Experiment protocol](experiment.md), [original probe matrix](milestone2-plan.md), [M2 MLP setup](mlp-plan.md), and [M2 source, scorer, and predictions](../milestones/milestone2/README.md). M2 test predictions and gold labels are in `milestones/milestone2/examples/`. The M2 report records that some test output formats were inspected during the parser audit.

## 1. Finish frozen/raw probes

Reuse M2's splits and labels (train/dev/test = 6,726/747/1,319). Existing results cover Raw and frozen SAE for last-token logistic, Mean32 logistic, and last-token MLP. Complete **Raw Mean32 MLP, frozen SAE Mean32 MLP, Raw Last32 LSTM, and frozen SAE Last32 LSTM**. Match raw/SAE classifier settings, label/preprocessing rules, and tuning budgets. Use the same MLP architecture across windows for the primary pooling comparison, and document that choice alongside the historical M2 plan. Mask padded positions, use the last valid recurrent state, and encode each token separately before applying SAE Mean32 or LSTM. Keep sequences in order. If ordered raw (h) is missing, extract it once from the frozen 1B prompt prefill at layer 13 and reuse it. Validate sample IDs, lengths, padding, and last-token agreement with the M2 cache before training.

## 2. Fine-tune the SAE and complete its probe matrix

Initialize from the pinned Gemma Scope 2 layer-13 resid-post 16K medium L0 checkpoint in [experiment.md](experiment.md). Train from cached raw states and M2 failure labels. Add question-level BCE to activation reconstruction MSE, use a JumpReLU training implementation with a threshold gradient surrogate, and track reconstruction MSE and actual mean L0. If needed, use a sparsity penalty to keep L0 comparable. For Mean32 and Last32, compute reconstruction over valid token positions and apply classification once per question. Fit all probe scaling and feature selection on train. Verify nonzero threshold gradients and document whether features are filtered and when.

Evaluate the task-fine-tuned SAE with all five corresponding heads/windows: **last-token logistic, last-token MLP, Mean32 logistic, Mean32 MLP, and Last32 LSTM**. A practical matched design is to initialize a fresh pretrained SAE for each configuration and jointly optimize it with that configuration's head on train, treating a linear sigmoid head as the logistic counterpart and documenting the optimizer and regularization differences from M2. Use only dev to select the BCE weight, sparsity setting, checkpoints, and routing policies. Compare to the same raw and frozen SAE configurations. Report the four probe metrics, per-seed results or mean and standard deviation across seeds, and paired question-level uncertainty for the main comparisons. Report the SAE's sparsity and reconstruction fidelity alongside probe performance.

## 3. Evaluate routing

Start a resumable 4B dev/test generation run on one available GPU while extracting features or training probes on another. Reuse compatible 4B answers if found. Follow the frozen M2 prompt, greedy decoding, answer format and parser, and log the exact configuration. Save question ID, generation, parsed answer, correctness, parse status, and truncation. Keep the 1B answers and labels from the same protocol.

Compare **1B-only (M2 test 61.18%), 4B-only, matched-budget random escalation, and dev-selected raw, frozen SAE, and fine-tuned SAE routing**. Join scores and 1B/4B correctness by ID. Freeze deployment thresholds on dev, then report held-out final-answer accuracy, observed escalation rate, paired accuracy differences, and counts of repairs and regressions. A matched-escalation-budget comparison answers whether the probes pick different-quality cases to send to 4B. Keep the diagnostic probe threshold 0.5 distinct from the routing threshold.

Run an actual end-to-end benchmark with the 1B prefill, online probe/SAE work, and generation from the chosen model. Compare average time per query and average GPU memory to 1B-only on the same hardware, precision, batch setting, and evaluation requests. Record warm-up and synchronization, model residency, and memory measurement method. If both models reside on separate GPUs, report per-device and total memory. Keep cached-answer accuracy and live benchmark measurements explicit. Preserve run logs, configs, seeds, predictions, and checkpoints. Record commands in the extension README, and distinguish completed runs from pending runs in the report.
