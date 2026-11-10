# Milestone 2 execution plan

Updated November 10, 2026, after the meeting with Yihao Li. This is an execution plan, not a record of completed experiments. The data preparation code exists; model inference, feature extraction, and probe training still need implementation.

## Course requirements

Checked against the [Fall 2026 course project page](https://www.cis.upenn.edu/~myatskar/teaching/cis5300_fa26///term-project.html#milestone-2) on November 10. M2 is due **November 18, 2026**, is worth **5%**, and requires evaluation code, a simple baseline, a literature-based strong baseline, and a scheduled next mentor meeting. The page does not specify a submission time; check Gradescope for that detail.

| Required submission | What we will provide |
| --- | --- |
| 1–2 page PDF | Evaluation definition, baseline methods, actual results, and limitations |
| `score.py` and `scoring.md` | Scorer accepting predictions and gold labels; formal metric definitions, citations, CLI example, and actual output |
| `simple-baseline.py` and `simple-baseline.md` | Training-majority baseline; usage, sample output, and measured test score |
| Strong-baseline code and `strong-baseline.md` | Raw-activation logistic regression; literature source, training/inference commands, settings, and results |
| Next mentor meeting | Arrange a meeting after the M2 submission and record the confirmed time |

The course allows standard ML libraries, but requires integrating the baseline with our own data and codebase. SAE comparisons are our project-specific work; they do not replace the required simple baseline. Multi-token experiments and full routing are later work, not M2 submission requirements.

## Experiment order

### 1. Define the scoring contract first

Implement the answer parser and scoring interface before large GPU runs. Keep math answer accuracy distinct from probe classification metrics.

- Gold probe records: question `id`, split, and binary `failure` from the fixed 1B protocol. Retain generation/protocol identifiers in the artifact manifest.
- Probe predictions: `id`, `p_failure` in [0, 1], and binary `pred_failure` from a fixed threshold. Join by ID, not row position.
- Reject duplicate, missing, or extra IDs, non-finite probabilities, and invalid labels. A single-class input must produce an explicit undefined-AUROC status.
- Primary metric: failure AUROC. Also report failure average precision, Brier score, and classification accuracy; document tie handling, the positive class, and the threshold. Show failure prevalence alongside every result table.
- Include small checks for perfect, reversed, and constant scores, shuffled ID order, malformed records, and numeric parser edge cases. Derive metric definitions from cited sources; do not label average precision as trapezoidal PR area.

**Exit condition:** a tiny saved example can be scored from the command line, and all checks pass. Example numbers are explicitly marked as fixtures, not experimental results.

### 2. Run a train-only protocol and compatibility pilot

Draw and save 200 question IDs from the existing 6,726-item training split with seed 5300. Follow [experiment.md](experiment.md) for the prompt, greedy decoding, token-cap decision, label policy, and SAE configuration.

- Load 1B and 4B sequentially on an available Colab GPU. Log the assigned GPU and memory; do not assume A100 availability. Estimate total run time from measured throughput.
- Pin model/tokenizer and SAE revisions and dependency versions. Keep 1B extraction unquantized initially; use a supported precision and record it. Run probes and data utilities locally when practical.
- Verify the 1B layer-13 hook, width 1,152, padding invariance, and pre-generation boundary. Validate the matching 16,384-feature SAE numerically before full extraction.
- Inspect answers, parser failures, cutoff cases, and both models' answer accuracy. Do not quote the meeting's 40–50% estimate as a result.
- Freeze the protocol after the pilot. If it changes, invalidate incompatible output and feature caches rather than mixing them.

**Exit condition:** save `protocol.json` and `pilot-summary.md` with actual configuration, resource measurements, parser/cutoff statistics, SAE checks, and a full-run estimate. If the SAE loader blocks progress, continue the raw baseline and record the blocker.

### 3. Produce 1B train/dev labels and paired features

Generate 1B answers for train 6,726 and dev 747. Save raw output, parsed value, correctness, parsing status, and termination reason. Extract the final non-padding prompt activation before generation and encode that same vector with the frozen SAE.

Write resumable ID-based shards with manifests. Assert complete ID coverage and finite features. Join raw features, SAE features, and labels by ID. Never feed gold answers or generated reasoning into the probe input. Keep the original natural label distribution.

Store model weights and large caches outside Git. Use the team's Drive folder for persistent outputs, with checksums and download instructions; use local temporary storage only while processing. Cache raw vectors and encode in batches so 16K feature matrices do not have to stay in RAM. Do not download entire model/SAE repositories unnecessarily.

**Exit condition:** complete, validated train/dev artifacts with reproducible protocol IDs. No test or transfer-based model selection.

### 4. Train and evaluate the required baselines

Run in this order:

1. Training-rate probability plus training-majority label. This is the required simplest baseline; document a deterministic tie rule.
2. Raw-state L2 logistic regression, adapting [LLMs Encode Their Failures](https://arxiv.org/abs/2602.09924v4). Use train-only standardization and a small shared regularization grid, initially `C = [0.01, 0.1, 1, 10]`, selected by dev AUROC. Use threshold 0.5 initially and report it. Set and record solver seed and convergence settings.
3. SAE-feature logistic regression with the same grid, labels, and selection metric. Apply train-fitted scaling after SAE encoding, without centering sparse matrices. Match the feature-scaling convention between raw and SAE runs. Record solver convergence; do not interpret a failed fit as evidence against SAE.

Report dev AUROC, average precision, Brier score, classification accuracy, and class counts. Include fit time and SAE overhead where measured. Use paired dev comparisons; optional bootstrap intervals must resample question IDs, not individual repeated generations.

The raw linear probe is the published starting point; we are adapting its method, not reproducing the paper's exact benchmark score. A raw-state MLP is a useful follow-up capacity control if time remains. Do not delay required deliverables for an LSTM.

**Exit condition:** reproducible baseline predictions and a real dev results table. SAE failing to improve is an acceptable finding.

### 5. Freeze M2 and perform its test evaluation

Lock prompts, parser, token limit, model revisions, preprocessing, regularization, and thresholds before examining GSM8K test results. Then generate the required 1B test labels/features for 1,319 questions and evaluate the simple baseline and frozen raw baseline; include the SAE probe if it is ready.

The course explicitly requests the simple baseline's test score. Report the strong baseline's test performance too so the M2 comparison is complete. Save predictions and scorer output from this planned evaluation. Later experiments must be developed on dev, with no test-driven retuning. Leave all 1,000 SVAMP questions for final transfer evaluation.

**Exit condition:** `results.csv` and prediction/gold artifacts can regenerate every M2 table. No invented or placeholder scores appear in the report.

### 6. Package and review the submission

Keep reusable implementation under `src/` and shared checks under `tests/`. Use small entry scripts for the course-required filenames and document their imports; avoid copying the implementation into milestone folders. Keep the submission and LaTeX sources under `milestones/milestone2/`, consistent with M1. A submission archive must include the reusable code those entry scripts need, so it works after extraction outside this checkout.

Target layout, to create during implementation:

```text
src/                         # inference, features, probes, evaluation
tests/                       # parser, scorer, extraction and ID checks
milestones/milestone2/
  report.pdf
  main.tex                   # plus any required bibliography/style files
  score.py
  scoring.md
  simple-baseline.py
  simple-baseline.md
  strong-baseline.py
  strong-baseline.md
```

Include environment/dependency instructions and prediction/gold examples with accessible links to large artifacts. Build a clean submission bundle containing the files above and required `src/` modules; run its documented commands from a fresh extraction. Check report page count, score agreement, and Drive access. Do not assume a private GitHub link is sufficient for grading. Schedule the next meeting and record its confirmation separately.

**Exit condition:** a 1–2 page report and a self-contained runnable baseline/scoring bundle, with all course-required documentation and measured results.

## Suggested schedule and fallback order

| Target | Work |
| --- | --- |
| Nov 10–11 | Scoring contract, parser tests, train-only pilot, freeze protocol |
| Nov 12–14 | 1B train/dev labels and features; simple and raw baselines |
| Nov 15–16 | SAE comparison, dev checks, freeze M2, planned test evaluation |
| Nov 17 | Write and compile report; clean-extraction and artifact-access checks |
| Nov 18 | Final review and submission; confirm next mentor meeting |

These are proposed team targets, not assigned ownership or completed work. If compute is tight, prioritize evaluation + simple baseline + raw published baseline + report. Report any reduced training size honestly and select it using train only. Do not quietly shorten test coverage or fabricate full-data results. SAE work comes next; MLP, 4B full generation, sampling robustness, and multi-token ablations follow only after the required submission is secure.

## Work after M2

- **Routing:** obtain paired 4B answers, compare failure-ranked and random escalation at matched budgets, and count repairs and regressions. No 4B activation probe is required. A learned benefit target remains optional.
- **Token ablations:** compare the current final prompt token with the last question token and a fixed last-k prompt-token mean. Identify question-token spans through the chat template rather than an assumed offset. Consider an LSTM only after simple pooling controls work.
- **Robustness:** use fixed sampling settings and multiple generation seeds in a separate experiment. Repeating greedy decoding with different seeds is not the main robustness experiment.
- **Extensions:** agree with Yihao on which SAE, routing, or token analysis counts toward the course's two final extensions. Do not claim that this classification is already approved.

## Working boundaries

`docs/notes.md` is Ricky's local speaking script and must not be committed or included in submission bundles. Preserve M1 submission files as historical deliverables. Update the current experiment document when a protocol decision changes, and distinguish plans, metadata checks, numerical validation, and measured results.
