# Run the CIS 5300 experiments

From the root of the extracted course archive, create a Python 3.10+ environment
for CPU scoring.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
```

## Recompute the reported tables

Use the frozen data and cached per-question predictions. These commands require
neither a GPU nor a model download.

```bash
python code/milestones/milestone2/score.py output/baselines/majority.csv output/probing/test_gold.csv
python code/milestones/milestone3/score_report.py output/probing output/probing/test_gold.csv
python code/milestones/milestone4/routing/replay.py output/gsm8k-routing
python code/milestones/milestone4/routing_transfer/score.py output/svamp-routing
python code/milestones/milestone4/ablation/score_report.py output/joint-ablation/test-pairs.jsonl
```

The replay commands write derived tables to their input directories. The
[output guide](../output/README.md) explains the expected results and their fields.

## Train the probes or generate fresh answers

1. Prepare the splits with `python code/src/data/prepare_data.py /path/to/data`.
   The project used the supplied frozen splits and saved 1B completions when
   forming failure labels. `src/data/relabel.py` documents the numerical parser.
2. Follow the baseline instructions in
   [Milestone 2](../../milestones/milestone2/README.md). The explanation of each scoring
   metric and an example command are in `milestones/milestone2/scoring.md`.
3. Follow the [Milestone 3 setup](../../milestones/milestone3/README.md) to retrieve the
   pinned prompt and feature artifacts and run `prepare.py` and `matrix.py`.
   Use the dev stage before test to lock thresholds and checkpoints. Raw and
   frozen logistic heads also run on CPU.
4. Follow the [GSM8K routing instructions](../../milestones/milestone4/routing/README.md)
   to get the two Gemma revisions, check generation parity, and run the dev
   and test sweeps. The team used PyTorch 2.6.0+cu124, Transformers 4.56.2,
   and A100 GPUs. The SVAMP adapter applies the GSM8K lock unchanged.
5. Follow the [joint ablation protocol](../../milestones/milestone4/ablation/README.md)
   for train-only feature selection and review. The supplied paired records
   include the reviewed outcomes for the two behaviors in the final report.

Run GPU generation in a separate workspace with the documented model and
checkpoint revisions. The locks bind generation settings and, in some cases,
exact source bytes. For an exact restart of a historical run, retain the
corresponding frozen source and lock.
