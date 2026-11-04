# Milestone 1 data

Complete data: https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view

## Collection and splits

Collected on November 4, 2026 from author repositories. GSM8K main version uses the official training and test files at revision `3101c7d5072418e28b9008a6636bde82a006892c` of https://github.com/openai/grade-school-math. SVAMP uses `SVAMP.json` at revision `78e727689e1c1bebfc4be39c446898e8e10b0518` of https://github.com/arkilpatel/SVAMP. Both source repositories provide MIT licenses, included in the archive. Source URLs and SHA-256 hashes appear in `manifest.json`.

| File | Items | Purpose |
| --- | ---: | --- |
| data/train.jsonl | 6726 | Fit supervised probes |
| data/dev.jsonl | 747 | Tune models and routing thresholds |
| data/test.jsonl | 1319 | Untouched official GSM8K test membership |
| data/transfer.jsonl | 1000 | SVAMP transfer evaluation without retuning |

GSM8K's 7,473 training questions are grouped by NFKC-normalized, case-folded text with collapsed whitespace. Sorted groups are shuffled with Python Random seed 5300, and the first round(10% of groups) form dev. Training questions overlapping official test would be removed. None were found. There are zero normalized-question duplicates within each split and zero overlaps across all four splits. These are exact normalized text checks, not semantic paraphrase detection. Benchmark questions may have appeared in pretrained models' training corpora.

## Format and example

UTF-8 JSON Lines, one object per line. `id` is stable within the pinned source, `source` is gsm8k or svamp, `question` is the model input, and `answer` is a finite decimal number represented as a string to preserve precision. GSM8K answers are extracted after the final #### marker. SVAMP questions concatenate Body and Question. Original rationales and equations are not included in model inputs.

```json
{
  "id": "gsm8k-train-02838",
  "source": "gsm8k",
  "question": "Lionel walked 4 miles. Esther walked 975 yards and Niklaus walked 1287 feet. How many combined feet did the friends walk?",
  "answer": "25332"
}
```

Only `question` should enter the model prompt. The main experiment routes from Gemma 3 1B IT to Gemma 3 4B IT. Failure labels target the 1B model and depend on the fixed Gemma generation protocol and will be generated later by numeric answer comparison, with parsing failures recorded separately. Test and transfer outcomes are reserved for final evaluation. Preprocessing and feature selection must be fitted on train only.

## Reproduce and inspect

Run `python3 src/data/prepare_data.py /tmp/cis5300-m1/data` from the repository root. The script downloads fixed sources, validates all records and split intersections, and creates `/tmp/cis5300-m1/data.tar.gz`. Extract with `tar -xzf data.tar.gz`. The archive includes all four complete splits, licenses and manifest. No sampling is used. Data preparation uses only Python's standard library and CPU.
