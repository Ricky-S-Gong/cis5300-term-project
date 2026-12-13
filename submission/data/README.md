# Data

The submission archive includes the four frozen JSONL splits. Each record
contains a stable question ID, source, question text, and numeric reference.
The manifest records the dataset versions, split sizes, and file hashes.

| File | Questions | Use |
| --- | ---: | --- |
| `train.jsonl` | 6,726 | Fit GSM8K probes and rank SAE latents |
| `dev.jsonl` | 747 | Select probe settings and set routing thresholds |
| `test.jsonl` | 1,319 | Official GSM8K test split |
| `transfer.jsonl` | 1,000 | SVAMP routing evaluation with GSM8K thresholds |

The GSM8K train/dev split uses seed 5300. Run
`python code/src/data/prepare_data.py /tmp/cis5300-data` from the extracted archive root
to rebuild all four splits from the pinned sources in a separate directory.
See the [original split documentation](https://github.com/Ricky-S-Gong/cis5300-term-project/blob/main/milestones/milestone1/data.md)
and the included licenses for data provenance.
