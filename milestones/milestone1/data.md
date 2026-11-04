# Milestone 1 Data

[Download the complete dataset (data.tar.gz)](https://drive.google.com/file/d/1qSzlqdChgsf74QUKpKvuO18wimn2RehR/view)

## Sources and splits

We use [GSM8K](https://github.com/openai/grade-school-math) for the main experiment and [SVAMP](https://github.com/arkilpatel/SVAMP) to test transfer to a different set of math word problems. Both datasets were downloaded from the authors' repositories on November 4, 2026.

| File | Examples | Use |
| --- | ---: | --- |
| `data/train.jsonl` | 6,726 | Train the probes |
| `data/dev.jsonl` | 747 | Choose hyperparameters and routing thresholds |
| `data/test.jsonl` | 1,319 | Final GSM8K evaluation |
| `data/transfer.jsonl` | 1,000 | SVAMP evaluation without retuning |

We split GSM8K's 7,473 training examples into 90% train and 10% dev using seed 5300, and keep its official test set intact. All 1,000 SVAMP examples are reserved for transfer evaluation. We checked for duplicate questions after normalizing Unicode, capitalization, and whitespace, and found none within or across the four splits.

## Format and examples

Each file uses UTF-8 JSONL, with one JSON object per line. Both datasets use the same four fields.

| Field | Meaning |
| --- | --- |
| `id` | Unique example ID |
| `source` | `gsm8k` or `svamp` |
| `question` | The text given to the model |
| `answer` | Numeric gold answer, stored as a string |

For GSM8K, we take the final answer following `####` in the original answer field. Here is an example from `train.jsonl`, expanded for readability.

```json
{
  "id": "gsm8k-train-02838",
  "source": "gsm8k",
  "question": "Lionel walked 4 miles. Esther walked 975 yards and Niklaus walked 1287 feet. How many combined feet did the friends walk?",
  "answer": "25332"
}
```

For SVAMP, we join the original `Body` and `Question` fields and retain the numeric answer. Here is an example from `transfer.jsonl`.

```json
{
  "id": "svamp-chal-1",
  "source": "svamp",
  "question": "Each pack of dvds costs 76 dollars. If there is a discount of 25 dollars on each pack How much do you have to pay to buy each pack?",
  "answer": "51.0"
}
```

Only `question` is passed to the model. We will compare Gemma 3 1B IT and 4B IT outputs with `answer` to create correctness labels. Test and transfer results are reserved for the final evaluation.

## Using the data

The download contains the complete dataset. Extract it with `tar -xzf data.tar.gz` to get the four files above, the source licenses, and a manifest with source versions and checksums.

To recreate the files, run `python3 src/data/prepare_data.py /tmp/cis5300-m1/data` from the repository root. This produces `/tmp/cis5300-m1/data.tar.gz` using Python's standard library.
