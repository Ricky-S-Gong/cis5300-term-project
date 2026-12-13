"""Produce the train shortlist and seeded complement sample for human review."""

import argparse
import json
import random
import re
from fractions import Fraction
from pathlib import Path

CUE = re.compile(r"\b(each|per|apiece|every|a day|a week|an hour|a month)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def numbers(text: str) -> set[Fraction]:
    """Extract numeric quantities, including simple fractions."""
    return {Fraction(value.replace(",", "")) for value in NUMBER.findall(text)}


def score(row: dict) -> int:
    """Rank a parsed numerical error by rate cues and the answer ratio."""
    question = row["question"]
    if (
        not row["failure"]
        or not row["parse_ok"]
        or row["truncated"]
        or not CUE.search(question)
    ):
        return 0
    predicted, gold = map(Fraction, (row["parsed_answer"], row["answer"]))
    if not predicted or not gold or predicted == gold:
        return 0
    quantities = numbers(question)
    factors = {gold / predicted, predicted / gold}
    base = bool(quantities & (factors - {0, 1}))
    nearby = any(
        quantities
        & numbers(question[max(0, match.start() - 24) : match.end() + 24])
        & factors
        for match in CUE.finditer(question)
    )
    return (
        2 * int(base)
        + 2 * int(nearby)
        + int(predicted in quantities)
        + int(bool(CUE.search(row["output"])))
    )


def main() -> None:
    """Write full review examples for the 61 candidates and 24 controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_labels", type=Path)
    args = parser.parse_args()
    with args.train_labels.open() as stream:
        rows = [(score(row), row) for row in map(json.loads, stream)]
    ranked = sorted(((-value, row["id"], row) for value, row in rows if value >= 4))
    complement = [
        row
        for value, row in rows
        if value < 4
        and CUE.search(row["question"])
        and row["parse_ok"]
        and not row["truncated"]
    ]
    print(
        json.dumps(
            {
                "screened": [row for _, _, row in ranked],
                "random_complement": random.Random(5300).sample(complement, 24),
                "complement_population": len(complement),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
