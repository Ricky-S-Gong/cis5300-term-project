"""Prepare train examples for human review of missing subtotals and wrong references."""

import argparse
import json
import random
import re
from fractions import Fraction
from pathlib import Path

SUM = re.compile(
    r"\b(total|in all|altogether|combined|together|profit|remaining)\b", re.I
)
RELATION = re.compile(
    r"\b(times|twice|triple|half|more than|less than|fewer than|percent of|% of)\b",
    re.I,
)
NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")


def score(row: dict, behavior: str) -> int:
    """Rank candidates for reading, retaining the final decision for reviewers."""
    if not row["failure"]:
        return 0
    question = row["question"]
    output = row["output"]
    if behavior == "A":
        if not SUM.search(question):
            return 0
        difference = abs(Fraction(row["answer"]) - Fraction(row["parsed_answer"]))
        amounts = {Fraction(x.replace(",", "")) for x in NUMBER.findall(output)}
        return 2 * int(difference in amounts) + int(bool(SUM.search(output[-400:])))
    if not RELATION.search(question):
        return 0
    relation_count = len(RELATION.findall(question))
    return min(3, relation_count) + int(
        bool(re.search(r"years? (ago|later)|currently|now", question, re.I))
    )


def main() -> None:
    """Export full questions and solutions for two fixed train review packets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_labels", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.train_labels.open() as stream:
        rows = [
            row
            for row in map(json.loads, stream)
            if row["parse_ok"] and not row["truncated"]
        ]
    args.out.mkdir(exist_ok=True)
    for behavior, cue in (("A", SUM), ("B", RELATION)):
        relevant = [row for row in rows if cue.search(row["question"])]
        ranked = sorted(relevant, key=lambda row: (-score(row, behavior), row["id"]))
        candidates = [row for row in ranked if score(row, behavior) > 0][:80]
        ids = {row["id"] for row in candidates}
        complement = [row for row in relevant if row["id"] not in ids]
        controls = random.Random(5300).sample(complement, 32)
        packet = {
            "behavior": behavior,
            "candidates": candidates,
            "random_complement": controls,
            "complement_population": len(complement),
        }
        path = args.out / f"train-{behavior}-review-packet.json"
        path.write_text(json.dumps(packet, ensure_ascii=False))
        print(
            f"{behavior}: {len(candidates)} candidates and {len(controls)} controls",
            flush=True,
        )


if __name__ == "__main__":
    main()
