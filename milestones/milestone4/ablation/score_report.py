"""Recompute the final report's joint ablation table from per-question pairs."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

BEHAVIORS = {"B": "Wrong referent", "C": "Omitted multiplier"}
GROUP_SIZES = (10, 20, 30)
TEST_SIZE = 1319


def count_flips(pairs):
    """Return counts of True→False and False→True transitions."""
    pairs = list(pairs)
    return pairs.count((True, False)), pairs.count((False, True))


def summarize(pairs_path):
    """Use judgeable opportunity pairs for errors and the full set for accuracy."""
    by_condition = defaultdict(dict)
    with pairs_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            condition = row["behavior"], row["k"]
            records = by_condition[condition]
            if row["id"] in records:
                raise ValueError(f"Duplicate question {row['id']} in {condition}")
            records[row["id"]] = row

    conditions = {(behavior, size) for behavior in BEHAVIORS for size in GROUP_SIZES}
    if by_condition.keys() != conditions:
        raise ValueError("Expected exactly six report conditions")

    reference_ids = by_condition["B", 10].keys()
    if len(reference_ids) != TEST_SIZE:
        raise ValueError(f"Expected all {TEST_SIZE} test questions per condition")
    for behavior, label in BEHAVIORS.items():
        for size in GROUP_SIZES:
            records = by_condition[behavior, size]
            if records.keys() != reference_ids:
                raise ValueError(f"Question IDs differ for {label}, Top {size}")
            rows = records.values()
            eligible = [
                row["target_error"]
                for row in rows
                if not row["excluded"] and row["target_error"] is not None
            ]
            judgeable = [tuple(pair) for pair in eligible if None not in pair]
            fixed, new = count_flips(judgeable)
            harmed, corrected = count_flips(
                (row["correct_before"], row["correct_after"]) for row in rows
            )
            yield {
                "behavior": label,
                "k": size,
                "scorable_pairs": len(judgeable),
                "fixed": fixed,
                "new": new,
                "error_change_pp": round(100 * (new - fixed) / len(judgeable), 2),
                "corrected": corrected,
                "harmed": harmed,
                "accuracy_change_pp": round(100 * (corrected - harmed) / TEST_SIZE, 2),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.pairs))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
