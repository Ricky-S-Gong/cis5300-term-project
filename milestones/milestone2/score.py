"""Compute test metrics from failure probabilities and binary labels.

Read two CSV files with columns id,p_failure and id,failure. Align by ID,
validate the inputs, and print AUROC, average precision, Brier score, and
accuracy at a 0.5 threshold as JSON.
"""

import argparse
import csv
import json
import math

from sklearn.metrics import average_precision_score, roc_auc_score


def read_csv(path, field, convert):
    with open(path, newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if not {"id", field}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path} requires id and {field} columns")
        values = {}
        for row in rows:
            key = row["id"]
            if not key or key in values:
                raise ValueError(f"Empty or duplicate ID in {path}: {key!r}")
            values[key] = convert(row[field])
    return values


def score(predictions, gold):
    if predictions.keys() != gold.keys():
        raise ValueError("Prediction and gold IDs must match exactly")
    targets = list(gold.values())
    scores = [predictions[key] for key in gold]
    if set(targets) != {0, 1}:
        raise ValueError("Gold must contain both classes and only binary labels")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in scores):
        raise ValueError("Failure probabilities must be finite and in [0, 1]")
    pairs = list(zip(targets, scores))
    return {
        "n": len(targets),
        "failure_auroc": roc_auc_score(targets, scores),
        "failure_ap": average_precision_score(targets, scores),
        "brier": sum((p - y) ** 2 for y, p in pairs) / len(pairs),
        "accuracy": sum((p >= 0.5) == y for y, p in pairs) / len(pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("gold")
    args = parser.parse_args()
    try:
        metrics = score(
            read_csv(args.predictions, "p_failure", float),
            read_csv(args.gold, "failure", int),
        )
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
