"""Score M3 probabilities and calculate paired test AUROC differences."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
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


def write_predictions(path, ids, scores):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "p_failure"))
        writer.writerows(zip(ids, scores, strict=True))


def labels(archive: Path, split: str) -> tuple[dict[str, int], dict[str, int]]:
    with ZipFile(archive) as file:
        rows = [
            json.loads(line) for line in file.read(f"{split}/labels.jsonl").splitlines()
        ]
    return (
        {row["id"]: row["failure"] for row in rows},
        {row["id"]: row["failure"] for row in rows if row.get("parse_ok")},
    )


def bootstrap(y: np.ndarray, comparisons: list[tuple[np.ndarray, np.ndarray]]) -> list:
    """Reuse the same resampled questions for all paired comparisons."""
    rng = np.random.default_rng(42)
    draws = []
    while len(draws) < 2000:
        index = rng.integers(0, len(y), len(y))
        if len(np.unique(y[index])) == 2:
            draws.append(index)

    multiplicity = np.zeros((len(draws), len(y)), dtype=np.int16)
    np.add.at(multiplicity, (np.arange(len(draws))[:, None], np.array(draws)), 1)
    cached = {}

    def aucs(samples: np.ndarray) -> tuple[np.ndarray, float]:
        key = id(samples)
        if key not in cached:
            estimates = []
            for row in samples:
                order = np.argsort(row)
                weights = multiplicity[:, order]
                cuts = np.concatenate(([0], np.flatnonzero(np.diff(row[order])) + 1))
                positive = np.add.reduceat(weights * y[order], cuts, axis=1)
                negative = np.add.reduceat(weights * (1 - y[order]), cuts, axis=1)
                wins = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(
                    1
                )
                estimates.append(wins / (positive.sum(1) * negative.sum(1)))
            cached[key] = (
                np.mean(estimates, axis=0),
                mean(roc_auc_score(y, row) for row in samples),
            )
        return cached[key]

    contrasts = []
    for first, second in comparisons:
        first_draws, first_point = aucs(first)
        second_draws, second_point = aucs(second)
        contrasts.append(
            [
                first_point - second_point,
                *np.percentile(first_draws - second_draws, [2.5, 97.5]).tolist(),
            ]
        )
    return contrasts


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main() -> None:
    """Score stored prior-adjusted probabilities at an explicit threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    predictions = read_csv(args.predictions, "p_failure", float)
    gold = read_csv(args.gold, "failure", int)
    result = score(predictions, gold)
    result["accuracy"] = mean(
        (predictions[key] >= args.threshold) == label for key, label in gold.items()
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
