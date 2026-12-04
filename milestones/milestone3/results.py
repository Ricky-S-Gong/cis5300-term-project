"""Recover M2 predictions, rank probes on dev, and summarize locked test results."""

import argparse
from collections import defaultdict
import csv
import importlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "milestone2"))
from baseline_io import read_split_features, write_predictions
from score import read_csv, score

METRICS = ("failure_auroc", "failure_ap", "brier", "accuracy")


def labels(archive: Path, split: str) -> tuple[dict[str, int], dict[str, int]]:
    with ZipFile(archive) as file:
        rows = [json.loads(line) for line in file.read(f"{split}/labels.jsonl").splitlines()]
    return (
        {row["id"]: row["failure"] for row in rows},
        {row["id"]: row["failure"] for row in rows if row.get("parse_ok")},
    )


def score_predictions(csv_path: Path, gold: dict, parsed: dict) -> dict:
    predicted = read_csv(csv_path, "p_failure", float)
    result = score(predicted, gold)
    result["parsed_auroc"] = score({key: predicted[key] for key in parsed}, parsed)["failure_auroc"]
    return result


def recover(workspace: Path) -> None:
    """Score the original M2 checkpoints on dev and verify their saved test scores."""
    simple = importlib.import_module("simple-baseline")
    strong = importlib.import_module("strong-baseline")
    archive = workspace / "cis5300-m3-data.archive"
    artifacts = workspace / "cis5300-m3-baselines"
    examples = Path(simple.__file__).parent / "examples"
    for split in ("dev", "test"):
        gold, parsed = labels(archive, split)
        for mode, original in (("raw", "raw"), ("frozen", "sae")):
            for window, head in (("last", "logistic"), ("mean32", "logistic"), ("last", "mlp")):
                ids, features = read_split_features(archive, original, window, split)
                seeds = (5300, 5301, 5302) if head == "mlp" else (5300,)
                for seed in seeds:
                    target = workspace / "baselines" / f"{mode}-{window}-{head}" / str(seed)
                    target.mkdir(exist_ok=True, parents=True)
                    if head == "mlp":
                        scores = strong.predict_mlp(features, original, seed, artifacts / "mlp")
                        expected = examples / f"{original}_mlp_{seed}.csv"
                    else:
                        scores = simple.predict_logistic(features, original, window, artifacts / window)
                        expected = examples / f"{original}_{window}_logistic.csv"
                    csv_path = target / f"{split}.csv"
                    write_predictions(csv_path, ids, scores.tolist())
                    result = score_predictions(csv_path, gold, parsed)
                    if split == "test":
                        published = score_predictions(expected, gold, parsed)
                        if any(abs(published[key] - result[key]) > 1e-4 for key in METRICS):
                            raise ValueError(f"M2 checkpoint does not reproduce {expected.name}: {result}")
                    result["trainable_parameters"] = features.shape[-1] + 1
                    if head == "mlp":
                        with np.load(artifacts / "mlp" / f"{original}-preprocessing.npz") as preprocessing:
                            width = len(preprocessing["columns"])
                        result["trainable_parameters"] = 128 * (width + 1) + 64 * 129 + 32 * 65 + 33
                    (target / f"{split}.json").write_text(json.dumps(result, indent=2))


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
                wins = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(1)
                estimates.append(wins / (positive.sum(1) * negative.sum(1)))
            cached[key] = (np.mean(estimates, axis=0), mean(roc_auc_score(y, row) for row in samples))
        return cached[key]

    contrasts = []
    for first, second in comparisons:
        first_draws, first_point = aucs(first)
        second_draws, second_point = aucs(second)
        contrasts.append([first_point - second_point,
                          *np.percentile(first_draws - second_draws, [2.5, 97.5]).tolist()])
    return contrasts


def summarize(workspace: Path, split: str, extended: bool = False) -> None:
    groups = defaultdict(list)
    selection = "extended-selection.json" if extended else "selection.json"
    prefix = "five-seed-" if extended else ""
    selected = json.loads((workspace / selection).read_text())
    for run in selected:
        key = run.split("/")[0]
        groups[key].append(workspace / "runs" / run / f"{split}.json")
    table = []
    for key, files in groups.items():
        rows = [json.loads(file.read_text()) for file in sorted(files)]
        row = {"probe": key, "seeds": len(rows), "n": rows[0]["n"]}
        for metric in (*METRICS, "parsed_auroc", "reconstruction_mse", "mean_l0", "trainable_parameters"):
            if all(metric in item for item in rows):
                row[metric] = mean(item[metric] for item in rows)
                if metric == "failure_auroc" and len(rows) > 1:
                    row["auroc_sd"] = stdev(item[metric] for item in rows)
        table.append(row)
    main = sorted(
        table,
        key=lambda row: (-row["failure_auroc"], row["brier"], row["trainable_parameters"]),
    )
    if len(main) != 15:
        raise ValueError(f"Expected 15 primary probes, found {len(main)}")
    output = workspace / (prefix + ("ranking.json" if split == "dev" else "results.json"))
    winner = (main[0]["probe"] if split == "dev" else
              json.loads((workspace / "ranking.json").read_text())["winner"])
    output.write_text(json.dumps({"winner": winner, "rows": table}, indent=2))
    if split == "test":
        gold, _ = labels(workspace / "cis5300-m3-data.archive", split)
        names = [(f"tuned-{window}-{head}", f"{mode}-{window}-{head}")
                 for window, head in (("last", "logistic"), ("last", "mlp"), ("mean32", "logistic"),
                                      ("mean32", "mlp"), ("last32", "lstm"))
                 for mode in ("raw", "frozen")]
        names += [(f"{mode}-mean32-mlp", f"{mode}-last-mlp") for mode in ("raw", "frozen", "tuned")]
        names += [(f"{mode}-last32-lstm", f"{mode}-mean32-mlp") for mode in ("raw", "frozen", "tuned")]
        samples = {}
        for key, files in groups.items():
            predictions = [
                read_csv(file.with_suffix(".csv"), "p_failure", float) for file in sorted(files)
            ]
            samples[key] = np.array([[row[item] for item in gold] for row in predictions])
        bounds = bootstrap(np.array(list(gold.values())), [(samples[a], samples[b]) for a, b in names])
        (workspace / f"{prefix}contrasts.json").write_text(json.dumps([
            {"first": a, "second": b, "delta": point, "ci95": [low, high]}
            for (a, b), (point, low, high) in zip(names, bounds, strict=True)
        ], indent=2))
    fields = tuple(dict.fromkeys(key for row in table for key in row))
    with (workspace / f"{prefix}{split}-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("action", choices=("recover", "dev", "test"))
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.action == "recover":
        recover(args.workspace)
    else:
        summarize(args.workspace, args.action, args.extended)


if __name__ == "__main__":
    main()
