"""Recompute the five-seed probing table from archived predictions."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from results import read_csv, score


def summarize(root: Path, gold_path: Path, split: str):
    """Apply the frozen dev threshold to the already corrected scores."""
    lock = json.loads((root / "dev-lock.json").read_text(encoding="utf-8"))
    gold = read_csv(gold_path, "failure", int)
    by_probe = defaultdict(dict)
    for run in lock["runs"]:
        name = f"{run['mode']}-{run['window']}-{run['head']}"
        path = root / "runs" / name / Path(run["path"]).name / f"{split}.csv"
        if not path.is_file():
            # The export gives all runs a uniform seed/lambda directory name.
            exported = f"seed-{run['seed']}-lambda-{run['weight']:g}"
            path = root / "runs" / name / exported / f"{split}.csv"
        predictions = read_csv(path, "p_failure", float)
        # The export already applies the train-prior correction.
        metrics = score(predictions, gold)
        cutoff = lock["thresholds"][name]
        metrics["accuracy"] = mean(
            (predictions[key] >= cutoff) == gold[key] for key in gold
        )
        seed = run["seed"]
        if seed in by_probe[name]:
            raise ValueError(f"Duplicate seed {seed} for {name}")
        by_probe[name][seed] = metrics

    for probe, seeds in by_probe.items():
        if seeds.keys() != set(range(5300, 5305)):
            raise ValueError(f"Expected seeds 5300–5304 for {probe}")
        yield {
            "probe": probe,
            **{
                key: mean(run[key] for run in seeds.values())
                for key in ("failure_auroc", "failure_ap", "brier", "accuracy")
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    rows = sorted(
        summarize(args.archive, args.gold, args.split),
        key=lambda row: -row["failure_auroc"],
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
