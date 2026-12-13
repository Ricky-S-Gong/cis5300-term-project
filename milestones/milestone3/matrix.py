"""Train the five-seed M3 matrix and verify the dev lock before test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from queue import Queue
from statistics import mean
import subprocess
import sys

import numpy as np

from prepare import MODEL
from results import atomic_json, bootstrap, digest, labels, read_csv, score


def threshold(scores, y):
    """Maximize mean seed accuracy on dev, breaking ties nearest 0.5."""
    scores = scores.ravel()
    truth = np.tile(y, len(scores) // len(y))
    order = np.argsort(scores)
    scores, truth = scores[order], truth[order]
    cuts = np.flatnonzero(np.diff(scores)) + 1
    candidates = np.r_[0.0, (scores[cuts - 1] + scores[cuts]) / 2, 0.5, 1.0]
    changes = np.r_[0, np.cumsum(1 - 2 * truth)]
    accuracy = changes[np.searchsorted(scores, candidates)]
    tied = candidates[accuracy == accuracy.max()]
    return float(min(tied, key=lambda t: (abs(t - 0.5), t)))


def scores_for(groups, split, gold, weight):
    data = {}
    for probe, runs in groups.items():
        matrices = []
        for run in runs:
            rows = read_csv(Path(run["path"]) / f"{split}.csv", "p_failure", float)
            if rows.keys() != gold.keys():
                raise ValueError(f"Prediction and {split} label IDs differ for {probe}")
            values = np.array([rows[key] for key in gold])
            matrices.append(values / (values + weight * (1 - values)))
        data[probe] = np.stack(matrices)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--stage", choices=("dev", "test"), required=True)
    parser.add_argument(
        "--model",
        default=MODEL,
        help="Gemma checkpoint for deferred test feature extraction",
    )
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = workspace / "balanced-m3"
    results = output / "runs"
    archive = workspace / "cis5300-m3-data.archive"
    lock_path = output / "dev-lock.json"
    split = args.stage
    runs = []
    groups = {}
    for name in sorted(json.loads((workspace / "extended-selection.json").read_text())):
        probe, seed_dir = name.split("/")
        mode, window, head = probe.split("-")
        _, seed, _, weight = seed_dir.split("-")
        if probe == "raw-mean32-mlp":
            path = workspace / "balanced-mlp-dev" / f"seed-{seed}"
        else:
            path = results / name
        run = dict(
            path=str(path),
            mode=mode,
            window=window,
            head=head,
            seed=int(seed),
            weight=float(weight),
        )
        groups.setdefault(probe, []).append(run)
        runs.append(run)
    assert len(groups) == 15 and all(len(group) == 5 for group in groups.values())
    train_gold, _ = labels(archive, "train")
    failures = sum(train_gold.values())
    weight = (len(train_gold) - failures) / failures
    if split == "dev" and any(
        (Path(run["path"]) / "test.json").exists() for run in runs
    ):
        raise ValueError("Dev choices cannot be regenerated after test evaluation")
    if split == "test":
        lock = json.loads(lock_path.read_text())
        if lock["runs"] != [
            {**run, "checkpoint_sha256": digest(Path(run["path"]) / "model.pt")}
            for run in runs
        ]:
            raise ValueError(
                "Checkpoint or run configuration differs from the dev lock"
            )

    available = Queue()
    devices = args.gpus.split(",")
    assert 1 <= len(devices) <= 5 and len(set(devices)) == len(devices)
    for device in devices:
        available.put(device)
    if split == "test" and not (workspace / "sequences/test.npz").is_file():
        command = [
            sys.executable,
            str(Path(__file__).with_name("prepare.py")),
            str(archive),
            str(workspace / "cis5300-m3-prompts.archive"),
            str(workspace / "sequences"),
            "--model",
            args.model,
            "--test-only",
            "--selection-lock",
            str(lock_path),
        ]
        if (workspace / "sae.safetensors").is_file():
            command.extend(["--sae", str(workspace / "sae.safetensors")])
        subprocess.run(
            command, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[0]}
        )

    def execute(run):
        path = Path(run["path"])
        if (path / f"{split}.json").exists():
            return
        path.mkdir(parents=True, exist_ok=True)
        cpu = run["head"] == "logistic" and run["mode"] != "tuned"
        device = "" if cpu else available.get()
        try:
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("train.py")),
                "--archive",
                str(archive),
                "--sequences",
                str(workspace / "sequences"),
                "--output",
                str(path),
                "--device",
                "cpu" if cpu else "cuda",
            ]
            if (workspace / "sae.safetensors").is_file():
                command.extend(["--sae", str(workspace / "sae.safetensors")])
            for key in ("mode", "window", "head", "seed", "weight"):
                command.extend([f"--{key}", str(run[key])])
            if split == "test":
                command.extend(["--test", "--selection-lock", str(lock_path)])
            with (path / f"{split}.log").open("a") as log:
                subprocess.run(
                    command,
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": device,
                        "OMP_NUM_THREADS": "2",
                        "MKL_NUM_THREADS": "2",
                        "OPENBLAS_NUM_THREADS": "2",
                    },
                )
            print(
                f"Completed {split} {path.name} {run['mode']}-{run['window']}-{run['head']}",
                flush=True,
            )
        finally:
            if not cpu:
                available.put(device)

    with ThreadPoolExecutor(len(devices)) as gpu, ThreadPoolExecutor(8) as cpu:
        jobs = [
            (
                cpu if run["head"] == "logistic" and run["mode"] != "tuned" else gpu
            ).submit(execute, run)
            for run in runs
        ]
        for job in jobs:
            job.result()
    gold, _ = labels(archive, split)
    y = np.array(list(gold.values()))
    predictions = scores_for(groups, split, gold, weight)
    thresholds = (
        {probe: threshold(values, y) for probe, values in predictions.items()}
        if split == "dev"
        else lock["thresholds"]
    )
    summary = []
    for probe, values in predictions.items():
        metrics = [score(dict(zip(gold, seed, strict=True)), gold) for seed in values]
        cutoff = thresholds[probe]
        summary.append(
            {
                "probe": probe,
                "seeds": len(values),
                "n": len(gold),
                "threshold": cutoff,
                **{
                    key: mean(row[key] for row in metrics)
                    for key in ("failure_auroc", "failure_ap", "brier")
                },
                "accuracy": float(np.mean((values >= cutoff) == y)),
                "accuracy_at_half": mean(row["accuracy"] for row in metrics),
                "recall": float(np.mean(values[:, y == 1] >= cutoff)),
            }
        )
    summary.sort(key=lambda row: (-row["failure_auroc"], row["brier"], row["probe"]))
    if split == "dev":
        atomic_json(
            lock_path,
            {
                "winner": summary[0]["probe"],
                "thresholds": thresholds,
                "pos_weight": weight,
                "train_failures": failures,
                "train_successes": len(train_gold) - failures,
                "selection": "mean dev AUROC for model; mean dev accuracy for each shared threshold",
                "runs": [
                    {**run, "checkpoint_sha256": digest(Path(run["path"]) / "model.pt")}
                    for run in runs
                ],
            },
        )
    else:
        names = [
            (probe, f"{mode}-{probe.split('-', 1)[1]}")
            for probe in predictions
            if probe.startswith("tuned-")
            for mode in ("raw", "frozen")
        ]
        names.append(("raw-mean32-mlp", "raw-last-mlp"))
        names += [
            (f"{mode}-last32-lstm", f"{mode}-{window}-mlp")
            for mode in ("raw", "frozen", "tuned")
            for window in ("last", "mean32")
        ]
        intervals = bootstrap(y, [(predictions[a], predictions[b]) for a, b in names])
        atomic_json(
            output / "test-contrasts.json",
            [
                {"first": a, "second": b, "delta": delta, "ci95": [lo, hi]}
                for (a, b), (delta, lo, hi) in zip(names, intervals, strict=True)
            ],
        )
    with (output / f"{split}-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
