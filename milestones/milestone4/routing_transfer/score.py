"""Replay the locked SVAMP policies from the paired model caches."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROUTING = Path(__file__).resolve().parent.parent / "routing"
sys.path.insert(0, str(ROUTING))

from protocol import digest, rows_by_id, stable_hash, upgrade, write_csv  # noqa: E402
from replay import paired_intervals, summarize  # noqa: E402

TABLES = ("summary.csv", "per-seed.csv", "paired-bootstrap.csv", "decisions.jsonl")


def read_caches(root: Path, transfer: dict, routing: dict) -> tuple[dict, dict]:
    """Require exact input coverage and check each recorded generation signature."""
    caches = []
    items = transfer["items"]
    for model, shards in transfer["shards"].items():
        rows = rows_by_id(root / "test" / model)
        config = routing["generation"][model]
        if rows.keys() != {item["id"] for item in items}:
            raise ValueError(f"Incomplete or unexpected {model} cache IDs")
        for shard in range(shards):
            profile = root / f"test-{model}-profile-{shard}.json"
            if json.loads(profile.read_text()) != config:
                raise ValueError(f"Unexpected generation profile: {profile}")
        size = config["batch_size"]
        config_id = stable_hash("generation-config", json.dumps(config, sort_keys=True))
        for index, item in enumerate(items):
            row = rows[item["id"]]
            offset = index // size * size
            signature = stable_hash(
                config_id,
                json.dumps(
                    [
                        item["id"],
                        item["question"],
                        offset,
                        min(size, len(items) - offset),
                    ]
                ),
            )
            if (
                row["question"] != item["question"]
                or row["gold_answer"] != item["answer"]
                or row["signature"] != signature
            ):
                raise ValueError(
                    f"Cache input disagrees with lock: {model}/{item['id']}"
                )
        caches.append(rows)
    return tuple(caches)


def score(root: Path, output: Path) -> None:
    transfer = json.loads((root / "svamp-lock.json").read_text())
    lock_path = root / "routing-lock.json"
    routing = json.loads(lock_path.read_text())
    # A macOS copy added AppleDouble sidecars to the historical lock. They
    # contain filesystem metadata. Verify every real Python source byte.
    code_hashes = {
        path.name: digest(path)
        for path in sorted(ROUTING.glob("*.py"))
        if not path.name.startswith("._")
    }
    locked_code = {
        name: sha
        for name, sha in routing["code_sha256"].items()
        if not name.startswith("._")
    }
    if (
        digest(lock_path) != transfer["routing_lock_sha256"]
        or code_hashes != locked_code
    ):
        raise ValueError(
            "Replay differs from the locked routing code or dev thresholds"
        )
    small, large = read_caches(root, transfer, routing)
    keys = sorted(small)
    seeds = routing["seeds"]
    probes = list(routing["probes"])
    main_budget = routing["main_budget_pct"]
    random_orders = [
        sorted(
            range(len(keys)),
            key=lambda i: stable_hash(f"{routing['random_salt']}:{seed}", keys[i]),
        )
        for seed in seeds
    ]
    summary, per_seed, intervals, outcomes = [], [], [], {}
    baseline = ("1b-only", 0)
    with (output / "decisions.jsonl").open("w") as stream:

        def record(policy: tuple[str, int], calls: np.ndarray) -> None:
            name, budget = policy
            labels = {"strategy": name, "budget_pct": budget}
            metrics, outcomes[policy] = summarize(small, large, keys, calls)
            summary.append({**labels, **metrics})
            for index, seed in enumerate(seeds if policy != baseline else [""]):
                metrics, _ = summarize(small, large, keys, calls[index : index + 1])
                per_seed.append({**labels, "seed": seed, **metrics})
                for i, key in enumerate(keys):
                    row = {
                        "id": key,
                        **labels,
                        "seed": seed,
                        "model": "4b" if calls[index, i] else "1b",
                        "correct": bool(outcomes[policy][index, i]),
                    }
                    stream.write(json.dumps(row) + "\n")

        record(baseline, np.zeros((1, len(keys)), dtype=bool))
        for budget in routing["budgets_pct"]:
            contrasts = []
            for probe in probes:
                calls = np.array(
                    [
                        [
                            upgrade(
                                key,
                                small[key]["scores"][f"{probe}/{seed}"],
                                routing["thresholds"][f"{probe}/{seed}"][str(budget)],
                            )
                            for key in keys
                        ]
                        for seed in seeds
                    ]
                )
                random_calls = np.zeros_like(calls)
                for index, order in enumerate(random_orders):
                    random_calls[index, order[: int(calls[index].sum())]] = True
                if not np.array_equal(calls.sum(axis=1), random_calls.sum(axis=1)):
                    raise ValueError("Matched random call counts differ")
                policy, control = (probe, budget), (f"random/{probe}", budget)
                record(policy, calls)
                record(control, random_calls)
                contrasts.extend(
                    [(policy, baseline), (control, baseline), (policy, control)]
                )
            if budget == main_budget:
                contrasts.extend(
                    ((a, budget), (b, budget)) for a, b in combinations(probes, 2)
                )
            intervals.extend(
                {**row, "budget_pct": budget}
                for row in paired_intervals(outcomes, contrasts, len(keys))
            )
    for name, rows in zip(TABLES[:3], (summary, per_seed, intervals), strict=True):
        write_csv(output / name, rows)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify:
        score(args.archive, args.archive)
        return
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        score(args.archive, scratch)
        for name in TABLES:
            if digest(scratch / name) != digest(args.archive / name):
                raise ValueError(f"Recomputed {name} differs from the archived result")
    print(f"Verified {len(TABLES)} outputs from the full paired model caches")


if __name__ == "__main__":
    main()
