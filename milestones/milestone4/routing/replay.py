"""Recompute GSM8K routing outcomes from locked caches without generation."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from protocol import (
    BUDGETS,
    MAIN_BUDGET,
    PROBES,
    RANDOM_SALT,
    SEEDS,
    SPLIT_SIZES,
    digest,
    rows_by_id,
    stable_hash,
    upgrade,
    write_csv,
)

DRAWS = 10_000


def summarize(
    small: dict, large: dict, keys: list[str], decisions: np.ndarray
) -> tuple[dict, np.ndarray]:
    """Compute seed-mean outcome statistics from paired completed answers."""
    small_ok = np.array([small[i]["correct"] for i in keys])
    large_ok = np.array([large[i]["correct"] for i in keys])
    outcomes = np.where(decisions, large_ok, small_ok)
    parse = np.where(
        decisions,
        [large[i]["parse_ok"] for i in keys],
        [small[i]["parse_ok"] for i in keys],
    )
    trunc = np.where(
        decisions,
        [large[i]["truncated"] for i in keys],
        [small[i]["truncated"] for i in keys],
    )
    return {
        "questions": len(keys),
        "probe_seeds": len(decisions),
        "accuracy_pct": 100 * outcomes.mean(),
        "delta_vs_1b_pp": 100 * (outcomes.mean() - small_ok.mean()),
        "call_rate_pct": 100 * decisions.mean(),
        "repaired_mean_count": np.sum(decisions & ~small_ok & large_ok, axis=1).mean(),
        "regressed_mean_count": np.sum(decisions & small_ok & ~large_ok, axis=1).mean(),
        "parse_failure_pct": 100 * (1 - parse.mean()),
        "truncation_pct": 100 * trunc.mean(),
    }, outcomes


def paired_intervals(outcomes: dict, comparisons: list[tuple], n: int) -> list[dict]:
    """Use one paired resample of questions for every policy and all five seed outcomes."""
    rng = np.random.default_rng(5300)
    indices = rng.integers(0, n, size=(DRAWS, n), dtype=np.int32)
    rows = []
    for first, second in comparisons:
        delta = outcomes[first].mean(axis=0) - outcomes[second].mean(axis=0)
        draws = delta[indices].mean(axis=1)
        low, high = 100 * np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "first": first[0],
                "second": second[0],
                "budget_pct": MAIN_BUDGET,
                "delta_pp": 100 * delta.mean(),
                "ci95_low_pp": low,
                "ci95_high_pp": high,
                "excludes_zero_alpha_05": bool(low > 0 or high < 0),
            }
        )
    return rows


def write_timing(output: Path, small: dict, large: dict) -> list[dict]:
    """Summarize measured online requests, with paired timing-sample accuracy."""
    rows = []
    lock_hash = digest(output / "routing-lock.json")
    timing_provenance = None
    for strategy in ("1b-only", "4b-only", *PROBES):
        path = output / "timing" / f"{strategy}.json"
        if not path.exists():
            continue
        measurement = json.loads(path.read_text())
        provenance = measurement["provenance"]
        if provenance["lock_sha256"] != lock_hash or (
            timing_provenance and provenance != timing_provenance
        ):
            raise ValueError("Timing policy, lock or sample differs")
        timing_provenance = provenance
        samples = measurement["rows"]
        if [row["id"] for row in samples] != provenance["timing_ids"]:
            raise ValueError("Missing or reordered timing samples")
        elapsed = np.array([row["elapsed_s"] for row in samples])
        per_request_peak = np.array([row["peak_allocated_bytes"] for row in samples])
        cache_answers = [
            (large if row["escalated"] else small)[row["id"]] for row in samples
        ]
        scores = [
            abs(
                row["risk"]
                - small[row["id"]]["scores"][f"{strategy}/{provenance['seed']}"]
            )
            for row in samples
            if "risk" in row
        ]
        locked_threshold = (
            json.loads((output / "routing-lock.json").read_text())["thresholds"]
            .get(f"{strategy}/{provenance['seed']}", {})
            .get(str(MAIN_BUDGET))
        )
        rows.append(
            {
                "strategy": strategy,
                "questions": len(samples),
                "mean_s": elapsed.mean(),
                "p50_s": np.quantile(elapsed, 0.5),
                "p95_s": np.quantile(elapsed, 0.95),
                "mean_prefill_1b_s": np.mean([row["prefill_1b_s"] for row in samples]),
                "mean_probe_ms": 1000 * np.mean([row["probe_s"] for row in samples]),
                "mean_final_generation_and_overhead_s": np.mean(
                    [row["final_generation_and_overhead_s"] for row in samples]
                ),
                "mean_start_allocated_mib": np.mean(
                    [row["start_allocated_bytes"] for row in samples]
                )
                / 2**20,
                "mean_request_peak_mib": per_request_peak.mean() / 2**20,
                "peak_mib": per_request_peak.max() / 2**20,
                "online_accuracy_pct": 100
                * np.mean([row["correct"] for row in samples]),
                "online_call_rate_pct": 100
                * np.mean([row["escalated"] for row in samples]),
                "online_cache_answer_matches": sum(
                    a["token_sha256"] == b["token_sha256"]
                    for a, b in zip(samples, cache_answers, strict=True)
                ),
                "max_online_cache_risk_error": max(scores) if scores else "",
                "online_cache_decision_matches": sum(
                    row["escalated"]
                    == upgrade(
                        row["id"],
                        small[row["id"]]["scores"][f"{strategy}/{provenance['seed']}"],
                        locked_threshold,
                    )
                    for row in samples
                )
                if locked_threshold
                else "",
            }
        )
    if rows:
        write_csv(output / "timing-summary.csv", rows)
    return rows


def plot(output: Path, results: list[dict], timing: list[dict]) -> None:
    """Plot budget and measured latency against accuracy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {
        "raw-mean32-mlp": "Raw Mean32 + MLP",
        "raw-last-mlp": "Raw Last + MLP",
        "tuned-last-logistic": "Tuned SAE Last + logistic",
        "1b-only": "1B-only",
        "4b-only": "4B-only",
    }
    colors = {
        "raw-mean32-mlp": "#225d9c",
        "raw-last-mlp": "#bd5f18",
        "tuned-last-logistic": "#875099",
        "1b-only": "#343945",
        "4b-only": "#287958",
    }
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    for name, label in names.items():
        data = [r for r in results if r["strategy"] == name]
        axis.plot(
            [r["call_rate_pct"] for r in data],
            [r["accuracy_pct"] for r in data],
            "o-",
            color=colors[name],
            label=label,
        )
        random = [r for r in results if r["strategy"] == f"random/{name}"]
        if random:
            axis.plot(
                [r["call_rate_pct"] for r in random],
                [r["accuracy_pct"] for r in random],
                "--",
                color=colors[name],
                alpha=0.65,
            )
    axis.plot([], [], "--", color="#5b6370", label="Matched random")
    axis.set(xlabel="Actual 4B call rate (%)", ylabel="GSM8K test accuracy (%)")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.savefig(output / "accuracy-budget.png", dpi=180)
    plt.close(fig)
    if timing:
        fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
        for row in timing:
            name = row["strategy"]
            axis.scatter(
                row["mean_s"],
                row["online_accuracy_pct"],
                label=names[name],
                color=colors[name],
            )
        axis.set(
            xlabel="Mean online request latency (s)",
            ylabel="Accuracy on timed GSM8K test sample (%)",
        )
        axis.grid(alpha=0.2)
        axis.legend()
        fig.savefig(output / "accuracy-latency.png", dpi=180)
        plt.close(fig)


def replay(output: Path) -> None:
    """Validate full caches and write decisions, metrics, contrasts and plots."""
    lock = json.loads((output / "routing-lock.json").read_text())
    small, large = (rows_by_id(output / "test" / model) for model in ("1b", "4b"))
    if small.keys() != large.keys() or len(small) != SPLIT_SIZES["test"]:
        raise ValueError("Both fresh generation caches must contain all 1,319 test IDs")
    for name in ("1b", "4b"):
        manifests = list(output.glob(f"test-{name}-profile-*.json"))
        if not manifests or any(
            json.loads(path.read_text()) != lock["generation"][name]
            for path in manifests
        ):
            raise ValueError(f"Generation profile differs from dev lock for {name}")
    keys = sorted(small)
    results, by_seed, outcomes = [], [], {}
    with (output / "test-route-decisions.jsonl").open("w") as decisions_file:

        def record(
            name: str, budget: int, decisions: np.ndarray, risk: list | None = None
        ) -> None:
            metrics, outcomes[name, budget] = summarize(small, large, keys, decisions)
            results.append({"strategy": name, "budget_pct": budget, **metrics})
            seeds = SEEDS if len(decisions) == len(SEEDS) else ("",)
            for seed_index, seed in enumerate(seeds):
                seed_metrics, _ = summarize(
                    small, large, keys, decisions[seed_index : seed_index + 1]
                )
                by_seed.append(
                    {
                        "strategy": name,
                        "budget_pct": budget,
                        "seed": seed,
                        **seed_metrics,
                    }
                )
                for index, i in enumerate(keys):
                    chosen = "4b" if decisions[seed_index, index] else "1b"
                    data = {
                        "id": i,
                        "strategy": name,
                        "budget_pct": budget,
                        "seed": seed,
                        "model": chosen,
                        "correct": bool(outcomes[name, budget][seed_index, index]),
                    }
                    if risk is not None:
                        data["risk"] = risk[seed_index][index]
                    decisions_file.write(json.dumps(data) + "\n")

        record("1b-only", 0, np.zeros((1, len(keys)), dtype=bool))
        record("4b-only", 100, np.ones((1, len(keys)), dtype=bool))
        random_orders = [
            sorted(
                range(len(keys)),
                key=lambda index: stable_hash(f"{RANDOM_SALT}:{seed}", keys[index]),
            )
            for seed in SEEDS
        ]
        for probe in PROBES:
            risk = [
                [small[i]["scores"][f"{probe}/{seed}"] for i in keys] for seed in SEEDS
            ]
            for budget in BUDGETS:
                routing = np.array(
                    [
                        [
                            upgrade(
                                i, p, lock["thresholds"][f"{probe}/{seed}"][str(budget)]
                            )
                            for i, p in zip(keys, probabilities, strict=True)
                        ]
                        for seed, probabilities in zip(SEEDS, risk, strict=True)
                    ]
                )
                random = np.zeros_like(routing)
                for seed_index, order in enumerate(random_orders):
                    random[seed_index, order[: int(routing[seed_index].sum())]] = True
                record(probe, budget, routing, risk)
                record(f"random/{probe}", budget, random)
    contrasts = [((p, MAIN_BUDGET), (f"random/{p}", MAIN_BUDGET)) for p in PROBES]
    contrasts.extend(
        ((a, MAIN_BUDGET), (b, MAIN_BUDGET)) for a, b in combinations(PROBES, 2)
    )
    contrasts.extend(
        ((p, MAIN_BUDGET), baseline)
        for p in PROBES
        for baseline in (("1b-only", 0), ("4b-only", 100))
    )
    write_csv(output / "test-summary.csv", results)
    write_csv(output / "test-per-seed.csv", by_seed)
    write_csv(
        output / "test-paired-bootstrap.csv",
        paired_intervals(outcomes, contrasts, len(keys)),
    )
    plot(output, results, write_timing(output, small, large))


def main() -> None:
    """Replay test scores and regenerable tables from an extracted archive."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive_dir", type=Path)
    args = cli.parse_args()
    replay(args.archive_dir)


if __name__ == "__main__":
    main()
