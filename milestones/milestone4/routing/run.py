"""Run pilot, resumable GSM8K generation, dev calibration, and live routing."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from protocol import (
    BUDGETS,
    MAIN_BUDGET,
    PROBES,
    RANDOM_SALT,
    SEEDS,
    atomic_json,
    cutoff,
    digest,
    read_labels,
    rows_by_id,
    stable_hash,
    upgrade,
)

from inference import AnswerParser, Gemma, Probes
from prepare import load_questions


def read_items(workspace: Path, split: str) -> list[dict]:
    """Match the original GSM8K prompts and gold answers by stable ID."""
    labels = read_labels(workspace, split)
    questions = load_questions(workspace / "cis5300-m3-prompts.archive")
    for row in labels:
        if row["question"] != questions[row["id"]]:
            raise ValueError(f"Prompt disagrees with M2 for {row['id']}")
    return labels


def profile(model: Gemma, parser: AnswerParser, batch_size: int) -> dict:
    """Record everything needed to identify a compatible generation cache."""
    return {**model.config, "parser_sha256": parser.sha256, "batch_size": batch_size}


def check_lock(output: Path) -> dict:
    """Require the dev lock before any routing test generation or timing."""
    path = output / "routing-lock.json"
    if not path.exists():
        raise ValueError("Routing test requires a dev lock")
    lock = json.loads(path.read_text())
    if lock["code_sha256"] != code_hashes():
        raise ValueError("Routing code differs from the dev lock")
    return lock


def code_hashes() -> dict[str, str]:
    """Bind the dev lock to the model, routing, replay and timing implementations."""
    return {
        path.name: digest(path)
        for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
    }


def verify_inputs(workspace: Path, lock: dict) -> None:
    """Check that test uses the same split, prompts and parser archive as dev."""
    if (
        digest(workspace / "cis5300-m3-data.archive") != lock["m2_data_sha256"]
        or digest(workspace / "cis5300-m3-prompts.archive") != lock["prompts_sha256"]
    ):
        raise ValueError("M2 data or prompts differ from the dev lock")


def run_generation(args: argparse.Namespace, parser: AnswerParser) -> None:
    """Do one model-only pass, with atomic per-question generation rows."""
    locked = check_lock(args.output) if args.split == "test" else None
    if args.batch_size is None:
        args.batch_size = (
            locked["generation"][args.model]["batch_size"] if locked else 8
        )
    if not 0 <= args.shard < args.shards or args.batch_size < 1:
        raise ValueError("Invalid shard or batch size")
    if locked:
        verify_inputs(args.m3, locked)
    items = read_items(args.m3, args.split)
    model = Gemma(args.model, args.small if args.model == "1b" else args.large)
    probes = Probes(args.m3) if args.model == "1b" else None
    config = profile(model, parser, args.batch_size)
    if locked and (
        config != locked["generation"][args.model]
        or (probes and probes.hashes != locked["checkpoints"])
    ):
        raise ValueError("Runtime or checkpoint differs from the dev lock")
    folder = args.output / args.split / args.model
    folder.mkdir(parents=True, exist_ok=True)
    config_id = stable_hash("generation-config", json.dumps(config, sort_keys=True))
    manifest = args.output / f"{args.split}-{args.model}-profile-{args.shard}.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(
            f"Existing cache has a different generation profile: {manifest}"
        )
    atomic_json(manifest, config)
    existing = rows_by_id(folder)
    batches = range(0, len(items), args.batch_size)
    start = perf_counter()
    generated = 0
    for batch_index, offset in enumerate(batches):
        if batch_index % args.shards != args.shard:
            continue
        batch = items[offset : offset + args.batch_size]
        signatures = {
            row["id"]: stable_hash(
                config_id, json.dumps([row["id"], row["question"], offset, len(batch)])
            )
            for row in batch
        }
        if any(
            existing[key]["signature"] != sig
            for key, sig in signatures.items()
            if key in existing
        ):
            raise ValueError(
                f"Existing cache mismatch at {args.split} batch {batch_index}"
            )
        if signatures.keys() <= existing.keys():
            continue
        answers, step, lengths = model.generate(batch, probes)
        for index, (item, (tokens, output), length) in enumerate(
            zip(batch, answers, lengths, strict=True)
        ):
            key = item["id"]
            if key in existing:
                continue
            if probes and length != item["prompt_tokens"]:
                raise ValueError(f"M2 prompt token count differs for {key}")
            result = parser.result(item, output, tokens, model.eos)
            row = {
                "id": key,
                "signature": signatures[key],
                "prompt_tokens": length,
                "question": item["question"],
                "gold_answer": item["answer"],
                **result,
            }
            if step is not None:
                row["scores"] = step.scores[index]
            atomic_json(folder / f"{key}.json", row)
            generated += 1
        print(
            f"{args.split}/{args.model}/{args.shard} batch {batch_index}: "
            f"{generated} new rows in {perf_counter() - start:.1f}s",
            flush=True,
        )


def pilot(args: argparse.Namespace, parser: AnswerParser) -> None:
    """Verify capped greedy generation and M3 scores on dev before test."""
    items = read_items(args.m3, "dev")[: args.batch_size]
    model = Gemma(args.model, args.small if args.model == "1b" else args.large)
    probes = Probes(args.m3) if args.model == "1b" else None
    start = perf_counter()
    generated, step, lengths = model.generate(items, probes)
    seconds = perf_counter() - start
    summary = {
        "generation": profile(model, parser, args.batch_size),
        "n": len(items),
        "seconds": seconds,
        "completion_tokens": sum(len(tokens) for tokens, _ in generated),
        "max_completion_tokens": max(len(tokens) for tokens, _ in generated),
    }
    if probes:
        plain, _, _ = model.generate(items)
        if [tokens for tokens, _ in generated] != [tokens for tokens, _ in plain]:
            raise ValueError("Probe callback changed normal cached greedy generation")
        reference = probes.dev_reference()
        differences = []
        agreements = []
        single_matches = []
        for index, (row, (tokens, output)) in enumerate(
            zip(items, generated, strict=True)
        ):
            if lengths[index] != row["prompt_tokens"]:
                raise ValueError(f"Pilot prompt token mismatch for {row['id']}")
            result = parser.result(row, output, tokens, model.eos)
            agreements.append(
                {
                    "id": row["id"],
                    "same_output": output == row["output"],
                    "matches_label": bool(result["correct"]) == (not row["failure"]),
                    "matches_parsed": result["parsed_answer"] == row["parsed_answer"],
                }
            )
            if index in (0, 4):
                single, single_step, _ = model.generate([row], probes)
                single_plain, _, _ = model.generate([row])
                if single != single_plain:
                    raise ValueError(
                        f"Online singleton cache parity failed: {row['id']}"
                    )
                single_matches.append(
                    {"id": row["id"], "batched_vs_single": single == [generated[index]]}
                )
                differences.extend(
                    abs(single_step.scores[0][key] - reference[key][row["id"]])
                    for key in probes.runs
                )
            differences.extend(
                abs(step.scores[index][key] - reference[key][row["id"]])
                for key in probes.runs
            )
        summary.update(
            cache_token_parity=True,
            comparisons=agreements,
            singleton=single_matches,
            max_reference_score_error=max(differences),
            mean_reference_score_error=mean(differences),
        )
        if max(differences) > 0.02:
            raise ValueError(
                f"Pilot scores differ from M3 dev by up to {max(differences):.6g}"
            )
    elif args.batch_size > 8:
        summary["singleton"] = []
        for index in (0, 1):
            single, _, _ = model.generate([items[index]])
            summary["singleton"].append(
                {
                    "id": items[index]["id"],
                    "batched_vs_single": single == [generated[index]],
                }
            )
        if not all(row["batched_vs_single"] for row in summary["singleton"]):
            raise ValueError(
                "4B test-batch pilot disagrees with singleton greedy tokens"
            )
    atomic_json(args.output / f"pilot-{args.model}.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def lock_thresholds(args: argparse.Namespace) -> None:
    """Freeze all dev thresholds and cache profiles before test inference."""
    destination = args.output / "routing-lock.json"
    if destination.exists() or (args.output / "test").exists():
        raise ValueError("A dev lock or routing test already exists")
    profiles = {}
    for model in ("1b", "4b"):
        pilot_result = json.loads((args.output / f"pilot-{model}.json").read_text())
        profiles[model] = pilot_result["generation"]
    dev_profile = profiles["1b"]
    test_pilots = args.output / "test-batch-pilot"
    if test_pilots.is_dir():
        for model in profiles:
            alternative = json.loads((test_pilots / f"pilot-{model}.json").read_text())
            production = alternative["generation"]
            if {**production, "batch_size": profiles[model]["batch_size"]} != profiles[
                model
            ]:
                raise ValueError(
                    f"{model} test-batch pilot changed generation settings beyond batch size"
                )
            if alternative["n"] != production["batch_size"]:
                raise ValueError(f"Incomplete test-batch pilot for {model}")
            if model == "1b" and (
                not alternative["cache_token_parity"]
                or not all(row["matches_label"] for row in alternative["comparisons"])
            ):
                raise ValueError(
                    "1B test-batch pilot must reproduce the M2 pilot labels"
                )
            profiles[model] = production
    items = read_items(args.m3, "dev")
    cached = rows_by_id(args.output / "dev/1b")
    if cached.keys() != {row["id"] for row in items}:
        raise ValueError("Dev 1B generation cache must cover the full original split")
    manifests = list(args.output.glob("dev-1b-profile-*.json"))
    if not manifests or any(
        json.loads(path.read_text()) != dev_profile for path in manifests
    ):
        raise ValueError("Dev generation differs from the successful pilot")
    m2_agreement = {
        "n": len(items),
        "same_output": sum(
            cached[row["id"]]["output"] == row["output"] for row in items
        ),
        "same_parsed": sum(
            cached[row["id"]]["parsed_answer"] == row["parsed_answer"] for row in items
        ),
        "same_label": sum(
            cached[row["id"]]["correct"] == (not row["failure"]) for row in items
        ),
        "m2_correct": sum(not row["failure"] for row in items),
        "routing_correct": sum(row["correct"] for row in cached.values()),
    }
    probes = Probes(args.m3)
    reference = probes.dev_reference()
    thresholds = {}
    comparisons = {}
    for key in probes.runs:
        scores = {i: row["scores"][key] for i, row in cached.items()}
        if scores.keys() != reference[key].keys():
            raise ValueError(f"M3 dev IDs differ for {key}")
        thresholds[key] = {str(rate): cutoff(scores, rate) for rate in BUDGETS}
        comparisons[key] = {
            "max_score_error": max(
                abs(p - reference[key][i]) for i, p in scores.items()
            ),
            "decisions_match": {
                rate: sum(
                    upgrade(i, p, bound) == upgrade(i, reference[key][i], bound)
                    for i, p in scores.items()
                )
                for rate, bound in thresholds[key].items()
            },
        }
    if max(row["max_score_error"] for row in comparisons.values()) > 0.02:
        raise ValueError("Full dev online scores exceed the M3 parity tolerance")
    small = Gemma("1b", args.small)
    singleton_parity = []
    sample = sorted(
        items, key=lambda row: stable_hash("gsm8k-m4-dev-parity-v1", row["id"])
    )[:16]
    for item in sample:
        key = item["id"]
        answers, step, lengths = small.generate([item], probes, prefill_only=True)
        if answers or lengths != [item["prompt_tokens"]]:
            raise ValueError(f"Online prefill verification failed for {key}")
        score = step.scores[0]
        singleton_parity.append(
            {
                "id": key,
                "max_m3_score_error": max(
                    abs(p - reference[run][key]) for run, p in score.items()
                ),
                "max_batched_score_error": max(
                    abs(p - cached[key]["scores"][run]) for run, p in score.items()
                ),
                "m3_decision_agreements": sum(
                    upgrade(key, p, bound) == upgrade(key, reference[run][key], bound)
                    for run, p in score.items()
                    for bound in thresholds[run].values()
                ),
                "batched_decision_agreements": sum(
                    upgrade(key, p, bound)
                    == upgrade(key, cached[key]["scores"][run], bound)
                    for run, p in score.items()
                    for bound in thresholds[run].values()
                ),
                "decisions": len(score) * len(BUDGETS),
            }
        )
    with_m2 = args.m3 / "cis5300-m3-data.archive"
    lock = {
        "split": "GSM8K dev",
        "n_dev": len(items),
        "budgets_pct": BUDGETS,
        "main_budget_pct": MAIN_BUDGET,
        "seeds": SEEDS,
        "probes": PROBES,
        "generation": profiles,
        "dev_generation": dev_profile,
        "m2_data_sha256": digest(with_m2),
        "prompts_sha256": digest(args.m3 / "cis5300-m3-prompts.archive"),
        "pos_weight": probes.pos_weight,
        "probe_float32_matmul_precision": "high",
        "sae_encoder_minimum_matmul_rows": 8,
        "checkpoints": probes.hashes,
        "thresholds": thresholds,
        "tie_rule": "Highest failure probability first. For exact ties, ascending SHA-256 of gsm8k-m4-tie-v1:<id>.",
        "m2_dev_agreement": m2_agreement,
        "m3_dev_parity": comparisons,
        "singleton_dev_parity": singleton_parity,
        "code_sha256": code_hashes(),
        "random_salt": RANDOM_SALT,
        "primary_comparisons": "Each router vs matched random and all router pairs at dev target 25%.",
        "bootstrap": {"question_resamples": 10000, "seed": 5300, "alpha": 0.05},
    }
    atomic_json(destination, lock)
    print(json.dumps(m2_agreement), flush=True)


def main() -> None:
    """Dispatch a fixed protocol step."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("pilot", "generate", "lock", "benchmark"))
    cli.add_argument("--m3", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--small", type=Path, required=True)
    cli.add_argument("--large", type=Path, required=True)
    cli.add_argument("--model", choices=("1b", "4b"), default="1b")
    cli.add_argument("--split", choices=("dev", "test"), default="dev")
    cli.add_argument("--batch-size", type=int)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    parser = AnswerParser(args.m3, args.output)
    if args.stage == "lock":
        lock_thresholds(args)
    elif args.stage == "pilot":
        if args.batch_size is None:
            args.batch_size = 8
        pilot(args, parser)
    elif args.stage == "generate":
        run_generation(args, parser)
    else:
        from timing import benchmark

        benchmark(args, parser)


if __name__ == "__main__":
    main()
