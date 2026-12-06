"""Measure batch-one online routing on one GPU with synchronized requests."""

import gc
import json
from time import perf_counter

import torch
from protocol import MAIN_BUDGET, PROBES, SEEDS, atomic_json, digest, stable_hash

from inference import Gemma, Probes

TIMING_COUNT = 48
WARMUPS = 3
SEED = SEEDS[0]


def benchmark(args, parser) -> None:
    """Measure the same fixed question sample for each main-budget policy."""
    from run import check_lock, profile, read_items, verify_inputs

    lock = check_lock(args.output)
    verify_inputs(args.m3, lock)
    bank = read_items(args.m3, "test")
    selected = sorted(
        bank, key=lambda row: stable_hash("gsm8k-m4-timing-v1", row["id"])
    )
    sample = selected[:TIMING_COUNT]
    warmups = selected[TIMING_COUNT : TIMING_COUNT + WARMUPS]
    timing = args.output / "timing"
    timing.mkdir(exist_ok=True)
    provenance = {
        "gpu": torch.cuda.get_device_name(),
        "seed": SEED,
        "budget_pct": MAIN_BUDGET,
        "batch_size": 1,
        "timing_ids": [row["id"] for row in sample],
        "warmup_ids": [row["id"] for row in warmups],
        "strategy_order": ["1b-only", "4b-only", *PROBES],
        "memory": "PyTorch max_memory_allocated within each synchronized request, including resident weights",
        "resident_models": "One for each baseline, both models and one probe for each router",
        "lock_sha256": digest(args.output / "routing-lock.json"),
    }
    for strategy in provenance["strategy_order"]:
        output = timing / f"{strategy}.json"
        if output.exists():
            previous = json.loads(output.read_text())
            if (
                previous["provenance"] != provenance
                or [row["id"] for row in previous["rows"]] != provenance["timing_ids"]
            ):
                raise ValueError(f"Timing cache mismatch for {strategy}")
            continue
        router = strategy in PROBES
        small = Gemma("1b", args.small) if strategy != "4b-only" else None
        large = Gemma("4b", args.large) if strategy != "1b-only" else None
        for name, model in (("1b", small), ("4b", large)):
            if (
                model
                and profile(model, parser, lock["generation"][name]["batch_size"])
                != lock["generation"][name]
            ):
                raise ValueError(f"Timing {name} model differs from dev lock")
        key = f"{strategy}/{SEED}"
        probes = Probes(args.m3, [key]) if router else None
        threshold = lock["thresholds"][key][str(MAIN_BUDGET)] if router else None
        if probes and probes.hashes[key] != lock["checkpoints"][key]:
            raise ValueError("Timing checkpoint differs from dev lock")
        results = []
        for index, row in enumerate([*warmups, *sample]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            start = perf_counter()
            step = None
            prefill = probe_time = 0.0
            if small:
                answers, step, _ = small.generate([row], probes, threshold, timed=True)
                prefill = step.prefill_seconds
                probe_time = step.probe_seconds
            escalated = not small or not answers
            if escalated:
                answers, _, _ = large.generate([row])
            tokens, output_text = answers[0]
            answer = parser.result(
                row, output_text, tokens, (large if escalated else small).eos
            )
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if index >= WARMUPS:
                result = {
                    "id": row["id"],
                    "escalated": escalated,
                    "prefill_1b_s": prefill,
                    "probe_s": probe_time,
                    "final_generation_and_overhead_s": elapsed - prefill - probe_time,
                    "elapsed_s": elapsed,
                    "start_allocated_bytes": resident,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    **answer,
                }
                if router:
                    result["risk"] = step.scores[0][key]
                results.append(result)
            print(
                f"timing {strategy} {index + 1}/{len(sample) + WARMUPS} {elapsed:.2f}s",
                flush=True,
            )
        atomic_json(output, {"provenance": provenance, "rows": results})
        del small, large, model, probes, step
        gc.collect()
        torch.cuda.empty_cache()
