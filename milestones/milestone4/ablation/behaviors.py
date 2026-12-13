"""GSM8K behavior annotation, feature selection, and paired SAE interventions."""

import argparse
import json
import importlib.util
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ablation_runner", HERE / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
BEHAVIORS = ("C", "A", "B")
KNOWN = {
    "gsm8k-test-00374",
    "gsm8k-test-01029",
    "gsm8k-test-00243",
    "gsm8k-test-00031",
    "gsm8k-test-00060",
    "gsm8k-test-00788",
    "gsm8k-dev-04216",
    "gsm8k-dev-02111",
}
SEED = 5300


def read_annotations(path, expected, key, values):
    labels = run.load(path)
    if set(labels) != set(expected):
        raise ValueError(f"{path}: annotation coverage differs from the packet")
    for identity, entry in labels.items():
        state = entry.get(key)
        if (
            key not in entry
            or not any(state is value for value in values)
            or not isinstance(entry.get("evidence"), str)
        ):
            raise ValueError(f"{path}: invalid annotation for {identity}")
        if state is not False and not entry["evidence"].strip():
            raise ValueError(f"{path}: missing evidence for {identity}")
    return labels


def opportunities(out, split, items):
    keys = [f"{row['id']}/{b}" for row in items for b in BEHAVIORS]
    labels = read_annotations(
        out / f"{split}-opportunities.json", keys, "eligible", (True, False)
    )
    return {
        b: {row["id"] for row in items if labels[f"{row['id']}/{b}"]["eligible"]}
        for b in BEHAVIORS
    }


def blind(out, split, records):
    rng = random.Random(SEED)
    rng.shuffle(records)
    mapping = {}
    packet = {}
    for index, (key, behavior, condition, output) in enumerate(records):
        identity = f"{split}-{index:06}"
        mapping[identity] = [key, behavior, condition]
        packet[identity] = dict(id=key, behavior=behavior, output=output)
    write_once(out / f"{split}-answer-key.json", mapping)
    write_once(out / f"{split}-answer-packet.json", packet)


def write_once(path, data):
    if path.exists() and run.load(path) != data:
        raise ValueError(f"Locked input or artifact changed: {path}")
    run.atomic_json(path, data)


def inputs_manifest():
    return {
        name: run.digest(run.M3_ROOT / name)
        for name in ("cis5300-m3-data.archive", "cis5300-m3-prompts.archive")
    }


def code_manifest():
    paths = [
        Path(__file__),
        HERE / "run.py",
        HERE / "BEHAVIORS.md",
        *(HERE.parent / "routing").glob("*.py"),
    ]
    return {
        path.name if path.parent == HERE else f"routing/{path.name}": run.digest(path)
        for path in paths
    }


def annotations(out, split, suffix="labels"):
    mapping = run.load(out / f"{split}-answer-key.json")
    labels = read_annotations(
        out / f"{split}-{suffix}.json", mapping, "error", (True, False, None)
    )
    return {tuple(key): labels[identity]["error"] for identity, key in mapping.items()}


def sae_checkpoint():
    _, config, state = run.checkpoint()
    if config["weight"] != 10:
        raise ValueError(f"Expected SAE lambda=10, found {config['weight']}")
    sae = (
        run.SAE(
            {
                key[4:].lower(): value
                for key, value in state.items()
                if key.startswith("sae.")
            }
        )
        .cuda()
        .eval()
    )
    return config, state, sae


def train_activation(out, items):
    """Prepare or load the label-independent activation bitmap."""
    path = out / "train-activation.npz"
    _, configs = run.selected_runs(run.M3_ROOT)
    checkpoint = configs[run.KEY]["checkpoint_sha256"]
    ids = [row["id"] for row in items]
    provenance = dict(
        checkpoint=checkpoint,
        inputs=inputs_manifest(),
        encoder=code_manifest(),
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if (
                cache["ids"].tolist() != ids
                or json.loads(cache["provenance"].item()) != provenance
            ):
                raise ValueError("Train activation cache provenance differs")
            packed = cache["packed"]
        active = np.unpackbits(packed, axis=1).astype(bool)
    else:
        config, state, sae = sae_checkpoint()
        probe = run.RiskProbe(state, config).cuda().eval()
        rows, values, _, _ = run.archived("train", sae, probe)
        if [row["id"] for row in rows] != ids:
            raise ValueError("Archived activation order differs from prompts")
        active = (values > 0).cpu().numpy()
        assert active.shape == (6726, 16384)
        with NamedTemporaryFile(dir=out, suffix=".npz") as stream:
            np.savez_compressed(
                stream,
                ids=ids,
                packed=np.packbits(active, axis=1),
                provenance=json.dumps(provenance, sort_keys=True),
            )
            stream.flush()
            path.hardlink_to(stream.name)
    assert active.shape == (6726, 16384)
    return checkpoint, active


def select(out, items):
    eligible = opportunities(out, "train", items)
    labels = annotations(out, "train")
    checkpoint, active = train_activation(out, items)
    rows = items
    targets = {"C": [801], "A": [], "B": []}
    for behavior in BEHAVIORS:
        codes = [labels.get((row["id"], behavior, "original")) for row in rows]
        matched = np.array([code is True for code in codes])
        comparison = np.array([code is False for code in codes])
        hits = active[matched].sum(axis=0)
        misses = active[comparison].sum(axis=0)
        gaps = hits / max(matched.sum(), 1) - misses / max(comparison.sum(), 1)
        order = np.lexsort((np.arange(len(hits)), -hits, -gaps))
        if matched.any() and comparison.any():
            for latent in order:
                if hits[latent] < 10 or gaps[latent] <= 0:
                    continue
                if behavior == "C":
                    if latent == 801:
                        continue
                    mask = np.array([row["id"] in eligible[behavior] for row in rows])
                    first, second = active[mask, 801], active[mask, latent]
                    if (first & second).sum() / (first | second).sum() > 0.8:
                        continue
                targets[behavior].append(int(latent))
                break
        write_once(
            out / f"train-{behavior}-ranking.json",
            dict(
                eligible=len(eligible[behavior]),
                errors=int(matched.sum()),
                no_error=int(comparison.sum()),
                ranking=[
                    [int(i), int(hits[i]), int(misses[i]), float(gaps[i])]
                    for i in order
                ],
            ),
        )
    write_once(
        out / "selection.json",
        dict(
            targets=targets,
            checkpoint=checkpoint,
            activation=run.digest(out / "train-activation.npz"),
            inputs=inputs_manifest(),
            code=code_manifest(),
            labels=run.digest(out / "train-labels.json"),
            opportunities=run.digest(out / "train-opportunities.json"),
        ),
    )
    print(targets, flush=True)


def definitions(selection):
    targets = selection["targets"]
    singles = {str(i): (i,) for ids in targets.values() for i in ids}
    if len(targets["C"]) == 2:
        singles["joint"] = tuple(targets["C"])
    return singles


def effective(condition, active, conditions):
    if condition == "reconstruction":
        return condition
    enabled = [i for i in conditions[condition] if i in active]
    if not enabled:
        return "reconstruction"
    return str(enabled[0]) if len(enabled) == 1 else condition


def cache_path(out, split, key, condition):
    return out / split / condition / f"{key}.json"


def scan(out, split, items, model, sae, config, selection, eligible):
    active = {}
    ids = sorted({i for group in selection["targets"].values() for i in group})
    for item in items:
        inputs = model.tokenize([item])
        assert inputs["input_ids"].shape[1] == item["prompt_tokens"]
        observed = []
        handle = run.hook(model, sae, inputs, None, observed, scan=True)
        try:
            model.model.model(**inputs, use_cache=True)
        finally:
            handle.remove()
        active[item["id"]] = [i for i in ids if observed[0][0, i]]
    write_once(out / f"{split}-activation.json", active)
    conditions = definitions(selection)
    jobs = required_jobs(items, active, eligible, conditions)
    old = out.parent / "attribution"
    old_lock = old / "experiment-lock.json"
    if old_lock.exists():
        prior = run.load(old_lock)["experiment"]
        if (
            prior["selection"]["checkpoint"] == selection["checkpoint"]
            and prior["data"] == selection["inputs"]["cis5300-m3-data.archive"]
            and prior["prompts"] == selection["inputs"]["cis5300-m3-prompts.archive"]
            and prior["layer"] == run.LAYER
            and prior["position"] == "last prompt token"
            and run.load(old / f"{split}-generation.json") == config
        ):
            for key, condition in jobs:
                source = cache_path(old, split, key, condition)
                dest = cache_path(out, split, key, condition)
                if (
                    condition in ("801", "reconstruction")
                    and source.exists()
                    and not dest.exists()
                ):
                    assert run.load(source)["id"] == key
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.hardlink_to(source)
    print(
        dict(
            eligible={b: len(eligible[b]) for b in BEHAVIORS},
            active={i: sum(i in v for v in active.values()) for i in ids},
            both=sum(
                effective("joint", v, conditions) == "joint" for v in active.values()
            )
            if "joint" in conditions
            else 0,
            cached=sum(cache_path(out, split, *job).exists() for job in jobs),
            jobs=len(jobs),
        ),
        flush=True,
    )


def required_jobs(items, active, eligible, conditions):
    opportunity = set.union(*eligible.values())
    jobs = []
    for row in items:
        key = row["id"]
        if key in opportunity or active[key]:
            jobs.append((key, "reconstruction"))
        jobs.extend(
            (key, name)
            for name in conditions
            if effective(name, active[key], conditions) == name
        )
    return jobs


def pilot(out, items, active, conditions, generate):
    groups = {}
    rng = random.Random(SEED)
    shuffled = rng.sample(items, len(items))
    group_ids = conditions.get("joint", (801,))
    for item in shuffled:
        signature = tuple(i for i in group_ids if i in active[item["id"]])
        groups.setdefault(signature, []).append(item)
    chosen = []
    while len(chosen) < min(32, len(items)):
        for group in groups.values():
            if group and len(chosen) < 32:
                chosen.append(group.pop())
    checks = []
    for item in chosen:
        key = item["id"]
        baseline = generate(item, "reconstruction")
        results = {"reconstruction": baseline}
        for name, indices in conditions.items():
            actual = generate(item, indices)
            reference = effective(name, active[key], conditions)
            if reference != name:
                assert actual["token_sha256"] == results[reference]["token_sha256"]
            results[name] = actual
        for name, result in results.items():
            path = cache_path(out, "dev", key, name)
            if path.exists():
                assert run.load(path)["token_sha256"] == result["token_sha256"]
            if (
                name == "reconstruction"
                or effective(name, active[key], conditions) == name
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    run.atomic_json(path, result)
            checks.append([key, name, result["seconds"]])
    run.atomic_json(out / "dev-pilot.json", dict(passed=True, checks=checks))


def schedule(out, split, items, jobs, workers):
    if not 1 <= workers <= 5:
        raise ValueError("Use between one and five workers")
    lengths = {row["id"]: row["generated_tokens"] + 16 for row in items}
    pending = [job for job in jobs if not cache_path(out, split, *job).exists()]
    queues = [[] for _ in range(workers)]
    loads = [0] * workers
    for job in sorted(pending, key=lambda job: -lengths[job[0]]):
        worker = min(range(workers), key=loads.__getitem__)
        queues[worker].append(job)
        loads[worker] += lengths[job[0]]
    run.atomic_json(out / f"{split}-queue.json", queues)
    print(dict(split=split, remaining=len(pending), tokens_by_worker=loads), flush=True)


def comparisons(selection):
    targets = selection["targets"]
    pairs = [("C", str(i), "reconstruction") for i in targets["C"]]
    if len(targets["C"]) == 2:
        pairs.extend(
            [
                ("C", "joint", "reconstruction"),
                *(("C", "joint", str(i)) for i in targets["C"]),
            ]
        )
    pairs.extend((b, str(i), "reconstruction") for b in ("A", "B") for i in targets[b])
    return pairs


def review_packet(out, split, eligible, selection, active, conditions):
    mapping = run.load(out / f"{split}-answer-key.json")
    packet = run.load(out / f"{split}-answer-packet.json")
    labels = annotations(out, split)
    ids = {tuple(key): identity for identity, key in mapping.items()}
    changed, others = set(), set()
    for b, trial, control in comparisons(selection):
        for key in eligible[b]:
            pair = tuple(
                sorted(
                    (key, b, effective(name, active[key], conditions))
                    for name in (trial, control)
                )
            )
            (changed if labels[pair[0]] != labels[pair[1]] else others).add(pair)
    pool = sorted(others - changed)
    sampled = random.Random(SEED).sample(pool, (len(pool) + 9) // 10)
    reviewed = {ids[k] for pair in changed.union(sampled) for k in pair}
    write_once(
        out / f"{split}-review-packet.json", {i: packet[i] for i in sorted(reviewed)}
    )


def pair_stats(delta, question_indices, weights):
    if not len(delta):
        return dict(n=0, improved=0, worsened=0, delta_pp=None, ci95_pp=None, p=None)
    changes = np.array(delta, dtype=int)
    good, bad = int((changes == 1).sum()), int((changes == -1).sum())
    counts = weights[:, question_indices]
    denominators = counts.sum(axis=1)
    usable = denominators > 0
    draws = counts[:, changes == 1].sum(axis=1) - counts[:, changes == -1].sum(axis=1)
    interval = np.quantile(100 * draws[usable] / denominators[usable], [0.025, 0.975])
    return dict(
        n=len(changes),
        improved=good,
        worsened=bad,
        delta_pp=100 * (good - bad) / len(changes),
        ci95_pp=interval.tolist(),
        p=binomtest(good, good + bad).pvalue if good + bad else 1.0,
    )


def report(out, split, items, eligible, selection, active, conditions):
    review_packet(out, split, eligible, selection, active, conditions)
    mapping = run.load(out / f"{split}-answer-key.json")
    packet = run.load(out / f"{split}-review-packet.json")
    primary = run.load(out / f"{split}-labels.json")
    review = read_annotations(
        out / f"{split}-review-labels.json", packet, "error", (True, False, None)
    )
    disputes = {key for key in review if review[key]["error"] != primary[key]["error"]}
    adjudicated = read_annotations(
        out / f"{split}-adjudicated.json", disputes, "error", (True, False, None)
    )
    labels = {
        tuple(key): adjudicated.get(i, primary[i])["error"]
        for i, key in mapping.items()
    }
    records = []
    summary = {}
    index_by_id = {r["id"]: i for i, r in enumerate(items)}
    weights = (
        np.random.default_rng(SEED)
        .multinomial(len(items), np.full(len(items), 1 / len(items)), 10000)
        .astype(np.int16)
    )

    def stats(rows, values):
        return pair_stats(values, [index_by_id[r["id"]] for r in rows], weights)

    for b, trial, control in comparisons(selection):
        rows = []
        for item in items:
            key = item["id"]
            if (
                control != "reconstruction"
                and effective("joint", active[key], conditions) != "joint"
            ):
                continue
            left, right = [
                effective(name, active[key], conditions) for name in (control, trial)
            ]
            files = [cache_path(out, split, key, name) for name in (left, right)]
            answers = [run.load(path) if path.exists() else None for path in files]
            accuracy = (
                (int(answers[1]["correct"]) - int(answers[0]["correct"]))
                if all(answers)
                else 0
            )
            before, after = [labels.get((key, b, name)) for name in (left, right)]
            original = labels.get((key, b, "original"))
            rows.append(
                dict(
                    id=key,
                    behavior=b,
                    trial=trial,
                    control=control,
                    eligible=key in eligible[b],
                    active=left != right,
                    before=before,
                    after=after,
                    original=original,
                    accuracy=accuracy,
                    repaired_original=bool(
                        original is True
                        and item["failure"]
                        and before is True
                        and after is False
                        and control == "reconstruction"
                        and accuracy == 1
                    ),
                )
            )
        records.extend(rows)
        for subset, scope in (
            ("all", rows),
            ("unseen_examples", [r for r in rows if r["id"] not in KNOWN]),
        ):
            slice_rows = [r for r in scope if r["eligible"]]
            judged = [
                r
                for r in slice_rows
                if r["before"] is not None and r["after"] is not None
            ]
            summary[f"{b}/{trial}/{control}/{subset}"] = dict(
                eligible=len(slice_rows),
                active=sum(r["active"] for r in slice_rows),
                unknown_before=sum(r["before"] is None for r in slice_rows),
                unknown_after=sum(r["after"] is None for r in slice_rows),
                behavior=stats(
                    judged, [int(r["before"]) - int(r["after"]) for r in judged]
                ),
                accuracy_slice=stats(slice_rows, [r["accuracy"] for r in slice_rows]),
                accuracy_all=stats(scope, [r["accuracy"] for r in scope]),
                original_repairs=sum(r["repaired_original"] for r in slice_rows),
            )
    secondary = sorted(
        [
            (value["behavior"]["p"], key)
            for key, value in summary.items()
            if key.endswith("/reconstruction/unseen_examples")
            and not key.startswith("C/801/")
            and value["behavior"]["p"] is not None
        ]
    )
    adjusted = 0
    for index, (p_value, key) in enumerate(secondary):
        adjusted = max(adjusted, min(1.0, (len(secondary) - index) * p_value))
        summary[key]["holm_p"] = adjusted
    write_once(out / f"{split}-paired.json", records)
    write_once(
        out / f"{split}-report.json",
        dict(
            n=len(items),
            reviewed=len(review),
            disputes=len(disputes),
            comparisons=summary,
        ),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "questions",
            "answers",
            "select",
            "train-activation",
            "scan",
            "pilot",
            "schedule",
            "generate",
            "review",
            "report",
            "lock",
        ),
    )
    parser.add_argument("split", choices=("train", "dev", "test"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    out, split, phase = args.out, args.split, args.phase
    out.mkdir(parents=True, exist_ok=True)
    if (
        (phase in ("select", "train-activation") and split != "train")
        or (
            split == "train"
            and phase not in ("questions", "answers", "select", "train-activation")
        )
        or (phase in ("pilot", "lock") and split != "dev")
    ):
        parser.error("Invalid phase for split")
    lock = run.load(out / "experiment-lock.json") if split == "test" else None
    selection = run.load(out / "selection.json") if split != "train" else None
    if selection and (
        selection["code"] != code_manifest()
        or selection["inputs"] != inputs_manifest()
        or selection["activation"] != run.digest(out / "train-activation.npz")
        or selection["labels"] != run.digest(out / "train-labels.json")
        or selection["opportunities"] != run.digest(out / "train-opportunities.json")
    ):
        raise ValueError("Train lock inputs changed")
    if lock and (
        lock["selection"] != selection
        or any(run.digest(out / name) != digest for name, digest in lock["dev"].items())
    ):
        raise ValueError("Dev lock inputs changed")
    items = run.read_items(run.M3_ROOT, split)
    if phase == "questions":
        write_once(
            out / f"{split}-question-packet.json",
            {r["id"]: r["question"] for r in items},
        )
        return
    if phase == "train-activation":
        checkpoint, active = train_activation(out, items)
        valid = np.array([row["parse_ok"] and not row["truncated"] for row in items])
        wrong = np.array([bool(row["failure"]) for row in items])
        print(
            dict(
                checkpoint=checkpoint,
                shape=active.shape,
                active_801_wrong=int(active[valid & wrong, 801].sum()),
                active_801_correct=int(active[valid & ~wrong, 801].sum()),
            ),
            flush=True,
        )
        return
    eligible = opportunities(out, split, items)
    if phase == "select":
        select(out, items)
        return
    if split == "train":
        blind(
            out,
            split,
            [
                (r["id"], b, "original", r["output"])
                for r in items
                for b in BEHAVIORS
                if r["id"] in eligible[b]
            ],
        )
        return

    conditions = definitions(selection)
    if phase != "scan":
        active = run.load(out / f"{split}-activation.json")
        jobs = required_jobs(items, active, eligible, conditions)
    if phase == "schedule":
        schedule(out, split, items, jobs, args.workers)
        return
    if phase == "answers":
        for job in jobs:
            if not cache_path(out, split, *job).exists():
                raise ValueError(f"Missing generation: {job}")
        records = []
        for item in items:
            key = item["id"]
            for b in BEHAVIORS:
                if key not in eligible[b]:
                    continue
                records.append((key, b, "original", item["output"]))
                names = {
                    effective(name, active[key], conditions) for name in conditions
                }
                names.add("reconstruction")
                for name in sorted(names):
                    answer = run.load(cache_path(out, split, key, name))
                    records.append((key, b, name, answer["output"]))
        blind(out, split, records)
        return
    if phase == "review":
        review_packet(out, split, eligible, selection, active, conditions)
        return
    if phase == "report":
        report(out, split, items, eligible, selection, active, conditions)
        return
    if phase == "lock":
        assert run.load(out / "dev-pilot.json")["passed"]
        required = (
            "opportunities",
            "generation",
            "pilot",
            "labels",
            "review-labels",
            "adjudicated",
            "report",
        )
        write_once(
            out / "experiment-lock.json",
            dict(
                selection=selection,
                generation=run.load(out / "dev-generation.json"),
                dev={
                    f"dev-{name}.json": run.digest(out / f"dev-{name}.json")
                    for name in required
                },
            ),
        )
        return

    config, _, sae = sae_checkpoint()
    if config["checkpoint_sha256"] != selection["checkpoint"]:
        raise ValueError("Checkpoint differs from selection")
    model = run.Gemma("1b", run.M3_ROOT / "gemma-mirror")
    answer_parser = run.AnswerParser(run.M3_ROOT, out)
    profile = run.profile(model, answer_parser, 1)
    if lock and profile != lock["generation"]:
        raise ValueError("Generation configuration differs from dev")
    write_once(out / f"{split}-generation.json", profile)

    def generate(row, condition):
        return run.generate(model, sae, answer_parser, row, condition)

    if phase == "scan":
        scan(out, split, items, model, sae, profile, selection, eligible)
        return
    if phase == "pilot":
        start = perf_counter()
        pilot(out, items, active, conditions, generate)
        print(dict(pilot_seconds=perf_counter() - start), flush=True)
        return
    if split == "dev" and not run.load(out / "dev-pilot.json")["passed"]:
        raise ValueError("Dev generation requires a passing pilot")
    queues = run.load(out / f"{split}-queue.json")
    if len(queues) != args.workers or not 0 <= args.worker < args.workers <= 5:
        raise ValueError("Worker count differs from schedule")
    pending = set(jobs)
    by_id = {r["id"]: r for r in items}
    for index, (key, name) in enumerate(queues[args.worker], 1):
        if (key, name) not in pending:
            raise ValueError(f"Unexpected queue entry: {(key, name)}")
        path = cache_path(out, split, key, name)
        if not path.exists():
            condition = name if name == "reconstruction" else conditions[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            run.atomic_json(path, generate(by_id[key], condition))
        if index % 25 == 0 or index == len(queues[args.worker]):
            print(dict(split=split, worker=args.worker, completed=index), flush=True)


if __name__ == "__main__":
    main()
