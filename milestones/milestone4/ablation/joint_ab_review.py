"""Build blinded review packets and score the locked A/B joint interventions."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np

from behaviors import pair_stats, run, write_once
from joint_ab import BEHAVIORS, record

SEED = 5300


def identity(key: str, behavior: str, output: str) -> str:
    """Share the same judgment for identical solution text on the same question."""
    return hashlib.sha256(f"{key}\0{behavior}\0{output}".encode()).hexdigest()[:24]


def build(old: Path, out: Path) -> tuple[dict, dict, dict]:
    """Collect available outputs and carry forward exact-text judgments."""
    lock = run.load(out / "lock.json")
    assert run.digest(old / "test-opportunities.json") == lock["test_opportunities"]
    opportunity = run.load(old / "test-opportunities.json")
    questions = run.load(old / "test-question-packet.json")
    prior = run.load(old / "test-answer-packet.json")
    first = run.load(old / "test-labels.json")
    adjudicated = run.load(old / "test-adjudicated.json")
    by_text, overrides = {}, {}
    for key, row in prior.items():
        text_id = identity(row["id"], row["behavior"], row["output"])
        by_text.setdefault(text_id, []).append(first[key])
        if key in adjudicated:
            overrides.setdefault(text_id, []).append(adjudicated[key])

    packet, inherited, rows = {}, {}, {}
    for key, design in run.load(out / "design.json").items():
        base_path = record(out, key, "reconstruction")
        if not base_path.exists():
            continue
        baseline = run.load(base_path)
        for trial, condition in design.items():
            path = record(out, key, condition)
            if not path.exists():
                continue
            answer = baseline if path == base_path else run.load(path)
            ids = {}
            for behavior in lock.get("behaviors", BEHAVIORS):
                if not opportunity[f"{key}/{behavior}"]["eligible"]:
                    continue
                pair = []
                for response in (baseline, answer):
                    response_text = response["output"]
                    label_id = identity(key, behavior, response_text)
                    old_labels = overrides.get(label_id, by_text.get(label_id, []))
                    if (
                        old_labels
                        and len({entry["error"] for entry in old_labels}) == 1
                    ):
                        inherited[label_id] = old_labels[0]
                    packet[label_id] = dict(
                        question=questions[key], behavior=behavior, output=response_text
                    )
                    pair.append(label_id)
                ids[behavior] = pair
            rows[f"{key}/{trial}"] = dict(
                id=key,
                trial=trial,
                effective=condition,
                labels=ids,
                before=baseline["correct"],
                after=answer["correct"],
                parse_ok=[baseline["parse_ok"], answer["parse_ok"]],
                truncated=[baseline["truncated"], answer["truncated"]],
            )
    return packet, inherited, rows


def load_review(out: Path, name: str) -> dict:
    """Merge review batches and reject conflicting duplicate judgments."""
    labels = {}
    for path in sorted(out.glob(f"{name}-labels-*.json")):
        for key, value in run.load(path).items():
            if value["error"] not in (True, False, None) or not value.get("evidence"):
                raise ValueError(f"Malformed judgment: {path} {key}")
            if key in labels and labels[key]["error"] != value["error"]:
                raise ValueError(f"Conflicting judgments: {key}")
            labels[key] = value
    return labels


def prepare_review(old: Path, out: Path, lane: str, batch: str) -> None:
    """Export a condition-blind primary, independent, or dispute packet."""
    packet, inherited, rows = build(old, out)
    primary = load_review(out, "primary")
    if lane == "primary":
        selected = set(packet) - set(primary) - set(inherited)
    else:
        assert (out / "generation-complete.json").exists() and set(packet) <= set(
            primary
        ) | set(inherited)
        labels = inherited | primary
        changed, others = set(), set()
        for row in rows.values():
            for pair in row["labels"].values():
                pair = tuple(sorted(pair))
                differing = labels[pair[0]]["error"] != labels[pair[1]]["error"]
                (changed if differing else others).add(pair)
        pool = sorted(others - changed)
        sampled = random.Random(SEED).sample(pool, (len(pool) + 9) // 10)
        selected = {i for pair in changed.union(sampled) for i in pair} & set(packet)
        write_once(out / "independent-required.json", sorted(selected))
        reviews = load_review(out, "independent")
        if lane == "independent":
            selected -= set(reviews)
        else:
            assert selected <= set(reviews)
            selected = {
                i for i in selected if reviews[i]["error"] != labels[i]["error"]
            }
            write_once(out / "adjudication-required.json", sorted(selected))
            selected -= set(load_review(out, "adjudication"))
    keys = sorted(selected)
    random.Random(SEED).shuffle(keys)
    write_once(out / f"{lane}-packet-{batch}.json", {i: packet[i] for i in keys})
    print(dict(lane=lane, pending=len(keys), eligible_pairs=len(rows)), flush=True)


def score(old: Path, out: Path) -> None:
    """Evaluate all six conditions using the same paired bootstrap draws."""
    packet, inherited, rows = build(old, out)
    primary = load_review(out, "primary")
    independent = load_review(out, "independent")
    adjudicated = load_review(out, "adjudication")
    assert set(run.load(out / "independent-required.json")) <= set(independent)
    assert set(run.load(out / "adjudication-required.json")) <= set(adjudicated)
    lock = run.load(out / "lock.json")
    assert len(rows) == 1319 * len(lock["selection"]) and set(packet) <= set(
        primary
    ) | set(inherited)
    labels = inherited | primary | adjudicated
    order = {k: i for i, k in enumerate(sorted({r["id"] for r in rows.values()}))}
    n = len(order)
    weights = (
        np.random.default_rng(SEED)
        .multinomial(n, np.full(n, 1 / n), 10_000)
        .astype(np.int16)
    )

    def stats(records: list, delta) -> dict:
        return pair_stats(
            [delta(r) for r in records], [order[r["id"]] for r in records], weights
        )

    for row in rows.values():
        row["behavior"] = {
            b: [labels[i]["error"] for i in pair] for b, pair in row["labels"].items()
        }
    report = {}
    for trial in lock["selection"]:
        condition = [r for r in rows.values() if r["trial"] == trial]
        for scope in ("all", "exclude_known"):
            subset = [
                r
                for r in condition
                if scope == "all" or r["id"] not in lock["exclusions"]
            ]
            metrics = {}
            for behavior in lock.get("behaviors", BEHAVIORS):
                eligible = [r for r in subset if behavior in r["behavior"]]
                judgeable = [r for r in eligible if None not in r["behavior"][behavior]]
                paired = stats(
                    judgeable,
                    lambda r: (
                        int(r["behavior"][behavior][1])
                        - int(r["behavior"][behavior][0])
                    ),
                )
                paired["introduced"] = paired.pop("improved")
                paired["resolved"] = paired.pop("worsened")
                paired["error_delta_pp"] = paired.pop("delta_pp")
                shared = [
                    r
                    for r in judgeable
                    if all(b in r["behavior"] for b in lock.get("behaviors", BEHAVIORS))
                ]
                metrics[behavior] = {
                    **paired,
                    "eligible": len(eligible),
                    "both_opportunities": stats(
                        shared,
                        lambda r: (
                            int(r["behavior"][behavior][1])
                            - int(r["behavior"][behavior][0])
                        ),
                    ),
                    "accuracy": stats(
                        eligible, lambda r: int(r["after"]) - int(r["before"])
                    ),
                    "unknown_before": sum(
                        r["behavior"][behavior][0] is None for r in eligible
                    ),
                    "unknown_after": sum(
                        r["behavior"][behavior][1] is None for r in eligible
                    ),
                    "resolved_error_and_answer_corrected": [
                        r["id"]
                        for r in judgeable
                        if r["behavior"][behavior] == [True, False]
                        and not r["before"]
                        and r["after"]
                    ],
                    "new_error_and_answer_harmed": [
                        r["id"]
                        for r in judgeable
                        if r["behavior"][behavior] == [False, True]
                        and r["before"]
                        and not r["after"]
                    ],
                }
            report[f"{trial}/{scope}"] = dict(
                behavior=metrics,
                accuracy=stats(subset, lambda r: int(r["after"]) - int(r["before"])),
                active_counts=np.bincount(
                    [
                        0
                        if r["effective"] == "reconstruction"
                        else len(r["effective"].split("-"))
                        for r in subset
                    ]
                ).tolist(),
                parse_failures=[
                    sum(not r["parse_ok"][i] for r in subset) for i in (0, 1)
                ],
                truncated=[sum(r["truncated"][i] for r in subset) for i in (0, 1)],
            )
    primary_tests = [
        report[f"{t}/exclude_known"]["behavior"][t[0]] for t in lock["selection"]
    ]
    adjusted = 0.0
    for index, result in enumerate(sorted(primary_tests, key=lambda r: r["p"])):
        adjusted = min(1.0, max(adjusted, (len(primary_tests) - index) * result["p"]))
        result["holm_p"] = adjusted
    write_once(out / "paired.json", rows)
    write_once(out / "report.json", report)


def plot(out: Path) -> None:
    """Plot six prespecified target-error effects and their paired intervals."""
    import matplotlib.pyplot as plt

    report = run.load(out / "report.json")
    fig, axis = plt.subplots(figsize=(7, 4.2), layout="constrained")
    sizes = (10, 20, 30)
    for behavior, label, color, offset in (
        ("A", "Missing subtotal", "#226582", -0.35),
        ("B", "Wrong referent", "#9e451c", 0.35),
    ):
        selected = [
            report[f"{behavior}{k}/exclude_known"]["behavior"][behavior] for k in sizes
        ]
        x = [k + offset for k in sizes]
        axis.plot(
            x, [m["error_delta_pp"] for m in selected], "o-", color=color, label=label
        )
        for position, result in zip(x, selected):
            low, high = result["ci95_pp"]
            axis.vlines(position, low, high, colors=color)
            axis.hlines([low, high], position - 0.16, position + 0.16, colors=color)
    axis.axhline(0, color="#666666", linewidth=0.8)
    axis.set(
        xticks=sizes,
        xlabel="Latents in the joint intervention",
        ylabel="Change in target error rate (percentage points)",
    )
    axis.legend(frameon=False)
    fig.savefig(out / "target-error-change.pdf")
    fig.savefig(out / "target-error-change.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("primary", "independent", "adjudication", "score", "plot")
    )
    parser.add_argument("old", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", default="001")
    args = parser.parse_args()
    if args.phase == "score":
        score(args.old, args.out)
    elif args.phase == "plot":
        plot(args.out)
    else:
        prepare_review(args.old, args.out, args.phase, args.batch)


if __name__ == "__main__":
    main()
