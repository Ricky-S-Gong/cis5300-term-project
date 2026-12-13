"""Merge the three train review lanes and lock their full-split SAE ranking."""

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import behaviors as experiment  # noqa: E402

run = experiment.run


def packet(out: Path, behavior: str, items: list[dict]) -> None:
    """Export the eligible original answers after the lane covers all prompts."""
    lane = out / f"formal-{behavior}"
    reviewed = experiment.read_annotations(
        lane / "train-opportunity-review.json",
        [item["id"] for item in items],
        "eligible",
        (True, False),
    )
    experiment.blind(
        lane,
        "train",
        [
            (item["id"], behavior, "original", item["output"])
            for item in items
            if reviewed[item["id"]]["eligible"]
        ],
    )


def freeze(out: Path, items: list[dict]) -> None:
    """Validate and rank all annotations, reusing the verified activation bitmap."""
    opportunities = {}
    answers = {}
    for behavior in experiment.BEHAVIORS:
        packet(out, behavior, items)
        lane = out / f"formal-{behavior}"
        opportunities.update(
            {
                f"{key}/{behavior}": value
                for key, value in run.load(
                    lane / "train-opportunity-review.json"
                ).items()
            }
        )
        key_map = run.load(lane / "train-answer-key.json")
        labels = experiment.read_annotations(
            lane / "train-answer-review.json", key_map, "error", (True, False, None)
        )
        answers.update({tuple(key_map[key]): label for key, label in labels.items()})
    records = [
        (row["id"], b, "original", row["output"])
        for row in items
        for b in experiment.BEHAVIORS
        if opportunities[f"{row['id']}/{b}"]["eligible"]
    ]
    experiment.write_once(out / "train-opportunities.json", opportunities)
    experiment.blind(out, "train", records)
    canonical = run.load(out / "train-answer-key.json")
    experiment.write_once(
        out / "train-labels.json",
        {opaque: answers[tuple(key)] for opaque, key in canonical.items()},
    )
    experiment.select(out, items)


@torch.inference_mode()
def main() -> None:
    """Prepare a lane's blind answer deck or lock the full train selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("answers", "lock"))
    parser.add_argument("--out", type=Path, default=Path("behavior-study"))
    parser.add_argument("--behavior", choices=experiment.BEHAVIORS)
    args = parser.parse_args()
    items = run.read_items(run.M3_ROOT, "train")
    if args.phase == "answers":
        if args.behavior is None:
            parser.error("answers requires --behavior")
        packet(args.out, args.behavior, items)
    else:
        if not (args.out / "train-activation.npz").is_file():
            parser.error(
                "Full train ranking requires the validated train activation bitmap"
            )
        freeze(args.out, items)


if __name__ == "__main__":
    main()
