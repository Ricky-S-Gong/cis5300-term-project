"""Use the frozen GSM8K generator with the original Milestone 1 SVAMP split."""

import argparse
import hashlib
import json
import re
import sys
import tarfile
import unicodedata
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "routing"))

import run as routing
from protocol import PROMPT, atomic_json, digest
from transformers import AutoTokenizer

SOURCE_SHA256 = "ec3bedfdaebf60ba43f4bd31bbbcd84a3bb97364f397cd992cad48820953bc20"
SHARDS = {"1b": 2, "4b": 3}


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prepare(output: Path, source: Path, prior_asdiv: Path) -> None:
    """Verify the submitted split and freeze the transfer protocol before inference."""
    if digest(source) != SOURCE_SHA256:
        raise ValueError("Milestone 1 source archive differs from Drive")
    routing_lock = routing.check_lock(output)
    with tarfile.open(source, "r:gz") as archive:
        manifest = json.load(archive.extractfile("data/manifest.json"))
        splits = {}
        for split, count in manifest["counts"].items():
            filename = f"{split}.jsonl"
            content = archive.extractfile(f"data/{filename}").read()
            rows = [json.loads(row) for row in content.splitlines()]
            if hashlib.sha256(content).hexdigest() != manifest["files"][filename]:
                raise ValueError(f"Split digest mismatch: {split}")
            if len(rows) != count or len({row["id"] for row in rows}) != count:
                raise ValueError(f"Split IDs are incomplete or repeated: {split}")
            splits[split] = rows

    items = splits.pop("transfer")
    if len(items) != 1000:
        raise ValueError("Expected all 1,000 original SVAMP IDs")
    for item in items:
        if item["source"] != "svamp" or not re.fullmatch(r"svamp-chal-\d+", item["id"]):
            raise ValueError(f"Unexpected SVAMP identity: {item['id']}")
        Fraction(item["answer"])
    prior_items = json.loads(prior_asdiv.read_text())["items"]
    splits["prior_asdiv"] = prior_items
    question_texts = {normalized(row["question"]) for row in items}
    overlaps = {
        name: sorted(question_texts & {normalized(row["question"]) for row in rows})
        for name, rows in splits.items()
    }
    if len(question_texts) != 1000 or any(overlaps[name] for name in ("train", "dev", "test")):
        raise ValueError("SVAMP differs from the documented duplicate audit")
    selection = {
        "dataset": manifest["sources"]["svamp/SVAMP.json"],
        "source_archive_sha256": SOURCE_SHA256,
        "source_split_sha256": manifest["files"]["transfer.jsonl"],
        "split": "transfer",
        "items": items,
        "exclusions": [],
        "normalized_text_overlap": {key: len(val) for key, val in overlaps.items()},
        "prior_asdiv_lock_sha256": digest(prior_asdiv),
        "routing_lock_sha256": digest(output / "routing-lock.json"),
        "generation_adapter_sha256": digest(Path(__file__)),
        "generation": routing_lock["generation"],
        "shards": SHARDS,
        "main_budget_pct": routing_lock["main_budget_pct"],
        "metrics": ["4B call rate", "accuracy", "delta vs 1B", "repairs", "regressions"],
        "comparisons": "Per budget, probe and matched random vs 1B, probe vs its matched random, and probe vs probe at 25%.",
        "intervals": "Question-paired percentile, 10,000 draws, seed 5300, all five probe seed outcomes retained per sampled question.",
        "timing": "No online timing planned",
    }
    path = output / "svamp-lock.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("Existing SVAMP lock disagrees with preparation")
    atomic_json(path, selection)


def load_lock(output: Path) -> dict:
    lock = json.loads((output / "svamp-lock.json").read_text())
    if lock["routing_lock_sha256"] != digest(output / "routing-lock.json"):
        raise ValueError("GSM8K routing lock changed after SVAMP was locked")
    if lock["generation_adapter_sha256"] != digest(Path(__file__)):
        raise ValueError("SVAMP generator changed after SVAMP was locked")
    if lock["shards"] != SHARDS:
        raise ValueError("SVAMP shard layout changed")
    return lock


def generate(args: argparse.Namespace) -> None:
    lock = load_lock(args.output)
    args.split = "test"  # Keep the locked test path and batch profile in this isolated run.
    args.batch_size = None
    args.shards = SHARDS[args.model]
    items = lock["items"]
    if args.model == "1b":
        tokenizer = AutoTokenizer.from_pretrained(args.small, local_files_only=True)
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(question=item["question"])}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for item in items
        ]
        token_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        items = [
            {**item, "prompt_tokens": len(ids)}
            for item, ids in zip(items, token_ids, strict=True)
        ]
    parser = routing.AnswerParser(args.m3, args.output)
    # Only substitute the dataset loader. The original code and all lock checks stay active.
    with patch.object(routing, "read_items", return_value=items):
        routing.run_generation(args, parser)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    subcommands = cli.add_subparsers(dest="command", required=True)
    lock = subcommands.add_parser("lock")
    lock.add_argument("source", type=Path)
    lock.add_argument("prior_asdiv", type=Path)
    runner = subcommands.add_parser("generate")
    for flag in ("m3", "small", "large"):
        runner.add_argument(f"--{flag}", type=Path, required=True)
    runner.add_argument("--model", choices=SHARDS, required=True)
    runner.add_argument("--shard", type=int, required=True)
    args = cli.parse_args()
    if args.command == "lock":
        prepare(args.output, args.source, args.prior_asdiv)
    else:
        generate(args)


if __name__ == "__main__":
    main()
