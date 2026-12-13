"""Recompute GSM8K labels from a preprocessing ZIP's saved model outputs."""

import argparse
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZIP_DEFLATED, ZipFile

SPLITS = ("train", "dev", "test")
FINAL_MARKER = re.compile(
    r"(?:\*\*final[ \t]+answer[ \t]*:\*\*|"
    r"\*\*final[ \t]+answer\*\*[ \t]*:|final[ \t]+answer[ \t]*:)[ \t]*",
    re.IGNORECASE,
)
ANSWER_PREFIX = re.compile(
    r"the[ \t]+final[ \t]+answer[ \t]+is\b[ \t]*:?[ \t]*", re.IGNORECASE
)
INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
NUMBER = re.compile(
    rf"[+-]?(?:{INTEGER}(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]{{1,3}})?(?:[ \t]*/[ \t]*[+-]?{INTEGER})?"
)
LATEX_FRACTION = re.compile(r"([+-]?)\\(?:d|t)?frac\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}")


UNIT_SCALES = {
    "second": ("time", 1),
    "minute": ("time", 60),
    "hour": ("time", 3600),
    "day": ("time", 86400),
    "week": ("time", 604800),
    "millimeter": ("metric length", Fraction(1, 1000)),
    "centimeter": ("metric length", Fraction(1, 100)),
    "meter": ("metric length", 1),
    "kilometer": ("metric length", 1000),
    "mile": ("miles", 1),
    "gallon": ("gallons", 1),
}
UNIT_PATTERN = rf"(?:{'|'.join(UNIT_SCALES)})s?"
REQUESTED_UNIT = re.compile(rf"\b(?:in|how many)\s+({UNIT_PATTERN})\b", re.I)
KNOWN_UNIT = re.compile(rf"\b({UNIT_PATTERN})\b", re.I)
SCALAR_IN_PROSE = re.compile(
    rf"(?<![\w.,])(?:[$€£]\s*)?[+−-]?(?:{INTEGER})(?:\.[0-9]+)?(?![\w.,])"
)
UNCERTAIN = re.compile(
    r"\b(?:not|never|negative|minus|or|either|wrong|incorrect|no answer|at least|at most|less than|more than)\b",
    re.I,
)


def marked_payload(line: str) -> str | None:
    """Find the payload of an explicit final-answer line, including a list item."""
    line = re.sub(r"^(?:\d+[.)]|[-*])\s+", "", line.strip())
    if line.startswith("**") and line.endswith("**"):
        unwrapped = line[2:-2].strip()
        if FINAL_MARKER.match(unwrapped):
            line = unwrapped
    marker = FINAL_MARKER.match(line)
    if not marker:
        return None
    payload = line[marker.end() :].strip()
    prefix = ANSWER_PREFIX.match(payload)
    return payload[prefix.end() :].strip() if prefix else payload


def parse_scalar(payload: str) -> Fraction | None:
    """Read one exact numeric value, with conventional notation wrappers."""
    while payload:
        payload = payload.removesuffix(".").strip()
        for start, end in (("**", "**"), ("$", "$"), ("<", ">"), (r"\boxed{", "}")):
            if (
                len(payload) > len(start) + len(end)
                and payload.startswith(start)
                and payload.endswith(end)
            ):
                payload = payload[len(start) : -len(end)].strip()
                break
        else:
            break
    payload = (
        re.sub(r"^[$€£][ \t]*|[ \t]*[$€£]$", "", payload).replace("−", "-").strip()
    )

    try:
        latex = LATEX_FRACTION.fullmatch(payload)
        if latex:
            sign, numerator, denominator = latex.groups()
            return (-1 if sign == "-" else 1) * Fraction(
                int(numerator), int(denominator)
            )
        if NUMBER.fullmatch(payload):
            parts = re.split(r"[ \t]*/[ \t]*", payload.replace(",", ""))
            if len(parts) == 1:
                return Fraction(parts[0])
            return Fraction(parts[0]) / Fraction(parts[1])
    except (ValueError, ZeroDivisionError):
        return None
    return None


def parse_payload(payload: str, question: str) -> Fraction | None:
    """Resolve single-valued percentages, units, and currency in marked answers."""
    scalar = parse_scalar(payload)
    if scalar is not None:
        return scalar

    payload = payload.removesuffix(".").strip()
    question_end = re.split(r"(?<=[.!?])\s+", question.rstrip())[-1]
    if payload.endswith("%") and re.search(
        r"\bpercent(?:age)?\b|%", question_end, re.I
    ):
        return parse_scalar(payload[:-1].removesuffix("\\").strip())
    if UNCERTAIN.search(payload):
        return None

    values = list(SCALAR_IN_PROSE.finditer(payload))
    if len(values) != 1:
        return None
    number = values[0]
    value = parse_scalar(number[0])
    if value is None:
        return None
    suffix = payload[number.end() :].strip()
    if suffix.casefold() in {"", "left", "left over", "remaining"} and number[
        0
    ].startswith(("$", "€", "£")):
        return value
    unit_match = KNOWN_UNIT.fullmatch(suffix)
    if not unit_match:
        return None
    unit = unit_match[1].lower().removesuffix("s")
    requested = {
        word.lower().removesuffix("s") for word in REQUESTED_UNIT.findall(question_end)
    }
    if len(requested) == 1:
        (expected_unit,) = requested
        dimension, unit_scale = UNIT_SCALES[unit]
        expected_dimension, expected_scale = UNIT_SCALES[expected_unit]
        return (
            value * Fraction(unit_scale) / Fraction(expected_scale)
            if dimension == expected_dimension
            else None
        )
    mentioned = {
        word.lower().removesuffix("s") for word in KNOWN_UNIT.findall(question)
    }
    return value if not requested and unit in mentioned else None


def parse_final_answer(output: str, question: str) -> Fraction | None:
    """Read the model's explicit conclusion without using a reference answer."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    payload = marked_payload(lines[-1])
    if payload is not None:
        return parse_payload(payload, question)
    if len(lines) < 2 or not re.fullmatch(r"<[^<>]+>", lines[-1]):
        return None
    previous = marked_payload(lines[-2])
    repeated = parse_scalar(lines[-1])
    if (
        previous is not None
        and repeated is not None
        and parse_payload(previous, question) == repeated
    ):
        return repeated
    return None


def relabel_split(source: ZipFile, split: str) -> tuple[bytes, dict[str, int]]:
    """Reparse a split and compare the new labels with its original labels."""
    ids = [
        json.loads(line)
        for line in source.read(f"{split}/ids.jsonl").split(b"\n")
        if line
    ]
    updated = []
    counts: Counter[str] = Counter(
        {
            key: 0
            for key in (
                "rows",
                "old_parse_failures",
                "new_parse_failures",
                "old_failures",
                "new_failures",
                "recovered",
                "previous_parse_lost",
                "previous_answer_changed",
                "failure_to_success",
                "success_to_failure",
            )
        }
    )
    with source.open(f"{split}/labels.jsonl") as labels:
        for line in labels:
            row = json.loads(line)
            old_value = Fraction(row["parsed_answer"]) if row["parse_ok"] else None
            old_failure = row["failure"]
            parsed = parse_final_answer(row["output"], row["question"])
            failure = int(parsed is None or parsed != Fraction(row["answer"]))
            counts.update(
                {
                    "rows": 1,
                    "old_parse_failures": old_value is None,
                    "new_parse_failures": parsed is None,
                    "old_failures": old_failure,
                    "new_failures": failure,
                    "recovered": old_value is None and parsed is not None,
                    "previous_parse_lost": old_value is not None and parsed is None,
                    "previous_answer_changed": old_value is not None
                    and parsed is not None
                    and old_value != parsed,
                    "failure_to_success": old_failure == 1 and failure == 0,
                    "success_to_failure": old_failure == 0 and failure == 1,
                }
            )
            row.update(
                parsed_answer=str(parsed) if parsed is not None else None,
                parse_ok=parsed is not None,
                failure=failure,
            )
            updated.append(row)
    manifest = json.loads(source.read(f"{split}/manifest.json"))
    if ids != [row["id"] for row in updated] or len(set(ids)) != manifest["count"]:
        raise ValueError(f"{split}: labels, IDs, and manifest counts disagree")
    return b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in updated
    ), dict(counts)


def main() -> None:
    """Audit train/dev or write a relabeled copy of the input ZIP."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path, nargs="?")
    args = cli.parse_args()

    with ZipFile(args.source) as source:
        open_splits = SPLITS if args.output else SPLITS[:2]
        results = {split: relabel_split(source, split) for split in open_splits}
        summary = {split: counts for split, (_, counts) in results.items()}
        print(json.dumps(summary, indent=2), flush=True)
        if args.output is None:
            return

        parser_path = Path(__file__)
        parser_bytes = parser_path.read_bytes()
        with args.source.open("rb") as original:
            source_hash = hashlib.file_digest(original, "sha256").hexdigest()
        audit = {
            "parser": "context-aware-final-answer",
            "parser_sha256": hashlib.sha256(parser_bytes).hexdigest(),
            "source_zip_sha256": source_hash,
            "rule_selection_splits": ["train", "dev"],
            "prior_test_audit": "A previous review examined some unparsed test output formats.",
            "splits": summary,
        }
        label_files = {
            f"{split}/labels.jsonl": data for split, (data, _) in results.items()
        }
        with ZipFile(
            args.output, "x", compression=ZIP_DEFLATED, compresslevel=3
        ) as output:
            output.writestr("label-audit.json", json.dumps(audit, indent=2) + "\n")
            output.writestr(parser_path.name, parser_bytes)
            for member in source.infolist():
                if member.filename in {"label-audit.json", parser_path.name}:
                    continue
                if member.filename in label_files:
                    output.writestr(member.filename, label_files[member.filename])
                elif member.filename == "README.md":
                    readme = (
                        source.read(member)
                        .decode("utf-8")
                        .split("\n## Label revision", 1)[0]
                        .rstrip()
                    )
                    output.writestr(
                        member.filename,
                        readme
                        + """
## Label revision

The parser reads the model's explicit final answer using only the question and
saved output. It supports numeric wrappers, percentage answers when requested,
single quantities with supported units, and a repeated angle-bracket answer
when the preceding marked answer agrees. Only then is the extracted value
compared with the numeric reference. Ambiguous answers and outputs without an
explicit, complete answer remain unparsed and count as failures.

The rule was checked on train/dev before running this revision on test.
Some previously unparsed test formats had been inspected in an earlier audit.
The generation manifests, IDs, model outputs, and feature arrays are unchanged.
See label-audit.json for hashes and per-split label changes against the
preceding archive.

Reproduce with Python 3.11 or newer.

    python relabel.py previous-data-prep.zip relabeled-data-prep.zip
""",
                    )
                else:
                    with (
                        source.open(member) as original,
                        output.open(member.filename, "w") as copy,
                    ):
                        copyfileobj(original, copy, 1024 * 1024)


if __name__ == "__main__":
    main()
