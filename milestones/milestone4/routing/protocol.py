"""Fixed experiment inputs and the dev-only routing policy."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

M3 = Path(__file__).resolve().parents[2] / "milestone3"
sys.path.insert(0, str(M3))

from results import atomic_json as atomic_json  # noqa: E402
from results import digest as digest  # noqa: E402

SPLIT_SIZES = {"train": 6726, "dev": 747, "test": 1319}
PROBES = {"raw-mean32-mlp": 1.0, "raw-last-mlp": 1.0, "tuned-last-logistic": 10.0}
SEEDS = tuple(range(5300, 5305))
BUDGETS = (10, 25, 50)
MAIN_BUDGET = 25
PROMPT = (
    "Solve the problem step by step. End with Final answer: <number>.\n\n{question}"
)
MAX_TOKENS = 2048
RANDOM_SALT = "gsm8k-m4-random-v1"
TIE_SALT = "gsm8k-m4-tie-v1"
M3_ROOT = Path("/home/gong8/Projects/cis5300-m3")


def read_labels(workspace: Path, split: str) -> list[dict]:
    """Read and validate the M2 split and labels in their original order."""
    with ZipFile(workspace / "cis5300-m3-data.archive") as archive:
        ids = [
            json.loads(line) for line in archive.read(f"{split}/ids.jsonl").splitlines()
        ]
        rows = [
            json.loads(line)
            for line in archive.read(f"{split}/labels.jsonl").splitlines()
        ]
    if (
        len(ids) != SPLIT_SIZES[split]
        or len(ids) != len(set(ids))
        or ids != [row["id"] for row in rows]
    ):
        raise ValueError(f"Invalid {split} IDs")
    return rows


def selected_runs(workspace: Path) -> tuple[float, dict[str, dict]]:
    """Find the preregistered checkpoints in the repository copy of the M3 lock."""
    lock = json.loads((M3 / "examples/dev-lock.json").read_text())
    runs = {}
    for run in lock["runs"]:
        name = "-".join(run[part] for part in ("mode", "window", "head"))
        if name in PROBES and run["weight"] == PROBES[name] and run["seed"] in SEEDS:
            relative = Path(run["path"]).relative_to(M3_ROOT)
            key = f"{name}/{run['seed']}"
            if key in runs:
                raise ValueError(f"Duplicate checkpoint for {key}")
            runs[key] = {**run, "path": workspace / relative}
    if runs.keys() != {f"{name}/{seed}" for name in PROBES for seed in SEEDS}:
        raise ValueError("M3 dev lock does not contain the planned checkpoint matrix")
    return lock["pos_weight"], runs


def stable_hash(salt: str, key: str) -> str:
    """Derive a reproducible ordering from a question ID."""
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()


def rank_key(key: str, probability: float) -> tuple[float, str]:
    """Order higher failure probability first, with stable ID-based ties."""
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Invalid risk score for {key}")
    return -probability, stable_hash(TIE_SALT, key)


def cutoff(probabilities: dict[str, float], budget: int) -> dict:
    """Choose the dev score boundary at the rounded target number of calls."""
    order = sorted(rank_key(key, value) for key, value in probabilities.items())
    count = (len(order) * budget + 50) // 100
    if not 0 < count < len(order):
        raise ValueError("Budget must select a nonempty proper subset of dev")
    risk, tie = order[count - 1]
    return {"probability": -risk, "tie": tie, "dev_calls": count}


def upgrade(key: str, probability: float, threshold: dict) -> bool:
    """Apply the locked boundary to one request without other test scores."""
    return rank_key(key, probability) <= (-threshold["probability"], threshold["tie"])


def rows_by_id(path: Path) -> dict[str, dict]:
    """Read one complete atomic cache row per ID."""
    rows = {}
    for file in sorted(path.glob("*.json")):
        row = json.loads(file.read_text())
        if file.stem != row["id"] or row["id"] in rows:
            raise ValueError(f"Invalid cache identity in {file}")
        rows[row["id"]] = row
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a compact result table."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
