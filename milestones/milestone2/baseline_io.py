"""Load archived features and labels and write ID-aligned probability CSVs."""

import csv
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile


def read_split_features(archive_path, kind, window, split, labeled=False):
    import numpy as np

    with tempfile.TemporaryDirectory() as temp, ZipFile(archive_path) as archive:
        member = f"{split}/{kind}_{window}.npy"
        path = Path(temp) / "features.npy"
        with archive.open(member) as source, path.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        with archive.open(f"{split}/ids.jsonl") as stream:
            ids = [json.loads(line) for line in stream]
        features = np.load(path, allow_pickle=False)
        if len(ids) != len(set(ids)) or len(ids) != len(features):
            raise ValueError(f"Feature rows and unique {split} IDs must align")
        if labeled:
            with archive.open(f"{split}/labels.jsonl") as stream:
                labels = [json.loads(line) for line in stream]
            if [row["id"] for row in labels] != ids:
                raise ValueError(f"Label order does not match {split} feature IDs")
            targets = np.array([row["failure"] for row in labels])
            if set(targets) != {0, 1}:
                raise ValueError(f"{split} must contain both binary classes")
            return targets, features
    return ids, features


def write_predictions(path, ids, scores):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "p_failure"))
        writer.writerows(zip(ids, scores, strict=True))
