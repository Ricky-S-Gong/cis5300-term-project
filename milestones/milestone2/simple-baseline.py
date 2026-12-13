"""Generate majority-class or logistic baseline predictions for GSM8K.

The default assigns the training failure rate to every test question.
Logistic mode trains or loads a Raw or SAE probe for last-token or mean32
features. It fits on train and selects regularization by dev AUROC.
Both modes write a CSV with id and p_failure for score.py.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from baseline_io import read_split_features, write_predictions


def predict_majority(archive_path):
    with ZipFile(archive_path) as archive:
        with archive.open("train/labels.jsonl") as stream:
            failures = [json.loads(line)["failure"] for line in stream]
        with archive.open("test/ids.jsonl") as stream:
            ids = [json.loads(line) for line in stream]
    return ids, [sum(failures) / len(failures)] * len(ids)


def logistic_input(features, kind, window, columns):
    import numpy as np
    from scipy.sparse import csr_matrix

    if kind == "sae":
        if window == "mean32":
            features = features[:, columns]
        return csr_matrix(features, dtype=np.float64)
    return features.astype(np.float64)


def model_name(kind, window):
    representation = "SAE" if kind == "sae" else "Raw"
    return f"{representation} {'last token' if window == 'last' else 'mean32'}"


def predict_logistic(features, kind, window, artifacts):
    import joblib

    saved = joblib.load(artifacts / "frozen_models.joblib")
    inputs = logistic_input(features, kind, window, saved.get("sae_columns"))
    scaled = saved[f"{kind}_scaler"].transform(inputs)
    return saved["models"][model_name(kind, window)].predict_proba(scaled)[:, 1]


def train_logistic(archive, kind, window, destination):
    import warnings

    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    train_y, train = read_split_features(archive, kind, window, "train", labeled=True)
    dev_y, dev = read_split_features(archive, kind, window, "dev", labeled=True)
    columns = None
    if kind == "sae":
        columns = np.arange(train.shape[1])
        if window == "mean32":
            columns = np.flatnonzero(np.any(train, axis=0))
    scaler = StandardScaler(with_mean=False)
    train = scaler.fit_transform(logistic_input(train, kind, window, columns))
    dev = scaler.transform(logistic_input(dev, kind, window, columns))
    solver = "newton-cg" if window == "last" else "lbfgs"
    best_auc = -np.inf
    for c in (0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(
            C=c, solver=solver, max_iter=2000, tol=1e-4, random_state=5300
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(train, train_y)
        auc = roc_auc_score(dev_y, model.predict_proba(dev)[:, 1])
        print(f"C={c:g}: dev AUROC={auc:.6f}")
        if auc > best_auc:
            best_model, best_auc = model, auc
    name = model_name(kind, window)
    joblib.dump(
        {
            "models": {name: best_model},
            f"{kind}_scaler": scaler,
            "sae_columns": columns,
        },
        destination,
    )
    print(f"Selected {name}: C={best_model.C:g}, dev AUROC={best_auc:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", help="Write test predictions")
    parser.add_argument("--model", choices=("majority", "logistic"), default="majority")
    parser.add_argument("--representation", choices=("raw", "sae"), default="raw")
    parser.add_argument("--window", choices=("last", "mean32"), default="last")
    parser.add_argument(
        "--artifacts", type=Path, help="Directory with frozen_models.joblib"
    )
    parser.add_argument(
        "--train", action="store_true", help="Fit a logistic model on train and dev"
    )
    args = parser.parse_args()
    if not args.train and args.output is None:
        parser.error("--output is required for prediction")
    if args.train and args.model != "logistic":
        parser.error("--train requires --model logistic")
    if args.model == "majority":
        ids, scores = predict_majority(args.archive)
    else:
        if args.artifacts is None:
            parser.error("--artifacts is required for logistic regression")
        if args.train:
            destination = args.artifacts / "frozen_models.joblib"
            if destination.exists():
                parser.error(
                    "Select an artifact directory without frozen_models.joblib"
                )
            args.artifacts.mkdir(parents=True, exist_ok=True)
            train_logistic(args.archive, args.representation, args.window, destination)
            if args.output is None:
                return
        ids, features = read_split_features(
            args.archive, args.representation, args.window, "test"
        )
        scores = predict_logistic(
            features, args.representation, args.window, args.artifacts
        ).tolist()
    write_predictions(args.output, ids, scores)


if __name__ == "__main__":
    main()
