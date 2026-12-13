"""Train and evaluate the strong baseline and its SAE comparison.

Fit a last-token MLP using train features and select a checkpoint on dev.
By default, load the saved Raw checkpoint for seed 5300 and predict on CPU.
Prediction writes a CSV with id and p_failure for score.py.
"""

import argparse
from pathlib import Path

import numpy as np

from baseline_io import read_split_features, write_predictions


def build_mlp(width):
    from torch import nn

    return nn.Sequential(
        nn.Linear(width, 128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


def scaled_inputs(features, columns, scale):
    return np.ascontiguousarray(features[:, columns] / scale, dtype=np.float32)


def predict_mlp(features, kind, seed, artifacts):
    import torch

    with np.load(artifacts / f"{kind}-preprocessing.npz") as prep:
        inputs = scaled_inputs(features, prep["columns"], prep["scale"])
    model = build_mlp(inputs.shape[1])
    weights = torch.load(
        artifacts / f"{kind}-{seed}.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(weights)
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(inputs)).flatten().sigmoid().numpy()


def train_mlp(archive, kind, seed, device, artifacts):
    import torch
    from sklearn.metrics import roc_auc_score
    from torch import nn

    train_y, train = read_split_features(archive, kind, "last", "train", labeled=True)
    dev_y, dev = read_split_features(archive, kind, "last", "dev", labeled=True)
    scale = np.zeros(train.shape[1], dtype=train.dtype)
    for offset in range(0, len(train), 256):
        scale = np.maximum(scale, np.abs(train[offset : offset + 256]).max(axis=0))
    columns = np.flatnonzero(scale) if kind == "sae" else np.arange(len(scale))
    scale = scale[columns]
    scale[scale == 0] = 1
    train_x = torch.from_numpy(scaled_inputs(train, columns, scale)).to(device)
    dev_x = torch.from_numpy(scaled_inputs(dev, columns, scale)).to(device)
    targets = torch.as_tensor(train_y, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    model = build_mlp(train_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_epoch = -np.inf, 0
    for epoch in range(1, 31):
        model.train()
        for batch in torch.randperm(len(targets), device=device).split(64):
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[batch]).flatten(), targets[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            scores = model(dev_x).flatten().sigmoid().cpu().numpy()
        auc = roc_auc_score(dev_y, scores)
        print(f"Epoch {epoch}: dev AUROC={auc:.6f}")
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_weights = {
                name: weight.detach().cpu().clone()
                for name, weight in model.state_dict().items()
            }
        if epoch - best_epoch >= 5:
            break

    np.savez(artifacts / f"{kind}-preprocessing.npz", columns=columns, scale=scale)
    torch.save(best_weights, artifacts / f"{kind}-{seed}.pt")
    print(f"Selected epoch {best_epoch}: dev AUROC={best_auc:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", help="Write test predictions")
    parser.add_argument("--representation", choices=("raw", "sae"), default="raw")
    parser.add_argument("--seed", type=int, choices=(5300, 5301, 5302), default=5300)
    parser.add_argument(
        "--train", action="store_true", help="Fit an MLP on train and dev"
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Training device"
    )
    args = parser.parse_args()
    if not args.train and args.output is None:
        parser.error("--output is required for prediction")
    if args.train:
        if (args.artifacts / f"{args.representation}-preprocessing.npz").exists():
            parser.error("Select a fresh artifact directory for training")
        if (args.artifacts / f"{args.representation}-{args.seed}.pt").exists():
            parser.error("Select a fresh artifact directory for training")
        args.artifacts.mkdir(parents=True, exist_ok=True)
        train_mlp(
            args.archive, args.representation, args.seed, args.device, args.artifacts
        )
        if args.output is None:
            return
    ids, features = read_split_features(
        args.archive, args.representation, "last", "test"
    )
    scores = predict_mlp(features, args.representation, args.seed, args.artifacts)
    write_predictions(args.output, ids, scores.tolist())


if __name__ == "__main__":
    main()
