"""Train or evaluate one balanced M3 probe."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import Tensor, nn

from models import Probe, SAE
from prepare import SAE_FILE, SAE_REPO, SAE_REVISION, SPLITS
from results import digest, score, write_predictions


def read_split(
    args: argparse.Namespace, split: str
) -> tuple[list[dict], Tensor, Tensor]:
    """Load features and their ordered M2 labels."""
    with ZipFile(args.archive) as archive:
        labels = [
            json.loads(line)
            for line in archive.read(f"{split}/labels.jsonl").splitlines()
        ]
        ids = [
            json.loads(line) for line in archive.read(f"{split}/ids.jsonl").splitlines()
        ]
        if args.window == "last" or (args.window == "mean32" and args.mode != "tuned"):
            representation = "raw" if args.mode in ("raw", "tuned") else "sae"
            with archive.open(f"{split}/{representation}_{args.window}.npy") as stream:
                features = np.load(stream, allow_pickle=False)
            lengths = np.ones(len(features), dtype=np.int64)
        else:
            with np.load(args.sequences / f"{split}.npz", allow_pickle=False) as data:
                if ids != data["ids"].tolist():
                    raise ValueError(f"Sequence ID mismatch on {split}")
                features, lengths = data["raw"], data["lengths"]
    if (
        [row["id"] for row in labels] != ids
        or not len(set(ids)) == len(ids) == len(features) == SPLITS[split]
        or not np.isfinite(features).all()
        or not np.all((lengths >= 1) & (lengths <= 32))
        or {row["failure"] for row in labels} != {0, 1}
    ):
        raise ValueError(f"Invalid features or labels on {split}")
    return labels, torch.from_numpy(features).float(), torch.from_numpy(lengths).long()


class Experiment(nn.Module):
    """Apply an optional SAE, input window, and probe."""

    def __init__(self, args: argparse.Namespace, width: int, sae: SAE | None) -> None:
        super().__init__()
        self.sae = sae
        self.window = args.window
        self.tuned = args.mode == "tuned"
        self.register_buffer("scale", torch.ones(width))
        self.probe = Probe(width, args.head)
        if self.sae is not None:
            self.sae.requires_grad_(self.tuned)

    def features(self, raw: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sequence = raw.ndim == 3
        valid = (
            torch.arange(raw.shape[1], device=raw.device) < lengths[:, None]
            if sequence
            else None
        )
        if self.sae is None:
            return raw, raw.new_zeros(()), raw.new_zeros(())
        # Encode only valid positions so padding never contributes to the SAE losses.
        positions = raw[valid] if sequence else raw
        latents = self.sae.encode(positions)
        l0 = latents.detach().count_nonzero(dim=-1).float().mean()
        reconstruction = (self.sae.decode(latents).float() - positions).square().mean()
        if sequence:
            ordered = latents.new_zeros((*raw.shape[:2], latents.shape[-1]))
            ordered[valid] = latents
            latents = (
                ordered.sum(1) / lengths[:, None]
                if self.window == "mean32"
                else ordered
            )
        return latents, reconstruction, l0

    def forward(self, raw: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        values, reconstruction, l0 = self.features(raw, lengths)
        return self.probe(values / self.scale, lengths), reconstruction, l0


def batches(
    data: tuple[list[dict], Tensor, Tensor],
    indices: Tensor,
    size: int,
    device: torch.device,
):
    """Yield batches with labels and tensors on the probe device."""
    rows, features, lengths = data
    for indices_batch in indices.split(size):
        yield (
            features[indices_batch].to(device),
            lengths[indices_batch].to(device),
            torch.tensor(
                [rows[i]["failure"] for i in indices_batch],
                device=device,
                dtype=torch.float32,
            ),
        )


def evaluate(
    model: Experiment, data: tuple[list[dict], Tensor, Tensor], size: int
) -> tuple[dict, list[float]]:
    """Compute all four M2 metrics and valid-position-weighted SAE diagnostics."""
    model.eval()
    probabilities = []
    mse_sum, l0_sum, positions = 0.0, 0.0, 0
    with torch.no_grad():
        for values, lengths, _ in batches(
            data, torch.arange(len(data[0])), size, model.scale.device
        ):
            logits, mse, l0 = model(values, lengths)
            probabilities.extend(logits.sigmoid().cpu().tolist())
            count = int(lengths.sum())
            positions += count
            mse_sum += float(mse) * count
            l0_sum += float(l0) * count
    gold = {row["id"]: row["failure"] for row in data[0]}
    predictions = dict(zip(gold, probabilities, strict=True))
    metrics = score(predictions, gold)
    parsed = {row["id"]: row["failure"] for row in data[0] if row.get("parse_ok")}
    if set(parsed.values()) == {0, 1}:
        metrics["parsed_auroc"] = score(
            {key: predictions[key] for key in parsed}, parsed
        )["failure_auroc"]
    if model.sae is not None:
        metrics.update(
            reconstruction_mse=mse_sum / positions, mean_l0=l0_sum / positions
        )
    return metrics, probabilities


def fit(args: argparse.Namespace, model: Experiment, train: tuple, dev: tuple) -> None:
    """Fit train-only scaling and keep the first checkpoint with best dev AUROC."""
    n = len(train[0])
    n_failure = sum(row["failure"] for row in train[0])
    n_success = n - n_failure
    pos_weight = model.scale.new_tensor(n_success / n_failure)
    class_weight_scale = n / (2 * n_success)
    scale = torch.zeros_like(model.scale)
    mse_sum, positions = 0.0, 0
    with torch.no_grad():
        for values, lengths, _ in batches(
            train, torch.arange(n), args.batch_size, model.scale.device
        ):
            features, mse, _ = model.features(values, lengths)
            scale = torch.maximum(scale, features.abs().reshape(-1, len(scale)).amax(0))
            count = int(lengths.sum())
            mse_sum += float(mse) * count
            positions += count
        model.scale.copy_(torch.where(scale > 0, scale, 1))
    normalizer = max(mse_sum / positions, 1e-12)
    parameters = [{"params": model.probe.parameters(), "lr": 1e-3}]
    if model.tuned:
        parameters.append(
            {"params": model.sae.parameters(), "lr": 1e-5, "weight_decay": 0.0}
        )
    optimizer = torch.optim.AdamW(parameters, weight_decay=1e-4)
    best_auc, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for raw, lengths, target in batches(
            train, torch.randperm(n), args.batch_size, model.scale.device
        ):
            optimizer.zero_grad(set_to_none=True)
            logits, mse, _ = model(raw, lengths)
            bce = class_weight_scale * nn.functional.binary_cross_entropy_with_logits(
                logits,
                target,
                pos_weight=pos_weight,
            )
            loss = mse / normalizer + args.weight * bce if model.tuned else bce
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            if model.tuned:
                with torch.no_grad():
                    model.sae.threshold.clamp_(min=1e-6)
        metrics, _ = evaluate(model, dev, args.batch_size)
        print(json.dumps({"epoch": epoch, **metrics}), flush=True)
        if metrics["failure_auroc"] > best_auc:
            best_auc, best_epoch = metrics["failure_auroc"], epoch
            temporary = args.output / "model.partial.pt"
            torch.save(model.state_dict(), temporary)
            temporary.replace(args.output / "model.pt")
        if epoch - best_epoch >= 5:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("raw", "frozen", "tuned"), required=True)
    parser.add_argument("--window", choices=("last", "mean32", "last32"), required=True)
    parser.add_argument("--head", choices=("logistic", "mlp", "lstm"), required=True)
    parser.add_argument("--seed", type=int, default=5300)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--sae", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--selection-lock", type=Path)
    args = parser.parse_args()
    if (args.window == "last32") != (args.head == "lstm"):
        parser.error("last32 and lstm must be used together")
    if args.test:
        if args.selection_lock is None or not args.selection_lock.is_file():
            parser.error("Test requires a dev selection lock")
        lock = json.loads(args.selection_lock.read_text())
        selected = [run for run in lock["runs"] if run["path"] == str(args.output)]
        if (
            len(selected) != 1
            or digest(args.output / "model.pt") != selected[0]["checkpoint_sha256"]
        ):
            parser.error(
                "Checkpoint is absent from or differs from the dev selection lock"
            )
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    train = read_split(args, "train") if not args.test else None
    split = "test" if args.test else "dev"
    data = read_split(args, split)
    sae = None
    if args.mode == "tuned" or (args.mode == "frozen" and args.window == "last32"):
        path = args.sae or hf_hub_download(SAE_REPO, SAE_FILE, revision=SAE_REVISION)
        sae = SAE(load_file(path))
    model = Experiment(args, 16384 if sae is not None else data[1].shape[-1], sae).to(
        args.device
    )
    if train is not None:
        hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
        config = {"torch": torch.__version__, "hardware": hardware, **vars(args)}
        n_failure = sum(row["failure"] for row in train[0])
        n_success = len(train[0]) - n_failure
        config.update(
            n_train_failure=n_failure,
            n_train_success=n_success,
            pos_weight=n_success / n_failure,
        )
        (args.output / "config.json").write_text(
            json.dumps(config, default=str, indent=2)
        )
        fit(args, model, train, data)
    model.load_state_dict(
        torch.load(
            args.output / "model.pt", map_location=args.device, weights_only=True
        )
    )
    metrics, probabilities = evaluate(model, data, args.batch_size)
    metrics["trainable_parameters"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    write_predictions(
        args.output / f"{split}.csv", [row["id"] for row in data[0]], probabilities
    )
    temporary = args.output / f"{split}.partial.json"
    temporary.write_text(json.dumps(metrics, indent=2) + "\n")
    temporary.replace(args.output / f"{split}.json")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
