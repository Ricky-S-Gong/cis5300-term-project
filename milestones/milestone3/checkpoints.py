"""Pack SAE checkpoints losslessly against their pinned pretrained weights."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from safetensors.torch import load_file
import torch


def pack(source: Path, target: Path, base: dict) -> None:
    """XOR shared float32 tensors so unchanged weights compress to zero."""
    state = torch.load(source, map_location="cpu", weights_only=True)
    changed = []
    for key, value in state.items():
        original = base.get(key)
        if original is not None and value.shape == original.shape and value.dtype == torch.float32:
            state[key] = value.contiguous().view(torch.int32) ^ original.view(torch.int32)
            changed.append(key)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        raw = Path(temp) / "model.pt"
        compressed = Path(temp) / "model.pt.zst"
        torch.save({"state": state, "deltas": changed}, raw)
        subprocess.run(["zstd", "-q", "-3", str(raw), "-o", str(compressed)], check=True)
        compressed.replace(target)


def restore(source: Path, target: Path, base: dict) -> None:
    """Restore the exact model state accepted by train.py."""
    with tempfile.TemporaryDirectory() as temp:
        raw = Path(temp) / "packed.pt"
        subprocess.run(["zstd", "-q", "-d", str(source), "-o", str(raw)], check=True)
        contents = torch.load(raw, map_location="cpu", weights_only=True)
    state = contents["state"]
    for key in contents["deltas"]:
        state[key] = (state[key] ^ base[key].view(torch.int32)).view(torch.float32)
    torch.save(state, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Official SAE params.safetensors")
    parser.add_argument("workspace", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--extra-only", action="store_true")
    parser.add_argument("--restore", nargs=2, type=Path, metavar=("PACKED", "MODEL"))
    args = parser.parse_args()
    pinned = "6be6fbfed9850588adb1826bcc9fc89551d9eaf573311e95b21307fd4a281cd5"
    with args.base.open("rb") as checkpoint:
        checksum = hashlib.sha256()
        for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != pinned:
        raise ValueError("Unexpected pretrained SAE checkpoint checksum")
    base = {
        f"sae.{name}": value.float().contiguous()
        for key, value in load_file(args.base).items()
        if (name := {"w_enc": "W_enc", "w_dec": "W_dec", "b_enc": "b_enc",
                     "b_dec": "b_dec", "threshold": "threshold"}.get(key))
    }
    if args.restore:
        restore(*args.restore, base)
        return
    selected = set(json.loads((args.workspace / "selection.json").read_text()))
    if args.extra_only:
        extra = set(json.loads((args.workspace / "extended-selection.json").read_text())) - selected
        checkpoints = [args.workspace / "runs" / run / "model.pt" for run in sorted(extra)]
        selected = extra
    else:
        checkpoints = sorted((args.workspace / "runs").glob("*/*/model.pt"))
    for checkpoint in checkpoints:
        run = str(checkpoint.parent.relative_to(args.workspace / "runs"))
        target = args.archive / run / "model.pt.zst"
        if not target.is_file():
            pack(checkpoint, target, base)
        print(f"{run}\t{target.stat().st_size}\t{'selected' if run in selected else 'pilot'}", flush=True)


if __name__ == "__main__":
    main()
