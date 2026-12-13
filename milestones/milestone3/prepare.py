"""Extract and verify ordered Last32 prompt activations."""

import argparse
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from models import SAE


MODEL = "google/gemma-3-1b-it"
MODEL_REVISION = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
SAE_REPO = "google/gemma-scope-2-1b-it"
SAE_REVISION = "b0fa29457c3601df0a70c48a15534c738d7c10e0"
SAE_FILE = "resid_post/layer_13_width_16k_l0_medium/params.safetensors"
SPLITS = {"train": 6726, "dev": 747, "test": 1319}


def load_questions(path: Path) -> dict[str, str]:
    """Read GSM8K prompt text keyed by stable dataset IDs."""
    with tarfile.open(path) as archive:
        return {
            row["id"]: row["question"]
            for name in archive.getnames()
            if name.endswith(".jsonl") and "svamp" not in name.lower()
            for line in archive.extractfile(name)
            if (row := json.loads(line))["id"].startswith("gsm8k-")
        }


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--sae", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--selection-lock", type=Path)
    args = parser.parse_args()
    if args.test_only and (
        args.selection_lock is None or not args.selection_lock.is_file()
    ):
        parser.error("Test feature extraction requires a dev selection lock")
    requested = ("test",) if args.test_only else ("train", "dev")
    questions = load_questions(args.prompts)
    args.output.mkdir(parents=True, exist_ok=True)
    revision = MODEL_REVISION if args.model == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    tokenizer.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=revision,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .to("cuda")
        .eval()
    )
    weights = args.sae or hf_hub_download(SAE_REPO, SAE_FILE, revision=SAE_REVISION)
    sae = SAE(load_file(weights)).to("cuda").eval()
    captured = []
    hook = model.model.layers[13].register_forward_hook(
        lambda module, inputs, output: captured.append(
            output[0] if isinstance(output, tuple) else output
        ),
    )
    with ZipFile(args.archive) as archive, torch.inference_mode():
        for split in requested:
            count = SPLITS[split]
            ids = [
                json.loads(line)
                for line in archive.read(f"{split}/ids.jsonl").splitlines()
            ]
            labels = [
                json.loads(line)
                for line in archive.read(f"{split}/labels.jsonl").splitlines()
            ]
            if (
                len(ids) != count
                or len(set(ids)) != count
                or [row["id"] for row in labels] != ids
            ):
                raise ValueError(f"Unexpected {split} IDs")
            intervals = (
                [(0, min(count, 32))]
                if args.validate_only
                else [
                    (start, min(start + args.batch_size, count))
                    for start in range(0, count, args.batch_size)
                ]
            )
            raw = np.zeros((intervals[-1][1], 32, 1152), dtype=np.float32)
            lengths = np.zeros(len(raw), dtype=np.int64)
            for start, end in intervals:
                prompts = [
                    tokenizer.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": (
                                    "Solve the problem step by step. End with Final answer: <number>.\n\n"
                                    + questions[key]
                                ),
                            }
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for key in ids[start:end]
                ]
                inputs = tokenizer(
                    prompts, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to("cuda")
                observed_lengths = inputs.attention_mask.sum(dim=1).tolist()
                if observed_lengths != [
                    row["prompt_tokens"] for row in labels[start:end]
                ]:
                    raise ValueError(
                        f"Prompt token count differs from M2: {split} rows {start}:{end}"
                    )
                captured.clear()
                model.model(**inputs, use_cache=False)
                for idx, (states, mask) in enumerate(
                    zip(captured[0], inputs.attention_mask), start
                ):
                    sequence = states[mask.bool()][-32:].float().cpu().numpy()
                    raw[idx, : len(sequence)] = sequence
                    lengths[idx] = len(sequence)
            sample = np.arange(min(len(raw), 32))
            valid = np.arange(32)[None, :] < lengths[sample, None]
            latent = sae.encode(torch.from_numpy(raw[sample]).cuda()).cpu().numpy()
            computed = {
                "raw_last": raw[sample, lengths[sample] - 1],
                "raw_mean32": (raw[sample] * valid[..., None]).sum(1)
                / lengths[sample, None],
                "sae_mean32": (latent * valid[..., None]).sum(1)
                / lengths[sample, None],
            }
            for name, values in computed.items():
                with archive.open(f"{split}/{name}.npy") as stream:
                    reference = np.load(stream, allow_pickle=False)[sample]
                error = np.linalg.norm(values - reference) / max(
                    np.linalg.norm(reference), 1e-12
                )
                print(f"{split} {name}: relative L2 error {error:.5f}", flush=True)
                if not np.isfinite(error) or error > 0.05:
                    raise ValueError(f"M2 feature parity failed for {split} {name}")
            if not args.validate_only:
                temporary = args.output / f"{split}.partial.npz"
                np.savez(temporary, ids=ids, raw=raw, lengths=lengths)
                temporary.replace(args.output / f"{split}.npz")
    hook.remove()


if __name__ == "__main__":
    main()
