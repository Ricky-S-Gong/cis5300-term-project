"""Gemma generation and pre-answer scoring with the original M3 probes."""

import hashlib
import json
import runpy
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import transformers
from protocol import MAX_TOKENS, PROMPT, digest, selected_runs, stable_hash, upgrade
from torch import Tensor, nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Gemma3ForConditionalGeneration,
    LogitsProcessor,
)

from models import JumpReLU, Probe
from prepare import MODEL, MODEL_REVISION
from results import read_csv

LAYER = 13
WINDOW = 32
LARGE_MODEL = "google/gemma-3-4b-it"
LARGE_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"


class AnswerParser:
    """Load the parser verbatim from the verified M2 data archive."""

    def __init__(self, workspace: Path, output: Path) -> None:
        with ZipFile(workspace / "cis5300-m3-data.archive") as archive:
            source = archive.read("relabel.py")
            self.sha256 = hashlib.sha256(source).hexdigest()
            if (
                self.sha256
                != json.loads(archive.read("label-audit.json"))["parser_sha256"]
            ):
                raise ValueError("M2 parser hash mismatch")
        parser_path = output / "relabel.py"
        if not parser_path.exists():
            with NamedTemporaryFile(dir=output, delete=False) as stream:
                stream.write(source)
                temporary = Path(stream.name)
            temporary.replace(parser_path)
        if digest(parser_path) != self.sha256:
            raise ValueError("Working copy of M2 parser differs from archive")
        self.parse = runpy.run_path(str(parser_path))["parse_final_answer"]

    def result(
        self, item: dict, output: str, tokens: list[int], stops: set[int]
    ) -> dict:
        """Score one generated answer without using gold during parsing."""
        parsed = self.parse(output, item["question"])
        return {
            "output": output,
            "parsed_answer": str(parsed) if parsed is not None else None,
            "parse_ok": parsed is not None,
            "correct": parsed is not None and parsed == Fraction(item["answer"]),
            "generated_tokens": len(tokens),
            "truncated": len(tokens) == MAX_TOKENS and tokens[-1] not in stops,
            "token_sha256": stable_hash("generated-tokens", json.dumps(tokens)),
        }


class RiskProbe(nn.Module):
    """Use the M3 train-fitted scale, optional JumpReLU encoder, and original head."""

    def __init__(self, state: dict, run: dict) -> None:
        super().__init__()
        self.window = run["window"]
        self.register_buffer("scale", state["scale"])
        self.probe = Probe(len(self.scale), run["head"])
        self.probe.load_state_dict(
            {
                key.removeprefix("probe."): value
                for key, value in state.items()
                if key.startswith("probe.")
            }
        )
        self.encode = run["mode"] == "tuned"
        if self.encode:
            for name in ("W_enc", "b_enc", "threshold"):
                self.register_buffer(name, state[f"sae.{name}"])

    def forward(self, last: Tensor, mean32: Tensor) -> Tensor:
        features = mean32 if self.window == "mean32" else last
        if self.encode:
            count = len(features)
            # Keep singleton inference on the M3 matrix-multiply path near JumpReLU thresholds.
            if count < 8:
                features = nn.functional.pad(features, (0, 0, 0, 8 - count))
            features = JumpReLU.apply(
                features @ self.W_enc + self.b_enc, self.threshold
            )[:count]
        lengths = torch.ones(len(features), dtype=torch.long, device=features.device)
        return self.probe(features / self.scale, lengths).sigmoid()


class Probes:
    """Load verified M3 checkpoints and expose their corrected failure probabilities."""

    def __init__(self, workspace: Path, keys: list[str] | None = None) -> None:
        self.pos_weight, runs = selected_runs(workspace)
        self.runs = {key: runs[key] for key in (keys if keys is not None else runs)}
        self.hashes = {}
        self.models = {}
        for key, run in self.runs.items():
            path = run["path"] / "model.pt"
            sha256 = digest(path)
            if sha256 != run["checkpoint_sha256"]:
                raise ValueError(f"M3 checkpoint hash mismatch for {key}")
            self.hashes[key] = sha256
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.models[key] = RiskProbe(state, run).cuda().eval()

    def score(self, last: Tensor, mean32: Tensor) -> list[dict[str, float]]:
        """Undo M3's positive class reweighting once, in probability space."""
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            raw = torch.stack(
                [probe(last, mean32) for probe in self.models.values()], dim=1
            )
        finally:
            torch.set_float32_matmul_precision(previous_precision)
        raw = raw.cpu().numpy()
        values = raw.astype(np.float64)
        corrected = values / (values + self.pos_weight * (1 - values))
        return [dict(zip(self.models, row.tolist(), strict=True)) for row in corrected]

    def dev_reference(self) -> dict[str, dict[str, float]]:
        """Read the original weighted probabilities and use M3's correction."""
        values = {}
        for key, run in self.runs.items():
            saved = read_csv(run["path"] / "dev.csv", "p_failure", float)
            values[key] = {
                i: p / (p + self.pos_weight * (1 - p)) for i, p in saved.items()
            }
        return values


class Escalate(Exception):
    """Stop the small model before its first argmax and release its generation state."""


class FirstStep(LogitsProcessor):
    """Inspect the completed prefill before generate selects the first answer token."""

    def __init__(
        self,
        model: "Gemma",
        inputs: dict,
        items: list[dict],
        probes: Probes | None,
        threshold: dict | None,
        timed: bool,
        prefill_only: bool,
    ) -> None:
        self.model = model
        self.inputs = inputs
        self.items = items
        self.probes = probes
        self.threshold = threshold
        self.timed = timed
        self.prefill_only = prefill_only
        self.prefill_start = perf_counter()
        self.prefill_seconds = 0.0
        self.probe_seconds = 0.0
        self.called = False
        self.scores = [{} for _ in items]

    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        if self.called:
            return scores
        self.called = True
        if self.timed:
            torch.cuda.synchronize()
            self.prefill_seconds = perf_counter() - self.prefill_start
        if self.probes is not None:
            if (
                input_ids.shape != self.inputs["input_ids"].shape
                or self.model.residual is None
            ):
                raise RuntimeError("Risk scoring must run at prompt prefill")
            start = perf_counter()
            windows = [
                state[mask.bool()][-WINDOW:].float()
                for state, mask in zip(
                    self.model.residual, self.inputs["attention_mask"], strict=True
                )
            ]
            self.model.residual = None
            last = torch.stack([window[-1] for window in windows])
            mean32 = torch.stack([window.mean(dim=0) for window in windows])
            self.scores = self.probes.score(last, mean32)
            if self.timed:
                torch.cuda.synchronize()
                self.probe_seconds = perf_counter() - start
        if self.prefill_only:
            raise Escalate
        if self.threshold is not None:
            (item,), (score,) = self.items, self.scores
            if upgrade(item["id"], next(iter(score.values())), self.threshold):
                raise Escalate
        return scores


class Gemma:
    """Run the pinned small model or a verified full-precision 4B snapshot."""

    def __init__(self, name: str, location: Path) -> None:
        self.small = name == "1b"
        self.residual = None
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        self.tokenizer.padding_side = "left"
        cls = AutoModelForCausalLM if self.small else Gemma3ForConditionalGeneration
        self.model = (
            cls.from_pretrained(
                location,
                dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
            )
            .cuda()
            .eval()
        )
        gen = self.model.generation_config
        self.eos = set(
            gen.eos_token_id
            if isinstance(gen.eos_token_id, list)
            else [gen.eos_token_id]
        )
        files = (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "added_tokens.json",
        )
        source = location / "source.json"
        self.config = {
            "model": MODEL if self.small else LARGE_MODEL,
            "official_revision": MODEL_REVISION if self.small else LARGE_REVISION,
            "source": json.loads(source.read_text()) if source.exists() else {},
            "metadata_sha256": {
                name: digest(location / name)
                for name in files
                if (location / name).is_file()
            },
            "weights_sha256": {
                path.name: digest(path)
                for path in sorted(location.glob("*.safetensors"))
            },
            "prompt": PROMPT,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "dtype": "float32",
            "attention": "eager",
            "tf32": False,
            "padding_side": "left",
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "max_new_tokens": MAX_TOKENS,
            "eos_token_ids": sorted(self.eos),
        }

    def capture(self, module: nn.Module, args: tuple, output: Tensor) -> None:
        """Keep only the layer output during the first forward pass."""
        self.residual = output[0] if isinstance(output, tuple) else output
        self.hook.remove()

    def tokenize(self, items: list[dict]) -> dict:
        """Render the model's own chat template before adding left padding."""
        prompts = []
        for item in items:
            content = PROMPT.format(question=item["question"])
            if not self.small:
                content = [{"type": "text", "text": content}]
            prompts.append(
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return self.tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")

    @torch.inference_mode()
    def generate(
        self,
        items: list[dict],
        probes: Probes | None = None,
        threshold: dict | None = None,
        timed: bool = False,
        prefill_only: bool = False,
    ) -> tuple[list[tuple[list[int], str]], FirstStep | None, list[int]]:
        """Continue ordinary greedy generation after the hook, or abort for 4B."""
        inputs = self.tokenize(items)
        lengths = inputs["attention_mask"].sum(1).tolist()
        step = (
            FirstStep(self, inputs, items, probes, threshold, timed, prefill_only)
            if (probes or timed or prefill_only)
            else None
        )
        if probes is not None:
            self.hook = self.model.model.layers[LAYER].register_forward_hook(
                self.capture
            )
        try:
            sequences = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=MAX_TOKENS,
                logits_processor=[step] if step is not None else None,
                disable_compile=True,
            )
        except Escalate:
            return [], step, lengths
        finally:
            if probes is not None:
                self.hook.remove()
                self.residual = None
        answers = []
        for tokens in sequences[:, inputs["input_ids"].shape[1] :].tolist():
            end = next(
                (index + 1 for index, token in enumerate(tokens) if token in self.eos),
                len(tokens),
            )
            tokens = tokens[:end]
            answers.append(
                (tokens, self.tokenizer.decode(tokens, skip_special_tokens=True))
            )
        return answers, step, lengths
