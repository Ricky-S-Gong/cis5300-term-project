"""Run the M3 matrix across available GPUs with per-run logs and restart markers."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import time

SEEDS = (5300, 5301, 5302)
SETTINGS = (("last", "logistic"), ("last", "mlp"), ("mean32", "logistic"),
            ("mean32", "mlp"), ("last32", "lstm"))
BASELINE_RUNS = tuple(
    (mode, window, head)
    for mode in ("raw", "frozen")
    for window, head in SETTINGS
)
READY = tuple(setting for setting in BASELINE_RUNS if setting[1] != "last32")
ORDERED = tuple(setting for setting in BASELINE_RUNS if setting[1] == "last32")
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Run:
    mode: str
    window: str
    head: str
    seed: int
    weight: float = 1.0

    @property
    def directory(self) -> str:
        return f"{self.mode}-{self.window}-{self.head}/seed-{self.seed}-lambda-{self.weight:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--gpus", required=True, help="Comma-separated GPU indices, up to five")
    parser.add_argument("--stage", choices=("cached", "remaining", "all", "test", "extra"), required=True)
    parser.add_argument("--gemma", default="google/gemma-3-1b-it")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    devices = args.gpus.split(",")
    if len(set(devices)) != len(devices) or not 1 <= len(devices) <= 5:
        parser.error("Use one to five distinct GPU indices")
    available = Queue()
    for device in devices:
        available.put(device)
    results = workspace / "runs"
    results.mkdir(parents=True, exist_ok=True)

    def cpu_run(run: Run, test: bool) -> bool:
        if test:
            config = results / run.directory / "config.json"
            return json.loads(config.read_text()).get("device") == "cpu"
        return run.head == "logistic" and run.mode != "tuned"

    def execute(run: Run, test: bool = False) -> None:
        out = results / run.directory
        out.mkdir(parents=True, exist_ok=True)
        split = "test" if test else "dev"
        if (out / f"{split}.json").exists():
            return
        on_cpu = cpu_run(run, test)
        device = "" if on_cpu else available.get()
        try:
            command = [
                sys.executable, "-u", str(HERE / "train.py"),
                "--archive", str(workspace / "cis5300-m3-data.archive"),
                "--sequences", str(workspace / "sequences"),
                "--output", str(out), "--mode", run.mode,
                "--window", run.window, "--head", run.head,
                "--seed", str(run.seed), "--weight", str(run.weight),
                "--device", "cpu" if on_cpu else "cuda",
            ]
            if (workspace / "sae.safetensors").is_file():
                command.extend(("--sae", str(workspace / "sae.safetensors")))
            hardware = "CPU" if on_cpu else f"GPU {device}"
            print(f"{hardware} starts {split} {run.directory}", flush=True)
            with (out / f"{split}.log").open("a") as log:
                process = subprocess.Popen(
                    command + (["--test"] if test else []),
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": device, "OMP_NUM_THREADS": "2"},
                    stdout=log, stderr=subprocess.STDOUT,
                )
                (out / f"{split}.status.json").write_text(json.dumps({"pid": process.pid, "gpu": device}))
                code = process.wait()
                (out / f"{split}.status.json").write_text(json.dumps({"pid": process.pid, "gpu": device, "exit": code}))
                if code:
                    raise RuntimeError(f"Run failed, see {out / (split + '.log')}")
        finally:
            if not on_cpu:
                available.put(device)

    def execute_group(runs: list[Run], test: bool = False) -> None:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool, ThreadPoolExecutor(max_workers=2) as cpu_pool:
            futures = [(cpu_pool if cpu_run(run, test) else pool).submit(execute, run, test) for run in runs]
            for future in futures:
                future.result()

    weights = (0.1, 1.0, 10.0)
    cached = [Run(*setting, seed) for setting in READY for seed in SEEDS]
    remaining = [Run(*setting, seed) for setting in ORDERED for seed in SEEDS]
    search = [Run("tuned", *setting, 5300, weight) for setting in SETTINGS for weight in weights]

    def choose(window: str, head: str) -> list[Run]:
        candidates = [run for run in search if (run.window, run.head) == (window, head)]
        winner = max(candidates, key=lambda run: (
            json.loads((results / run.directory / "dev.json").read_text())["failure_auroc"],
            -run.weight,
        ))
        return [Run("tuned", window, head, seed, winner.weight) for seed in SEEDS]

    def prepare_sequences() -> None:
        if all((workspace / "sequences" / f"{split}.npz").is_file() for split in ("train", "dev", "test")):
            return
        local_model = Path(args.gemma)
        if local_model.is_dir():
            deadline = time.monotonic() + 3600
            while not (local_model / "model.safetensors").is_file():
                if time.monotonic() >= deadline:
                    raise ValueError(f"Gemma model download is incomplete: {local_model}")
                time.sleep(15)
        device = available.get()
        try:
            print(f"GPU {device} starts Last32 extraction", flush=True)
            with (workspace / "extract.log").open("a") as log:
                command = [
                    sys.executable, "-u", str(HERE / "prepare.py"),
                    str(workspace / "cis5300-m3-data.archive"),
                    str(workspace / "cis5300-m3-prompts.archive"),
                    str(workspace / "sequences"), "--model", args.gemma,
                ]
                if (workspace / "sae.safetensors").is_file():
                    command.extend(("--sae", str(workspace / "sae.safetensors")))
                subprocess.run(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            available.put(device)

    if args.stage in ("cached", "remaining", "all"):
        cached_jobs = cached.copy()
        cached_jobs += [run for run in search if run.window == "last"]
        sequence_jobs = [run for run in remaining + search if run.window != "last"]
        failures = []
        with (
            ThreadPoolExecutor(max_workers=len(devices) + (args.stage == "all")) as pool,
            ThreadPoolExecutor(max_workers=2) as cpu_pool,
        ):
            pending = {}
            if args.stage == "all":
                pending[pool.submit(prepare_sequences)] = None
            for run in cached_jobs + (sequence_jobs if args.stage == "remaining" else []):
                executor = cpu_pool if cpu_run(run, False) else pool
                pending[executor.submit(execute, run)] = run
            submitted = set()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    run = pending.pop(future)
                    try:
                        future.result()
                    except (RuntimeError, subprocess.CalledProcessError, ValueError) as error:
                        failures.append(str(error))
                        print(error, flush=True)
                        continue
                    if run is None:
                        for next_run in sequence_jobs:
                            pending[pool.submit(execute, next_run)] = next_run
                        continue
                    setting = run.window, run.head
                    if run.mode != "tuned" or setting in submitted:
                        continue
                    if all((results / Run("tuned", *setting, 5300, w).directory / "dev.json").exists()
                           for w in weights):
                        submitted.add(setting)
                        for followup in choose(*setting)[1:]:
                            pending[pool.submit(execute, followup)] = followup
        if failures:
            raise RuntimeError("\n".join(failures))
        if args.stage == "cached":
            return
    chosen = [run for setting in SETTINGS for run in choose(*setting)]
    selected = cached + remaining + chosen
    if args.stage == "extra":
        if json.loads((workspace / "selection.json").read_text()) != [run.directory for run in selected]:
            raise ValueError("Saved selection differs from current dev runs")
        extra = [
            Run(run.mode, run.window, run.head, seed, run.weight)
            for run in selected if run.seed == 5300
            for seed in (5303, 5304)
        ]
        execute_group(extra)
        execute_group(extra, test=True)
        (workspace / "extended-selection.json").write_text(
            json.dumps([run.directory for run in selected + extra], indent=2),
        )
        return
    if args.stage in ("remaining", "all"):
        (workspace / "selection.json").write_text(json.dumps([run.directory for run in selected], indent=2))
    else:
        if not (workspace / "ranking.json").is_file():
            raise ValueError("Compute the dev-only ranking before running test evaluation")
        frozen = json.loads((workspace / "selection.json").read_text())
        if frozen != [run.directory for run in selected]:
            raise ValueError("Saved selection differs from current dev runs")
        execute_group(selected, test=True)


if __name__ == "__main__":
    main()
