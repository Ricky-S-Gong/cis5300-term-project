"""Locked A/B top-10/20/30 causal interventions on GSM8K test."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from behaviors import KNOWN, inputs_manifest, run, sae_checkpoint, write_once

SPLIT = "test"
BEHAVIORS = ("A", "B")
SIZES = (10, 20, 30)


def freeze(old: Path, out: Path, behaviors: tuple = BEHAVIORS) -> dict:
    """Bind the train rankings, generation protocol, and scoring inputs."""
    prior = run.load(old / "experiment-lock.json")
    selection = prior["selection"]
    provenance = inputs_manifest()
    assert selection["inputs"] == provenance
    assert run.load(old / "test-generation.json") == prior["generation"]
    bitmap = old / "train-activation.npz"
    assert run.digest(bitmap) == selection["activation"]
    groups, ranks, active_counts = {}, {}, {}
    with np.load(bitmap, allow_pickle=False) as archive:
        active = np.unpackbits(archive["packed"], axis=1)
    assert active.shape == (6726, 16384)
    for behavior in behaviors:
        ranking = old / f"train-{behavior}-ranking.json"
        ranks[behavior] = run.digest(ranking)
        ordered = sorted(run.load(ranking)["ranking"], key=lambda row: (-row[3], -row[1], row[0]))
        selected = [i for i, hits, _, gap in ordered if hits >= 10 and gap > 0]
        assert len(selected) >= 30 and len(set(selected)) == len(selected)
        for size in SIZES:
            name = f"{behavior}{size}"
            groups[name] = selected[:size]
            active_counts[name] = dict(sorted(Counter(active[:, selected[:size]].sum(axis=1).tolist()).items()))
    lock = dict(
        selection=groups,
        behaviors=list(behaviors),
        rankings=ranks,
        train_active_count={k: {str(n): c for n, c in v.items()} for k, v in active_counts.items()},
        overlap={f"{a}/{b}": len(set(aa) & set(bb)) for a, aa in groups.items() for b, bb in groups.items()},
        generation=prior["generation"],
        checkpoint=selection["checkpoint"],
        train_activation=selection["activation"],
        inputs=provenance,
        layer=run.LAYER,
        position="last valid prompt token at prefill",
        exclusions=sorted(key for key in KNOWN if key.startswith("gsm8k-test-")),
        test_opportunities=run.digest(old / "test-opportunities.json"),
        code={p.name: run.digest(p) for p in (Path(__file__), Path(run.__file__))},
        inference_code={
            path: run.digest(Path(run.__file__).parent.parent / path)
            for path in ("routing/inference.py", "routing/run.py", "routing/protocol.py")
        },
    )
    assert all(prior["selection"]["code"][p] == v for p, v in lock["inference_code"].items())
    assert prior["selection"]["code"]["run.py"] == lock["code"]["run.py"]
    write_once(out / "lock.json", lock)
    return lock


def signature(active: list[int]) -> str:
    """Identify interventions with identical active coefficients on a question."""
    return "reconstruction" if not active else "-".join(map(str, active))


def record(out: Path, question: str, intervention: str) -> Path:
    return out / "answers" / question / f"{intervention}.json"


@torch.inference_mode()
def scan(old: Path, out: Path, lock: dict, items: list, model, sae) -> None:
    """Find the effective conditions and import compatible prior answers."""
    groups = lock["selection"]
    union = sorted(set().union(*map(set, groups.values())))
    old_activation = run.load(old / "test-activation.json")
    compatible = []
    for root in sorted(old.parent.glob("behavior-study-joint-*")):
        path = root / "lock.json"
        if root.resolve() == out.resolve() or not path.exists():
            continue
        previous = run.load(path)
        keys = ("generation", "checkpoint", "inputs", "layer", "position", "inference_code")
        if all(previous[k] == lock[k] for k in keys) and previous["code"]["run.py"] == lock["code"]["run.py"]:
            compatible.append(root)
    design, jobs, cached = {}, [], 0
    for item in items:
        key = item["id"]
        inputs = model.tokenize([item])
        assert inputs["input_ids"].shape[1] == item["prompt_tokens"]
        observed = []
        handle = run.hook(model, sae, inputs, None, observed, scan=True)
        try:
            model.model.model(**inputs, use_cache=True)
        finally:
            handle.remove()
        assert len(observed) == 1
        active = {i for i, keep in zip(union, (observed[0][0, union] > 0).tolist()) if keep}
        assert active & {801, 1589} == set(old_activation[key]) & set(union)
        design[key] = {name: signature(sorted(active & set(group))) for name, group in groups.items()}
        for intervention in sorted(set(design[key].values()) | {"reconstruction"}):
            dest = record(out, key, intervention)
            prior_name = "joint" if intervention == "801-1589" else intervention
            source = old / SPLIT / prior_name / f"{key}.json"
            candidates = [record(root, key, intervention) for root in compatible]
            if prior_name in {"reconstruction", "801", "1589", "joint"}:
                candidates.insert(0, source)
            source = next((path for path in candidates if path.is_file()), None)
            if source is not None:
                assert run.load(source)["id"] == key
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.hardlink_to(source)
                cached += 1
            jobs.append([key, intervention])
    jobs.sort(key=lambda job: (job[1] != "reconstruction", job[0], job[1]))
    write_once(out / "design.json", design)
    write_once(out / "queue.json", jobs)
    print(dict(total=len(jobs), cached=cached, pending=len(jobs)-cached,
               active={name: sum(v[name] != "reconstruction" for v in design.values()) for name in groups}),
          flush=True)


def worker(old: Path, out: Path) -> None:
    """Scan once, then claim individual persistent jobs until the queue drains."""
    lock = run.load(out / "lock.json")
    assert run.digest(Path(__file__)) == lock["code"][Path(__file__).name]
    config, _, sae = sae_checkpoint()
    assert config["checkpoint_sha256"] == lock["checkpoint"]
    items = run.read_items(run.M3_ROOT, SPLIT)
    assert len(items) == len({item["id"] for item in items}) == 1319
    model = run.Gemma("1b", run.M3_ROOT / "gemma-mirror")
    parser = run.AnswerParser(run.M3_ROOT, out)
    assert run.profile(model, parser, 1) == lock["generation"]
    if not (out / "queue.json").exists():
        scan(old, out, lock, items, model, sae)
    by_id = {item["id"]: item for item in items}
    done = 0
    for key, intervention in run.load(out / "queue.json"):
        path = record(out, key, intervention)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as claim:
            try:
                fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            condition = intervention if intervention == "reconstruction" else tuple(map(int, intervention.split("-")))
            run.atomic_json(path, run.generate(model, sae, parser, by_id[key], condition))
        done += 1
        if done % 25 == 0:
            print(dict(completed=done), flush=True)


def supervise(
    old: Path, out: Path, behaviors: tuple = BEHAVIORS, *,
    initialize=None, worker_script: str = __file__,
) -> None:
    """Use up to five idle A100s and replace interrupted workers."""
    with (out / "supervisor.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if initialize is None:
            freeze(old, out, behaviors)
        else:
            initialize(old, out)
        children, failures = {}, Counter()
        while True:
            for gpu, process in list(children.items()):
                status = process.poll()
                if status is not None:
                    del children[gpu]
                    failures[gpu] += status != 0
                    print(dict(gpu=gpu, exit=status), flush=True)
            queue = out / "queue.json"
            if queue.exists() and not children and all(
                record(out, *job).exists() for job in run.load(queue)
            ):
                write_once(out / "generation-complete.json", {"jobs": len(run.load(queue))})
                return
            if not children and sum(failures.values()) >= 5:
                raise RuntimeError("Repeated worker failures. Inspect worker logs.")
            gpus = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
            )
            occupied = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
            ).splitlines()
            limit = 5 if queue.exists() else 1
            for line in gpus.splitlines():
                gpu, uuid, name, memory, utilization = map(str.strip, line.split(","))
                if len(children) >= limit:
                    break
                if (gpu in children or failures[gpu] >= 2 or uuid in occupied or
                        "A100" not in name or int(memory) > 32 or int(utilization) != 0):
                    continue
                with (out / f"worker-{gpu}.log").open("a") as log:
                    children[gpu] = subprocess.Popen(
                        [sys.executable, "-u", worker_script, "worker", str(old), str(out)],
                        stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid),
                    )
                print(dict(gpu=gpu, pid=children[gpu].pid), flush=True)
            time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "supervise", "worker"))
    parser.add_argument("old", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--behaviors", nargs="+", choices=("A", "B", "C"), default=BEHAVIORS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "worker":
        worker(args.old, args.out)
    else:
        {"freeze": freeze, "supervise": supervise}[args.phase](args.old, args.out, tuple(args.behaviors))


if __name__ == "__main__":
    main()
