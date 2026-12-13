"""Run the 1B single-latent GSM8K intervention on Spruce."""

import argparse
import json
import re
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "routing"))
from inference import LAYER, AnswerParser, Gemma, RiskProbe  # noqa: E402
from models import SAE  # noqa: E402
from protocol import M3_ROOT, atomic_json, digest, read_labels, selected_runs  # noqa: E402
from run import profile, read_items  # noqa: E402

KEY = "tuned-last-logistic/5300"


def load(path: Path):
    return json.loads(path.read_text())


def checkpoint():
    weight, runs = selected_runs(M3_ROOT)
    run = runs[KEY]
    path = run["path"] / "model.pt"
    if digest(path) != run["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    return weight, run, torch.load(path, weights_only=True, map_location="cpu")


def archived(split, sae, probe):
    rows = read_labels(M3_ROOT, split)
    with ZipFile(M3_ROOT / "cis5300-m3-data.archive") as archive:
        with archive.open(f"{split}/raw_last.npy") as stream:
            raw = torch.from_numpy(np.load(stream, allow_pickle=False)).float()
    assert len(raw) == len(rows) and torch.isfinite(raw).all()
    lengths = torch.ones(len(rows), dtype=torch.long)
    torch.set_float32_matmul_precision("high")
    acts = torch.cat([sae.encode(batch.cuda()) for batch in raw.split(64)])
    scaled = acts / probe.scale
    logits = probe.probe(scaled, lengths.cuda())
    contribution = scaled * probe.probe.head.weight.flatten()
    return rows, acts, logits, contribution


def select(out, sae, probe, run, weight):
    train, acts, logits, contribution = archived("train", sae, probe)
    labels = np.array([r["failure"] for r in train], dtype=bool)
    scores = logits.cpu().numpy()
    changed = contribution.cpu().numpy()
    n = labels.sum()
    auc = roc_auc_score(labels, scores)
    drops = np.concatenate(
        [
            auc
            - (
                rankdata(scores[:, None] - chunk, axis=0)[labels].sum(axis=0)
                - n * (n + 1) / 2
            )
            / (n * (~labels).sum())
            for chunk in np.array_split(changed, 128, axis=1)
        ]
    )
    targets = np.lexsort((np.arange(len(drops)), -drops))[:2].tolist()
    statistics = (
        torch.stack(
            [
                (acts != 0).float().mean(0),
                acts.abs().mean(0) * sae.W_dec.norm(dim=1),
            ],
            dim=1,
        )
        .cpu()
        .numpy()
    )
    normalized = statistics / statistics.std(axis=0)
    rng = np.random.default_rng(5300)
    used = set(targets)
    pairs = []
    for target in targets:
        distance = np.linalg.norm(normalized - normalized[target], axis=1)
        eligible = sorted(
            (i for i in np.flatnonzero(statistics[:, 0]) if i not in used),
            key=lambda i: (distance[i], i),
        )
        control = int(rng.choice(eligible[:20]))
        used.add(control)
        pairs.append(
            dict(target=target, control=control, distance=float(distance[control]))
        )
    for latent in used:
        explicit = acts[:64].clone()
        explicit[:, latent] = 0
        actual = probe.probe(
            explicit / probe.scale, torch.ones(64, device="cuda", dtype=torch.long)
        )
        torch.testing.assert_close(
            actual, logits[:64] - contribution[:64, latent], atol=1e-4, rtol=1e-4
        )
    dev, _, dev_logits, _ = archived("dev", sae, probe)
    import csv

    with (run["path"] / "dev.csv").open() as stream:
        reference = {
            row["id"]: float(row["p_failure"]) for row in csv.DictReader(stream)
        }
    p = dev_logits.sigmoid().cpu().numpy().astype(float)
    ref = np.array([reference[row["id"]] for row in dev])

    def correction(v):
        return v / (v + weight * (1 - v))

    error = float(np.max(np.abs(correction(p) - correction(ref))))
    if error > 0.001:
        raise ValueError(f"M3 dev probabilities differ by {error}")
    result = dict(
        pairs=pairs,
        checkpoint=run["checkpoint_sha256"],
        dev_probability_max_error=error,
        train_auc=float(auc),
        features={
            i: dict(
                train_auroc_drop=float(drops[i]),
                activation=float(statistics[i, 0]),
                residual_change=float(statistics[i, 1]),
            )
            for i in sorted(used)
        },
    )
    atomic_json(out / "selection.json", result)
    print(result, flush=True)


def hook(model, sae, inputs, latent, observed, scan=False):
    """Modify a singleton prefill once and preserve the layer's output structure."""
    expected = inputs["input_ids"].shape[1]

    def apply(module, args, output):
        residual = output[0] if isinstance(output, tuple) else output
        if observed or residual.shape[:2] != (1, expected):
            raise ValueError("Unexpected intervention location")
        hidden = residual[:, -1, :]
        encoded = sae.encode(torch.nn.functional.pad(hidden, (0, 0, 0, 7)))[:1]
        observed.append(encoded)
        handle.remove()
        if scan or latent == "original":
            return None
        baseline = sae.decode(encoded)
        if latent != "reconstruction":
            indices = [latent] if isinstance(latent, int) else list(latent)
            changed = encoded.clone()
            changed[:, indices] = 0
            replacement = sae.decode(changed)
            torch.testing.assert_close(
                replacement - baseline,
                -(encoded[:, indices, None] * sae.W_dec[indices]).sum(dim=1),
                # Subtracting two FP32 reconstructions adds rounding error.
                atol=1e-3,
                rtol=1e-3,
            )
            if not encoded[0, indices].any():
                assert torch.equal(replacement, baseline)
        else:
            replacement = baseline
        modified = residual.clone()
        modified[:, -1, :] = replacement
        assert torch.equal(modified[:, :-1, :], residual[:, :-1, :])
        return (modified, *output[1:]) if isinstance(output, tuple) else modified

    handle = model.model.model.layers[LAYER].register_forward_hook(apply)
    return handle


def generate(model, sae, parser, item, condition):
    observed = []
    handle = (
        hook(model, sae, model.tokenize([item]), condition, observed)
        if condition != "plain"
        else None
    )
    start = perf_counter()
    try:
        [(tokens, output)], _, _ = model.generate([item])
    finally:
        if handle is not None:
            handle.remove()
    if handle is not None and len(observed) != 1:
        raise ValueError("Prefill hook failed to run once")
    return dict(
        id=item["id"],
        seconds=perf_counter() - start,
        **parser.result(item, output, tokens, model.eos),
    )


def tasks(items, activation):
    for row in items:
        key = row["id"]
        if activation[key]:
            yield row, "reconstruction"
        for latent in activation[key]:
            yield row, latent


def schedule(out, split, items, activation, shards):
    """Assign unfinished requests by estimated decode cost before starting workers."""
    reference = HERE.parents[3] / "results" / split / "1b"
    costs = {
        row["id"]: load(reference / f"{row['id']}.json")["generated_tokens"] + 16
        for row in items
        if activation[row["id"]]
    }
    pending = [
        (row["id"], condition)
        for row, condition in tasks(items, activation)
        if not (out / split / str(condition) / f"{row['id']}.json").exists()
    ]
    round_robin = [
        sum(costs[key] for key, _ in pending[shard::shards]) for shard in range(shards)
    ]
    queues = [[] for _ in range(shards)]
    loads = [0] * shards
    for key, condition in sorted(pending, key=lambda task: -costs[task[0]]):
        shard = min(range(shards), key=loads.__getitem__)
        queues[shard].append((key, condition))
        loads[shard] += costs[key]
    assert {tuple(job) for queue in queues for job in queue} == set(pending)
    assert sum(map(len, queues)) == len(pending)
    atomic_json(out / f"{split}-schedule.json", dict(queues=queues, loads=loads))
    print(
        dict(
            split=split, pending=len(pending), round_robin=round_robin, balanced=loads
        ),
        flush=True,
    )


def report(out, split, items, activation, conditions, sae, probe):
    rows, _, logits, contributions = archived(split, sae, probe)
    assert [r["id"] for r in rows] == [r["id"] for r in items]
    labels = [r["failure"] for r in rows]
    items_by_id = {row["id"]: idx for idx, row in enumerate(rows)}
    full = logits.cpu().numpy()
    cases = []
    delta = np.zeros((len(items), len(conditions)))
    per_latent = []
    for col, latent in enumerate(conditions):
        changed = full - contributions[:, latent].cpu().numpy()
        flags = dict(
            changed=0,
            improved=0,
            harmed=0,
            base_parse_fail=0,
            parse_fail=0,
            base_truncated=0,
            truncated=0,
            active=0,
        )
        for index, row in enumerate(items):
            key = row["id"]
            if latent not in activation[key]:
                continue
            base = load(out / split / "reconstruction" / f"{key}.json")
            intervention = load(out / split / str(latent) / f"{key}.json")
            diff = int(intervention["correct"]) - int(base["correct"])
            answer_changed = base["parsed_answer"] != intervention["parsed_answer"]
            delta[index, col] = diff
            flags["active"] += 1
            flags["changed"] += answer_changed
            flags["improved"] += diff == 1
            flags["harmed"] += diff == -1
            flags["base_parse_fail"] += not base["parse_ok"]
            flags["parse_fail"] += not intervention["parse_ok"]
            flags["base_truncated"] += base["truncated"]
            flags["truncated"] += intervention["truncated"]
            cases.append(
                dict(
                    id=key,
                    latent=latent,
                    question=row["question"],
                    gold=row["answer"],
                    base=base["parsed_answer"],
                    intervention=intervention["parsed_answer"],
                    diff=diff,
                    answer_changed=answer_changed,
                )
            )
        per_latent.append(
            dict(
                latent=latent,
                **flags,
                auroc=float(roc_auc_score(labels, changed)),
                ap=float(average_precision_score(labels, changed)),
            )
        )
    effects = delta
    if len(conditions) == 4:
        effects = np.column_stack(
            [
                delta,
                delta[:, 0] - delta[:, 1],
                delta[:, 2] - delta[:, 3],
                delta[:, ::2].mean(1) - delta[:, 1::2].mean(1),
            ]
        )
    rng = np.random.default_rng(5300)
    draws = np.array(
        [
            effects[rng.integers(len(items), size=len(items))].mean(0)
            for _ in range(10000)
        ]
    )
    results = dict(
        n=len(items),
        union=sum(bool(v) for v in activation.values()),
        base_auroc=float(roc_auc_score(labels, full)),
        base_ap=float(average_precision_score(labels, full)),
        latents=per_latent,
        effects_pp=(100 * effects.mean(0)).tolist(),
        ci_pp=(100 * np.quantile(draws, [0.025, 0.975], axis=0)).T.tolist(),
        cases=cases,
    )
    selection = load(out / "selection.json")
    if "targets" in selection:
        masks = load(out / f"{split}-wording.json")
        assert set(masks) == {row["id"] for row in rows}
        results["wording"] = {}
        for col, latent in enumerate(conditions):
            inside = np.array([str(latent) in masks[row["id"]] for row in rows])
            active = np.array([latent in activation[row["id"]] for row in rows])
            valid = np.array([row["parse_ok"] and not row["truncated"] for row in rows])
            failures = np.asarray(labels, dtype=bool)
            restored = failures & (delta[:, col] == 1)
            latent_slices = {}
            for name, mask in (
                ("inside", inside),
                ("outside", ~inside),
                ("all", np.ones(len(rows), dtype=bool)),
            ):
                changes = delta[mask, col]
                n = len(changes)
                intervals = None
                if n:
                    bootstrap = np.array(
                        [changes[rng.integers(n, size=n)].mean() for _ in range(10000)]
                    )
                    intervals = (100 * np.quantile(bootstrap, [0.025, 0.975])).tolist()
                latent_slices[name] = dict(
                    n=n,
                    active=int((mask & active).sum()),
                    valid=int((mask & valid).sum()),
                    numeric_wrong=int((mask & valid & failures).sum()),
                    improved=int((changes == 1).sum()),
                    harmed=int((changes == -1).sum()),
                    restored_original_wrong=int((mask & restored).sum()),
                    effect_pp=float(100 * changes.mean()) if n else None,
                    ci_pp=intervals,
                )
            results["wording"][latent] = latent_slices
            for case in cases:
                if case["latent"] == latent:
                    case["matches_wording"] = str(latent) in masks[case["id"]]
                    case["original_wrong"] = bool(labels[items_by_id[case["id"]]])
    atomic_json(out / f"{split}-report.json", results)
    print({k: v for k, v in results.items() if k != "cases"}, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=["select", "scan", "pilot", "schedule", "generate", "report", "lock"],
    )
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    out, split = args.out, args.split
    out.mkdir(parents=True, exist_ok=True)
    weight, run, state = checkpoint()
    sae = (
        SAE(
            {
                k.removeprefix("sae.").lower(): v
                for k, v in state.items()
                if k.startswith("sae.")
            }
        )
        .cuda()
        .eval()
    )
    probe = RiskProbe(state, run).cuda().eval()
    if args.phase == "select":
        assert split == "dev"
        select(out, sae, probe, run, weight)
        return

    selection = load(out / "selection.json")
    assert selection["checkpoint"] == run["checkpoint_sha256"]
    conditions = (
        [target["latent"] for target in selection["targets"]]
        if "targets" in selection
        else [pair[k] for pair in selection["pairs"] for k in ("target", "control")]
    )
    code = {
        str(path.relative_to(HERE.parent)): digest(path)
        for path in (Path(__file__).resolve(), *(HERE.parent / "routing").glob("*.py"))
    }
    manifest = dict(
        selection=selection,
        code=code,
        layer=LAYER,
        position="last prompt token",
        data=digest(M3_ROOT / "cis5300-m3-data.archive"),
        prompts=digest(M3_ROOT / "cis5300-m3-prompts.archive"),
    )
    if split == "test":
        locked = load(out / "experiment-lock.json")
        assert locked["experiment"] == manifest
    items = read_items(M3_ROOT, split)
    activation_path = out / f"{split}-activation.json"
    if args.phase == "scan" and "targets" in selection:
        # Apply the frozen wording rules without reading outputs or activations.
        rules = {
            str(t["latent"]): re.compile(t["pattern"], re.I)
            for t in selection["targets"]
        }
        atomic_json(
            out / f"{split}-wording.json",
            {
                row["id"]: [
                    latent
                    for latent, pattern in rules.items()
                    if pattern.search(row["question"])
                ]
                for row in items
            },
        )
    if args.phase == "schedule":
        schedule(out, split, items, load(activation_path), args.shards)
        return
    if args.phase == "report":
        report(out, split, items, load(activation_path), conditions, sae, probe)
        return
    if args.phase == "lock":
        assert split == "dev"
        for shard in range(args.shards):
            assert load(out / f"pilot-{shard}.json")["passed"]
        assert load(out / "dev-report.json")["n"] == len(items)
        atomic_json(
            out / "experiment-lock.json",
            dict(
                experiment=manifest,
                generation=load(out / "dev-generation.json"),
                bootstrap=dict(seed=5300, resamples=10000),
                matched_pairs=conditions,
            ),
        )
        return
    model = Gemma("1b", M3_ROOT / "gemma-mirror")
    parser = AnswerParser(M3_ROOT, out)
    config = profile(model, parser, 1)
    if split == "test":
        assert config == locked["generation"]
    config_path = out / f"{split}-generation.json"
    if config_path.exists():
        assert load(config_path) == config
    elif args.phase == "scan":
        atomic_json(config_path, config)
    else:
        raise ValueError("Run activation scan first")

    if args.phase == "scan":
        activation = {}
        for item in items:
            inputs = model.tokenize([item])
            assert inputs["input_ids"].shape[1] == item["prompt_tokens"]
            observed = []
            handle = hook(model, sae, inputs, None, observed, scan=True)
            try:
                model.model.model(**inputs, use_cache=True)
            finally:
                handle.remove()
            activation[item["id"]] = [
                latent for latent in conditions if observed[0][0, latent]
            ]
        if "targets" in selection:
            previous = out.parent / "ablation"
            assert (
                load(previous / "selection.json")["checkpoint"]
                == selection["checkpoint"]
            )
            assert load(previous / f"{split}-generation.json") == config
            cached = out / split / "reconstruction"
            cached.mkdir(parents=True, exist_ok=True)
            for key, enabled in activation.items():
                source = previous / split / "reconstruction" / f"{key}.json"
                dest = cached / source.name
                if enabled and source.is_file() and not dest.exists():
                    assert load(source)["id"] == key
                    dest.hardlink_to(source)
        atomic_json(activation_path, activation)
        print(
            dict(
                split=split,
                active={
                    j: sum(j in v for v in activation.values()) for j in conditions
                },
                union=sum(bool(v) for v in activation.values()),
                jobs=sum(len(v) + bool(v) for v in activation.values()),
            ),
            flush=True,
        )
        return

    activation = load(activation_path)
    assert set(activation) == {row["id"] for row in items}
    if args.phase == "pilot":
        groups = {}
        for row in items:
            groups.setdefault(tuple(activation[row["id"]]), []).append(row)
        chosen = []
        while len(chosen) < 32:
            for group in groups.values():
                if group and len(chosen) < 32:
                    chosen.append(group.pop(0))
        checks = []
        for row in chosen[args.shard :: args.shards]:
            original = generate(model, sae, parser, row, "plain")
            recorded = generate(model, sae, parser, row, "original")
            assert original["token_sha256"] == recorded["token_sha256"]
            routing = (
                load(HERE.parents[3] / "results" / split / "1b" / f"{row['id']}.json")
                if (
                    HERE.parents[3] / "results" / split / "1b" / f"{row['id']}.json"
                ).exists()
                else None
            )
            baseline = generate(model, sae, parser, row, "reconstruction")
            active = activation[row["id"]]
            cached = out / split / "reconstruction" / f"{row['id']}.json"
            if cached.exists():
                assert load(cached)["token_sha256"] == baseline["token_sha256"]
            checks.append(
                dict(
                    id=row["id"],
                    condition="reconstruction",
                    seconds=baseline["seconds"],
                    routing_token_match=None
                    if routing is None
                    else routing["token_sha256"] == original["token_sha256"],
                )
            )
            for latent in active + [j for j in conditions if j not in active][:1]:
                trial = generate(model, sae, parser, row, latent)
                if latent not in active:
                    assert baseline["token_sha256"] == trial["token_sha256"]
                else:
                    checks.append(
                        dict(id=row["id"], condition=latent, seconds=trial["seconds"])
                    )
                file = out / split / str(latent) / f"{row['id']}.json"
                if latent in active:
                    file.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(file, trial)
            file = out / split / "reconstruction" / f"{row['id']}.json"
            if active:
                file.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(file, baseline)
        atomic_json(out / f"pilot-{args.shard}.json", dict(passed=True, checks=checks))
        print(f"Pilot shard {args.shard} passed", flush=True)
        return

    by_id = {row["id"]: row for row in items}
    queues = load(out / f"{split}-schedule.json")["queues"]
    assert len(queues) == args.shards
    queue = queues[args.shard]
    for index, (key, condition) in enumerate(queue, start=1):
        assert (
            activation[key]
            if condition == "reconstruction"
            else condition in activation[key]
        )
        file = out / split / str(condition) / f"{key}.json"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(file, generate(model, sae, parser, by_id[key], condition))
        if index % 25 == 0 or index == len(queue):
            print(f"{split} shard {args.shard}: {index}/{len(queue)}", flush=True)


if __name__ == "__main__":
    main()
