"""Reproducible eight-way comparison with held-out validation and test."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from nns_run import Job, b
from v2_data import datasets

PACKS = (
    ("loop", "linear4", "mars4", "mars9"),
    ("base", "isolated4", "isolated9", "macro9"),
)
SEEDS = (101, 102, 103)


@torch.no_grad()
def measure(m, task, split):
    x, y, *meta = split
    m.eval()
    z = torch.cat([m(t.cuda()) for t in x.split(64)]).cpu()
    m.train()
    assert torch.isfinite(z).all()
    if task == "maze":
        loss = F.binary_cross_entropy_with_logits(
            z, y, pos_weight=torch.tensor(3.0)
        ).item()
        solve = 100 * b.eval_maze_solve_rate(
            z.sigmoid().numpy(), x.numpy(), *[t.numpy() for t in meta]
        )
        return {"loss": loss, "accuracy": solve}
    loss = F.cross_entropy(z.flatten(0, 1), y.flatten()).item()
    mask = y != -100
    hit = z.argmax(-1)[mask] == y[mask]
    scores = {"loss": loss, "accuracy": 100 * hit.double().mean().item()}
    if task == "lm":
        scores["bpc"] = loss / math.log(2)
    else:
        scores["all_four"] = 100 * hit.view(-1, 4).all(1).double().mean().item()
    return scores


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def train_group(task, seed, variants, sets, root, quick):
    vocab, train, val, tests = sets
    if quick:
        val = tuple(t[:32] for t in val)
        tests = [tuple(t[:32] for t in test) for test in tests]
    batch = 32
    n = 8 if quick else len(train[0]) // batch
    x, y = [t[: batch * n].cuda().split(batch) for t in train]
    jobs = {}
    best = {}
    for v in variants:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        j = Job(v, task, vocab, seed, train[0][:batch], train[1][:batch])
        jobs[v] = j
        best[v] = float("inf")
        j.info.update(
            peak_mb=j.peak_mb - before / 2**20,
            steps=n,
            batch=batch,
            vocab=vocab,
            parallel=list(variants),
            device=torch.cuda.get_device_name(),
        )
    torch.cuda.synchronize()
    print(
        task,
        seed,
        variants,
        "MiB",
        round(torch.cuda.memory_reserved() / 2**20),
        flush=True,
    )
    start = time.perf_counter()
    elapsed = 0.0
    for i in range(n + 1):
        if i % (n // 8) == 0:
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            for v, j in jobs.items():
                metrics = measure(j.m, task, val)
                j.curve.append({"step": i, **metrics})
                if metrics["loss"] < best[v]:
                    best[v] = metrics["loss"]
                    j.info["best_step"] = i
                    save(j.m.state_dict(), root / f"{task}_{seed}_{v}.pt")
            print(
                task,
                seed,
                i,
                round(elapsed, 1),
                {v: round(j.curve[-1]["accuracy"], 1) for v, j in jobs.items()},
                flush=True,
            )
            torch.cuda.synchronize()
            start = time.perf_counter()
        if i == n:
            break
        p = i / n
        lr = (
            0.002
            * min(1, (i + 1) / (0.05 * n))
            * (0.55 + 0.45 * math.cos(math.pi * max(0, (p - 0.65) / 0.35)))
        )
        for j in jobs.values():
            j.step(x[i], y[i], lr)
    for v, j in jobs.items():
        assert {int(state["step"].item()) for state in j.opt.state.values()} == {n}
        prefix = root / f"{task}_{seed}_{v}"
        j.m.load_state_dict(
            torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location="cpu")
        )
        assert abs(measure(j.m, task, val)["loss"] - best[v]) < 1e-5
        scores = [measure(j.m, task, t) for t in tests]
        info = j.info
        info.update(test=scores, train_group_seconds=elapsed, examples=n * batch)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            j.step(x[0], y[0], 0.0)
        torch.cuda.synchronize()
        info["examples_s"] = 10 * batch / (time.perf_counter() - start)
        save(info, prefix.with_suffix(".json"))
        print("test", task, seed, v, scores, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["mqar", "lm", "maze"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    root = Path(".gpu/smoke_v2" if args.quick else "results_v2")
    root.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        for seed in args.seeds:
            sets = datasets(task, seed)
            for pack in PACKS:
                todo = [
                    v
                    for v in pack
                    if args.quick or not (root / f"{task}_{seed}_{v}.json").exists()
                ]
                if todo:
                    train_group(task, seed, todo, sets, root, args.quick)


if __name__ == "__main__":
    main()
