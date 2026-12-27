"""Extend language-model training for v2 baselines and v3 models until plateau.

Reuses extend_train.inputs / checkpoint / restore / plateau and matches the
final LR of v2/v3 (0.0002) with no jump, atomic checkpointing, and test BPC
evaluated strictly on the best validation checkpoint.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

import extend_train as et
from nns_blocks import BLOCK_VARIANTS
from nns_run import Job
from nns_v3 import V3_VARIANTS
from v2_data import datasets
from v2_run import SEEDS, measure, save

OUT = Path("results_limit")
DEFAULT_MODELS = (
    "loop",
    "loop_gated",
    "base",
    "base_v2",
    "mars4",
    "spin_gated4",
    "mars9",
    "macro9",
    "macro9_v2",
    "nnt_grid4",
    "nnt_stack",
)


class JobAny(Job):
    """Same CUDA-graph AdamW Job as nns_run.Job, supporting v2, v3, and block builders."""

    def __init__(self, v, task, vocab, seed, x, y):
        if v in V3_VARIANTS:
            from bench_v3 import JobV3

            j = JobV3(v, task, vocab, seed, x, y)
            self.__dict__.update(j.__dict__)
            self._is_v3 = True
        elif v in BLOCK_VARIANTS:
            from bench_blocks import JobBlocks

            j = JobBlocks(v, task, vocab, seed, x, y)
            self.__dict__.update(j.__dict__)
            self._is_v3 = True
        else:
            super().__init__(v, task, vocab, seed, x, y)
            self._is_v3 = False


def base_dir(v: str) -> Path:
    if v in V3_VARIANTS:
        return Path("results_v3")
    if v in BLOCK_VARIANTS:
        return Path("results_blocks")
    return Path("results_v2")


def out_path(v: str, s: int) -> Path:
    return OUT / f"lm_{s}_{v}.json"


def train_variant(v: str, validation, test, max_steps: int, delta: float):
    if all(out_path(v, s).exists() for s in SEEDS):
        print(f"SKIP {v} (already done)", flush=True)
        return
    resume = OUT / f"{v}.resume.pt"
    saved = (
        torch.load(resume, weights_only=True, map_location="cpu")
        if resume.exists()
        else {}
    )
    start = saved.get("step", et.START)
    jobs = {}
    bdir = base_dir(v)
    for seed in SEEDS:
        init = bdir / f"lm_{seed}_{v}.pt"
        meta = json.loads(init.with_suffix(".json").read_text())
        assert meta["best_step"] == et.START, (v, seed, meta["best_step"])
        j = JobAny(v, "lm", 96, seed, validation[0][:32], validation[1][:32])
        if saved:
            et.restore(j, saved["jobs"][seed])
            assert (
                abs(measure(j.m, "lm", validation)["bpc"] - j.curve[-1]["bpc"]) < 1e-5
            )
        else:
            j.m.load_state_dict(torch.load(init, weights_only=True, map_location="cpu"))
            metrics = measure(j.m, "lm", validation)
            assert abs(metrics["bpc"] - meta["curve"][-1]["bpc"]) < 1e-5
            j.curve.append({"step": et.START, **metrics})
            save(j.m.state_dict(), out_path(v, seed).with_suffix(".pt"))
        jobs[seed] = j
    del saved
    step = start
    batches = {}
    base = et.START
    t0 = time.perf_counter()
    while step < max_steps and not et.plateau(
        [j.curve for j in jobs.values()], delta=delta, min_points=et.MIN_POINTS
    ):
        if not batches or step % 4096 == 0:
            for s in SEEDS:
                xy, base = et.inputs(s, step)
                batches[s] = tuple(t.split(32) for t in xy)
        index = step - base
        chunk = {
            s: tuple(
                torch.stack(t[index : index + et.INTERVAL]).cuda() for t in batches[s]
            )
            for s in SEEDS
        }
        torch.cuda.synchronize()
        for i in range(et.INTERVAL):
            updates = step - et.START + i + 1
            lr = (
                et.PEAK_LR
                * min(1, updates / 128)
                * math.sqrt(2048 / max(2048, updates))
            )
            for s, j in jobs.items():
                x, y = chunk[s]
                j.step(x[i], y[i], lr)
        step += et.INTERVAL
        torch.cuda.synchronize()
        pending_best = []
        for s, j in jobs.items():
            assert {int(st["step"].item()) for st in j.opt.state.values()} == {
                step - et.START
            }
            metrics = measure(j.m, "lm", validation)
            if metrics["bpc"] < min(r["bpc"] for r in j.curve):
                tmp = out_path(v, s).with_name(f"{out_path(v, s).stem}.pending.pt")
                save(j.m.state_dict(), tmp)
                pending_best.append((tmp, out_path(v, s).with_suffix(".pt")))
            j.curve.append({"step": step, **metrics})
        save(
            {"step": step, "jobs": {s: et.checkpoint(j) for s, j in jobs.items()}},
            resume,
        )
        for tmp, dst in pending_best:
            tmp.replace(dst)
        print(
            v,
            step,
            [round(j.curve[-1]["bpc"], 4) for j in jobs.values()],
            round(time.perf_counter() - t0, 1),
            flush=True,
        )

    for s, j in jobs.items():
        file = out_path(v, s)
        best = min(j.curve, key=lambda r: r["bpc"])
        j.m.load_state_dict(
            torch.load(file.with_suffix(".pt"), weights_only=True, map_location="cpu")
        )
        assert abs(measure(j.m, "lm", validation)["bpc"] - best["bpc"]) < 1e-5
        score = measure(j.m, "lm", test)
        save(
            {
                "variant": v,
                "seed": s,
                "task": "lm",
                "curve": j.curve,
                "best_step": best["step"],
                "last_step": step,
                "test": score,
                "stop_delta": delta,
                "peak_lr": et.PEAK_LR,
                "params": j.m.count_params(),
            },
            file,
        )
        print("RESULT", v, s, best["step"], round(score["bpc"], 4), round(score["accuracy"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--max-steps", type=int, default=8192)
    parser.add_argument("--delta", type=float, default=0.005)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    _, _, val, tests = datasets("lm", 101)
    for variant in args.models:
        torch.cuda.empty_cache()
        train_variant(variant, val, tests[0], args.max_steps, args.delta)
