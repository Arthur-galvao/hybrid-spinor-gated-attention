"""Continue each language architecture in three synchronized GPU streams."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from nns_run import Job
from v2_data import datasets
from v2_run import SEEDS, measure, save

BASE = Path("results_v2")
OUT = Path("results_extra")
ORDER = (
    "loop",
    "base",
    "isolated4",
    "isolated9",
    "linear4",
    "mars4",
    "mars9",
    "macro9",
)
START = 2048
INTERVAL = 512
DELTA = 0.005
PEAK_LR = 0.0002
MIN_POINTS = 9  # step >= 6144, after entering epoch(0)
DEFAULT_MAX_STEPS = 12288


def plateau(curves, delta=DELTA, min_points=MIN_POINTS):
    # Two 512-update windows. Compare best mean validation BPC, not test.
    means = [
        sum(r["bpc"] for r in point) / len(point) for point in zip(*curves, strict=True)
    ]
    return len(means) >= min_points and min(means[:-2]) - min(means) < delta


def inputs(seed, step):
    from extend_data import epoch, extra

    if step < 4096:
        return extra(seed), START
    index = (step - 4096) // 4096
    return epoch(seed, index), 4096 + 4096 * index


def checkpoint(job):
    return {
        "model": job.m.state_dict(),
        "opt": job.opt.state_dict(),
        "curve": job.curve,
    }


def restore(job, state):
    # Copy into buffers already bound to the captured CUDA graph.
    job.m.load_state_dict(state["model"])
    saved = state["opt"]
    assert len(saved["param_groups"]) == len(job.opt.param_groups)
    for old, group in zip(saved["param_groups"], job.opt.param_groups, strict=True):
        for idx, param in zip(old["params"], group["params"], strict=True):
            src = saved["state"][idx]
            dst = job.opt.state[param]
            assert src.keys() == dst.keys()
            for k, t in src.items():
                dst[k].copy_(t)
    job.curve.extend(state["curve"])


def path(v, s):
    return OUT / f"lm_{s}_{v}.json"


def train(v, validation, test, max_steps=DEFAULT_MAX_STEPS, delta=DELTA):
    if all(path(v, s).exists() for s in SEEDS):
        return
    resume = OUT / f"{v}.resume.pt"
    saved = (
        torch.load(resume, weights_only=True, map_location="cpu")
        if resume.exists()
        else {}
    )
    start = saved.get("step", START)
    jobs = {}
    for seed in SEEDS:
        init = BASE / f"lm_{seed}_{v}.pt"
        meta = json.loads(init.with_suffix(".json").read_text())
        assert meta["best_step"] == START
        j = Job(v, "lm", 96, seed, validation[0][:32], validation[1][:32])
        if saved:
            restore(j, saved["jobs"][seed])
            assert (
                abs(measure(j.m, "lm", validation)["bpc"] - j.curve[-1]["bpc"]) < 1e-5
            )
        else:
            j.m.load_state_dict(torch.load(init, weights_only=True, map_location="cpu"))
            metrics = measure(j.m, "lm", validation)
            assert abs(metrics["bpc"] - meta["curve"][-1]["bpc"]) < 1e-5
            j.curve.append({"step": START, **metrics})
            save(j.m.state_dict(), path(v, seed).with_suffix(".pt"))
        jobs[seed] = j
    del saved
    step = start
    batches = {}
    t0 = time.perf_counter()
    while step < max_steps and not plateau([j.curve for j in jobs.values()], delta=delta):
        if not batches or step % 4096 == 0:
            for s in SEEDS:
                xy, base = inputs(s, step)
                batches[s] = tuple(t.split(32) for t in xy)
        # Upload the next interval once. Shared tensors stay live through synchronization.
        index = step - base
        chunk = {
            s: tuple(
                torch.stack(t[index : index + INTERVAL]).cuda() for t in batches[s]
            )
            for s in SEEDS
        }
        torch.cuda.synchronize()
        for i in range(INTERVAL):
            updates = step - START + i + 1
            lr = PEAK_LR * min(1, updates / 128) * math.sqrt(2048 / max(2048, updates))
            for s, j in jobs.items():
                x, y = chunk[s]
                j.step(x[i], y[i], lr)
        step += INTERVAL
        torch.cuda.synchronize()
        pending_best = []
        for s, j in jobs.items():
            assert {int(st["step"].item()) for st in j.opt.state.values()} == {
                step - START
            }
            metrics = measure(j.m, "lm", validation)
            if metrics["bpc"] < min(r["bpc"] for r in j.curve):
                tmp = path(v, s).with_name(f"{path(v, s).stem}.pending.pt")
                save(j.m.state_dict(), tmp)
                pending_best.append((tmp, path(v, s).with_suffix(".pt")))
            j.curve.append({"step": step, **metrics})
        save(
            {"step": step, "jobs": {s: checkpoint(j) for s, j in jobs.items()}}, resume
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
        file = path(v, s)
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
                "peak_lr": PEAK_LR,
            },
            file,
        )
        print("RESULT", v, s, best["step"], score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=ORDER, default=ORDER)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--delta", type=float, default=DELTA)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    _, _, val, tests = datasets("lm", 101)
    for variant in args.models:
        torch.cuda.empty_cache()
        train(variant, val, tests[0], max_steps=args.max_steps, delta=args.delta)
