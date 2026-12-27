import argparse
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from nns import VARIANTS, b, build

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = True


def data(task, seed):
    if task == "maze":
        x, y, *_ = b.generate_maze_dataset(2400, 6, 14, 101)
        rng = torch.Generator().manual_seed(seed)
        idx = torch.cat([torch.randperm(len(x), generator=rng) for _ in range(2)])
        tests = [
            b.generate_maze_dataset(1000, *spec)[:4]
            for spec in [(6, 14, 202), (18, 34, 303)]
        ]
        return 4, (x[idx].split(32), y[idx].split(32)), tests
    if task == "lm":
        path = Path(".gpu/english.txt")
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
                path,
            )
        raw = path.read_bytes()
        assert (
            hashlib.sha256(raw).hexdigest()
            == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
        )
        chars, ids = np.unique(np.frombuffer(raw, np.uint8), return_inverse=True)
        train = b.sample_lm_batch(
            ids[:900000], 300 * 24, 48, np.random.default_rng(seed)
        )
        test = b.sample_lm_batch(ids[1000000:], 1000, 48, np.random.default_rng(999))
        return len(chars), tuple(t.split(24) for t in train), [test]
    train = b.generate_mqar_batch(300 * 32, rng=np.random.default_rng(seed))
    x, y = b.generate_mqar_batch(1000, rng=np.random.default_rng(777))
    filler = torch.randint(
        33, 37, (1000, 48), generator=torch.Generator().manual_seed(888)
    )
    longer = (
        torch.cat((x[:, :32], filler, x[:, 32:]), 1),
        torch.cat((y[:, :32], torch.full_like(filler, -100), y[:, 32:]), 1),
    )
    return 37, tuple(t.split(32) for t in train), [(x, y), longer]


@torch.no_grad()
def evaluate(model, task, tests):
    model.eval()
    result = {}
    for i, (x, y, *extra) in enumerate(tests):
        batch = 64 if task == "maze" else 24
        z = torch.cat([model(t.cuda()) for t in x.split(batch)]).cpu()
        assert z.isfinite().all()
        if task == "maze":
            result[["id", "ood"][i]] = 100 * b.eval_maze_solve_rate(
                z.sigmoid().numpy(), x.numpy(), *[t.numpy() for t in extra]
            )
        else:
            mask = y != -100
            acc = 100 * (z.argmax(-1)[mask] == y[mask]).float().mean().item()
            if task == "lm":
                result.update(
                    acc=acc,
                    bpc=F.cross_entropy(z.flatten(0, 1), y.flatten()).item()
                    / math.log(2),
                )
            else:
                result[["recall", "long"][i]] = acc
    model.train()
    return result


class Job:
    def __init__(self, v, task, vocab, seed, x, y):
        torch.manual_seed(seed)
        model = build(v, task, vocab)
        with torch.no_grad(), FlopCounterMode(display=False) as count:
            model(x[:1])
        self.curve: list[dict[str, float]] = []
        self.info: dict[str, object] = {
            "variant": v,
            "task": task,
            "seed": seed,
            "params": model.count_params(),
            "gflops": count.get_total_flops() / 1e9,
            "curve": self.curve,
        }
        self.stream = torch.cuda.Stream()
        self.m = model.cuda()
        self.x, self.y = x.cuda(), y.cuda()
        self.lr = torch.tensor(0.003, device="cuda")
        # Replay uses this exact address, including after __init__ returns.
        self.pos_weight = torch.tensor(3.0, device="cuda")
        opt = torch.optim.AdamW(
            self.m.parameters(),
            lr=self.lr,
            weight_decay=0.01,
            fused=True,
            capturable=True,
        )

        def train():
            opt.zero_grad(set_to_none=True)
            z = self.m(self.x)
            loss = (
                F.binary_cross_entropy_with_logits(
                    z, self.y, pos_weight=self.pos_weight
                )
                if task == "maze"
                else F.cross_entropy(z.flatten(0, 1), self.y.flatten())
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
            return loss

        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                train()
            # Allocate and initialize Adam state outside the replayed graph.
            self.lr.zero_()
            opt.step()
            for state in opt.state.values():
                for value in state.values():
                    value.zero_()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.loss = train()
            opt.step()
        self.opt = opt
        self.peak_mb = torch.cuda.max_memory_allocated() / 2**20

    def step(self, x, y, lr):
        with torch.cuda.stream(self.stream):
            self.x.copy_(x, non_blocking=True)
            self.y.copy_(y, non_blocking=True)
            self.lr.fill_(lr)
            self.graph.replay()


def run(variants, task, seed, directory, quick):
    vocab, (xs, ys), tests = data(task, seed)
    if quick:
        xs, ys = xs[:6], ys[:6]
        tests = [tuple(t[:48] for t in ts) for ts in tests]
    xs, ys = [torch.stack(seq).cuda() for seq in (xs, ys)]
    jobs = []
    for v in variants:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        job = Job(v, task, vocab, seed, xs[0].cpu(), ys[0].cpu())
        job.peak_mb -= initial / 2**20
        jobs.append(job)
        print(v, task, seed, round(job.peak_mb), "MiB", flush=True)
    steps = len(xs)
    elapsed = 0
    start = None
    for step in range(steps + 1):
        if step in (0, steps // 4, steps // 2, steps):
            torch.cuda.synchronize()
            if start is not None:
                elapsed += time.perf_counter() - start
            for j in jobs:
                score = evaluate(j.m, task, tests)
                j.curve.append(dict(step=step, **score))
                print(j.info["variant"], step, score, flush=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
        if step == steps:
            break
        p = step / steps
        lr = (
            0.003
            * min(1, (step + 1) / (0.1 * steps))
            * (0.5 + 0.5 * math.cos(math.pi * max(0, (p - 0.8) / 0.2)))
        )
        for j in jobs:
            j.step(xs[step], ys[step], lr)
    for j in jobs:
        info = j.info
        updates = {int(s["step"].item()) for s in j.opt.state.values()}
        assert updates == {steps}, (updates, steps)
        # Isolated timing after scoring. These extra steps never enter the metrics.
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(20):
            j.step(xs[0], ys[0], 0.0)
        torch.cuda.synchronize()
        speed = 20 * len(xs[0]) / (time.perf_counter() - begin)
        info.update(
            j.curve[-1],
            peak_mb=j.peak_mb,
            seconds=elapsed,
            examples_s=speed,
            parallel=variants,
            device=torch.cuda.get_device_name(),
        )
        path = directory / f"{task}_{seed}_{info['variant']}.json"
        path.with_suffix(".tmp").write_text(json.dumps(info, indent=2, allow_nan=False))
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--parallel", type=int, default=7)
    p.add_argument("--tasks", nargs="+", default=["lm", "mqar", "maze"])
    args = p.parse_args()
    directory = Path("smoke" if args.quick else "results")
    directory.mkdir(exist_ok=True)
    for seed in args.seeds:
        for task in args.tasks:
            todo = [
                v
                for v in VARIANTS
                if args.quick or not (directory / f"{task}_{seed}_{v}.json").exists()
            ]
            for i in range(0, len(todo), args.parallel):
                run(todo[i : i + args.parallel], task, seed, directory, args.quick)
