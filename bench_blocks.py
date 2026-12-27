"""GPU benchmark for true multi-block NNT architectures (nns_blocks.py).

Uses the exact same v2 training recipe as v2_run.py / bench_v3.py:
same datasets, seeds (101, 102, 103), batch=32, AdamW(weight_decay=0.01),
grad clip=1.0, pos_weight=3.0 on maze, same LR schedule, ~250k params.
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

from nns_blocks import BLOCK_VARIANTS, build_blocks
from bench_v3 import eval_challenge_split
from v2_data import datasets
from v2_run import SEEDS, measure, save

OUT = Path("results_blocks")
OUT.mkdir(exist_ok=True)


class JobBlocks:
    def __init__(self, v, task, vocab, seed, x, y):
        torch.manual_seed(seed)
        model = build_blocks(v, task, vocab)
        with torch.no_grad(), FlopCounterMode(display=False) as count:
            model(x[:1])
        self.curve = []
        self.info = {
            "variant": v,
            "task": task,
            "seed": seed,
            "params": model.count_params(),
            "block_params": model.block_param_counts(),
            "gflops": count.get_total_flops() / 1e9,
            "curve": self.curve,
        }
        self.stream = torch.cuda.Stream()
        self.m = model.cuda()
        self.x, self.y = x.clone().cuda(), y.clone().cuda()
        self.lr = torch.tensor(0.003, device="cuda")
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
            self.lr.zero_()
            opt.step()
            for state in opt.state.values():
                for value in state.values():
                    value.zero_()
        torch.cuda.synchronize()
        self.opt = opt
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.loss = train()
            opt.step()
        torch.cuda.synchronize()

    def step(self, x, y, lr):
        self.x.copy_(x)
        self.y.copy_(y)
        self.lr.fill_(lr)
        self.graph.replay()


def run_task(task, seeds, variants):
    for seed in seeds:
        todo = [v for v in variants if not (OUT / f"{task}_{seed}_{v}.json").exists()]
        if not todo:
            continue
        vocab, train, val, tests = datasets(task, seed)
        batch = 32
        n = len(train[0]) // batch
        x, y = [t[: batch * n].cuda().split(batch) for t in train]
        jobs = {}
        best = {}
        for v in todo:
            jobs[v] = JobBlocks(v, task, vocab, seed, train[0][:batch], train[1][:batch])
            best[v] = float("inf")
        torch.cuda.synchronize()
        print(f"blocks {task} seed={seed} variants={todo} n={n} batch={batch}", flush=True)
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
                        save(j.m.state_dict(), OUT / f"{task}_{seed}_{v}.pt")
                key = "bpc" if task == "lm" else "accuracy"
                print(
                    f"  step {i:4d} ({elapsed:5.1f}s)",
                    {v: round(j.curve[-1][key], 3) for v, j in jobs.items()},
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
            assert {int(st["step"].item()) for st in j.opt.state.values()} == {n}
            prefix = OUT / f"{task}_{seed}_{v}"
            j.m.load_state_dict(
                torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location="cpu")
            )
            assert abs(measure(j.m, task, val)["loss"] - best[v]) < 1e-5
            scores = [measure(j.m, task, t) for t in tests]
            info = j.info
            info.update(
                test=scores,
                train_group_seconds=elapsed,
                examples=n * batch,
                steps=n,
                batch=batch,
                vocab=vocab,
                parallel=list(todo),
            )
            if task == "mqar":
                info["challenge_split"] = eval_challenge_split(j.m)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(10):
                j.step(x[0], y[0], 0.0)
            torch.cuda.synchronize()
            info["examples_s"] = 10 * batch / (time.perf_counter() - ts)
            save(info, prefix.with_suffix(".json"))
            extra = f" chal={info['challenge_split']}" if task == "mqar" else ""
            print(f"TEST blocks {task} {seed} {v}: {scores}{extra}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["mqar", "lm", "maze"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--variants", nargs="+", default=list(BLOCK_VARIANTS))
    args = parser.parse_args()
    for task in args.tasks:
        run_task(task, args.seeds, args.variants)
