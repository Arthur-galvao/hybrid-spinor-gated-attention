"""Evaluate simple untuned controls on the same held-out v2 examples."""

import json
from pathlib import Path

import numpy as np
import torch

from hybrid_attention_benchmark import eval_maze_solve_rate
from v2_data import datasets


def controls():
    result = {}
    vocab, (x, y), _, [(tx, ty)] = datasets("lm", 101)
    # Add-one smoothing. Same context resets as the model.
    counts = (
        torch.bincount((x * vocab + y).flatten(), minlength=vocab * vocab).view(
            vocab, vocab
        )
        + 1
    )
    probs = counts / counts.sum(1, keepdim=True)
    result["english_bigram_acc"] = (
        100 * (probs.argmax(1)[tx] == ty).double().mean().item()
    )
    result["english_bigram_bpc"] = -probs[tx, ty].log2().mean().item()
    for name, split in zip(["short", "long"], datasets("maze", 101)[-1], strict=True):
        grid, truth, start, goal = [t.numpy() for t in split]

        def solve(scores, x=grid, s=start, g=goal):
            return 100 * eval_maze_solve_rate(scores, x, s, g)

        pos = np.arange(81)[None, :]
        dist = abs(goal[:, None] // 9 - pos // 9) + abs(goal[:, None] % 9 - pos % 9)
        assert solve(truth) == 100
        result[name + "_toward_goal"] = solve(1 - dist / 16)
        result[name + "_random"] = np.mean(
            [solve(np.random.default_rng(i).random(dist.shape)) for i in range(20)]
        )
    result["memory_random_observed"] = 100 / 8
    result["memory_random_vocab"] = 100 / 16
    path = Path("results_v2/controles.txt")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    controls()
