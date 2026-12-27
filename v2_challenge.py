"""Select task difficulty on independent calibration data, then test once."""

import json
from pathlib import Path

import torch

from nns import build
from v2_run import PACKS, SEEDS

ROOT = Path("results_v2")
VARIANTS = sum(PACKS, ())
TARGET = 70.0
CALIBRATION = 659901
TEST = 659902


def make_split(n, seed, pairs, gaps):
    """Insert one ignorable token within each of k randomly chosen pairs."""
    assert 8 <= pairs <= 16 and 0 <= gaps <= pairs
    gen = torch.Generator().manual_seed(seed)
    keys = torch.rand(n, 16, generator=gen).argsort(1)[:, :pairs]
    values = torch.rand(n, 16, generator=gen).argsort(1)[:, :pairs]
    # Independent uniform queries, including pairs separated by distractors.
    q = torch.rand(n, pairs, generator=gen).argsort(1)[:, :4]
    mask = torch.rand(n, pairs, generator=gen).argsort(1) < gaps
    x = torch.randint(33, 37, (n, 2 * pairs + 64 + 8), generator=gen)
    ends = 2 * torch.arange(pairs) + 1 + mask.long().cumsum(1)
    starts = ends - 1 - mask.long()
    x.scatter_(1, starts, keys)
    x.scatter_(1, ends, values + 16)
    x[:, -8::2] = 32
    x[:, -7::2] = keys.gather(1, q)
    y = values.gather(1, q)
    # Solve by stripping filler, using no generator state.
    stripped = x[:, :-8][x[:, :-8] < 32].view(n, pairs, 2)
    exact = stripped[:, :, 0, None] == x[:, None, -7::2]
    assert exact.sum(1).eq(1).all()
    assert torch.equal(stripped[:, :, 1].gather(1, exact.long().argmax(1)) - 16, y)
    assert (x >= 33).sum(1).eq(64).all()
    return x, y


@torch.inference_mode()
def assess(models, n, seed, pairs, gaps):
    x, y = make_split(n, seed, pairs, gaps)
    result = {}
    for v in VARIANTS:
        scores = []
        for s in SEEDS:
            m = models[v, s]
            pred = torch.cat([m(t)[:, -7::2].argmax(-1) for t in x.split(32)])
            hit = pred == y
            scores.append(
                {
                    "accuracy": 100 * hit.double().mean().item(),
                    "all_four": 100 * hit.all(1).double().mean().item(),
                }
            )
        result[v] = scores
    means = {
        v: sum(row["accuracy"] for row in rows) / len(rows)
        for v, rows in result.items()
    }
    print(seed, pairs, gaps, {v: round(x, 2) for v, x in means.items()}, flush=True)
    return {"pairs": pairs, "gaps": gaps, "best": max(means.values()), "scores": result}


def main():
    torch.set_num_threads(5)
    models = {}
    for v in VARIANTS:
        for s in SEEDS:
            m = build(v, "mqar", 37)
            m.load_state_dict(
                torch.load(
                    ROOT / f"mqar_{s}_{v}.pt", map_location="cpu", weights_only=True
                )
            )
            models[v, s] = m.eval()
    # Level 0..8 adds pairs. Level 9..24 moves filler inside a growing number of pairs.
    levels = {}

    def evaluate(level):
        if level not in levels:
            levels[level] = assess(
                models, 512, CALIBRATION, min(8 + level, 16), max(level - 8, 0)
            )
        return levels[level]["best"]

    lo, hi = (8, 24) if evaluate(8) > TARGET else (0, 8)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if evaluate(mid) > TARGET:
            lo = mid
        else:
            hi = mid
    evaluate(lo)
    evaluate(hi)
    choice = min(levels, key=lambda i: abs(levels[i]["best"] - TARGET))
    calibration = {"target": TARGET, "levels": levels, "selected": choice}
    (ROOT / "calibracao.txt").write_text(json.dumps(calibration, indent=2))
    rule = levels[choice]
    final = assess(models, 4096, TEST, rule["pairs"], rule["gaps"])
    (ROOT / "desafio.txt").write_text(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
