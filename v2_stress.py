"""Extra held-out memory tasks. No gradients or model selection."""

import json
from pathlib import Path

import torch

from nns import build
from v2_run import PACKS, SEEDS, measure

ROOT = Path("results_v2")


def difficult(pairs, distractors=64, n=2048):
    # Same queries, same pairs and same fillers in both conditions.
    rng = torch.Generator().manual_seed(9981)
    keys = torch.rand(n, 16, generator=rng).argsort(1)
    values = torch.rand(n, 16, generator=rng).argsort(1)
    questions = torch.rand(n, 8, generator=rng).argsort(1)[:, :4]
    selected = torch.arange(pairs).repeat(n, 1)
    if pairs > 8:
        selected = torch.rand(
            n, pairs, generator=torch.Generator().manual_seed(911)
        ).argsort(1)
    filler = torch.randint(33, 37, (n, distractors), generator=rng)
    x = torch.full((n, 2 * pairs + distractors + 8), 32)
    x[:, : 2 * pairs : 2] = keys.gather(1, selected)
    x[:, 1 : 2 * pairs : 2] = values.gather(1, selected) + 16
    x[:, 2 * pairs : -8] = filler
    x[:, -7::2] = keys.gather(1, questions)
    y = torch.full_like(x, -100)
    y[:, -7::2] = values.gather(1, questions)
    assert torch.equal(
        x[:, 1 : 2 * pairs : 2].gather(
            1, (x[:, : 2 * pairs : 2, None] == x[:, None, -7::2]).long().argmax(1)
        )
        - 16,
        y[:, -7::2],
    )
    return x, y


def main():
    tasks = [difficult(k) for k in [8, 12, 16]]
    for x, y in tasks:
        assert torch.equal(x[:, -72:], tasks[0][0][:, -72:])
        assert torch.equal(y[:, -8:], tasks[0][1][:, -8:])
    for seed in SEEDS:
        for pack in PACKS:
            for v in pack:
                path = ROOT / f"mqar_{seed}_{v}.pt"
                assert path.with_suffix(".json").exists()
                model = build(v, "mqar", 37).cuda()
                model.load_state_dict(
                    torch.load(path, weights_only=True, map_location="cpu")
                )
                scores = [measure(model, "mqar", t) for t in tasks]
                path.with_suffix(".stress").write_text(json.dumps(scores, indent=2))
                print(seed, v, [round(s["accuracy"], 1) for s in scores], flush=True)


if __name__ == "__main__":
    main()
