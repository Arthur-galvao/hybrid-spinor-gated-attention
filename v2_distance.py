"""Find a common maze length using fresh maps, never the final test scores."""

import json
from pathlib import Path

import numpy as np
import torch

from hybrid_attention_benchmark import eval_maze_solve_rate
from nns import build
from v2_maze import _generate_unique, _grid_keys, _previous_study_grids, load_maze
from v2_run import PACKS, SEEDS

ROOT = Path("results_v2")
SIZES = range(14, 21)
MODELS = sum(PACKS, ())


def fresh_maps():
    known = _previous_study_grids()
    for x, *_ in load_maze():
        known.update(_grid_keys(x))
    seen = set()
    for d in SIZES:
        split = _generate_unique(256, d, d, 805000 + d * 10, known, seen)
        assert (split[1].sum(1) == d + 1).all()
        yield split
    yield known


@torch.inference_mode()
def solve(m, split):
    x, _, s, g = split
    p = torch.cat([m(t).sigmoid() for t in x.split(24)]).numpy()
    return 100 * eval_maze_solve_rate(p, x.numpy(), s.numpy(), g.numpy())


def main():
    torch.set_num_threads(6)
    *cal, known = fresh_maps()
    models = {}
    val = {}
    for v in MODELS:
        models[v] = []
        val[v] = []
        for seed in SEEDS:
            file = ROOT / f"maze_{seed}_{v}.pt"
            assert file.with_suffix(".json").exists()
            model = build(v, "maze", 4).eval()
            model.load_state_dict(
                torch.load(file, map_location="cpu", weights_only=True)
            )
            models[v].append(model)
            val[v].append([solve(model, t) for t in cal])
        print(v, np.mean(val[v], 0), flush=True)
    best = np.mean(list(val.values()), axis=1).max(axis=0)
    distance = SIZES[int(np.argmin(abs(best - 70)))]
    rule = {
        "length": distance,
        "validation": val,
        "lengths": list(SIZES),
        "maxima": best.tolist(),
    }
    (ROOT / "distancia_calibracao.txt").write_text(json.dumps(rule, indent=2))
    test = _generate_unique(1536, distance, distance, 817000, known, set())
    assert (test[1].sum(1) == distance + 1).all()
    scores = {}
    for v, models_v in models.items():
        scores[v] = [solve(m, test) for m in models_v]
        print(distance, v, scores[v], flush=True)
    (ROOT / "distancia.txt").write_text(
        json.dumps({"length": distance, "scores": scores}, indent=2)
    )


if __name__ == "__main__":
    main()
