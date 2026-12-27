"""Check whether direct messages help when training nine cells from scratch."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from diagnostico import distinct_pairs, percent, predict
from nns import build
from nns_run import Job, data


def without_messages(*args):
    model = build(*args)
    # Keep the nine origins and all common parameters exactly as initialized.
    model.cells.kind = "isolated4"  # branch name only, count comes from origin
    assert model.cells.c == 9
    del model.cells.query, model.cells.value, model.cells.edges
    return model


def pair(seed):
    vocab, (xx, yy), tests = data("mqar", seed)
    args = ("mars9", "mqar", vocab, seed, xx[0], yy[0])
    on = Job(*args)
    with patch("nns_run.build", without_messages):
        off = Job(*args)
    original = dict(on.m.named_parameters())
    for name, param in off.m.named_parameters():
        assert torch.equal(param, original[name])
    xs, ys = torch.stack(xx).cuda(), torch.stack(yy).cuda()
    torch.cuda.synchronize()
    for i in range(len(xs)):
        p = i / len(xs)
        lr = (
            0.003
            * min(1, (i + 1) / (0.1 * len(xs)))
            * (0.5 + 0.5 * math.cos(math.pi * max(0, (p - 0.8) / 0.2)))
        )
        for j in (on, off):
            j.step(xs[i], ys[i], lr)
    torch.cuda.synchronize()
    x, y = tests[0]
    unique, target = distinct_pairs(x)
    rows = []
    for label, j in (("com", on), ("sem", off)):
        assert {int(s["step"].item()) for s in j.opt.state.values()} == {300}
        model = j.m.eval()
        normal = predict(model, x)[:, -7::2]
        distinct = predict(model, unique)[:, -7::2]
        model.cells.kind = "isolated4"
        disabled = predict(model, unique)[:, -7::2]
        row = {
            "seed": seed,
            "canal": label,
            "params": model.count_params(),
            "original": percent(normal == y[:, -7::2]),
            "distintos": percent(distinct == target),
            "distintos_sem_canal_no_teste": percent(disabled == target),
        }
        print(row, flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    results = [row for s in (42, 43, 44) for row in pair(s)]
    Path("results/controle_nove.txt").write_text(json.dumps(results, indent=2))
