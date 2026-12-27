"""Re-run one seed and change one input or communication path at a time."""

import json
import math
from pathlib import Path

import torch

from nns import VARIANTS
from nns_run import Job, data


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(batch.cuda()).argmax(-1).cpu() for batch in x.split(24)])


def percent(hit):
    return round(100 * hit.double().mean().item(), 4)


def distinct_pairs(x):
    # Preserve keys, queries and distractors. Sample eight distinct values per row.
    out = x.clone()
    rng = torch.Generator().manual_seed(123)
    vals = torch.rand(len(x), 16, generator=rng).argsort(1)[:, :8]
    out[:, 1:16:2] = vals + 16
    keys = x[:, :16:2]
    queries = x[:, -7::2]
    match = queries[:, :, None] == keys[:, None, :]
    assert (match.sum(2) == 1).all()
    targets = vals.gather(1, match.long().argmax(2))
    return out, targets


def audit(task, seed):
    vocab, (xx, yy), tests = data(task, seed)
    xs, ys = torch.stack(xx).cuda(), torch.stack(yy).cuda()
    jobs = {v: Job(v, task, vocab, seed, xx[0], yy[0]) for v in VARIANTS}
    initial = {
        v: {k: p.detach().clone() for k, p in j.m.named_parameters()}
        for v, j in jobs.items()
    }
    torch.cuda.synchronize()
    for step in range(len(xs)):
        p = step / len(xs)
        lr = (
            0.003
            * min(1, (step + 1) / (0.1 * len(xs)))
            * (0.5 + 0.5 * math.cos(math.pi * max(0, (p - 0.8) / 0.2)))
        )
        for j in jobs.values():
            j.step(xs[step], ys[step], lr)
    torch.cuda.synchronize()
    x, y = tests[0]
    valid = y != -100
    if task == "mqar":
        distinct, targets = distinct_pairs(x)
        rotated = distinct.clone()
        rotated[:, 1:16:2] = distinct[:, 1:16:2].roll(1, 1)
    results = {}
    predictions = {}
    for v, j in jobs.items():
        assert {int(s["step"].item()) for s in j.opt.state.values()} == {len(xs)}
        model = j.m.eval()
        changes = {
            k: (param.detach() - initial[v][k]).abs().max().item()
            for k, param in model.named_parameters()
        }
        assert all(math.isfinite(d) and d > 0 for d in changes.values()), changes
        pred = predict(model, x)[valid]
        predictions[v] = pred
        score = percent(pred == y[valid])
        saved = json.loads(Path(f"results/{task}_{seed}_{v}.json").read_text())
        row = {
            "accuracy": score,
            "previous": saved["recall" if task == "mqar" else "acc"],
            "tensors_updated": len(changes),
            "disagree_transformer": percent(pred != predictions["loop"]),
        }
        if task == "mqar":
            a = predict(model, distinct)[:, -7::2]
            b = predict(model, rotated)[:, -7::2]
            row.update(
                unique=percent(a == targets),
                changed_when_remapped=percent(a != b),
                old_target_after_remap=percent(b == targets),
                repeats_one_answer=percent(
                    (pred.view(-1, 4) == pred.view(-1, 4)[:, 0:1]).all(1)
                ),
            )
        if model.cells is not None:
            row["cell_params"] = sum(p.numel() for p in model.cells.parameters())
            row["cell_max_update"] = max(
                d for k, d in changes.items() if k.startswith("cells.")
            )
            if v != "isolated4":
                model.cells.kind = "isolated4"
                off = predict(model, x)[valid]
                row.update(
                    channel_off=percent(off == y[valid]),
                    changed_when_off=percent(pred != off),
                )
        results[v] = row
        print(task, v, row, flush=True)
    Path(f"results/diagnostico_{task}_{seed}.txt").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    for name in ("mqar", "lm"):
        audit(name, 42)
