"""Paired missing-key probe. Frozen weights, no model selection or fine-tuning."""

import json
import math
from pathlib import Path

import torch

from nns import build
from v2_run import PACKS, SEEDS

ROOT = Path("results_v2")


def paired(n, distractors, seed):
    rng = torch.Generator().manual_seed(seed)
    keys = torch.rand(n, 16, generator=rng).argsort(1)
    values = torch.rand(n, 16, generator=rng).argsort(1)[:, :8]
    query = torch.randint(0, 8, (n, 1), generator=rng)
    ids = keys[:, :8]
    extra = torch.randint(33, 37, (n, 64), generator=rng)
    prefix = torch.stack((ids, values + 16), dim=2).flatten(1)
    marker = torch.full((n, 1), 32)
    x = torch.cat([prefix, extra[:, :distractors], marker, ids.gather(1, query)], 1)
    missing = x.clone()
    missing[:, -1] = keys[:, 8]
    answer = values.gather(1, query).flatten()
    assert torch.equal(x[:, :-1], missing[:, :-1])
    assert (ids == x[:, -1:]).sum(1).eq(1).all()
    assert (ids != missing[:, -1:]).all()
    return x, missing, answer


@torch.inference_mode()
def probe(m, x):
    # Log odds avoid ties at softmax probability 1 in single precision.
    z = torch.cat([m(t)[:, -1, :] for t in x.split(32)]).double()
    top, idx = z.max(1)
    z.scatter_(1, idx[:, None], -torch.inf)
    margin = top - z.logsumexp(1)
    assert torch.isfinite(margin).all()
    return margin, idx


def pct(hit):
    return 100 * hit.double().mean().item()


def evaluate(m, dist):
    valid, _, _ = paired(1024, dist, 77121)
    c, _ = probe(m, valid)
    threshold = torch.quantile(c, 0.10).item()
    x, missing, answer = paired(2048, dist, 77122)
    present, pred = probe(m, x)
    absent, _ = probe(m, missing)
    accept = present >= threshold
    return {
        "questions_each": len(answer),
        "threshold_log_odds": threshold,
        "valid_accuracy": pct(pred == answer),
        "missing_confident_90": pct(absent >= math.log(9)),
        "valid_confident_90": pct(present >= math.log(9)),
        "valid_coverage": pct(accept),
        "valid_correct_accepted": pct((pred == answer) & accept),
        "missing_accepted": pct(absent >= threshold),
        "missing_refused": pct(absent < threshold),
        "paired_confidence_higher": pct(present > absent),
    }


def main():
    torch.set_num_threads(4)
    for s in SEEDS:
        for v in sum(PACKS, ()):
            path = ROOT / f"mqar_{s}_{v}.pt"
            target = path.with_suffix(".missing")
            if target.exists():
                continue
            m = build(v, "mqar", 37).eval()
            m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            result = [evaluate(m, d) for d in (16, 64)]
            tmp = target.with_suffix(".partial")
            tmp.write_text(json.dumps(result, indent=2))
            tmp.replace(target)
            print(
                v,
                s,
                [
                    (
                        round(a["missing_confident_90"], 1),
                        round(a["missing_accepted"], 1),
                    )
                    for a in result
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
