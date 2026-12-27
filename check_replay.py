"""Compare three GPU updates with and without CUDA graph replay."""

import copy

import torch
from torch.nn import functional as F

from nns import VARIANTS
from nns_run import Job


def check(variant, task):
    rng = torch.Generator().manual_seed(111)
    vocab = {"lm": 65, "maze": 4, "mqar": 37}[task]
    if task == "maze":
        x = torch.randn(3, 4, 81, 4, generator=rng)
        y = torch.randint(0, 2, (3, 4, 81), generator=rng).float()
    else:
        x = torch.randint(0, vocab, (3, 4, 16), generator=rng)
        y = torch.randint(0, 65 if task == "lm" else 16, (3, 4, 16), generator=rng)
        if task == "mqar":
            y[:, :, :12] = -100
    job = Job(variant, task, vocab, 42, x[0], y[0])
    eager = copy.deepcopy(job.m)
    lr = torch.tensor(0.0, device="cuda")
    opt = torch.optim.AdamW(
        eager.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True
    )
    for i, rate in enumerate((0.0003, 0.003, 0.001)):
        xb, yb = x[i].cuda(), y[i].cuda()
        torch.cuda.synchronize()
        job.step(xb, yb, rate)
        torch.cuda.synchronize()
        opt.zero_grad(set_to_none=True)
        lr.fill_(rate)
        logits = eager(xb)
        loss = (
            F.binary_cross_entropy_with_logits(
                logits, yb, pos_weight=torch.tensor(3.0, device="cuda")
            )
            if task == "maze"
            else F.cross_entropy(logits.flatten(0, 1), yb.flatten())
        )
        torch.testing.assert_close(job.loss, loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(eager.parameters(), 1.0)
        opt.step()
    for a, b in zip(job.m.parameters(), eager.parameters()):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
    print(variant, task, "OK", flush=True)


if __name__ == "__main__":
    for task in ("maze", "mqar", "lm"):
        for variant in VARIANTS:
            check(variant, task)
