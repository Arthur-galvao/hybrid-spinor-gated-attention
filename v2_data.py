"""Fixed, disjoint datasets for the extended benchmark."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

DIGESTS = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
COUNTS = {
    "lm": (65536, 512, 4096),
    "mqar": (38400, 512, 2048),
    "maze": (38400, 512, 2000),
}


def english(split):
    import pyarrow.parquet as pq

    path = Path(".gpu") / (split + ".parquet")
    if not path.exists():
        url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/"
        urllib.request.urlretrieve(url + split + "-00000-of-00001.parquet", path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGESTS[split]
    raw = "".join(pq.read_table(path)["text"].to_pylist()).encode("ascii", "replace")
    a = np.frombuffer(raw, dtype=np.uint8)
    ids = np.where(a == 10, 0, np.where((a >= 32) & (a <= 126), a - 31, 32)).astype(
        np.int64
    )
    blocks = torch.from_numpy(ids[: len(ids) // 81 * 81]).view(-1, 81)
    # Disjoint windows, no repeated windows or train/test copies.
    return blocks


def text_data(seed):
    used = set()
    splits = []
    for i, (name, count) in enumerate(zip(DIGESTS, COUNTS["lm"], strict=True)):
        blocks = english(name)
        rows = []
        for idx in np.random.default_rng(9700 + i).permutation(len(blocks)):
            row = blocks[int(idx)]
            digest = hashlib.sha256(row.numpy().tobytes()).digest()
            if digest not in used:
                used.add(digest)
                rows.append(row)
                if len(rows) == count:
                    break
        assert len(rows) == count
        packed = torch.stack(rows)
        splits.append((packed[:, :-1].contiguous(), packed[:, 1:].contiguous()))
    return splits


def memory(n, seed):
    rng = torch.Generator().manual_seed(seed)
    keys = torch.rand(n, 16, generator=rng).argsort(1)[:, :8]
    vals = torch.rand(n, 16, generator=rng).argsort(1)[:, :8]
    order = torch.rand(n, 8, generator=rng).argsort(1)[:, :4]
    x = torch.randint(33, 37, (n, 40), generator=rng)
    x[:, :16:2] = keys
    x[:, 1:16:2] = vals + 16
    x[:, 32::2] = 32
    x[:, 33::2] = keys.gather(1, order)
    y = torch.full_like(x, -100)
    y[:, 33::2] = vals.gather(1, order)
    return x, y


def datasets(task, seed):
    if task == "lm":
        train, val, test = text_data(seed)
        order = torch.randperm(
            len(train[0]), generator=torch.Generator().manual_seed(seed)
        )
        train = tuple(t[order] for t in train)
        return 96, train, val, [test]
    if task == "mqar":
        train, val, test = [
            memory(n, s) for n, s in zip(COUNTS[task], (seed, 9801, 9802), strict=True)
        ]
        pairs = torch.cat([t[0][:, :16] for t in (train, val, test)])
        assert len(pairs.unique(dim=0)) == len(pairs)
        x, y = test
        extra = torch.randint(
            33, 37, (len(x), 48), generator=torch.Generator().manual_seed(9803)
        )
        long = (
            torch.cat([x[:, :32], extra, x[:, 32:]], 1),
            torch.cat([y[:, :32], torch.full_like(extra, -100), y[:, 32:]], 1),
        )
        return 37, train, val, [test, long]
    from v2_maze import load_maze

    train, val, short, long = load_maze()
    order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(seed))
    return 4, (train[0][order], train[1][order]), val, [short, long]
