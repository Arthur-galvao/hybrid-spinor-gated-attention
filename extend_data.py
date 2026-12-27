"""Extra LM training windows from the unused half of WikiText-2 train."""

from functools import lru_cache

import numpy as np
import torch

from v2_data import COUNTS, datasets, english

BLOCK = 81
EXTRA = COUNTS["lm"][0]


def _chunks(packed):
    raw = packed.numpy().astype(np.uint8).tobytes()
    return [raw[i : i + BLOCK] for i in range(0, len(raw), BLOCK)]


def _pair(packed):
    return packed[:, :-1].contiguous(), packed[:, 1:].contiguous()


@lru_cache(maxsize=1)
def _used():
    """Exact 81-character blocks already used by v2 train, validation and test."""
    _, train, val, tests = datasets("lm", 0)
    used = set()
    for x, y in (train, val, *tests):
        used.update(_chunks(torch.cat((x, y[:, -1:]), 1)))
    return used


@lru_cache(maxsize=1)
def _extra_blocks():
    """First 65536 unseen blocks along the same v2 train permutation (seed 9700)."""
    used = set(_used())
    rows = _chunks(english("train"))
    chosen = []
    for idx in np.random.default_rng(9700).permutation(len(rows)):
        key = rows[int(idx)]
        if key in used:
            continue
        used.add(key)
        chosen.append(key)
        if len(chosen) == EXTRA:
            break
    assert len(chosen) == EXTRA
    raw = b"".join(chosen)
    return torch.from_numpy(
        np.frombuffer(bytearray(raw), dtype=np.uint8).reshape(-1, BLOCK)
    ).long()


@lru_cache(maxsize=1)
def _combined_blocks():
    """Full 131072-block training pool: v2 train plus the extra blocks."""
    _, train, _, _ = datasets("lm", 0)
    base = torch.cat((train[0], train[1][:, -1:]), 1)
    return torch.cat((base, _extra_blocks()), 0)


def extra(seed: int):
    """Fresh 65536-block LM training pair, the same set for every seed."""
    order = torch.randperm(EXTRA, generator=torch.Generator().manual_seed(seed))
    return _pair(_extra_blocks()[order])


def epoch(seed: int, index: int):
    """Deterministic reshuffle of the combined 131072 training blocks."""
    packed = _combined_blocks()
    key = (seed * 0x9E3779B97F4A7C15 + index * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    order = torch.randperm(len(packed), generator=torch.Generator().manual_seed(key))
    return _pair(packed[order])
