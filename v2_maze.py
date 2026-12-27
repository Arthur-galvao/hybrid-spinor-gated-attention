"""Larger, deduplicated 9x9 maze benchmark (v2), CPU only.

Builds train / validation / in-distribution test / out-of-distribution test
splits with hybrid_attention_benchmark.generate_maze_dataset and caches them
under .gpu/maze_v2.pt. All grids (first feature channel) and all examples are
unique across every split.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch

from hybrid_attention_benchmark import generate_maze_dataset

Split: TypeAlias = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
Cache: TypeAlias = dict[str, object]

CACHE_PATH = Path(__file__).resolve().parent / ".gpu" / "maze_v2.pt"
H = W = 9
CELLS = H * W
CHUNK = 4096

# Fixed seeds independent of the v1 study (42, 101, 202, 303) and of each other.
SEEDS: dict[str, int] = {
    "train": 771_101,
    "val": 771_202,
    "short": 771_303,
    "long": 771_404,
}
# name -> (n_examples, min_shortest_path, max_shortest_path)
SPECS: dict[str, tuple[int, int, int]] = {
    "train": (38_400, 6, 14),
    "val": (512, 6, 14),
    "short": (2_000, 6, 14),
    "long": (2_000, 18, 34),
}
# Previous-study datasets, reproduced only to exclude their grids from v2.
PREVIOUS_STUDY: tuple[tuple[int, int, int, int], ...] = (
    (2_400, 6, 14, 101),
    (1_000, 6, 14, 202),
    (1_000, 18, 34, 303),
    (100, 6, 14, 42),
    (100, 18, 34, 42),
)


def _example_keys(x: torch.Tensor, y: torch.Tensor, starts: torch.Tensor, goals: torch.Tensor) -> list[bytes]:
    """One byte key per example covering all four tensors."""
    xn = x.numpy()
    yn = y.numpy()
    sn = starts.numpy()
    gn = goals.numpy()
    return [
        xr.tobytes() + yr.tobytes() + sr.tobytes() + gr.tobytes()
        for xr, yr, sr, gr in zip(xn, yn, sn, gn, strict=True)
    ]


def _grid_keys(x: torch.Tensor) -> list[bytes]:
    """One byte key per example covering only the first feature channel (the grid)."""
    return [row.tobytes() for row in x[:, :, 0].numpy()]


def _valid_shortest_path(open_grid: np.ndarray, start: int, goal: int, y: np.ndarray) -> bool:
    """Check that y marks an actual shortest path from start to goal."""
    dist = np.full(CELLS, -1, dtype=np.int32)
    dist[start] = 0
    queue = collections.deque([start])
    while queue:
        cur = queue.popleft()
        r, c = divmod(cur, W)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < H and 0 <= nc < W:
                nxt = nr * W + nc
                if open_grid[nxt] and dist[nxt] < 0:
                    dist[nxt] = dist[cur] + 1
                    queue.append(nxt)
    path = [int(i) for i in np.flatnonzero(y > 0.5)]
    if dist[goal] < 0 or len(path) != int(dist[goal]) + 1:
        return False
    path.sort(key=lambda cell: int(dist[cell]))
    if path[0] != start or path[-1] != goal:
        return False
    for k in range(1, len(path)):
        if dist[path[k]] != k:
            return False
        pr, pc = divmod(path[k - 1], W)
        cr, cc = divmod(path[k], W)
        if abs(pr - cr) + abs(pc - cc) != 1:
            return False
    return True


def _validate_split(name: str, split: Split, lo: int, hi: int) -> None:
    """Validate shapes, dtypes, CPU placement, structure and path lengths."""
    x, y, starts, goals = split
    n = x.shape[0]
    assert x.shape == (n, CELLS, 4), name
    assert y.shape == (n, CELLS), name
    assert starts.shape == (n,), name
    assert goals.shape == (n,), name
    assert x.dtype == torch.float32 and y.dtype == torch.float32, name
    assert starts.dtype == torch.int64 and goals.dtype == torch.int64, name
    assert all(t.device.type == "cpu" for t in split), name

    assert torch.equal(x[:, :, 0] + x[:, :, 1], torch.ones_like(x[:, :, 0])), name
    assert torch.equal((x[:, :, 0] > 0.5).to(torch.float32), x[:, :, 0]), name
    idx = torch.arange(n)
    assert torch.equal(x[idx, starts, 2], torch.ones(n)), name
    assert torch.equal(x[idx, goals, 3], torch.ones(n)), name
    assert torch.equal(y[idx, starts], torch.ones(n)), name
    assert torch.equal(y[idx, goals], torch.ones(n)), name
    assert bool((y[x[:, :, 0] == 0] == 0).all()), name

    lengths = y.sum(1)
    assert bool((lengths >= lo + 1).all() and (lengths <= hi + 1).all()), name

    # Exact shortest-path verification on a deterministic subset of each split.
    open_grid = x[:, :, 0].numpy()
    yn = y.numpy()
    sn = starts.numpy()
    gn = goals.numpy()
    for i in range(min(64, n)):
        assert _valid_shortest_path(open_grid[i], int(sn[i]), int(gn[i]), yn[i]), (name, i)


def _generate_unique(
    count: int,
    lo: int,
    hi: int,
    seed: int,
    seen_grids: set[bytes],
    seen_examples: set[bytes],
) -> Split:
    """Generate `count` examples with grids and examples unseen in `seen_*`."""
    rows_x: list[torch.Tensor] = []
    rows_y: list[torch.Tensor] = []
    rows_s: list[torch.Tensor] = []
    rows_g: list[torch.Tensor] = []
    attempt = 0
    while len(rows_x) < count:
        needed = count - len(rows_x)
        batch = min(max(2 * needed, 512), 8192)
        x, y, starts, goals, _ = generate_maze_dataset(batch, lo, hi, seed + attempt)
        attempt += 1
        for i, (gkey, ekey) in enumerate(
            zip(_grid_keys(x), _example_keys(x, y, starts, goals), strict=True)
        ):
            if gkey in seen_grids or ekey in seen_examples:
                continue
            seen_grids.add(gkey)
            seen_examples.add(ekey)
            rows_x.append(x[i])
            rows_y.append(y[i])
            rows_s.append(starts[i])
            rows_g.append(goals[i])
            if len(rows_x) == count:
                break
    return (torch.stack(rows_x), torch.stack(rows_y), torch.stack(rows_s), torch.stack(rows_g))


def _validate_all(splits: dict[str, Split]) -> None:
    """Validate every split and global uniqueness of grids and examples."""
    all_grids: set[bytes] = set()
    all_examples: set[bytes] = set()
    total = 0
    for name, (count, lo, hi) in SPECS.items():
        split = splits[name]
        assert len(split[0]) == count, name
        _validate_split(name, split, lo, hi)
        all_grids.update(_grid_keys(split[0]))
        all_examples.update(_example_keys(*split))
        total += count
    assert len(all_grids) == total, f"repeated grids: {len(all_grids)} != {total}"
    assert len(all_examples) == total, f"repeated examples: {len(all_examples)} != {total}"


def _previous_study_grids() -> set[bytes]:
    """Collect grid keys from the previous study so v2 shares none of them."""
    grids: set[bytes] = set()
    for n, lo, hi, seed in PREVIOUS_STUDY:
        x, _, _, _, _ = generate_maze_dataset(n, lo, hi, seed)
        grids.update(_grid_keys(x))
    return grids


def build_cache() -> dict[str, Split]:
    """Generate all splits from fixed seeds and save the CPU cache."""
    previous_grids: set[bytes] = _previous_study_grids()
    seen_grids: set[bytes] = set(previous_grids)
    seen_examples: set[bytes] = set()
    splits: dict[str, Split] = {}
    for name, (count, lo, hi) in SPECS.items():
        split = _generate_unique(count, lo, hi, SEEDS[name], seen_grids, seen_examples)
        _validate_split(name, split, lo, hi)
        splits[name] = split
        print(f"v2_maze {name}: {count} examples (paths {lo}-{hi})", flush=True)
    _validate_all(splits)
    assert not ({key for split in splits.values() for key in _grid_keys(split[0])} & previous_grids)
    payload: Cache = {
        "version": 2,
        "seeds": SEEDS,
        "specs": SPECS,
        "splits": splits,
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CACHE_PATH)
    print(f"v2_maze cached: {CACHE_PATH}", flush=True)
    return splits


def load_maze() -> tuple[Split, Split, Split, Split]:
    """Return (train, val, short, long), each (x, y, starts, goals) on CPU."""
    if not CACHE_PATH.exists():
        build_cache()
    payload = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
    splits: dict[str, Split] = payload["splits"]
    _validate_all(splits)
    return (splits["train"], splits["val"], splits["short"], splits["long"])


if __name__ == "__main__":
    build_cache()
    train, val, short, long = load_maze()
    for name, split in (("train", train), ("val", val), ("short", short), ("long", long)):
        x, y, starts, goals = split
        print(name, tuple(t.shape for t in split), tuple(str(t.dtype) for t in split), f"path_cells={float(y.sum(1).min()):.0f}-{float(y.sum(1).max()):.0f}")
