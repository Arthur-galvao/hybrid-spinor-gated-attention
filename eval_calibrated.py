"""Unified ~70%-calibrated evaluation across ALL model families (v2, v3, blocks).

Ensures no benchmark is saturated (too easy) or collapsed (too hard), so the
best model across EVERY family sits near 70% accuracy on fresh held-out data.
Also separates MQAR pair-count extrapolation (no_gap) from intra-pair gap
robustness (gap) to eliminate confounding.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hybrid_attention_benchmark import eval_maze_solve_rate
from nns import build as build_v2
from nns_blocks import BLOCK_VARIANTS, build_blocks
from nns_v3 import V3_VARIANTS, build_v3
from v2_challenge import CALIBRATION, TARGET, TEST, make_split
from v2_maze import _generate_unique, _grid_keys, _previous_study_grids, load_maze
from v2_run import PACKS, SEEDS

V2_VARIANTS = sum(PACKS, ())
OUT = Path("results_calibrated")


def all_specs():
    specs = []
    for v in V2_VARIANTS:
        specs.append((v, "v2", Path("results_v2")))
    for v in V3_VARIANTS:
        specs.append((v, "v3", Path("results_v3")))
    for v in BLOCK_VARIANTS:
        specs.append((v, "blocks", Path("results_blocks")))
    return specs


def build_any(variant: str, family: str, task: str, vocab: int):
    if family == "v2":
        return build_v2(variant, task, vocab)
    if family == "v3":
        return build_v3(variant, task, vocab)
    if family == "blocks":
        return build_blocks(variant, task, vocab)
    raise ValueError(f"Unknown family: {family}")


def load_models(task: str, vocab: int, device: str):
    loaded = {}
    for v, fam, root in all_specs():
        files = [root / f"{task}_{s}_{v}.pt" for s in SEEDS]
        jsons = [f.with_suffix(".json") for f in files]
        if not all(f.exists() and j.exists() for f, j in zip(files, jsons)):
            print(f"SKIP {task} {v} (incomplete in {root})", flush=True)
            continue
        ms = []
        for f in files:
            m = build_any(v, fam, task, vocab)
            m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            ms.append(m.to(device).eval())
        loaded[v] = (fam, ms)
    return loaded


@torch.inference_mode()
def eval_mqar_split(model, x, y, device: str, batch: int = 128):
    n = x.shape[0]
    has_gap = torch.zeros(y.shape, dtype=torch.bool)
    for i in range(n):
        prefix = x[i, :-8].tolist()
        for j in range(4):
            qk = x[i, -7 + 2 * j].item()
            pos = prefix.index(qk)
            has_gap[i, j] = prefix[pos + 1] != y[i, j].item() + 16
    preds = []
    for t in x.split(batch):
        preds.append(model(t.to(device)).cpu()[:, -7::2].argmax(-1))
    pred = torch.cat(preds)
    ok = pred == y
    out = {
        "all": 100.0 * ok.float().mean().item(),
        "all_four": 100.0 * ok.all(1).float().mean().item(),
    }
    if (~has_gap).any():
        out["no_gap"] = 100.0 * ok[~has_gap].float().mean().item()
    if has_gap.any():
        out["gap"] = 100.0 * ok[has_gap].float().mean().item()
    return out


def run_mqar(device: str):
    loaded = load_models("mqar", 37, device)
    print(f"MQAR loaded ({len(loaded)} models): {list(loaded.keys())}", flush=True)

    # 1. Calibrate intra-pair gaps on CALIBRATION seed so global best ~ 70%
    gap_candidates = [0, 5, 7, 8, 9, 10, 11, 12]
    cal = {}
    for g in gap_candidates:
        x, y = make_split(1024, CALIBRATION, 16, g)
        means = {}
        for v, (_, ms) in loaded.items():
            sc = [eval_mqar_split(m, x, y, device)["all"] for m in ms]
            means[v] = float(np.mean(sc))
        best_v = max(means, key=means.get)
        cal[str(g)] = {
            "gaps": g,
            "best_variant": best_v,
            "best": means[best_v],
            "means": means,
        }
        print(
            f"  CAL gaps={g:2d}: best={best_v} ({means[best_v]:.2f}%)",
            flush=True,
        )

    # Pick gaps >= 1 closest to TARGET (70%)
    nonzero = [g for g in gap_candidates if g > 0]
    best_g = min(nonzero, key=lambda g: abs(cal[str(g)]["best"] - TARGET))
    print(
        f"Selected MQAR calibrated gaps={best_g} "
        f"(best={cal[str(best_g)]['best_variant']} {cal[str(best_g)]['best']:.2f}%)",
        flush=True,
    )

    # 2. Final test on fresh TEST seed (n=4096) for:
    #    - pure pair extrapolation (16, 0)
    #    - v2 legacy challenge (16, 7)
    #    - global ~70%-calibrated challenge (16, best_g)
    eval_levels = sorted(set([0, 7, best_g]))
    test_results = {}
    for g in eval_levels:
        x, y = make_split(4096, TEST, 16, g)
        scores = {}
        for v, (fam, ms) in loaded.items():
            rows = [eval_mqar_split(m, x, y, device) for m in ms]
            scores[v] = {"family": fam, "seeds": rows}
        means = {v: float(np.mean([r["all"] for r in d["seeds"]])) for v, d in scores.items()}
        bv = max(means, key=means.get)
        print(f"TEST MQAR (16, {g:2d}): best={bv} ({means[bv]:.2f}%)", flush=True)
        for v in sorted(means, key=means.get, reverse=True):
            ng = np.mean([r["no_gap"] for r in scores[v]["seeds"]]) if "no_gap" in scores[v]["seeds"][0] else float("nan")
            gp = np.mean([r["gap"] for r in scores[v]["seeds"]]) if "gap" in scores[v]["seeds"][0] else float("nan")
            print(f"    {v:14s}: all={means[v]:5.2f}%  no_gap={ng:5.2f}%  gap={gp:5.2f}%", flush=True)
        test_results[str(g)] = {"pairs": 16, "gaps": g, "best_variant": bv, "best": means[bv], "scores": scores}

    OUT.mkdir(exist_ok=True)
    payload = {
        "target": TARGET,
        "selected_gaps": best_g,
        "calibration": cal,
        "test": test_results,
    }
    (OUT / "mqar_calibrated.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved {OUT / 'mqar_calibrated.json'}", flush=True)


@torch.inference_mode()
def solve_maze(m, split, device: str, batch: int = 64):
    x, _, s, g = split
    p = torch.cat([m(t.to(device)).sigmoid().cpu() for t in x.split(batch)]).numpy()
    return 100.0 * eval_maze_solve_rate(p, x.numpy(), s.numpy(), g.numpy())


def run_maze(device: str):
    loaded = load_models("maze", 4, device)
    print(f"MAZE loaded ({len(loaded)} models): {list(loaded.keys())}", flush=True)

    known = _previous_study_grids()
    for x, *_ in load_maze():
        known.update(_grid_keys(x))

    # 1. Calibrate on fresh validation maps across lengths 14..22
    lengths = list(range(14, 23))
    seen = set()
    val_splits = {}
    for d in lengths:
        sp = _generate_unique(256, d, d, 805000 + d * 10, known, seen)
        assert (sp[1].sum(1) == d + 1).all()
        val_splits[d] = sp

    cal = {}
    for d in lengths:
        means = {}
        for v, (_, ms) in loaded.items():
            sc = [solve_maze(m, val_splits[d], device) for m in ms]
            means[v] = float(np.mean(sc))
        bv = max(means, key=means.get)
        cal[str(d)] = {"length": d, "best_variant": bv, "best": means[bv], "means": means}
        print(f"  CAL maze len={d:2d}: best={bv} ({means[bv]:.2f}%)", flush=True)

    best_d = min(lengths, key=lambda d: abs(cal[str(d)]["best"] - TARGET))
    print(
        f"Selected MAZE calibrated len={best_d} "
        f"(best={cal[str(best_d)]['best_variant']} {cal[str(best_d)]['best']:.2f}%)",
        flush=True,
    )

    # 2. Final test on fresh held-out unique maps (n=1536) at calibrated len (plus 16 & 20)
    test_lens = sorted(set([16, best_d, 20]))
    test_seen = set()
    test_results = {}
    for d in test_lens:
        sp = _generate_unique(1536, d, d, 817000 + d * 100, known, test_seen)
        assert (sp[1].sum(1) == d + 1).all()
        scores = {}
        for v, (fam, ms) in loaded.items():
            sc = [solve_maze(m, sp, device) for m in ms]
            scores[v] = {"family": fam, "seeds": sc, "mean": float(np.mean(sc))}
        bv = max(scores, key=lambda k: scores[k]["mean"])
        print(f"TEST MAZE len={d:2d}: best={bv} ({scores[bv]['mean']:.2f}%)", flush=True)
        for v in sorted(scores, key=lambda k: scores[k]["mean"], reverse=True):
            print(f"    {v:14s}: {scores[v]['mean']:5.2f}%  {[round(x, 1) for x in scores[v]['seeds']]}", flush=True)
        test_results[str(d)] = {"length": d, "best_variant": bv, "best": scores[bv]["mean"], "scores": scores}

    OUT.mkdir(exist_ok=True)
    payload = {
        "target": TARGET,
        "selected_length": best_d,
        "calibration": cal,
        "test": test_results,
    }
    (OUT / "maze_calibrated.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved {OUT / 'maze_calibrated.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["mqar", "maze"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if "mqar" in args.tasks:
        run_mqar(args.device)
    if "maze" in args.tasks:
        run_maze(args.device)
