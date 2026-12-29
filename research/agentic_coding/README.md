# Agentic coding architecture exploration (CPU research)

**Work in progress: R1 training ongoing, R2 has not been trained. No winning architecture, GPU result, VRAM speedup or agentic coding capability has been established.** Independent experimental branch off Hybrid Spinor commit `4380e39a1a0fb084e73ba3581a5e90a83f515098`. Research memo source: Arthur-galvao/community-memo `9225bd7d8e1158157f05592549c9398cd3837f56`.

## Stages and gates
1. R1: seven comparable ~250k parameter models. 3 paired seeds (101–103), 100 steps × 8 × 128 byte positions, identical mixed stream, same optimizer and evaluation. Code heldout NLL is primary; action choice, unrestricted exact next byte and greedy completion are distinct diagnostics. Equal-time checkpoints and RSS are descriptive; CPU timing is not GPU timing. Pilot has only ~0.41 byte positions/parameter.
2. R2: compare local+delta versus identical-initialization additive control, plus conventional plain Transformer and the R1 quality/compute Pareto finalists. Test completion/action supervision against stream/record LM; use new unseen synthetic dev templates, and compact real repair trajectories with repo-level split. Do not select using official validation. R2 sources are implementation prototypes, not tested training results.
3. Promote only after paired reproducible quality gains or an efficiency-quality tradeoff; longer 250k training and then ~500k/1M. Measure parameter count, actual tokens, wall time, memory, quality, and uncertainty. Target 250M only subject to real memory/compute budget; meta instantiation is never training. No paid compute authorized.

See r1/memo/notes.md, r1/arch/ARCHITECTURE_AUDIT.md, r1/data/DATA_CARD.md and r2/arch/R2_DELTA_AUDIT.md. Original 13.3x cache estimate is not measured end-to-end VRAM; wider accounting includes the outer GQA layers. Do not claim novelty without further literature review.

## Replay
Python 3.11+ with torch, numpy, pyarrow, matplotlib; original runs use torch 2.7.1 CPU and NumPy 2.3.5. Run from this directory:
```sh
python r1/data/prepare_code.py
python r1/data/prepare_agent.py
python -m unittest r1.arch.test_models
python -m unittest r2.arch.test_r2
(cd r1/bench && python -m unittest test_train test_r2_records)
bash r1/bench/run_r1.sh
python r1/bench/aggregate.py r1/bench/results --out r1/bench/results/summary.json
python r1/report/plot.py
```
Use real agent trajectory prep only in isolated directory: `(cd r2/data && python download.py && python prepare_trajectories.py && python -m unittest test_prepare)`. Replay uses the pinned public SPDX allowlist; audit_license.py can independently refresh current evidence without changing the frozen allowlist. Current repo-level license evidence is not historical per-file verification. No trace/tool command or model-generated code is executed. Keep source rows, caches, attribution, arrays, per-example logs and checkpoints local. Only reproducible scripts and aggregate metrics belong here.
Generate synthetic R2 splits locally using `python r2/data/prepare_proxy.py`. The final templates are visible in source; hold final arrays out of model selection. Explicit state rules have 100% oracle accuracy by construction; chance baseline 25%.

## Continuing after a workspace restart
For a fresh clone of the reviewed branch, recreate the pinned local data first. To avoid repeating completed 250k R1 runs, restore only reviewed aggregate reports: `python r1/bench/restore_aggregate_reports.py r1/observations r1/bench/results`. This restores no weights/optimizer or per-case predictions. `run_r1.sh` skips completed reports and trains missing runs. `aggregate.py` and `report/pareto.py` work on these reports; computing new item-level paired contingency counts requires original local score rows or rerunning the relevant matched seed. Never infer unavailable per-case counts from aggregate accuracy.
