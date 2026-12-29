# Partial observations (not final)
Three first paired runs at seed 101. Same 102,400 byte positions; lower is better for validation NLL.
| Variant | Code NLL | Synthetic trace NLL | Train throughput CPU positions/s |
|---|---:|---:|---:|
| Looped Transformer | 2.7278 | 2.2873 | 9045 |
| Gated Spinor | 2.7022 | 2.2002 | 2563 |
| LoopFiLM | 2.6985 | 2.2062 | 2079 |

Both spinor variants improve matched-token losses only slightly on this single seed, and are much slower in this unfused CPU implementation. Every arm predicts just one action (25% constrained), 0% unrestricted, 0/24 complete or structurally valid greedy responses. No agentic coding capability. No selection, no GPU measurements. Other seeds and variants still in progress.

Reports have only aggregate metrics and pins; per-case outputs remain local.

## Priority block (9 of 21)
All three seeds for the three preselected first models are now complete; 12 other exploratory runs remain. See priority9_summary.json, priority9_pairwise.json, priority9_pareto.json and priority9_comparison.png. Independent review confirmed equal data/order, training/evaluation settings and source pins.

| Variant | Median code NLL | Median synthetic NLL | Constrained action mean | Unrestricted action mean | Median CPU positions/s |
|---|---:|---:|---:|---:|---:|
| Looped Transformer | 2.718264 | 2.291680 | 24.50% | 0.00% | 9,054 |
| Gated Spinor | 2.695577 | 2.226425 | 25.00% | 0.28% | 2,361 |
| LoopFiLM | 2.704077 | 2.225615 | 23.58% | 0.00% | 2,079 |

Paired code NLL deltas are consistently small negative for both spinor candidates; no unrestricted action/exact response competency (0/24 exact in all nine runs), and unfused spinor variants are ~3.83×/4.36× slower on shared CPU by median throughput, with larger process RSS. These are not iso-FLOP experiments or GPU measurements. Priority co-run timing caveat applies to later R1 runs after the first nine; do not compare shared-host wall time as isolated kernel speed. Quality measurements remain deterministic paired comparisons. No candidate selected. 

## Complete R1: 21 of 21 (7 architectures × seeds 101–103)
Independent review checked matched 102,400 training positions per run, pinned files/harness/model, eval 1200 actions / 24 greedy cases; 2,150,400 positions across all runs. Median code and synthetic trace validation NLL, median constrained and unrestricted action:

| Variant | Code NLL | Trace NLL | Constrained | Unrestricted |
|---|---:|---:|---:|---:|
| Transformer | 2.71826 | 2.29168 | 25.00% | 0% |
| Base spinor | 2.68407 | 2.21540 | 25.00% | 11.67% |
| Gated spinor | 2.69558 | 2.22642 | 25.00% | 0% |
| Local-window gated | 2.68320 | 2.16236 | 25.00% | 11.17% |
| Gated GQA hybrid | 2.70133 | 2.23228 | 25.00% | 0% |
| Selective EMA | 2.69526 | 2.22469 | 25.00% | 0% |
| LoopFiLM | 2.70408 | 2.22562 | 25.00% | 0% |

ALL 21 runs produced zero valid and zero exact completions out of 24 each. Tiny undertrained stream-LM; local/base have lower code NLL and some unrestricted action improvement, but unstable across seeds and no reliable action decision above four-way chance. Descriptive median Pareto frontier on code NLL, trace NLL, and shared CPU throughput: Transformer, base spinor, local gated; not an inferential claim, CPU after primary9 ran alongside other experiments and cannot support controlled speed comparisons. Baseline median CPU throughput9054, base4156, local1369 positions/s; no GPU or actual VRAM benchmark. Advance base/local only to targeted-objective harder-history studies with conventional Transformer controls. No architecture declared best; report negative results. See final_summary.json, final_pairwise.json, final_pareto.json and final_comparison.png.
