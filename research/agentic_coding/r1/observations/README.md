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
