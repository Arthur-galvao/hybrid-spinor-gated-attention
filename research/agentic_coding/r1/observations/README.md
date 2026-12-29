# Partial observations (not final)
Three first paired runs at seed 101. Same 102,400 byte positions; lower is better for validation NLL.
| Variant | Code NLL | Synthetic trace NLL | Train throughput CPU positions/s |
|---|---:|---:|---:|
| Looped Transformer | 2.7278 | 2.2873 | 9045 |
| Gated Spinor | 2.7022 | 2.2002 | 2563 |
| LoopFiLM | 2.6985 | 2.2062 | 2079 |

Both spinor variants improve matched-token losses only slightly on this single seed, and are much slower in this unfused CPU implementation. Every arm predicts just one action (25% constrained), 0% unrestricted, 0/24 complete or structurally valid greedy responses. No agentic coding capability. No selection, no GPU measurements. Other seeds and variants still in progress.

Reports have only aggregate metrics and pins; per-case outputs remain local.
