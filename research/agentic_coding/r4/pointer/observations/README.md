# Actual causal pointer-copy closed-loop repair (seed601)
Original clean train data and same exact 600 steps/B4/T256/seed601, same completion+action objective, exact dry sampler digest0f5729…ca04 and counts614400 processed/2400 draws/2009 unique/valid200596/comp21120+2400 aux. Model249122 vs vanilla249681 (−0.224%; FFN reallocated and added pointer compute; not iso-FLOPs). All source/data/approval and expected dev digest independently checked. Same 24 fixed DEV tasks, unrestricted greedy through finite DSL, same budgets and four matched baseline outcomes; no final.

| Metric | Vanilla Transformer | Pointer-copy |
|---|---:|---:|
| Hidden tests / exact patch | 2/24 (8.33%) | **12/24 (50%)** |
| Op repair | 2/12 | **12/12** |
| Constant repair | 0/12 | 0/12 |
| Invalid commands | 44 | **0** |
| Syntactically valid | 83/110 | 96/96 |
| Mean steps | 4.58 | 4.00 |
| Train seconds (shared CPU) | 142.44 | 166.70 |
| Last20 train loss | 0.11517 | 0.01946 |

Beats same-case random-repair7/24 and previous inference-only constrained7/24, still far from rule/oracle24/24. All model episodes submit; finite DSL hidden tests actually verify repairs, no arbitrary code execution or general SWE claim. All 12 operation repairs and none of constant repairs, one exploratory seed; known pointer mechanism likely fixes path copying, but no numeric inference improvement. R5 workflow matched control supports copy identity, and matched R4 scrambled pointer specifically is next. No weights/raw exports and no final data.

## Scrambled matched pointer control complete
Same249122 params, seed601 initial tensors, exact clean sample digest0f5729…ca04/counts/unique, same 24 dev cases/baselines/limits, only copy-symbol mapping differs. Reviewed:
- Vanilla hidden/exact2/24 (8.33%), copy12/24 (50%), scrambled0/24. Copy operation12/12, constant0/12; scrambled both0; all submit.
- Copy vs scrambled +12/24 (+50pp) on one exploratory dev seed: 12 copy-only, no inverse, 12 both fail. Same tasks so descriptive paired difference; no generalization significance from a small selected dev set. Both have same compute topology, no causal performance claim.
- Invalid vanilla44, copy0, scrambled48 (9 malformed+39 syntactic but absent paths), copy96/96 valid commands, scrambled95/104 syntax valid. Copy actual solve exceeds the stronger random-repair7/24. Known pointer identity mechanism explains large argument-grounding signal in this synthetic safe DSL; no real SWE or geometry claim. All constants remain unsolved.

Seed602 fixed no-retune replicated pair next; no final access. 
