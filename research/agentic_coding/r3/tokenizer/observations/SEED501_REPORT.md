# R3 tokenizer/tying paired seed501: actual CPU pilot
**Completed** retry with four arms × 300 steps, 1:1 code/workflow, seed501, B4/context512, D80, 250k params. CPU5, one intra/inter-op Torch thread, deterministic algorithms enabled. This is a single seed and synthetic workflow proxy, not a real coding-agent outcome. Source pin pre/post verified. Aggregate `seed501_pair_retry.json`, SHA256 eee4f421aa7d30c48b198cdcf489551a88d26f51fd9800e16136f1e22a59b35f.

## Quality, same original byte budgets
All arms matched independently reconstructed chain e9201fe6f3018079a6affbd8d411865dcf67c82de353f28098a588f11793ae00. Identical 600 code records/149,349 supervised original payload bytes and 600 workflow records/161,192 raw payload bytes/5,418 supervised completion bytes. Dev: 64 code windows, 15,769 original bytes; 800 workflow rows, 213,594 raw/7,200 completion bytes; fixed 24 greedy rows (16 revision-applicable, 9 value-applicable).

Lower BPC better, normalized to original payload bytes, not token counts. Parenthetical BPC includes special frame overhead in numerator. Raw action accuracy full balanced 800, singleton ID. The decoded-leading-byte and constrained action accuracy equal raw figures for all arms.

| V / head | Unique params | Code BPC (framed) | Workflow completion BPC (framed) | Raw action exact | Greedy exact |
|---|---:|---:|---:|---:|---:|
| 260 untied | 249,681 | 4.5280 (4.5613) | **1.8998** (1.9179) | 25.00% (200/800) | 0/24 |
| 260 tied | 250,001 | 5.7704 (5.8018) | 3.3669 (3.4269) | 25.625% (205/800) | 0/24 |
| 512 untied | 249,681 | **4.3728** (4.4003) | 2.0439 (2.0719) | 25.00% (200/800) | 0/24 |
| 512 tied | 249,041 | 4.7632 (4.7990) | 3.9312 (4.0259) | 25.00% (200/800) | 0/24 |

- V512 untied beats V260 untied on code BPC by **3.43%** but is 7.58% worse on completion BPC. At tied heads, V512 improves code BPC relative to V260 tied, but tied arm remains worse than untied V512 on both losses. Tying changed expert widths under matched unique parameter budgets; no pure causal tying claim.
- All four have 100% raw-action singleton validity and decoded-leading-byte validity, but three collapse to chance (only W class correct: 200/200, other classes zero). V260 tied has W=197/200 and R=8/200, T/S zero. No evidence of usable workflow policy. All grammar-valid, exact command, path, revision/value, decoded action under strict grammar, joint argument **0/24** in each arm. Every greedy sample stopped on newline; valid newline is insufficient for a valid command.
- Comparison across arms is paired by same source bytes/steps/seed, but single seed, no repeated-selection significance or end-to-end agency claim. The untrained tokenizer compression diagnostic used R2 real compact traces, whereas this run uses R3 synthetic symbolic strings; no expectation of identical compression.

## Actual positions, not speed/FLOPs claims
Tied and untied have equal token counts at each vocab. Frames are part of valid positions, but not raw payload bytes.

| Stream | V260 actual/allocated/pad | V512 actual/allocated/pad | actual position change |
|---|---:|---:|---:|
| Code train | 149,949 / 154,136 / 4,187 | 78,527 / 93,768 / 15,241 | −47.63% |
| Workflow train | 162,392 / 193,048 / 30,656 | 161,486 / 192,124 / 30,638 | −0.56% |
| Total | 312,341 / 347,184 / 34,843 | 240,013 / 285,892 / 45,879 | −23.16% |

Allocated total positions −17.65%; varying BPE code lengths increased padding waste. Supervised workflow positions = 6,018 (V260) vs 5,389 (V512); same 5,418 target bytes, 600 auxiliary action positions in each. Workflow context compression is almost absent with the R1-code/R2-trace-fitted tokenizer on R3 synthetic grammar; code compression remains ~48%. Head vocab changes, body/expert widths differ, padding and compute differ; CPU timing measured under other workloads and not valid for speed inference.

## Causal gate, failed first attempt and retry
Original comparison of natural shorter prefix vs differently shaped teacher batch failed closed without saving any model/aggregate; arm not identified from silent initial logging. Review-approved retry preserved all training and target bytes/seed/step budgets and changed **evaluation shape only**: fixed target-independent width from encoded prompts plus public reserve 24. Across all 3,200 dev action rows, teacher and independently randomized future suffix match same-shaped PAD prefix **exactly (maximum absolute error 0)**. No tolerance relaxation. Natural shorter shape differed from fixed shape for one V260 tied row at existing tolerance, maximum absolute 0.00115056; all four had zero natural-vs-fixed argmax disagreement. Other three arms natural max errors ≤2.15e-6 and zero failed rows. This demonstrates same-shape future invariance at evaluated prefixes and suggests shape-induced numerical sensitivity, not universal proof of all causal paths.

## Decision
V512 untied is a promising code-LM compression variant, not a superior coding-agent architecture. Do not promote tied variants in this budget/init regime or raise scale based on this pilot alone; compare V260 untied vs V512 untied under replicated seeds plus actual coding traces with agentic outcome evaluation, longer budgets, and study better tokenization for tool/structured grammar. At this current 300-step setup workflow chance collapse dominates. No final split read, no commands executed, no weights/checkpoints/tokenizer pieces or raw records exported.
