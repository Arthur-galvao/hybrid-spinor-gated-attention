# Objective ablation, first paired seed (201)

Both models have 249,681 registered parameters, identical source/data hashes, initialization, record draws and 300×8×128=307,200 processed byte positions (includes padding). The only changed field was objective. Both read code train and proxy train/dev; no final examples used. Independent reviewer reconstructed all 75 sampled record minibatches and exact counts (230,400 code supervised positions; 52,916 agent valid, 7,594 completion, 600 action occurrences).

| Development metric | Record LM | Completion + action CE |
|---|---:|---:|
| Code NLL (↓) | 2.429850 | 2.456849 |
| Entire-record NLL | 0.656838 | 3.379889 |
| Completion NLL (↓) | 1.083615 | 1.009834 |
| First-action NLL (↓) | 1.020484 | 0.005660 |
| Constrained action | 709/1000 | 1000/1000 |
| Unrestricted action | 708/1000 | 1000/1000 |
| Grammar valid, greedy subset | 23/24 | 23/24 |
| Exact completion, greedy subset | 12/24 | 12/24 |
| Supervised positions | 283,316 | 237,994 |
| Auxiliary action-weighted positions | 0 | 600 |

An objective-only gain in an explicit workflow-flag synthetic development proxy, not an architecture gain: +29.2 pp unrestricted action, no exact-completion gain, code NLL worsens 1.11%. Whole-record loss not comparable as objective quality because prompt CE is intentionally masked. Equal processed positions and draws, not equal supervised positions. Neither run can establish real agentic coding or shifted final performance. All four classes balanced and rule oracle is 100% by construction. Actual wall time/RSS measurements descriptively reflect concurrent CPU activity, not speed or GPU performance.

Second seed and real trajectory comparison are documented below. Do not use the locked final proxy for model selection.

## Replication, seed 202 (reverse execution order)
Matched 307,200 positions, 230,400 code targets, 53,617 agent valid positions, 7,954 completion positions, 600 action occurrences. Independent review matched every data/source hash and reconstructed sampler counts.

| Metric | Record LM | Completion + action CE |
|---|---:|---:|
| Code NLL | 2.408037 | 2.408521 |
| Completion NLL | 1.069430 | 0.982417 |
| First-action NLL | 1.057833 | 0.007030 |
| Constrained / unrestricted action | 562/1000 | 1000/1000 |
| Grammar valid | 24/24 | 24/24 |
| Exact completion | 7/24 | 12/24 |
| Supervised positions | 284,017 | 238,354 (+600 aux) |

Across two paired seeds, mean unrestricted action 63.50%→100%, exact generation 19/48→24/48 (39.58%→50%, one seed unchanged), grammar 47/48 unchanged. Action and completion CE both improve; code CE slightly worsens in both. The two seeds score the SAME 1,000 development records and matched 24-record generation subset, so pooled counts are descriptive, not 2,000 independent cases. Full-vocab action is genuine metric rather than restricted decoder, but explicit states determine the label and the rule oracle is perfect. No final results; real trajectory pilot documented below. Timings differ in opposite directions because simultaneous CPU activity; no speed gain claim. Graph shows means, min–max, dots for individual seeds.

## Real repair trajectory prefix pilot, seed 301
Same looped Transformer, 249,681 weights, T256/B4, 300 steps, same exact data and seed. Train-only sampled public trajectories with repo split (154 trajectories/10 repos training, 34/3 development; 837 compact development records). Actual paired processed positions 307,200, code targets 230,400, agent valid 70,510, completion 14,579, first action occurrences 300. Record-LM 300,910 unique supervised vs completion_action 244,979+300 aux.

| Metric | Record LM | Completion + action |
|---|---:|---:|
| Code NLL | 2.513010 | 2.585638 |
| Completion NLL | 2.361593 | 2.196974 |
| First-action NLL | 2.936511 | 1.336306 |
| Constrained action | 457/837 (54.60%) | 457/837 (54.60%) |
| Unrestricted action | 9/837 (1.08%) | 457/837 (54.60%) |
| Macro-unrestricted action | 0.394% | 20% |

Both models get every R example correct when constrained and zero of every minority class W/T/S/O; targeted supervision also gets all R examples correct without constraint. These aggregate counts do not establish the distribution of wrong predictions. Read prevalence 457/837 (54.60%) is majority-class baseline and five-class macro chance is 20%. No success beyond majority; lower action/completion CE does not equal command or repair correctness. Raw accuracy improved only by learning the response format/majority; code NLL +2.89%. Training is small, class imbalance and dev only three repos, independent final official validation untouched. No greedy command execution or actual edit measure here. Next hypothesis: inverse-frequency auxiliary action weighting based exclusively on training classes, same records and budgets; evaluate macro and per class, not raw majority accuracy. 
