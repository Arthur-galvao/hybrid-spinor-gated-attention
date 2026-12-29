# R3: agent workflow state and tokenizer hypotheses
Prototypes, not trained model comparisons. R3 isolates temporal-history vs one-token reset and non-spinor delta vs additive with matched parameter counts. See arch/R3_ARCHITECTURE_AUDIT.md for the recurrence definitions, gradients, causal checks, counts and caveats. No full-model incremental cache or fused GPU kernel was implemented.

The workflow benchmark uses actual observed state transitions in synthetic records, including stale read/pass, failed writes/tests, retry, fallback, overwrite and irrelevant files. Train/dev contexts 128/256/512 contain at most one causal motif; final combines 11 unseen motif combinations. Exact action and argument are measured separately. Full oracle =100%, task-aware one-last-relevant-event baseline ~71–72% exact on final, much stronger than balanced chance. Independent alternate oracle matched all 20,400 train/dev examples. No model training on R3 yet.

Tokenizer diagnostic is real train-fit and dev measurement, not model quality: byte BPE V512 reduces byte positions by ~47% in both sampled code and compact repair trajectories; context 256 full trace coverage 0.96%→41.94%. Dense head arithmetic per byte is ~1.03–1.04× at fixed width and untied head costs more parameters. V1024 brings context coverage but larger head and core capacity tradeoffs, so test at matched parameters, bytes and compute. Learned merges are never published and no final set is used for selection.

Replay:
```sh
python -m unittest r3.arch.test_r3
(cd r3/data && python prepare_workflow.py && python -m unittest test_workflow)
python r3/tokenizer/measure.py --r1-data r1/data --r2-data r2/data --output r3/tokenizer/aggregate.replay.json
```
R2 trajectory reviewer approval required locally, regenerated independently; tokenizers 0.22.1. Raw data and checkpoints excluded, no tool or generated code execution.
