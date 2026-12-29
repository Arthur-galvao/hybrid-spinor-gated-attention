# R5 base_v2 Spinor pointer/negative-control pilot

**Prepared, no new training at time of protocol freeze; independent review required before launch.** Existing R5 Transformer pointer result suggests strong copy-symbol contribution: matched 249122-param copy vs scrambled yielded19/24 vs6/24 full exact greedy dev outputs; vanilla Transformer and base_v2 Spinor each3/24 at same 600-step objective. The pointer generator is a known mechanism, not novelty or speed claim. This lane asks whether the same mechanism works within Hybrid Spinor.

New isolated trainer `train_spinor_pointer_workflow.py` SHA256 `0d530abe6433f45b2dfc6d7ebcaa08040ec162cd95271f303d7de63cae2fa24c` is a minimal derivative of frozen approved R5 Transformer trainer `12d72aa0f66c652e6b1efc9350aa596a8a8faeb039877e0ebce8a0d30f039472`. Source dispatch points to base_v2 Spinor (R1 named spinor); pointer implementation unchanged `f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78`. Additional explicit parent trainer hash pin and seed401 lock. R1/R3 underlying actual modules, pinned train/dev data arrays/records/stats, code arrays, and source hashes checked identically to previous approved R5. No final reader or command execution.

## Exact matched controls

- **spinor_pointer_copy**: use pinned rank8 causal prefix byte copy generator alongside base_v2 Spinor LM.
- **spinor_pointer_scrambled**: same base geometry, q/k/gate, parameter count, exact seeded state dict, and cost shape, but fixed invertible byte permutation applied to the copy-symbol path. This negative control can learn to compensate, and is not a vanilla no-copy baseline.
- Existing vanilla base_v2 Spinor benchmark (249692 params, expert width109) is comparison without pointer, at identical R3 sample digest and recipe.
- Existing Transformer pointer-copy result (249122 params) is comparison of cross-family transfer, at identical R3 sample digest and recipe but different core. Do not infer pure geometry effect; compute differs.

Both new arms exactly250093 parameters, D80, K16, two loops, expert width108, no CellsV3 (not gated four-cell variant), base248732 weights +1361 pointer weights, vocab260 untied. Parameter difference from vanilla base spinor is401 (~0.16%), same architecture except pointer head and one-unit FFN-budget reconciliation. Pointer branch accesses hidden activation through the unchanged local pre-hook, which is removed after use and retains gradients; no streaming/compile/concurrency promise. Copy scores are dense causal O(T²), normalized log-domain mixture; no physical memory/speed conclusion.

## Fixed run

```bash
cd r5/bench
python train_spinor_pointer_workflow.py --name spinor_pointer_copy --source workflow_r3 \
 --seed 401 --schedule code1_workflow1 --objective completion_action --action-weight 1 \
 --target 250000 --context 128 --batch 8 --steps 600 --eval-every 100 \
 --decode-count 24 --threads 1 --out results-spinor-pointer-workflow-s401
# Same command except --name spinor_pointer_scrambled.
```

CPU7 affinity if available, sequential. Both match exact R3 input digest `2de7a6b982a5c24189d177c8fc4d3790a517342f2e6ea0a9d1911bafd561386b` and expected counts: 614400 processed/331170 unique supervised+2400 auxiliary action, 300 code and300 workflow steps. All dev action/completion scores and fixed 24-case decode use only development; report grammar/path/revision/value/joint/exact and motif tables. Strong cheap latest-relevant baseline action89.5%/exact84.75%, matched subset22/24 action and21/24 exact. Local checkpoints safe weights_only and no publication of raw generations/weights.

## Model-only verification

`test_train_spinor_pointer_workflow.py` SHA256 `c2ce98ac37114338b8d83bfe5ab288b84b6ae2c0cc5f9e635c744ed572630ddc`; four tests pass in2.948s CPU single thread: pinned source/data mismatch rejection, paired exact weights and normalized probabilities/shapes, actual finite gradients/nonzero pointer gradients and causal/padding prefix parity with hook cleanup, fixed seed/budget/source validation. Tests read no actual dataset or final items and perform no model updates.

Report empirical differences as exploratory single seed, fixed small dev decode sample and cross-family comparison. A mechanism transferring to base Spinor is evidence for usefulness of known copying in this proxy, not novelty or superiority to strong heuristic/real code repair.
