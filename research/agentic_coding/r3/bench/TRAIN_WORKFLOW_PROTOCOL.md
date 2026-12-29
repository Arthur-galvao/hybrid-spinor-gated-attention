# R3 synthetic workflow trainer — pre-registration template

**Status: engineering-only.** This harness has one mocked-data software smoke, no actual R3 corpus training. Do not start empirical R3 until R1 finishes, R2 objective is replicated, the R3 source is independently reviewed, and a fixed experiment manifest has been agreed. No final loader or final item access is included.

Source SHA256 `2f3e7b94ac0a1a2848742eccc5028fb16eb5e743c6650f22253e49a7d9d6c968` for train_workflow.py; test_train_workflow.py `2147d2384bd51074797d9f945739a0def2f02fead8447155e7adde969be38ec4`.

## Reproduction and scope

Portable tree layout: sibling `r1/` and `r3/` directories (or `spinor-r1/` and `spinor-r3/`), with R1's frozen benchmark utilities, byte code arrays and R2 record sampler; R3's frozen arch modules and reviewed workflow evaluator. Current environment Linux CPU PyTorch 2.7.1/numpy (R1's inherited resource helper is Linux/Unix oriented; Windows use WSL or port/prove the RSS helper separately).

The only accepted `--source` is `workflow_r3`. Reviewed loader verifies train/dev array hashes/reconstruction, separate project/canonical prompts and context reserve. It reads only train/dev item stems; the stats manifest has aggregate metadata but only development references are returned. Code route if chosen loads explicit `code_train.npy` / `code_val.npy`; no final item file is read. All target commands are labels, never executed, and no raw prompt, raw generated string, per-record score or item identity is logged.

Example proposed future 300-step pilot (not executed):

```bash
cd r3/bench
python train_workflow.py --source workflow_r3 --schedule code1_workflow1 \
  --objective completion_action --action-weight 1 --name transformer --seed 101 \
  --target 250000 --context 256 --batch 4 --steps 300 --eval-every 100 \
  --decode-count 128 --threads 1
```

Specify explicit objective and schedule. Three fixed schedules:
- **code1_workflow1 (recommended first):** even step code, odd workflow. 300 steps =>150 code steps and150 workflow steps. At T256×B4 this consumes exactly 307,200 processed positions, 153,600 each stream; 600 workflow records sampled with replacement. T128×B8 also consumes 307,200 positions but 1,200 workflow records, from the distinct context-specific dataset. Same count of positions does not imply same seen examples or data distribution.
- **workflow_only:** all steps masked workflow objective, useful separate fast diagnostic. Do not pool with mixed runs.
- **code3_workflow1:** three code then one workflow step, inherited R2 ratio; 300 steps gives 75 workflow batches (300/600 records under B4/B8 respectively). Diagnostic only unless separately pre-registered.

Total steps must divide the mix period (2 or 4). All arms use fixed seed/step sampling, identical datasets and batch/context, identical optimizer, WSD-like inherited warm/cosine learning-rate schedule, action weight, eval interval and decode subset. `--stop-after` allows partial local checkpoint and `--resume` with identical configuration (except stop boundary). Never compare across mismatched objective, schedule, seed, context, data hash, model source, or eval subset. Architecture comparisons use the per-step chain digest to verify sampled inputs and masks are identical across the matched pair. Count differences across seeds are expected.

## Candidate admission and pilot design

Before launch, freeze exact model names/seed(s), comparison families and promotion thresholds; do not decide after seeing metrics. Suggested initial limited tier:
1. indispensable controls `transformer`, `spinor_gated`;
2. R2 overwrite hypothesis `spinor_delta` vs `spinor_additive` (paired init);
3. if compute allows R3 capacity allocation `no_spinor_delta` vs `no_spinor_additive`, compared to R2 delta;
4. distinct horizontal mechanism `dual_history` vs `dual_shift` (matched pair; full GQA topology).

All R1/R2/R3 named variants and 250k/500k/1M targets supported. Fixed byte vocab260, contexts 128/256/512; no BPE comparison through this byte-specific scorer. Do not use context 512 simply to increase sequence length without measuring computational cost. T128/T256 datasets have different context-specific histories/splits, so compare models within context rather than treating them as repeated samples. At 250k, 300 steps is screening, **600–1,200 sampled workflow records only**, from 6,000 training records; even weak or improving learning curves can reflect undertraining. Longer 600–1,000 step gate with fixed architecture, seeds and matched manifests is warranted before eliminating/promoting close arms; use full dev greedy decode or fixed substantially sized decode sample, and do not tune on unseen final combinations.

After a repeatable winner with uncertainty and cheap baselines considered, increase to 500k/1M and re-evaluate. Do not jump to 250M without learning curve evidence and hardware. Report baseline vs candidate across both completion/argument quality and code dev NLL, processed/supervised positions, elapsed CPU and only conditional compute proxies. Strong cheap last-relevant heuristic is mandatory, not just 25% balanced random. R3 remains a synthetic revision/overwrite workflow task, not actual agentic coding or repair success.

## Objective and exact accounting

Same masked R2 record sampler and loss. Completion_action = mean CE on completion bytes + EOS + action_weight × mean CE at first-action target over full 260 vocabulary. Action position overlaps completion; count it separately as an auxiliary term, not as a newly processed or unique supervised position. `record_lm` alternative must specify `--action-weight 0`; its loss includes all valid next-token positions. Code steps use usual next-token mean CE.

Record positions are right-padded to the configured context; required chronology never silently truncated. Report:
- actual processed positions (including padding) and separate stream step counts;
- code supervised, workflow valid, workflow completion incl EOS, workflow first-action and padding;
- actual **unique** supervised positions according to objective, and separately aux action terms when action_weight>0 (not weighted loss mass);
- sample digest, train-time sum (includes sampling, digest, forward/backward/optimizer; excludes eval), median positions/s after warmup, process RSS, 6×registered-trainable-params×processed-position proxy **not actual FLOPs**.

## Dev report and local checkpoints

Every scheduled dev report uses reviewed `evaluate_dev` helper: prefix-only action, constrained/unrestricted and full-vocabulary CE; compare causal/pad numerical parity with teacher forced future completion, fail closed if violated. Score all dev rows, per action/motif/combinations/length bucket. At intermediate checkpoints teacher-force only. At scheduled terminal training step unrestricted generation on fixed stratified dev subset (`--decode-count`; explicit 0 allowed only for diagnostic), report exact command, parsed args, invalid outputs, action and matched latest-event/latest-relevant baselines on identical selected examples. Code dev NLL remains separate for mixed schedule. Never confuse "scheduled terminal training step" with final heldout evaluation; no final runner in this file.

Only local `checkpoint.pt`, atomic replace, loaded with `weights_only=True`, same pinned config/source/data hash and position/step/accounting validated. No raw outputs and no checkpoint/weights publication. Only aggregate `report.json` and approved source/tests/docs may be published. Local sample digest is a non-reversible comparison marker, not a substitute for independently audited data access and split controls.

## Verification

`cd r3/bench && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v test_train_workflow`

5/5 tests passed in 5.274s, CPU. Tests verify exact mix schedules/ratios and final-source rejection, mask-accounting plus auxiliary overlap, identical sampled tensors/digests, explicit code train/dev names, and a single real Transformer training update at 250k/T128/B1 **on a temporary fixture containing one mock training row and two mock dev rows only**. Full CLI exercised reviewed train/dev loader without final files, actual dev metric grouping, aggregate-only output, actual local checkpoint load via weights_only, and mismatched resume-config rejection. No actual R3 item file read by the smoke test and no actual empirical run started.
