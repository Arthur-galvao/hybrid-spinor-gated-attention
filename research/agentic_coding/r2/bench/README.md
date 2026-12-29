# R2 paired record-supervision pilot
No training run has yet been performed here. Independent review verified corrected causal prompts, source and data hashes, exact target masks and deterministic sampling, safe checkpoint round trip, distinct development/final data route. The approval for the real trajectory source is local-only and must be regenerated independently from source/data SHA-256 after any drift. No manual bypass.

From the R2 bench directory, after preparing R1 code and R2 proxy data:
```sh
python -m unittest test_train_r2
python train_r2.py --name transformer --seed 201 --objective record_lm --source proxy --steps 300 --eval-every 150 --context 128 --batch 8
python train_r2.py --name transformer --seed 201 --objective completion_action --source proxy --steps 300 --eval-every 150 --context 128 --batch 8
```
Repeat the targeted-objective arm for `spinor_gated`, `plain_transformer`, `spinor_delta`, `spinor_additive`, and appropriate R1 finalists. Use matched seeds, processed byte positions and action opportunities. Record-LM and targeted objectives intentionally supervise different numbers of positions; report both actual supervised positions and auxiliary first-action count. Do not label the explicit-state proxy a SWE benchmark. Development only for selection; `final_once.py` requires a human or independent reviewer-frozen manifest and exclusive receipt. Final is a separately worded synthetic proxy, not blinded against anyone who reads the generator. Real trajectory source additionally requires independent local review and historical provenance caveat; report majority baseline, macro accuracy and completion-only NLL. Do not execute generated command or share data/checkpoint. 
