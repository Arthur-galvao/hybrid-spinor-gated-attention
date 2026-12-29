# Tokenizer-capacity lane (untrained)

High-ROI question: if a frozen, train-only-fit BPE vocabulary V512 reportedly reduces measured positions by ~47% versus byte V260, can we avoid spending the freed sequence budget on disproportionately large token tables? This lane does not establish the tokenizer position reduction independently; it calculates exact model-capacity tradeoffs and supplies a trainable tied-control baseline. No new data or training was performed.

`models_tokenizer.py` SHA256: 9e9f9c6f2958657bfae02886cb27271aebfebcd52a08fdc84a199f06eedb99a8
`test_tokenizer.py` SHA256: 5179fc96ba7ca209dfc5abd33160198f493df7afa4ca8539578657daba1fba70

Source is independent, does not modify frozen R1/R2/R3. Both names use the R1 loop_gated architecture (same pre/post, recurrent GQA/MoE topology); `transformer_untied` is exact R1 `transformer`. `transformer_tied` aliases LM-head weight to embedding Parameter and multiplies head logits by fixed 1/sqrt(3D). Reason: original Embedding initializes N(0,1), linear head uniform ±1/sqrt(D), so multiplier matches their marginal variance at initialization without changing input embedding scale. Correlations of logits with token identities, gradient update scale, and FFN widths still differ. No claim of pure causal effect of tying alone from iso-parameter comparison.

## Actual budget reconciliation (meta counts, no weights allocated in table check)

Columns: total unique parameters, hidden D, expert width, embedding+head unique weights. All registered parameters counted once (shared embedding/head weight deduplicated). Counts differ by less than 0.4% from target.

| Target | Vocabulary | Tied (params / D / width / vocab weights) | Untied (params / D / width / vocab weights) |
|---:|---:|---|---|
| 250k | 260 | 250001 / 80 / 72 / 20800 | 249681 / 80 / 61 / 41600 |
| 250k | 512 | 249041 / 80 / 61 / 40960 | 249681 / 80 / 40 / 81920 |
| 250k | 1024 | 249681 / 80 / 40 / 81920 | 250633 / 72 / 17 / 147456 |
| 500k | 260 | 499633 / 112 / 109 / 29120 | 499185 / 112 / 98 / 58240 |
| 500k | 512 | 500977 / 112 / 99 / 57344 | 499185 / 112 / 77 / 114688 |
| 500k | 1024 | 499185 / 112 / 77 / 114688 | 500977 / 112 / 35 / 229376 |
| 1M | 260 | 1001761 / 160 / 156 / 41600 | 1001121 / 160 / 145 / 83200 |
| 1M | 512 | 999841 / 160 / 145 / 81920 | 1001121 / 160 / 124 / 163840 |
| 1M | 1024 | 1001121 / 160 / 124 / 163840 | 999841 / 160 / 81 / 327680 |

At 250k and V512, tying preserves D80 and width61, exactly matching width of the existing V260 untied decoder, while vocabulary weights remain ~41k. By contrast untied V512 reduces expert width from 61 to 40. At V1024, the untied comparator cannot fit D80 under budget, so shrinks to D72 and width17; this is a genuine architecture confound. Tied V1024 stays at D80 but expert width40. No claim of matched hidden/FFN widths when comparing within a given vocabulary. At same D and V, tying redistributes exactly V*D unique weight slots before integer-width rounding.

## Compute and experimental design

Tying saves unique model/gradient/optimizer slots but still computes the full vocabulary projection/softmax. At D80, head matmul ≈2DV per token. Conditional on about 47% fewer BPE positions, V512 head-only FLOPs per original text volume relative to V260 is (512/260)×0.53≈1.044, not a reduction; attention and other body operations may benefit from fewer positions but expert widths can change. BPE V1024 would need compression measurements rather than extrapolating.

For quality, compare bits per original byte (sum NLL / ln2 / byte count), not per-token loss across tokenizations. Report token budget **and** byte/text volume, equal data splits, train-only tokenizer fitting, representability and truncation, and separately measure actual elapsed time/compute. Use cross-vocabulary heldout byte-level generation and exact task outputs, no eval leakage. At matched token lengths BPE sees more raw bytes; that is not a fair same-text comparison. One useful contrast is V260 untied vs V512 tied (same D/expert width at 250k) plus V512 untied to see capacity effects and V260 tied to measure effect of tying at original vocabulary.

## Verification

Run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m r3.arch.test_tokenizer`.

4/4 passed in 5.233s, PyTorch 2.7.1 CPU:
- unique meta Parameter count across both controls, 3 vocabulary sizes × 3 target budgets (18 configs), alias identity exactly as specified;
- seeded exact parameter-state equality between V260 untied and R1 original transformer;
- for each vocabulary at 250k, actual tied shared storage, gradient decomposition checked against an independent two-Parameter clone with identical forward and scaled head, both emb and head contributions nonzero, sum matches tied gradient;
- all six real 250k vocabulary/architecture combinations produce deterministic causal logits, truncated-prefix/future perturbation checks, finite full backwards and actual parameter count matches config.

No training, speedup, perplexity, tokenizer novelty or 250M claim. Source ready for paired screening only.
