# R7 visible context packing: T256 classical probe

One deterministic packing policy predeclared before any classifier fit. Goal: preserve useful prior assistant command and tool observation at each existing T256 visible byte cap, using only the matching visible T512 prefix. No target label, current call ID, external/future history or hidden command; no neural training, official final, real execution, or architecture claim.

## Provenance, reconstruction, and scope

Published source commit 045d4a5a1ac602574b060272fac8ce5244d130ea from hybrid-spinor-gated-attention. Cloud temporary storage reset before the first fit. Recovered exact R2 preparation/test and existing diagnostic source from that commit, then re-read the same pinned public HF **train** parquet revision 5b07a4343abee4680f5ff28cf10ef2d38eb11059, same fixed 11 rowgroups [0,1,2,3,4,5,6,18,29,34,42], 14,320,936 range bytes under the 18MB cap; official validation untouched. Conservative published allowlist and unchanged preparation regenerated all four JSONLs and corresponding NPY arrays byte-identically. No raw files staged.

| Reconstructed data | Exact SHA-256 |
|---|---|
| train_256.jsonl | afb39835d3b2780aadbac0a3299843ff007e3bdf5f731206faee08792842ebe3 |
| dev_256.jsonl | e265c01f1c583de7668ad4c145d7697f858e1697605c4bcf7e35571b7d4e9586 |
| train_512.jsonl | 0499ca2e9acb3f5569520b3b8d2c02fee3609d47cf85cbe3b15f2f44d0730d6f |
| dev_512.jsonl | 2d8f9409bb9c917afe2f6e635ab51b1398788f18fd46b12ce463584dcf3134d5 |
| train_256.npy | de4ce8353aac51b3cb3428094c18134ea1787bee1a7de6d3eff3c95fbf35cd67 |
| dev_256.npy | eb120f41be0c6e8bcf87584514931643f3f0587e6b0727475068f0af553633e7 |
| train_512.npy | 6ac389dc6a683113d7d1b98fad249e81ff8b8b38ad57d9e92d17b74a8d59c569 |
| dev_512.npy | 203d288c502a301cb85812b010713adbdd08072225d05329cbcc1e77575c8b7b |

Original local review marker SHA 6b6a1717aab26ef5c73b184385d853ddcd346a04f793e6444aa223a7012ca121 was lost in reset. Reviewer independently verified restored exact data and reissued scoped local trajectory marker SHA93204ecf86819f7e5c7414c86a214be1db48d7f00b55abbff729b64520e932b8. Restored packing source originally byte-identical SHA ea727c191cac9cf536d5ae2481a7521323799720272c666f5e30c06cf9f14d57; only approval SHA constant updated to new marker, yielding source SHA068b34c882fc185714e6a0e7e7e282a25d01e73e2da68a90e2b5ea81060a7960. Test SHA unchanged683eb4ef15caaf13d7d2cc9b82249dce170cdea307eabf5fac88a6e9308b7843, 5/5 tests pass. Renewed independent packing marker SHA01244c7464f59c74c22f75226a350901b3a5165e2714bba531b35108c8d3acf5; markers not staged. Pre/post actual four JSONL hashes, source/test, prep and diagnostic pins checked. Same scikit-learn 1.8.0 as original diagnostic. Both native controls reproduced exactly.

## Fixed cap and transform

Original approved R2 preparation SHA9518e3a88f98884ea132eaf6df1fb13f41a892f868b93ee3e265149115cc2ed1 and test SHA73c35c6761eea3fcf6c02d5c18c255825f212fd4e43eaa7f26cb443707ad1922 implement cmd_budget=min(40,T//4), max_prompt=T−2−len("R:bash:\n")−cmd_budget, **not current command length/class**. Regression test verifies different next command lengths/classes leave prefix unchanged.

Pure transform takes only visible T512 string and native T256 visible UTF8 byte length. Cap=min(206,native visible bytes); issue line min(48,max(16,cap//4)) incl U:/newline (head), remaining after terminal A:2 split floor-half latest recognized prior assistant command (head) and remainder latest tool observation (tail). Selected roles kept chronological; visible role IDs aliased locally (same ID preserved). UTF8-safe cut, role syntax protected, no fabricated roles, no redistribution when absent, no malformed-prefix acceptance. This is the only policy evaluated; no dev-selected alternatives.

## Matched classical results

Exactly aligned 3348 train /837 dev records by unique trajectory_id+call_id intersection; one additional T512 train row excluded, no label/repo mismatch, IDs discarded before feature extraction. Char3–5 + word1–2 TF-IDF balanced C1 lbfgs, fixed reviewed settings, vocabulary/IDF/fit train-only. Diagnostic source hashes65e6cc7bfd401c8a18d4f170ef66500c7f1bc1d6c48eee3f8d6ef685b2988c72 and080ae6ae259686ba733d23589df1feca25e12578b55e93ca70396464ec72dc46. Scrub only observed role IDs/static visible repo/task strings, not current target ID.

| Same 837 DEV calls | Macro recall | Raw accuracy | Macro F1 | Mean visible bytes | Prior A recognized |
|---|---:|---:|---:|---:|---:|
| Native T256 |30.52%|34.65%|.2748|185.03|22/837 (2.63%)|
| Native T512 |45.72%|42.53%|.4139|430.62|395/837 (47.19%)|
| Packed T256 |**49.63%**|**45.28%**|**.4839**|**145.63**|395/837 (47.19%)|

Packed vs native256: +19.10 macro pp, +10.63 raw pp, mean −39.40 visible bytes/dev (−29.36 train); packed vs T512 +3.91 macro pp/2.75 raw pp. All packed rows ≤ original native cap, no cross-split exact raw or scrubbed prompt overlap. Prior observations 773/837, selected A+O matching ID 395/837. Per-class exact recalls packed: R213/457, W82/161, T16/56, S32/34, O36/129. Packed raw/scrub visible prefix groups547,90 conflicts/227 records; empirical same-prefix majority ceiling88.77%. Full detail/confusions/counts in aggregate.

Raw accuracy remains below majority54.60%; macro is the target balanced metric. More relevant history appears helpful, but representation/shorter issue and altered vocabulary change jointly; 3 dev repos/34 correlated trajectories, heuristic action labels, no generalization or neural quality claim. Retain same budget and exact matched sample IDs in separate neural trial only if reviewed; report actual visible and padded/processed counts, no silent truncation or final access.

## Reproduce

Use existing approved diagnostic source at ../diagnostic and original reconstructed train/dev at ../../r2/data; local reviewer approval required (do not distribute markers).
    R2_DATA=../../r2/data DIAG_DATA=../diagnostic python -m unittest -v test_pack_visible_context.py
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python pack_visible_context.py --data ../../r2/data --diagnostic-dir ../diagnostic --approval LOCAL_MARKER.json --out packing_aggregate.json
    python plot_packing.py --aggregate packing_aggregate.json --out packing_comparison.png

Only source/test/protocol/aggregate/chart staged. No raw trajectories, token arrays, approval files or weights.
