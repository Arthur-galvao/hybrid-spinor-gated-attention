# R21 synthetic timing and resource forecast
CPU2 sequential, deterministic one thread, 24 random-byte B8 T64 synthetic updates per arm, seed913 and independent synthetic batch generator1300. A/B R3 fixed, C/D cyclic 2/3/4 (eight each); no corpus read. Refresh step1 warmup excluded; five refresh and eighteen non-refresh measurements. Complete per-step timings in dry/{A,B,C,D}.json.
| Arm | Refresh median s | Non-refresh median s | 1200-step proxy s | Peak RSS MiB |
|---|---:|---:|---:|---:|
| A | .741656 | .138511 | 347.16 | 386.18 |
| B | .687575 | .172301 | 361.34 | 402.38 |
| C | .673560 | .177349 | 361.68 | 412.60 |
| D | .679553 | .177328 | 363.46 | 411.82 |
Proxy 25% refresh-weighted medians; aggregate 5734.6 CPU-process s (~95.6min), ideal four lanes four waves ~24.3min, two lanes eight chunks ~48.3min, exclusive CPU timing only (reviewer may run CPU3 during measurement); excludes validation, checkpoint I/O, contention, audit and updates. Not guaranteed real wall time. Four lanes measured summed RSS ~1.58GiB as rough independent-process proxy; allow extra system headroom and explicit root resource gate. Checkpoints contain params ~4MB, persistent optimizer state ~24.02MB A/~22.37MB S plus trace/config/unique draws and serialization overhead; ~30MB each or ~480MB for 16 retained plus temporary replacements and raw reports. No GPU or throughput claims. No corpus fit performed.

## Bounded concurrent preflight
Four simultaneous synthetic 24-step processes pinned CPU2/3/4/5; all exit0, wall 13.843s, sampled minimum available memory 5,285,152 KiB (~5.04GiB), minimum /tmp available 2,465,157,120 B (~2.30GiB). Every 0.2s sample in dry/concurrent/resources.json; per-arm timing and hook counts in concurrent/{A,B,C,D}.json. Concurrent proxy 1200-step A443.04/B430.77/C440.99/D460.61s, peak per process383.89/402.20/412.98/411.42 MiB. Four waves worst-process proxy30.71min plus heldout eval/checkpoints/audits, likely faster than two sequential chunks ideal48.3min despite ~27% cost contention. Exact resource guard revised prestart ≥5GiB, individual four-lane launches ≥3GiB available and tmp≥1GiB, two-lane fallback prestart4GiB/per-launch2GiB; no actual fit and no optimizer/algorithm/data changes.
