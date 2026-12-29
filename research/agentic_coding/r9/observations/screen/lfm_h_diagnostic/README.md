# LFM-H aggregate latent diagnostics — actual four completed checkpoints

Independent exact diagnostic gate; fixed 32 prompt-only DEV inputs per task, same across arms, explicit valid masks, 4751 real and1878 workflow positions. No target labels/completions, generation, raw records, per-token latents, or final. Initial and trained observations are aggregate descriptive only; not used for tuning or scoring.

| Consensus trained | Real | Workflow |
|---|---:|---:|
| Residual pair cosine |.3313|.3665|
| Shared-base endpoint cosine |.8741|.9091|
| Normalized residual spread |.4452|.4201|
| Effective branch count (max3) |2.8698|2.8496|
| Mean max weight |.4108|.4164|
| Normalized deviation from uniform fusion |.0894|.0939|
| Zero-energy positions |0|0|

Distinct residual paths indeed exist; shared input endpoint cosine would exaggerate agreement. Consensus weights are moderately nonuniform but effective lane count nearly3 and intervention magnitude modest (<.10 residual-energy-normalized). Uniform control has exact zero leverage and effective3.0. Actual restricted action confusion identical to serial9 and mean; workflow exact0 across controls. This is real latent diversity without established performance benefit; no claim of confidence, reasoning correctness, or true parallel hardware speed. Conditional NNT transfer implementation architecture-only, not trained here.
