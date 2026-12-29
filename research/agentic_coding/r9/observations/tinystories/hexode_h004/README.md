# HexODE-inspired separated A/B + Arthur's parallel H idea — actual matched comparison

Both250096 exact same seed912 initial state as previous ratio/core arms; nine native transform invocations per sample (three independently learned module weight sets reused; serial9 versus three frames×three and cosine-based consensus), identical downstream separated A/B local/global two-pass state map. Same frozen TinyStories614400 ASCII labels/draws/validation,1200 B8/T64. Comparison bundles parallel path/depth and fusion against serial, not an isolated fusion intervention; no matched mean third arm was authorized, no JEPA. Not official HexODE or calibrated confidence. Equal executed stage count does not imply equal wall, FLOPs, or memory.

|Model|BPC ↓|Byte correct/15360|Word exact/128|CPU train+validation s descriptive|
|---|---:|---:|---:|---:|
|Hex-H serial9|1.873171|9325|16|295.66|
|Hex-H parallel consensus|1.868505|9366|14|259.57|
|Core separate A/B (3 stages)|1.866359|9378|18|189.51|
|Core overwrite B→A (3 stages)|1.861449|9369|15|190.48|

Parallel bundle lower BPC0.249% and +41 bytes but −2 lexical words vs serial9; reference shared-host CPU wall12.2% lower descriptive only, no actual accelerator benchmarking or proof of equivalent compute. Both H variants BPC worse than simpler core3-stage overwrite, and neither improves all metrics vs separate A/B. No robust isolated consensus gain; no branch utility inference from cosine/energy. User-directed final pair, no additional fit/diagnostic, final or scale.
