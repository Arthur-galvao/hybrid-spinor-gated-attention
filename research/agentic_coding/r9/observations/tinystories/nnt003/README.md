# Corrected NNT topology on TinyStories natural simple corpus — actual matched pair

User-requested comparison of one monolithic2×4 vs two interconnected2×2 NNT grids, eight independent H each with native local/global attention and 3 distinct Spinor transforms, P2. Both250056 exact same initialization seed912 and data/task/digest as prior pure arms,1200 updates B8/T64,614400 ASCII labels,9565 unique windows, fixed240 validation windows/15360 targets and128 lexical continuations. Same per-cell D32 FFN25, tied global vocabulary; narrower cells than pure backbones. Equal parameter/data budget does not imply equal executed compute.

|Topology/model|BPC ↓|Byte correct/15360|Lexical exact word/128|CPU train+eval s descriptive|
|---|---:|---:|---:|---:|
|NNT single2×4|2.135646|8685|16|1382.55|
|NNT multi2×2|2.137078|8713|15|1399.11|
|Pure corrected3:1|1.882345|9260|17|174.35|
|Transformer|1.967450|8997|12|148.99|

Both learn natural byte prediction from BPC~8.03 to~2.136, and word counts above train-frequency6/128. Within exact-matched topology pair, single BPC lower just0.067%, multi+28 byte correct and single+1 lexical exact. No meaningful consistent topology advantage at this capacity/budget (one seed; not statistical significance). Both worse BPC than pure corrected3:1 and Transformer even after full1200 updates; per-cell width/FFN and layered execution differ, so not universal NNT failure or isolated topology vs pure claim. Depth6/9 not pursued due limited gain evidence, no third topology/parallel NNT. Shared CPU time descriptive, no GPU/VRAM/speed claim. No raw or model checkpoint weights, no final/coding/scale.
