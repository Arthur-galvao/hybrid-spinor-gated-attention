# TinyStories ASCII basic corpus — four actual 250k anchors

Public pinned official `roneneldan/TinyStories@f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, CDLA-Sharing-1.0, ASCII-only first sampled train/validation stories (2211/240 retained). Fixed240 one-window-per-story validation (15360 bytes) and fixed128 word-boundary prompts. Same independent 1200 seed912 updates B8/T64 from scratch,614400 actual ASCII next-byte labels,9565 unique windows, identical training selection/tensor digest28721486…e823, full V260 denominator. No pretraining or raw stories/predictions exported.

|Model|BPC ↓|Byte argmax /15360|Exact lexical word /128|CPU train/eval seconds (descriptive)|
|---|---:|---:|---:|---:|
|Transformer|1.967450|8997|12|148.99|
|Hybrid Spinor/TALA|1.954253|9008|15|221.75|
|Mini LFM tri-hybrid|1.894456|9256|15|89.84|
|Mini LFM + Spinor|1.889508|9247|13|102.04|

All learn basic character language. Original Hybrid Spinor BPC0.67% below Transformer at this budget; more expensive reference CPU. Mini families lower BPC versus canonical, but inserting Spinor into mini tri offers only0.26% BPC difference and slightly worse byte/word accuracy; cannot attribute general learning benefit from one run. No paired per-window uncertainty or multiple seeds; word exact low and not unique semantic target, train most-frequent-word baseline6/128, no natural conversation or coding capability claim. Data dedup sample only, ASCII filtering and tiny initial corpus subset limit generalization. Shared host CPU times descriptive; no GPU/iso-FLOP claims. Separate from word grammar; no final/scale. Corrected ratios/parallel follow same exact task if approved.
