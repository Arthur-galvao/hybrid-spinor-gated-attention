# Corrected ratio/parallel family — TinyStories ASCII actual basic corpus, same fixed task

Five independently approved 250096-param actuals, identical seed912 initial tensors, same training and validation digest as four anchors,1200 updates B8/T64,614400 actual ASCII next-byte labels,9565 unique windows, private 240 fixed validation windows (15360 targets) and fixed128 lexical continuations. Attention preserved in all, three independent Spinor transforms; serial 3/6/9 executed stages or three transformed paths and uniform/agreement fusion. Not same actual compute across depths, no pretrained weights or full official LFM.

|Model|BPC ↓|Byte correct /15360|Exact word /128|CPU train+validation s (descriptive)|
|---|---:|---:|---:|---:|
|Transformer|1.967450|8997|12|148.99|
|Hybrid Spinor/TALA|1.954253|9008|15|221.75|
|Mini LFM tri-hybrid|1.894456|9256|15|89.84|
|Mini LFM+Spinor|1.889508|9247|13|102.04|
|3:1|1.882345|9260|17|174.35|
|6:1|1.893605|9233|14|220.48|
|9:1 serial|1.893243|9259|17|268.93|
|Parallel mean|1.901967|9219|19|221.39|
|Parallel consensus|1.893992|9253|13|240.13|

3:1 best observed BPC, best byte count by margin1–4 near other minis, word count17 tied serial9; lower CPU time than deeper6/9 but slower than simple mini control. Relative to mini tri, BPC lower0.64% and +2 word count, nearly2× shared reference CPU time. Relative to Transformer, BPC lower4.33%, but attention, architecture, embedding tying differ; cannot attribute the full difference to Spinor. Parallel mean best word count19, consensus lower BPC by0.42% but word13, no consistent consensus benefit. Both are small one-seed differences; no robust claim, no paired per-window uncertainty. Word exact is lexical single selected continuation with alternative valid words, not semantic language quality. Report train-frequency baseline6/128 words and19.32% byte.

Original Hybrid and mini insertion results are compatible with learning-role hypothesis in longer synthetic grammar but no definitive isolated natural-language gain. NNT natural comparison is not included in this batch; separate targeted follow-up authorized. No scale or final code. Same public ASCII-filtered pinned sample, no raw or generated text, checkpoint, model weights or local markers. Shared host CPU timings are descriptive, never iso-FLOP or GPU measurements.
