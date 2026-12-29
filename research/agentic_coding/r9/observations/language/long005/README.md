# Fresh 1200-update basic word-language anchors — actual one-seed follow-up

Four independently approved actual from-scratch fits. Same architecture-specific seed901 initial weights as first 300-update screen, same first300 record draws and tensor digest, extended train-only balanced sampler and LR schedule stretched over1200, not resumed short experiment or isolated step-only ablation. Exact 136575 valid next-token labels incl EOS,19200 target labels,614400 padded processed positions,2400 draws/task,1999 unique records, same basic 2016 train/368 DEV.

|Model|First word /368|Forced /368|Free full exact /32|Target CE|Heldout template first /184|Unseen delay4 /32|
|---|---:|---:|---:|---:|---:|---:|
|Transformer|322|343|22|.6268|140|26|
|Hybrid Spinor/TALA|306|326|23|.6828|133|10|
|Mini LFM tri-hybrid|140|200|15|1.0888|52|5|
|Mini LFM + Spinor|220|267|17|1.2411|85|0|

Original Spinor closes much of the short-budget gap (300 first143 versus Transformer286; 1200 first306 vs322), both short/attribute at ceiling80/80, still weaker unseen delay4 and CE. Mini insertion reverses earlier first-word/forced/free disadvantage at longer budget (+80 first, +67 forced, +2 free vs mini control) but target CE worse and delay4 floor (0 vs5/32). This indicates architecture-specific optimization/learning trajectories at this recipe; not general superiority, isolated step effect, reliable mechanism, or successful memory substitute. Single seed and narrow synthetic grammar; no tuning, no code/final/scale. Natural simple corpus TinyStories remains separate next-byte BPC/word continuation evaluation.
