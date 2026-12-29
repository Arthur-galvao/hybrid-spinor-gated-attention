# Corrected mini LFM tri-hybrid with/without Spinor — actual elementary word language

Both attention mixers retained (Conv→SWA→Conv→GQA); Spinor representation residual inserted after SWA. Tiny independently initialized reference, not official full LFM3 or pretrained weights. Exact matched 300 seed901 updates, 34235 valid next-token labels,4800 target,153600 processed positions, same train draws/digest, same full LM objective. Near-equal parameters249856 vs249936; tied embeddings both and adjusted width, not exact same entire parameter tensor bundle.

|Model|Unrestricted first word|Forced choice|Free full exact/32|Target CE|
|---|---:|---:|---:|---:|
|Transformer|286/368|316/368|25|.750|
|Original Hybrid Spinor/TALA|143/368|224/368|14|1.094|
|Mini LFM tri-hybrid|80/368|131/368|12|1.566|
|Mini LFM + Spinor|58/368|141/368|5|1.436|

Adding Spinor does not consistently improve this tiny-budget task: lower first-word and free exact, higher forced choice and lower target CE. Both mini variants much weaker than Transformer; shared synthetic grammar limited, one seed, short token budget, no verdict about official architecture or full corpus. Delay4 4/32 each (near floor), withheld template first27/184 vs18/184. Fixed heldout data, no tuning, no code/scale/final.
