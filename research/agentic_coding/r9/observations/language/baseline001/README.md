# Basic language sanity: Transformer vs original Hybrid Spinor/TALA, actual 250k

Both independently approved terminal fits, exact same seed901/train draws, 34235 valid next-token labels, 4800 target labels, 153600 processed positions, 1421 distinct train records, 600 draws/task. Word vocabulary260, 2016 train /368 DEV, same full-vocabulary LM objective, AdamW .003 cosine. This is elementary synthetic compositional language, not natural English corpus or coding ability.

| Model | Unrestricted first word | Forced choice | Full free exact/32 | Target CE |
|---|---:|---:|---:|---:|
| Transformer |286/368 (77.72%)|316/368 (85.87%)|25/32|.750|
| Hybrid Spinor/TALA |143/368 (38.86%)|224/368 (60.87%)|14/32|1.094|

Transformer first word by task: agreement40/80, attribute78/80, short79/80, delay89/128. Spinor:37/80,48/80,42/80,16/128. Withheld templates120/184 vs55/184; untrained delay4 6/32 vs4/32 (hard tier near chance/floor), Transformer short/attribute near ceiling. Training objective/language sample budget and recipe are identical here, different from prior upstream original WikiText and optimizer experiment; one seed does not isolate every architectural mechanism. Neither claim natural language proficiency nor general architecture verdict. Original geometry/learning role studied with attention preserved in subsequent corrected mini pair. No code/final/scale.

Plots: validation curves, same fixed DEV task/tier counts, familiar/withheld. Full free exact requires target word + punctuation + EOS on fixed32 records; forced choice is not free generation.
