# Corrected attention-preserving Spinor ratios and parallel fusion — actual basic language sanity

Five independently approved actual 250096-parameter arms, identical initial tensors and common basic-language protocol (300 updates seed901, 34235 actual next labels,4800 target,153600 processed positions, same train examples/order/digest). Preserve four-layer LFM-inspired Conv→SWA→Conv→GQA; Spinor residual representation composition after SWA; three independent transform tensors reused across serial cycles or three rotated latent frames. Not full official LFM3 or independent model plurality. Serial ratio counts executed stages, not equal FLOPs.

| Model | First word correct /368 | Forced choice /368 | Free exact /32 | Target CE (no EOS) |
|---|---:|---:|---:|---:|
|Transformer|286|316|25|.750|
|Hybrid Spinor/TALA|143|224|14|1.094|
|Mini tri-hybrid|80|131|12|1.566|
|Mini + single Spinor|58|141|5|1.436|
|3:1|61|120|9|1.604|
|6:1|70|145|10|1.557|
|9:1 serial|60|136|7|1.474|
|Parallel mean|64|137|8|1.508|
|Parallel consensus|78|148|11|1.559|

Consensus improves counts over matched mean but target CE worsens; not uniformly better, still below mini control's free and first-word counts. Serial depth does not monotonically improve exact or retrieval. All corrected five unseen delay4 exactly4/32 first-word (near chance/floor). Transformer easy short/attribute near ceiling (79/80,78/80); harder heldout templates and delay4 remain informative but tiny sample. Narrow synthetic, one seed and very short word-label budget; no general architecture verdict, no claim of real reasoning or code ability. Actual NNT corrected topology is separate planned comparison; no tuning/final/scale.

Charts show all nine actual matched language models with separate unrestricted vs forced and full free output; pooled uniform-choice chance30.4348%, train frequency unrestricted12.5%, choice-restricted train frequency29.89%; no composite average. Per-task validation curves include all models. Time shared CPU descriptive, not GPU or iso-compute.
