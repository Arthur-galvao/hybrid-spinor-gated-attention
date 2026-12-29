# LFM-H three rotated latent paths: actual matched consensus vs mean

Four independently reviewed complete ~250k fits. Both250040 parameters, exact serial9 initial tensor state and objective/draws; shared weights between paths, fixed orthogonal frame rotation, inverse residuals, three stages per path and one LFM conv. Agreement vs uniform only changes fusion, not capacity/paths. Not independent parameter experts, self-consistency decoding or epistemic confidence.

|Model|Real macro %|Real raw %|Minority/380|Real CE|Public code NLL|Workflow action %|Workflow CE|Greedy exact/24|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Consensus|22.972|24.134|127|1.58411|2.01435|42.125|.640887|0|
|Uniform mean|22.972|24.134|127|1.58463|2.01670|43.375|.640905|0|
|Serial 9:1|22.972|24.134|127|1.58492|2.01221|41.000|.640363|0|
|Transformer|41.338|44.683|112|1.20444|2.32495|74.500|.41857|3|

No meaningful consensus-specific performance gain: identical restricted-action confusion across all three LFM architectures, tiny code/CE differences, workflow exact floor, mean higher action than consensus. All code NLL better than canonical Transformer but real and workflow much worse. Branch latent diagnostic and genuine code-span secondary pending separately; no validation-driven change, no unseen/final/scale. Shared CPU times descriptive, no GPU or acceleration evidence. No raw prompts/outputs, weights, checkpoints, approval files, ordered traces.
