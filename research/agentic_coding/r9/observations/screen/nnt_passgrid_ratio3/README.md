# Corrected NNT passgrid ratio3 — actual four matched fit terminals

User-confirmed topology: one 2×4 NNT vs two interconnected full 2×2 NNT grids; eight independent H cells, two passes, identical 249992 parameter tensors/initialization, inputs injected each pass and top mean readout. Same 48 native Spinor stages +16 LFM blocks per sample. Separate fixed real action and public-code+synthetic workflow tasks.

|Topology |Real macro %|Real raw %|Minority/380|Real CE|Code NLL|Workflow action %|Workflow CE|Greedy exact/24|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|single2×4|26.532|21.027|101|1.55352|2.09772|56.875|.58872|0|
|multi2×2|26.356|18.638|81|1.57000|2.09076|53.750|.59417|0|
|Transformer|41.338|44.683|112|1.20444|2.32495|74.500|.41857|3|

No uniform advantage of several NNT grids; single modestly higher action and lower completion CE, multi modestly lower code NLL, both exact floor and weak real task. One seed; ratio6/9 remain separate paired trials. No final rank, semantic coding claim, GPU or physical speed claim. Actual four terminal fits passed source/data and independent gates; aggregate only, no raw or ordered training traces.
