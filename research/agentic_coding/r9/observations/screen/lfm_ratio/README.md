# LFM3-inspired convolution × shared Spinor ratio — actual 250k screen

All eight independently gated fits completed (four models × separate real restricted action and code+synthetic workflow tasks). Three ratios share exact initial weights and 250040 parameters; only number of executed native Spinor stages changes (3,6,9), followed by one LFM3-inspired conv decoder. LFM conv-only control250016. Not full official LFM3, no weights/pretraining reused. Different actual depth/compute despite equal parameter and token budgets.

| Model | Real macro % | Real raw % | Minority correct/380 | Real CE | Public code NLL | Workflow action % | Workflow completion CE | Greedy exact/24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LFM conv only |23.239|12.903|34|1.58326|2.01238|38.625|.64387|0|
| Spinor:LFM 3:1 |22.972|24.134|127|1.58915|2.00740|43.125|.64095|0|
| Spinor:LFM 6:1 |22.972|24.134|127|1.57948|2.00363|43.625|.64307|0|
| Spinor:LFM 9:1 |22.972|24.134|127|1.58492|2.01221|41.000|.64036|0|
| Transformer |41.338|44.683|112|1.20444|2.32495|74.500|.41857|3|

All three shared ratios finish with identical action confusion margins; restricted real macro near random 20%, workflow exact floor. Improved byte NLL relative Transformer, but substantially worse action/workflow quality. Increasing shared depth doesn't improve these diagnostic endpoints consistently; no mechanism promotion. Code-span secondary and unseen frozen evaluation remain separate; NNT topology expanded next by user. Shared host times descriptive, no GPU, no real-code repair/production claim. No raw examples, checkpoints, model weights, approval markers, ordered traces or final scores.
