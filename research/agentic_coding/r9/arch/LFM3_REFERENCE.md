# LFM3 primitive verification (independent tiny reference)

## Provenance

Observed official `LiquidAI/LFM3-1.7B` HEAD at revision
`f72dfe953f534820b0cbbbff63b003fd2d43ced5` via HF model API.
Read only these three text files, no weights, no remote module import/execution.

- [Config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/config.json): SHA256 8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d
- [Model source](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py): SHA256 e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab
- [Config source](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/configuration_lfm3.py): SHA256 176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5
- [Liquid architecture description](https://www.liquid.ai/blog/lfm3)
- Prior working inspiration: Arthur's [Community Memo pinned commit](https://github.com/Arthur-galvao/community-memo/tree/9225bd7d8e1158157f05592549c9398cd3837f56); not an official LFM design source.

The official checkpoint is 1.73B, D2048, I7680, vocab128000 **tied**
embeddings, 24 decoder layers: conv, conv, full, conv, sliding, conv,
full, conv, sliding, conv, full, conv, sliding, conv, full, conv,
sliding, conv, full, conv, sliding, conv, full, conv.
13 conv / 6 full GQA / 5 sliding GQA; K7; H16, KV4, head128;
sliding window 256, global context limit 262144, norm eps 1e-5, no conv bias.
A block is a decoder layer with one mixer, not an entire tri-hybrid cycle.

## Independently implemented equations

For an input sequence x, each layer computes
r=x+RMS_post(Mixer(RMS_pre(x))), then
y=r+RMS_post2(W2[SiLU(W1 RMS_pre2(r)) ⊙ W3 RMS_pre2(r)]).
Four separately trained RMS scales. Bias-free weights.

Conv mixer: B,C,u = split(W_in x); z_t = B_t ⊙ u_t;
m_t=Σ_{j=0}^{K-1} w_j ⊙ z_{t-K+1+j};
out_t=W_out(C_t ⊙ m_t). Missing and cross-boundary positions zero.
No sigmoid or activation on the B,C bilinear gates. Parameter count
4D²+KD+3DI+4D for a complete conv decoder layer; leading forward linear MACs/token
4D²+KD+3DI (excludes pointwise operations/norm).

Attention: Q,K projected and RMS-normalized per head; V linear.
Q,K RoPE; global theta 1e6 with the fastest half of frequencies rotated
and remaining half zero, **using full-head denominator**, pairs span head
halves; local theta 1e4, all frequencies. GQA groups share K/V;
A=softmax(QK^T/sqrt(head_dim)+causal mask)V. local also masks lag>=window.
out=W_o(flatten(A⊙sigmoid(W_gate x))) per-head gate.
Layer parameter count 2D²+2D² KV/H + D H + 2D/H + 3DI+4D.
Dominant projection/FFN MACs/token 2D²+2D² KV/H + DH +3DI;
attention adds approximately 2D per permitted query/key pair.
Tiny implementation uses PyTorch SDPA and dense explicit mask;
sparse logical pair count is **not measured actual FLOPs**.

## Scope and tests
Source `lfm3_reference.py` independently authored in PyTorch; not remote
HF model source, not checkpoint reproduction. No weights or training.
Public API `LFM3Block(d_model,hidden_dim,kind='conv',num_heads=4,num_kv_heads=1,window=256,kernel_size=7)`
returns same-shaped hidden sequence. Supports optional contiguous
segment reset (reused IDs still reset), conv explicit K−1 history and
chunk parity; attention no KV-cache. Reduced D/I/head counts, no embedding
or model head here; experiment shell uses common untied byte head,
thus not checkpoint equivalent. FP32 tiny CPU reference, no fused
wide conv/Triton, generation/cache API, HF mask semantics or numerical
identity verification; no padded-left training assumption.
Test file `test_lfm3_reference.py` 6/6 tests passed: exact params, future
and prefix invariance, segmented reset including gradient isolation,
finite nonzero parameter gradients, conv chunk parity, actual global
zero-tail layout, sliding bound, official schedule counts.
No actual fits and reviewer gate required.
