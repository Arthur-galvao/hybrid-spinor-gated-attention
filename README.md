# Hybrid Spinor S² + Gated Attention: Iso-Parameter Benchmark

> **Novo (benchmark consolidado ~250k, 14 modelos, 4 famílias):** veja [RESULTADOS_FINAIS.md](RESULTADOS_FINAIS.md) com avaliações calibradas em ~70% (MQAR e Labirintos 9×9), blocos NNT independentes, extensão de WikiText-2 até 8.192 passos, gráficos finais em `results_final/` e ressalvas da revisão técnica cega.

Controlled iso-parameter (~135k–142k ±1% params) evaluation comparing pure recurrent **Spinor S²**, a **Looped MoE Transformer**, and **3:1 Hybrid Spinor + Gated Attention** architectures (**Gated GQA** and **Gated TALA**) under a single standardized training recipe.

![Hybrid Spinor S² + Gated Attention Benchmark](hybrid_spinor_attention_benchmark_x_fhd.png)

## Key Findings

| Architecture | English LM BPC (↓) | English LM Acc (↑) | MQAR-8 Recall (↑) | Maze 9×9 ID Solve (↑) | Maze 9×9 OOD Solve (↑) | KV + State @ L=4096, R=4 (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **Looped Transformer** (GQA, per-loop KV) | 3.256 | 40.1% | 17.2% | 41.9% | 23.7% | 5,120.0 KB (1.0×) |
| **Spinor S² Pure** (0 KV) | 3.088 | 42.4% | 5.8% *(chance)* | 51.8% | 25.5% | **0.4 KB** *(O(1))* |
| **3:1 Spinor + Gated GQA** *(Last-Loop KV)* | **2.987** | **45.4%** | **24.8%** | 56.2% | **31.3%** | 640.3 KB *(8.0× smaller)* |
| **3:1 Spinor + Gated TALA** *(Shared Token Latent)* | 3.029 | 44.8% | **24.8%** | **56.8%** | 31.2% | **384.3 KB** *(13.3× smaller)* |

- **Fixes associative recall collapse & beats pure attention**: Adding a single 1-in-4 **G1 Sigmoid-Gated Attention** layer with **QK-Norm** and **Partial RoPE (25%)** takes Spinor S² from random-chance collapse (`5.8%`) to **`24.8%` on MQAR-8** (`+7.6 pp` over the pure Looped Transformer) while also winning on English LM (`-0.23` to `-0.27 BPC`) and 2D Maze 9×9 (`+14.9 pp` ID, `+7.6 pp` OOD).
- **13.3× smaller KV cache in looped inference**: **Gated TALA** shares a token-anchored base latent $b = W_{\text{base}} h^{(0)}$ across all layers and recursions plus a compact per-stage latent $s^{(r)}$, matching Gated GQA on MQAR-8 and Maze with **40% less KV cache** than Last-Loop GQA and **13.3× less** than standard looped attention.

## Standardized Training Recipe

All four models share identical seeds, splits, parameter budgets (±1%), and training recipe:
- **Optimizer**: **NorMuon** (5-step Newton-Schulz orthogonalization + neuron-wise RMS normalization on 2D hidden matrices, [arXiv:2510.05491](https://arxiv.org/abs/2510.05491)) + **AdamW** (embeddings, heads, 1D params).
- **LR Schedule**: **WSD** (10% linear warmup → 70% stable plateau → 20% cosine decay).
- **Looped Topology**: **Prelude → Recurrent Core (Input Injection) → Coda** ([arXiv:2610.23036](https://arxiv.org/abs/2610.23036)).
- **Attention Mechanisms**: **G1 Sigmoid Gate** (NeurIPS 2025 Best Paper, Qiu et al.) + **QK-Norm** + **Partial RoPE (25%)** + **TALA** ([arXiv:2611.39694](https://arxiv.org/abs/2611.39694)).

## Reproduce

```bash
pip install -r requirements.txt
python hybrid_attention_benchmark.py --task all
python plot_hybrid_x_fhd.py
```

*Note: This is a controlled ~140k-parameter proof-of-concept benchmark. Next validation steps are scaling to 15M–150M+ parameters on GPU, testing needle-in-a-haystack at $L \ge 4096$, and measuring fused GPU throughput.*
