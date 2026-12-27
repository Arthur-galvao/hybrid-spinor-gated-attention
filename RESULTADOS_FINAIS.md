# Benchmark Consolidado ~250k Parâmetros (14 Modelos, 4 Famílias)

Comparação controlada em baixa parametrização (**249.361–250.881 parâmetros**) avaliando **14 arquiteturas** em **3 tarefas**:

1. **MQAR (Memória Associativa)** — Wiki/chaves únicas sem atalho de frequência, calibrada em **~70%** (`16 pares / 9 gaps`, n=4.096 inéditos).
2. **Labirintos 9×9 inéditos** — mapas únicos sem repetição entre treino/validação/teste, calibrados em **~70%** (`distância = 16`, n=1.536) + stress extremo (`distância = 20`, n=1.536).
3. **Linguagem em Inglês (WikiText-2 char)** — extensão até **8.192 passos** (`batch=32`, 3 seeds: `101, 102, 103`).

---

## Famílias e Arquiteturas

| Família | Modelos | Descrição |
|---|---|---|
| **Transformer Loop** | `loop`, `loop_gated` | Baseline estilo Dory 2.0 / Inkling 2 mini com pesos compartilhados (`loop_gated` adiciona QK-Norm + G1 Sigmoid Gate). |
| **MarsMV4-style (v2)** | `base`, `linear4`, `mars4`, `mars9`, `isolated4`, `isolated9`, `macro9` | Híbridos 3:1 Spinor + TALA com 4 ou 9 células (isoladas, comunicação fixa, troca dinâmica estilo Mars ou macro-grupos). |
| **Melhorias (v3)** | `base_v2`, `spin_gated4`, `macro9_v2` | Escala por camada / gates dinâmicos nos spinors e nos macro-grupos. |
| **Blocos NNT separados** | `nnt_stack`, `nnt_grid4` | **4 blocos `NNTBlock` totalmente independentes** (sem compartilhamento de pesos; 74,6% e 78,3% dos ~250k params nos blocos). |

---

## Gráficos Finais

![MQAR calibrado em ~70%](results_final/final_mqar_calibrated.png)

![Labirintos 9×9 calibrados em ~70% e stress extremo](results_final/final_maze_calibrated.png)

![WikiText-2 char estendido até 8.192 passos](results_final/final_lm_limit.png)

![Fronteira Qualidade × Velocidade](results_final/final_tradeoff.png)

---

## Resultados Principais (média de 3 seeds)

### 1. MQAR Calibrado (`16 pares / 9 gaps`, n=4.096)
- **Melhor:** `spin_gated4` — **71,01%** (`no_gap=84,36%`, `gap=60,49%`)
- Seguido por: `macro9_v2` (67,20%), `mars4` (64,19%), `base` (64,12%), `macro9` (61,88%), `base_v2` (61,77%)
- Blocos NNT: `nnt_stack` (57,69%), `nnt_grid4` (54,06%)
- Transformers em loop: `loop` (52,04%), `loop_gated` (38,78%)

### 2. Labirintos 9×9 Calibrados (`len=16`) e Stress (`len=20`)
- **`len=16` (n=1.536):** `base_v2` (**67,93%**), `macro9` (67,34%), `spin_gated4` (66,82%), `macro9_v2` (66,62%), `isolated4` (66,45%), `mars4` (65,95%), `nnt_stack` (50,41%), `nnt_grid4` (43,38%), `loop_gated` (31,53%), `loop` (31,45%).
- **`len=20` (n=1.536):** `macro9` (**41,99%**), `macro9_v2` (41,73%), `spin_gated4` (41,56%), `linear4` (40,82%), **`nnt_stack` (40,49%, 5º lugar)**, `loop_gated` (27,1%), `loop` (25,7%).

### 3. Linguagem WikiText-2 char (`results_limit/`, até 8.192 passos)

| Modelo | BPC teste (média ± DP) | Acerto | Melhor passo |
|---|---:|---:|---|
| `loop_gated` | **2,1248 ± 0,0012** | **57,14%** | `[8192, 8192, 8192]` |
| `base` | 2,1317 ± 0,0033 | 57,02% | `[8192, 8192, 8192]` |
| `spin_gated4` | 2,1346 ± 0,0072 | 56,98% | `[8192, 8192, 8192]` |
| `base_v2` | 2,1349 ± 0,0027 | 56,94% | `[8192, 8192, 8192]` |
| `loop` | 2,1351 ± 0,0015 | 56,91% | `[8192, 8192, 8192]` |
| `mars4` | 2,1390 ± 0,0036 | 56,84% | `[8192, 8192, 8192]` |
| `nnt_stack` | 2,1392 ± 0,0036 | 56,86% | `[8192, 7680, 8192]` |
| `macro9` | 2,1397 ± 0,0005 | 56,84% | `[8192, 8192, 8192]` |
| `macro9_v2` | 2,1402 ± 0,0045 | 56,83% | `[8192, 8192, 8192]` |
| `mars9` | 2,1413 ± 0,0066 | 56,87% | `[8192, 8192, 8192]` |
| `nnt_grid4` | 2,2051 ± 0,0052 | 55,72% | `[8192, 8192, 8192]` |

O `nnt_stack` foi o modelo **mais rápido** do conjunto (49,0s para as 3 seeds no LM estendido).

---

## Ressalvas da Revisão Técnica Cega (`PASS WITH CAVEATS`)

- **Precisão no throughput:** os 4 modelos do lote `v3` (`base_v2`, `spin_gated4`, `macro9_v2`, `loop_gated`) foram treinados antes da ativação de TF32 em `bench_v3.py`, enquanto `v2` e blocos NNT rodaram com TF32.
- **LM ainda em queda no passo 8.192:** todos os 11 modelos estendidos ainda melhoravam (`Δ val` de `-0,0074` a `-0,0100` BPC na seed 101; 32/33 runs tiveram `best_step=8192`). `linear4`, `isolated4` e `isolated9` não entraram na extensão.
- **Variância (`n=3` seeds):** no Maze `len=16`, o top 8 está dentro de `3,3%`, sem separação estatística forte entre líderes próximos.
- **Iso-parâmetro, não iso-FLOP:** `nnt_stack`/`nnt_grid4` executam 1 passada (~0,040–0,044 GFLOPs no LM) vs 2–4 loops nos modelos `v2`/`v3` (~0,070–0,087 GFLOPs).
- **Parâmetros não utilizados:** `self.spin_scales` (3 params) em `nns_v3.py` não é usado quando `cells_v3 is not None` (`spin_gated4`, `macro9_v2`).
- **Independência NNT verificada:** `nns_blocks.py` cria 4 blocos `NNTBlock` distintos sem compartilhamento de ponteiros (`unique_ptrs=52`, `w_gate` max diff `0,221`).

---

## Como Reproduzir

```powershell
# Testes unitários
.\.gpu\Scripts\python.exe -m unittest -v test_nns test_v2

# Avaliação calibrada (~70%)
.\.gpu\Scripts\python.exe -u eval_calibrated.py

# Extensão de linguagem até 8.192 passos
.\.gpu\Scripts\python.exe -u extend_v3.py --models loop loop_gated base base_v2 mars4 spin_gated4 mars9 macro9 macro9_v2 nnt_stack nnt_grid4 --max-steps 8192 --delta 0.005

# Gerar gráficos finais
.\.gpu\Scripts\python.exe -u plot_final.py
```

Os arquivos de pesos `.pt` foram ignorados no Git (`.gitignore`) para manter o repositório leve; todos os scripts, JSONs de métricas, CSVs, HTMLs e PNGs estão versionados.
