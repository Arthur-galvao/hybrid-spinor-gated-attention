# R20 — profundidade variável e âncora no MP-2S

Comparação pareada pré-registrada: 8 treinos novos C/D e 4 controles B históricos, com quatro seeds (913–916). Todas as arquiteturas esféricas têm 251.008 parâmetros, 1.200 atualizações, 614.400 alvos e 3.600 ciclos. C/D usam 400 passos em cada R2/3/4; D adiciona somente âncora latente pós-prelúdio λ=0,1. Dados de prosa Gutenberg, DEV fixo de 15.360 bytes-alvo, sem avaliação final independente. MP-2S reduzido (§8.1/8.2), não reprodução integral do paper. Nenhum treino novo de B, nenhuma variante adicional.

Fonte: [commit 62859566](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/commit/62859566d15a45a9ed05e8d70f58acdc34cd9cdb); [relatórios finais f043bc02](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/commit/f043bc02eb3aca8d4070aa0b8bf5c29a72577e71); [protocolo](../../PROTOCOL.md).

## Resultados primários

BPC = bits por caractere/byte-alvo; menor é melhor. Média ± DP amostral, mediana e n de seeds finitas. Valores negativos em comparações pareadas favorecem o candidato.

| Modelo | BPC R3 | Deriva R6−R3 | Deriva R4−R3 | Deriva R12−R3 | R4 ≥1 ou não finito | R6 ≥1 ou não finito |
|---|---:|---:|---:|---:|---:|---:|
| B: R3 fixo | 3.181 ± 0.008; med 3.178 (n=4) | 1.336 ± 0.223; med 1.339 (n=4) | 0.528 ± 0.126; med 0.523 (n=4) | 3.110 ± 3.232; med 1.553 (n=4) | 0/4 | 4/4 |
| C: R2/3/4 | 3.210 ± 0.009; med 3.210 (n=4) | 0.035 ± 0.004; med 0.035 (n=4) | 0.007 ± 0.001; med 0.007 (n=4) | 0.205 ± 0.020; med 0.205 (n=4) | 0/4 | 0/4 |
| D: R2/3/4 + âncora | 3.194 ± 0.005; med 3.193 (n=4) | 0.032 ± 0.004; med 0.031 (n=4) | 0.008 ± 0.001; med 0.008 (n=4) | 0.113 ± 0.017; med 0.107 (n=4) | 0/4 | 0/4 |

![Curvas R1–R12](01_curvas_profundidade.png)

![Deriva e guarda R3](02_deriva_e_qualidade.png)

### Critérios do protocolo v2

Estabilização versus B: ≥3/4 seeds conjuntamente finitas R3/R4/R6; ≥3/4 pares com deriva menor; mediana de deriva ≤0,1 BPC; penalidade mediana R3 ≤0,1 BPC. Redução isolada **relevante na escala prática pré-registrada, não significância estatística**: ≥3/4 pares favoráveis finitos, redução mediana ≥0,01 BPC, mesma guarda finita e penalidade R3. Aplicada C−B (profundidade) e D−C (âncora). D−B é comparação conjunta, não isolamento.

| Contraste | ΔS médio ± DP; mediana | ΔR3 médio ± DP; mediana | Pares finitos | Pares favoráveis | Estabilização vs B | Redução isolada |
|---|---:|---:|---:|---:|---:|---:|
| C−B | -1.301 ± 0.220; med -1.304 (n=4) | 0.029 ± 0.005; med 0.028 (n=4) | 4/4 | 4/4 | sim | sim |
| D−B | -1.304 ± 0.222; med -1.305 (n=4) | 0.013 ± 0.005; med 0.011 (n=4) | 4/4 | 4/4 | sim | — |
| D−C | -0.002 ± 0.003; med -0.001 (n=4) | -0.016 ± 0.004; med -0.017 (n=4) | 4/4 | 3/4 | — | não |

| Seed | S de B | S de C | S de D | C−B ΔS | C−B ΔR3 | D−B ΔS | D−B ΔR3 | D−C ΔS | D−C ΔR3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 913 | 1.370741 | 0.038678 | 0.038823 | -1.332064 | 0.022708 | -1.331919 | 0.011789 | 0.000145 | -0.010919 |
| 914 | 1.605030 | 0.037886 | 0.031829 | -1.567144 | 0.036007 | -1.573201 | 0.020253 | -0.006058 | -0.015753 |
| 915 | 1.306933 | 0.031381 | 0.029109 | -1.275551 | 0.028755 | -1.277823 | 0.010869 | -0.002272 | -0.017886 |
| 916 | 1.061375 | 0.030898 | 0.030210 | -1.030477 | 0.028133 | -1.031165 | 0.007427 | -0.000688 | -0.020706 |

![Pares isolados](03_pares_isolados.png)

### Interpretação delimitada pelos critérios

As duas variantes esféricas de profundidade variável passam as guardas de estabilização versus B: o efeito de variar a profundidade está isolado em C−B e passa o limiar prático pré-registrado. A comparação D−B combina mudança de profundidade e âncora. A âncora isolada D−C melhora a deriva em 3/4 pares, mas a redução mediana de 0.001480 BPC fica abaixo do limiar 0,01; não sustenta uma melhora incremental material de estabilidade. D tem R3 menor que C em 4/4 seeds (diferença média -0.016316 BPC) e menor R12 médio (3.307304 contra 3.414740 de C; B 6.291370); é uma escolha prática **entre os braços esféricos aqui testados**, não uma vitória arquitetural geral.
B MP apresentou degradação em R6, mas o limiar de colapso R4 do artigo foi atingido em 0/4 seeds. Portanto, a melhora de robustez em R6 não demonstra cura daquele colapso específico.
Contexto histórico, sem treino novo: A (Transformer residual + MP-2S) tinha R3 médio 3.121004 BPC e deriva R6−R3 média 0.059970 BPC ([R19 MP-2S anterior](../../../mp2s/results/summary/README.md)). O R3 de A permanece mais baixo em média; não se pode declarar superioridade geral da família esférica a partir deste teste.

## Custo e diagnósticos secundários

| Modelo | Tempo em CPU (s decorridos) | RSS MiB | Acerto byte R3 (fração) | Rank R3 | Maior autovalor (fração) | Ângulo R3 (rad) | R1–12 finitas |
|---|---:|---:|---:|---:|---:|---:|---:|
| B: R3 fixo | 125.112 ± 1.027; med 125.438 (n=4) | 369.158 ± 1.293; med 369.160 (n=4) | 0.395 ± 0.002; med 0.394 (n=4) | 7.603 ± 0.393; med 7.698 (n=4) | 0.278 ± 0.007; med 0.278 (n=4) | 0.955 ± 0.081; med 0.982 (n=4) | 48/48 |
| C: R2/3/4 | 133.518 ± 6.182; med 130.673 (n=4) | 376.682 ± 1.322; med 377.102 (n=4) | 0.390 ± 0.003; med 0.390 (n=4) | 7.097 ± 0.260; med 7.126 (n=4) | 0.266 ± 0.013; med 0.263 (n=4) | 0.117 ± 0.011; med 0.119 (n=4) | 48/48 |
| D: R2/3/4 + âncora | 133.330 ± 6.681; med 130.857 (n=4) | 376.940 ± 1.324; med 377.055 (n=4) | 0.394 ± 0.002; med 0.394 (n=4) | 7.300 ± 0.320; med 7.288 (n=4) | 0.264 ± 0.008; med 0.264 (n=4) | 0.090 ± 0.012; med 0.092 (n=4) | 48/48 |

![Custo e estado](04_custo_e_estado.png)

Pico RSS é memória do processo CPU, não VRAM. Tempo decorrido em ambiente CPU inclui avaliações/checkpoints; valores descritivos, não teste de throughput GPU. Categorias FP32 analíticas por modelo: pesos 1.004.032 B, gradientes 1.004.032 B, covariância+roots 4.411.264 B, momentum 911.040 B, momentos AdamW excluídos 185.984 B, captura Gram 2.205.632 B; não são pico real e excluem outros buffers/runtime. Diagnósticos de covariância são por batch e relativos, sem escala absoluta/diagnóstico de significado do estado; estabilidade não prova pensamento latente.

## C/D AdamW históricos (descritivo)

| Modelo | R3 AdamW | S AdamW | ΔR3 MP−AdamW | ΔS MP−AdamW |
|---|---:|---:|---:|---:|
| C: R2/3/4 | 3.652 ± 0.113; med 3.653 (n=4) | 0.012 ± 0.012; med 0.009 (n=4) | -0.442 ± 0.114; med -0.438 (n=4) | 0.023 ± 0.015; med 0.026 (n=4) |
| D: R2/3/4 + âncora | 3.716 ± 0.008; med 3.718 (n=4) | 0.001 ± 0.002; med 0.000 (n=4) | -0.523 ± 0.008; med -0.521 (n=4) | 0.032 ± 0.005; med 0.029 (n=4) |

## Reprodutibilidade e limites

[Dados agregados por seed, métrica e profundidade](aggregate.json); [auditoria dos oito checkpoints](checkpoint_audits.json); [gerador](aggregate_r20.py). Manifestos dos relatórios conferidos antes de agregar; todos os 96 pontos DEV novos foram independentemente reavaliados a partir dos checkpoints. O orçamento de treino é pareado, mas quatro seeds sobre o mesmo DEV não são avaliações independentes de domínio. O critério de colapso R4≥1 BPC do paper não ocorreu no B MP histórico; a degradação posterior R6≥1 é outra observação. Não há prova de custo GPU, resultado de coding, generalização, colapso semântico ou de uma arquitetura equivalente a 4B. Não há testes de hipótese estatísticos ou imputação.

[Parecer independente cego](BLIND_VERDICT.md).

