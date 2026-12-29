# R16 — Replicação TinyStories: quatro arquiteturas, cinco seeds

**Resultado primário:** nas quatro novas seeds (913–916), todos os três candidatos tiveram menor perda por byte que o Transformer. As médias foram 1,938647 BPC (Transformer), 1,883041 (mini tri-híbrido), 1,867444 (HexODE separate), 1,865525 (HexODE overwrite). A diferença entre os dois HexODE foi ínfima em comparação à variação pareada entre seeds; não há vencedor robusto demonstrado. Na métrica secundária de palavras completas, nenhum candidato superou a média do Transformer nas quatro novas seeds.

A seed histórica 912 foi usada na seleção. As quatro novas seeds são a replicação confirmatória por inicialização/amostragem; as cinco combinadas são apenas descritivas. R16 não é teste final em novos exemplos, prova de raciocínio, capacidade de código ou resultado de GPU.

## Protocolo e proveniência

- [Pré-registro R16](PROTOCOL.md), [manifesto de fontes](SOURCE_STAGE_SHA256.txt), [NNT encerrada no R15](../../r15/NNT_POSTMORTEM.md). Fonte pré-registrada no commit [adb4e619](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/commit/adb4e61967496039c6458d91b3a401b712a7a0b8) (ver manifesto); treinador original SHA256 8000d3d5fd87413ab5ec6603e7f40a56f5f74a8607c23bac52e5218f55885320; replicador 15ec9a41b23348a7a87c0569397e6505a10c68fc0f2b1d1f2d66d8d1a2b3ea82, teste 7d8d35e63b4a0333dabfac147feac7018ac2e10cf6897605ffb3fc1c8c9a0816. Nenhuma nova variante, mudança de arquitetura ou hiperparâmetro entre seeds.
- [TinyStories oficial](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64), revisão f54c09fd23315a6f9c86f9dc80f725de7d8f9c64, licença CDLA-Sharing-1.0, histórias sintéticas inglesas. [Protocolo ASCII](../../r9/tinystories/TINYSTORIES_PROTOCOL.md), [estatísticas](../../r9/tinystories/tinystories_stats.json). 2.211/240 histórias train/dev, 1.991.367/216.152 bytes ASCII. Primeiras 2.400/240 linhas oficiais, filtro ASCII sem reamostragem; não representa corpus inteiro. Recuperação verificou todos hashes do conjunto original, sem trocar dados (6.463.250 bytes parquet em ranges, 6.725.394 limite conservador de payload total; não corpus completo). SHA256 train.npy 70a79a8cb33f9bd83a60ff3f2ffa1cf5261e6e5d35d1e47833dcdaefb6fa208a; dev.npy 8271f0b2023d3cb19775bb74f1f0526675aa3a4eb9046c6d77920b1777bd3adf; digest de validação da8e82493fbe911b5414117d9593c603d00c0973cfe1a217587406ccf5d98ebd.
- V260, alvos ASCII (1 caractere = 1 byte nesta amostra), sem PAD/BOS/EOS como alvo, CE sobre todo vocabulário. Treino desde inicialização aleatória, sem pré-treinamento. 1.200 atualizações B8×T64 por braço e seed = 614.400 alvos supervisionados cada; 9.600 janelas amostradas por treino, sem cruzar histórias. AdamW LR pico .003, betas(.9,.95), weight decay .01, clip1, warmup/cosine original, PyTorch CPU2.7.1, 1 thread por processo. As 16 novas execuções somam 9.830.400 posições processadas/alvos (não bytes distintos).
- Dentro de cada seed os quatro braços usam **mesma sequência de janelas**, mesmo orçamento e DEV; HexODE separate/overwrite também mesmo digest de init e mesmas formas/execuções. Seeds diferentes mudam init e janelas de treino, mas reutilizam exatamente as mesmas 240 janelas de validação (15.360 próximos bytes) e 128 tarefas lexicais congeladas. Seed de janelas DEV925401 e tarefas lexicais912. BPC=NLL em nats / ln2 (menor é melhor). Byte: acerto argmax. Palavra: continuação greedy exata até término, não mede todas alternativas semânticas válidas. Não são exemplos IID novos por seed; não usamos teste final.
- Todas as 16 novas execuções terminais foram auditadas individualmente e publicadas até o [commit c16ceff4](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/commit/c16ceff450a0100621bddb20d5949526a017b801), verificadas contra protocolo/dados/manifesto. [Agregados completos](aggregate.json) incluem SHA256 dos 20 relatórios e digests por seed. A agregação utiliza endpoint 1200 pré-fixado, não melhor checkpoint/seed. Dados, pesos e predições individuais não publicados.

## Arquiteturas e escopo

| Braço | Parâmetros | Construção | Embeddings |
|---|---:|---|---|
| Transformer |249.681|D80, 2 loops, baseline looped|não atados|
| Mini tri-híbrido |249.856|D64/FFN231; Conv K7 → SWA W16 → Conv K7 → GQA global, 4 camadas independentes|atados|
| HexODE separate |250.096|D64/FFN198; 3 transformações Spinor distintas antes dos estágios local/global; 2 passagens, 8 invocações LFM; A persiste separadamente|atados|
| HexODE overwrite |250.096|mesma construção e init; A recebe B na passagem seguinte, único contraste de roteamento|atados|

A mini tri-híbrida retém os três tipos de mixer do [LFM3 oficial](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/config.json), mas apenas um ciclo reduzido, não o modelo oficial de 24 camadas. Os braços HexODE são inspirados no [roteamento de estados de HexODE](https://github.com/evaccorp/HexODE/tree/e62e94ab0b183ff630d902e62c436748659ec076), não reproduzem solver/quantização/experimento de jogo. A comparação HexODE pareada isola roteamento nesta arquitetura. A comparação contra mini/Transformer confunde diversas decisões (width/FFN, ligadura dos embeddings, atenção, transformações e compute). Parâmetros quase iguais, FLOPs não iguais; não atribuir toda a melhora exclusivamente a Spinor ou HexODE.

## Seed histórica 912 (descoberta, separada)

| Modelo | BPC | Bytes /15360 | Palavras /128 | Tempo decorrido (s) | RSS pico (MiB) |
|---|---:|---:|---:|---:|---:|
| Transformer | 1,967450 | 8997 | 12 | 148,99 | 343,39 |
| Mini tri-híbrido | 1,894456 | 9256 | 15 | 89,84 | 340,34 |
| HexODE separate | 1,866359 | 9378 | 18 | 189,51 | 371,39 |
| HexODE overwrite | 1,861449 | 9369 | 15 | 190,48 | 370,98 |

## Quatro novas seeds (replicação confirmatória)

### Qualidade primária: BPC e diferença pareada contra Transformer

| Seed | Transformer | Mini | Separate | Overwrite | Δ mini | Δ separate | Δ overwrite |
|---|---:|---:|---:|---:|---:|---:|---:|
| 913 | 1,937886 | 1,884252 | 1,850271 | 1,872651 | -0,053634 | -0,087615 | -0,065235 |
| 914 | 1,922855 | 1,891652 | 1,874014 | 1,865912 | -0,031203 | -0,048841 | -0,056943 |
| 915 | 1,951602 | 1,879594 | 1,868791 | 1,863029 | -0,072008 | -0,082812 | -0,088573 |
| 916 | 1,942245 | 1,876667 | 1,876700 | 1,860506 | -0,065578 | -0,065545 | -0,081739 |

Δ negativo = menor BPC. Sinais: mini/separate/overwrite melhoraram em **4/4, 4/4, 4/4** contra Transformer; não houve empate nesses pares. Em overwrite–separate, deltas 0,022380; -0,008102; -0,005762; -0,016194: overwrite melhor em 3/4 seeds, pior em 1/4; média -0,001919 ± 0,016805 DP amostral. A média de overwrite é menor por apenas 0,001919 BPC (≈0,10% de separate); esse contraste não mostra superioridade robusta. Em 916 mini e separate são praticamente iguais em BPC (Δ≈0,000033).

| Modelo | Média BPC | DP amostral | Mín–máx BPC | Mediana | Δ médio pareado | Bytes médio /15360 | Palavras médio /128 | Tempo decorrido médio s | RSS médio MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 1,938647 | 0,011983 | 1,922855–1,951602 | 1,940066 | 0,000000 | 9098,25 | 17,50 | 123,45 | 348,05 |
| Mini tri-híbrido | 1,883041 | 0,006535 | 1,876667–1,891652 | 1,881923 | -0,055606 | 9276,50 | 16,75 | 69,40 | 341,04 |
| HexODE separate | 1,867444 | 0,011910 | 1,850271–1,876700 | 1,871402 | -0,071203 | 9312,50 | 14,50 | 176,54 | 370,39 |
| HexODE overwrite | 1,865525 | 0,005239 | 1,860506–1,872651 | 1,864471 | -0,073122 | 9332,50 | 17,25 | 176,29 | 370,14 |

Reduções relativas de BPC nas médias de 913–916 versus Transformer: Mini tri-híbrido 2,87%; HexODE separate 3,67%; HexODE overwrite 3,77%. São resultados em quatro seeds no mesmo DEV, não significância estatística ou generalização universal. DP amostral é variação das seeds, não intervalo de confiança ou erro de cada exemplo.

![BPC por seed e deltas pareados](bpc_por_seed.svg)

### Métricas secundárias e recursos por seed

| Seed | Modelo | Bytes /15360 | Palavra exata /128 | Tempo decorrido s | RSS pico MiB |
|---|---|---:|---:|---:|---:|---:|
| 913 | Transformer | 9113 | 16 | 129,90 | 348,59 |
| 913 | Mini tri-híbrido | 9256 | 15 | 69,02 | 341,76 |
| 913 | HexODE separate | 9402 | 15 | 181,17 | 366,48 |
| 913 | HexODE overwrite | 9322 | 17 | 177,97 | 365,63 |
| 914 | Transformer | 9138 | 19 | 124,88 | 348,73 |
| 914 | Mini tri-híbrido | 9286 | 18 | 72,12 | 340,90 |
| 914 | HexODE separate | 9255 | 15 | 180,70 | 371,50 |
| 914 | HexODE overwrite | 9341 | 19 | 182,98 | 371,50 |
| 915 | Transformer | 9092 | 16 | 118,37 | 347,74 |
| 915 | Mini tri-híbrido | 9303 | 16 | 68,20 | 341,20 |
| 915 | HexODE separate | 9287 | 15 | 170,70 | 372,46 |
| 915 | HexODE overwrite | 9308 | 19 | 172,18 | 371,52 |
| 916 | Transformer | 9050 | 19 | 120,65 | 347,14 |
| 916 | Mini tri-híbrido | 9261 | 18 | 68,25 | 340,28 |
| 916 | HexODE separate | 9306 | 13 | 173,59 | 371,11 |
| 916 | HexODE overwrite | 9359 | 14 | 172,03 | 371,92 |

Métricas não são intercambiáveis: menor BPC não implica melhor acerto lexical exato. Mini/separate/overwrite superaram byte argmax do Transformer nas quatro novas seeds, mas palavra exata média é 16,75/14,50/17,25 versus 17,50. A amostra contém apenas 128 continuações fixas; não inferir competência de escrita ou raciocínio. Detalhes de primeira letra/terminação, NLL e curvas no JSON.

![Qualidade secundária e recursos por seed](metricas_e_recursos.svg)

## Cinco seeds combinadas (descritivo; 912 selecionada)

| Modelo | Média BPC | DP amostral | Mín–máx BPC | Mediana | Δ médio pareado | Bytes médio /15360 | Palavras médio /128 | Tempo decorrido médio s | RSS médio MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 1,944408 | 0,016541 | 1,922855–1,967450 | 1,942245 | 0,000000 | 9078,00 | 16,40 | 128,56 | 347,12 |
| Mini tri-híbrido | 1,885324 | 0,007622 | 1,876667–1,894456 | 1,884252 | -0,059083 | 9272,40 | 16,40 | 73,49 | 340,90 |
| HexODE separate | 1,867227 | 0,010326 | 1,850271–1,876700 | 1,868791 | -0,077180 | 9325,60 | 15,20 | 179,13 | 370,59 |
| HexODE overwrite | 1,864709 | 0,004890 | 1,860506–1,872651 | 1,863029 | -0,079698 | 9339,80 | 16,80 | 179,13 | 370,31 |

Não somar cinco seeds como cinco conjuntos DEV independentes. Os resultados acima incluem a seed de descoberta, portanto as quatro novas seeds são a evidência principal.

## Custos: medidos e analíticos

| Modelo | Parâmetros | FP32 pesos (bytes) | Gradientes (bytes) | AdamW m+v (bytes) | Subtotal (bytes) | Proxy 6NP (T) |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 249681 | 998724 | 998724 | 1997448 | 3994896 | 0,9204 |
| Mini tri-híbrido | 249856 | 999424 | 999424 | 1998848 | 3997696 | 0,9211 |
| HexODE separate | 250096 | 1000384 | 1000384 | 2000768 | 4001536 | 0,9220 |
| HexODE overwrite | 250096 | 1000384 | 1000384 | 2000768 | 4001536 | 0,9220 |

N = total de parâmetros e P = 614.400 posições treinadas. 6NP é apenas um proxy de escala densa, **não FLOPs medidos/estimativa completa desta arquitetura**; não distingue compartilhamento, MoE, atenção, convolução, repetições ou operações elementares. A contagem de invocações acima é estrutural, não custo de hardware. Pesos+gradientes+momentos =16 bytes/param FP32 (escalares e alocações temporárias excluídos), não memória total de treino. Pico RSS é do processo CPU (inclui ativações, runtime, checkpoints/avaliação; máximos de segmentos se retomado); train_seconds inclui treino+avaliações após inicialização, tempo decorrido de relógio em CPU concorrente, descritivo, não benchmark de throughput. Mini teve menor tempo/RSS observado nas quatro novas ondas; HexODE consumiu mais tempo e RSS que Transformer, sem controle de ambiente dedicado. Não medir nem extrapolar VRAM, RX7600, 4B/8GB, desempenho de inferência ou aceleração GPU.

## Conclusão e limites

A melhoria BPC sobre Transformer foi consistente nestas quatro novas seeds, mas o ganho adicional do roteamento overwrite sobre separate é pequeno e instável. Para eficiência prática no ambiente atual, mini é ponto de referência útil. Para menor média BPC, overwrite é descritivamente o melhor, não campeão robusto; a métrica secundária palavra não comprova avanço nessa direção. A [avaliação independente cega](BLIND_RANKING.md), conduzida separadamente com identificadores anônimos e revelação posterior, também indicou mini como referência prática e overwrite como candidato de qualidade. Não há teste de código/agentic, retenção longa, raciocínio interno, generalização para corpus completo ou evidência de especialização geométrica. Não expandir os experimentos a partir deste relatório.

Referências para hipóteses futuras, **não testes novos**: [Polyphase Looped LM](https://arxiv.org/abs/2612.39608) trabalha com fases/estados parametrizados e média de distribuições de saída em vez de média latente; [Wait-CS](https://arxiv.org/abs/2612.15632) discute consistência de estados de espera em tarefa sintética, não explica causalmente R15; [teoria de inicialização de loops](https://arxiv.org/html/2612.43392v1) motiva medir variância residual, Gram/correlação entre loops e estabilidade em eventual diagnóstico aprovado. Resultados em inicialização não provam desempenho após treino nem vantagem de Spinor. Nenhuma dessas ideias foi aplicada, treinada ou retunada em R16.
