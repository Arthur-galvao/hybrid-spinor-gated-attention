# R17 — Spinor nativo vs. aditivo normalizado (corpus novo)
> Resultado terminal emparelhado: quatro seeds, oito treinos novos.

## O que foi isolado

- **Nativo:** três transformações de representação Spinor, seguidas pelas duas passagens HexODE overwrite (Conv/SWA/Conv/GQA), conforme o [protocolo](../../PROTOCOL.md).
- **Controle aditivo:** mesmas projeções, normalização de triplas S², campo local + EMA, gate de amortecimento, pesos iniciais e topologia; a atualização nativa
  `normalize(s − 0,5 (s × H_eff) − 0,75 α s × (s × H_eff))`
  é substituída por `normalize((1 − 0,25 α) s + 0,5 (1+α) H_eff)`. Muda precessão, ganho e resposta radial conjuntamente; não retira toda geometria S² nem isola apenas o produto vetorial.
- Ambos têm 250.096 parâmetros, **três** estágios Spinor/aditivos e oito chamadas de camadas LFM por amostra; mesma forma, não necessariamente FLOPs ou latência.

## Corpus e protocolo

NLTK Gutenberg Selections ([proveniência](../../corpus/PROVENANCE.md)): seis obras no treino (1.991.367 caracteres ASCII, 2.211 segmentos), duas obras de autores distintos no desenvolvimento (216.152 caracteres, 240 segmentos). As janelas de desenvolvimento fixas somam 15.360 alvos de byte; 128 tarefas de continuação literal de palavra. A auditoria não encontrou duplicatas normalizadas de segmentos nem janelas exatas de 65 bytes de desenvolvimento nos prefixos de treino. Não se garante ausência de similaridade semântica.

Cada braço foi treinado do zero com 1.200 atualizações, lote 8 × contexto 64, 614.400 alvos/execução, mesmos sorteios e inicialização dentro de cada seed. AdamW, lr 0,003 (agenda herdada), vocabulário 260. PyTorch 2.16.0+cpu, Python 3.12.16 e NumPy 2.3.5. Fontes, dados, propostas e orçamentos foram auditados; os resultados abaixo são de desenvolvimento, sem seleção da melhor etapa e sem avaliação final independente. O corpus não é TinyStories, então não se comparam os valores absolutos às rodadas anteriores.

## Métrica primária: BPC final (menor é melhor)

| Seed | Nativo | Aditivo | Δ = aditivo − nativo | Menor BPC |
|---:|---:|---:|---:|---|
| 913 | 2,523749 | 2,503858 | -0,019891 | Aditivo |
| 914 | 2,529823 | 2,539463 | +0,009640 | Nativo |
| 915 | 2,522604 | 2,521869 | -0,000736 | Aditivo |
| 916 | 2,524299 | 2,545357 | +0,021058 | Nativo |
| Média | 2,525119 | 2,527637 | +0,002518 | Spinor nativo |

Desvios-padrão amostrais de BPC por braço: 0,003214 (nativo) e 0,018731 (aditivo). Desvio-padrão amostral dos deltas: **0,017389** BPC; mediana +0,004452; extremos -0,019891 a +0,021058. Diferença média relativa ao nativo +0,100%; menor BPC em 2/4 seeds nativo, 2/4 aditivo, 0 empate(s). Diferenças positivas favorecem o nativo; negativas favorecem o aditivo.

![R17 BPC terminal por seed e deltas emparelhados](bpc_por_seed.svg)

## Métricas secundárias e custo medido em CPU

| Seed | Bytes corretos nativo / aditivo (de 15.360) | Palavras exatas nativo / aditivo (de 128) | Tempo nativo / aditivo (s) | RSS pico nativo / aditivo (MiB) |
|---:|---:|---:|---:|---:|
| 913 | 7700 / 7692 | 10 / 8 | 90,61 / 86,41 | 399,55 / 398,34 |
| 914 | 7642 / 7582 | 9 / 10 | 91,81 / 87,76 | 399,45 / 398,25 |
| 915 | 7642 / 7695 | 7 / 10 | 89,55 / 87,85 | 399,55 / 398,41 |
| 916 | 7658 / 7637 | 10 / 8 | 90,59 / 86,91 | 398,84 / 399,95 |
| Média | 7660,50 / 7651,50 | 9,00 / 9,00 | 90,64 / 87,23 | 399,35 / 398,74 |

![R17 métricas secundárias e custo CPU](metricas_e_recursos.svg)

A ordem de leitura é BPC; acerto literal e consumo CPU são secundários. Os totais não representam 4 conjuntos independentes de exemplos: as mesmas janelas de desenvolvimento são reutilizadas em todas as seeds. As palavras são continuações literais, com outras alternativas textuais possíveis. O tempo foi medido com execução concorrente em CPU, não benchmark isolado. Pico RSS é memória do processo em CPU. Pesos, gradientes e dois momentos AdamW FP32 somam analiticamente **4.001.536 B** (~3,816 MiB) em ambos, sem ativações/runtime. Não se mediu VRAM, nem se testou equivalência a modelo denso de 4B.

## Interpretação

O menor BPC médio observado foi de **Spinor nativo**, com diferença emparelhada de +0,002518 BPC (aditivo menos nativo). Este resultado é específico à atualização testada, ao protocolo e ao novo corpus; quatro seeds não demonstram equivalência universal, nem qualidade semântica, raciocínio latente, ganho de VRAM ou contribuição causal isolada da precessão. A normalização S² permanece no controle. Não se deve interpretar a comparação como "Spinor vs. não-Spinor" nem comparar BPC absoluto com R16. O resultado não demonstra que a atualização precessional seja necessária para este nível de qualidade, e tampouco prova que a substituição seja equivalente. O teste seguinte R18 é distinto: mistura de probabilidades versus CE média sob mesma estrutura de trajetórias.

## Revisão independente de identidade ocultada

O revisor final recebeu métricas anonimizadas M/Q; a identidade foi revelada após o parecer (M = nativo, Q = aditivo). Considerou os braços sem vantagem robusta comprovada: M tem BPC médio um pouco menor e menor variabilidade observada, Q venceu duas de quatro seeds e registrou tempo CPU cerca de 3,8% menor (descritivo, não benchmark isolado). Ambos obtiveram 36 acertos literais de palavra em 512 avaliações acumuladas, que reutilizam os mesmos 128 exemplos. A recomendação operacional é manter M como backbone conservador da R18; não é uma vitória estatística nem validação de superioridade arquitetural. A revisão de integridade dos oito relatórios foi separada dessa avaliação anônima.

## Artefatos e integridade

Resultados publicados no commit `c7c9f90cc74a5bfba68b2db3aac20a9aaff6c96e`. O arquivo [aggregate.json](aggregate.json) preserva valores completos, hashes SHA-256 dos oito relatórios, gates, digests de inicialização/sorteio e estatísticas. Os relatórios primários e seus manifestos estão em [results/](../). Reproduzir esta agregação (sem treinar): `python aggregate_r17.py --results .. --output . --source-commit c7c9f90cc74a5bfba68b2db3aac20a9aaff6c96e`.
