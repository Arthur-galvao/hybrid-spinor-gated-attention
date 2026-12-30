# R18 — CE média vs. NLL da mistura de probabilidades
> Resultado terminal: quatro seeds emparelhadas, oito treinos novos.

## Hipótese e controle

O [protocolo](../../PROTOCOL.md) fixa a mesma arquitetura HexODE overwrite nativa nos dois braços: uma representação Spinor, três trajetórias com rotações fixas 0°, +120°, −120° de pares de características, a mesma recorrência compartilhada e rotação inversa antes da RMSNorm e cabeça de saída amarrada. São três estágios de representação; oito chamadas de recorrência sobre o lote expandido B×K correspondem a 24 execuções de camadas LFM por amostra original, e uma chamada batelada da cabeça representa três avaliações dessa cabeça por amostra; **250.096 parâmetros** em ambos, não três modelos de pesos independentes. Não se trata de superposição quântica.

Para o mesmo alvo correto y, com probabilidades pₖ(y):

- **Controle (CE média):** Lmean = −(1/K) Σₖ log pₖ(y).
- **Experimental (NLL da mistura):** Lmix = −log[(1/K) Σₖ pₖ(y)].

As duas reduções usam o mesmo log-softmax FP32; só a perda escolhida retropropaga. Ambos são avaliados pela mesma média aritmética das probabilidades, não média dos logits, melhor trajetória ou oráculo. Jensen implica Lmix ≤ Lmean para as **mesmas predições**, mas não implica melhor validação após treinar modelos distintos. O objetivo de mistura pondera os gradientes das trajetórias pela responsabilidade rₖ = pₖ(y)/Σⱼ pⱼ(y).

## Protocolo e corpus

Corpus NLTK Gutenberg Selections congelado na R17: 2.211 segmentos de seis obras no treino (1.991.367 bytes ASCII) e 240 segmentos de dois outros autores no desenvolvimento (216.152 bytes). Janelas fixas de desenvolvimento: 15.360 alvos de byte e 128 tarefas de continuação literal de palavra. Sem avaliação final independente. Cada execução usa 1.200 atualizações, B8 × T64, 614.400 alvos de byte e 1.843.200 avaliações de alvo somadas nos três caminhos (614.400 × 3). AdamW, LR 0,003 (agenda herdada), vocabulário 260, Torch 2.16.0+cpu, Python 3.12.16, NumPy 2.3.5. Mesmas inicializações, sorteios, configurações e dados dentro de cada seed, exceto o objetivo de treino. Nenhum peso reaproveitado; não se compara causalmente com R17 porque K e grafo mudaram.

## Métrica principal: BPC final de desenvolvimento (↓)

| Seed | CE média | NLL mistura | Δ mistura − média | Menor BPC |
|---:|---:|---:|---:|---|
| 913 | 2,516405 | 2,565281 | +0,048877 | CE média |
| 914 | 2,527349 | 2,595764 | +0,068415 | CE média |
| 915 | 2,523817 | 2,602575 | +0,078757 | CE média |
| 916 | 2,519652 | 2,590825 | +0,071173 | CE média |
| Média | 2,521806 | 2,588611 | +0,066805 | CE média |

Média emparelhada **+0,066805 BPC** (+2,649% em relação à CE média), DP amostral dos deltas 0,012727, mediana +0,069794, intervalo [+0,048877, +0,078757]. DP amostral dos braços: 0,004781 / 0,016282. Vitórias CE média 4/4, mistura 0/4, empates 0. Δ positivo favorece CE média.

![BPC por seed e delta emparelhado](bpc_por_seed.svg)

## Métricas secundárias

| Seed | Bytes corretos média / mistura (de 15.360) | Palavras exatas média / mistura (de 128) | Tempo (s) média / mistura | RSS pico (MiB) média / mistura |
|---:|---:|---:|---:|---:|
| 913 | 7657 / 7440 | 9 / 10 | 180,97 / 180,01 | 499,45 / 498,73 |
| 914 | 7649 / 7359 | 9 / 7 | 180,61 / 178,95 | 494,61 / 497,63 |
| 915 | 7672 / 7353 | 8 / 9 | 180,33 / 179,12 | 497,92 / 498,38 |
| 916 | 7685 / 7429 | 8 / 6 | 184,58 / 183,90 | 495,00 / 497,16 |
| Média | 7665,75 / 7395,25 | 8,50 / 8,00 | 181,62 / 180,49 | 496,75 / 497,98 |

![Métricas secundárias CPU](metricas_e_recursos.svg)

Os pares reutilizam as mesmas janelas DEV; quatro seeds não são quatro conjuntos independentes de exemplos. Acerto de palavra é literal, não semântico. Tempo concorrente em CPU e pico do processo RSS são descritivos, não velocidade isolada, VRAM ou FLOPs. Subtotal analítico FP32 de pesos, gradientes e dois momentos AdamW: 4.001.536 B (~3,816 MiB), excluindo ativações/runtime. Não houve teste de GPU ou escala 4B.

## Diagnósticos do último minibatch de TREINO, antes da atualização 1200

| Diagnóstico | CE média (média das seeds) | NLL mistura (média das seeds) |
|---|---:|---:|
| Gap Jensen (nats) | 0,0403 | 0,7240 |
| Entropia de responsabilidade / log K | 0,9681 | 0,6871 |
| K efetivo (média de exp(H)) | 2,9034 | 2,2205 |
| JSD preditiva (nats) | 0,0450 | 0,3511 |
| Responsabilidade máxima média | 0,4091 | 0,6219 |
| Responsabilidade mínima média | 0,2643 | 0,1063 |

![Diagnósticos descritivos do último minibatch de treino](diagnosticos_treino.svg)

Gap Jensen = Lmean − Lmix sobre as mesmas predições; entropia normalizada mede quão equilibradas são as responsabilidades do alvo correto entre os três caminhos; K efetivo = média de exp(H(r)); JSD mede desacordo entre distribuições de probabilidade, não especialização semântica. Esses valores são apenas um retrato do mesmo ponto de treino por seed, não uma métrica de validação e não um teste de raciocínio. Maior desacordo pode coexistir com menor qualidade de predição.

## Interpretação

A média emparelhada indica +0,066805 BPC de mudança com a perda de mistura neste protocolo (4/4 pares favorecem CE média). Os diagnósticos do último minibatch mostram JSD de 0,0450 para 0,3511 nats, com K efetivo de 2,9034 para 2,2205. O desacordo maior observado sob a perda de mistura coexistiu com a piora de BPC de desenvolvimento; não identifica mecanismo causal nem a utilidade individual de caminhos. Aumentar a diversidade/desacordo observado não é equivalente a melhorar a qualidade nem demonstrar hipóteses latentes independentes. O experimento avalia somente a escolha do objetivo na arquitetura K=3 fixada, não a vantagem de trajetórias sobre um único caminho, nem a hipótese de neurodivergência ou computação quântica. Não se deve promover a mistura por sua desigualdade de Jensen isolada. Os resultados são limitados ao corpus em domínio público e ao orçamento de 1.200 atualizações; não demonstram que a perda de mistura seja universalmente inferior ou superior.

## Revisor final de identidade ocultada

O revisor final recebeu métricas anonimizadas P/R; a identidade foi revelada após o parecer (P = CE média, R = NLL da mistura). Recomendou manter P para o próximo teste controlado: vantagem de 0,0668 BPC (cerca de 2,58% em relação a R; inversamente, R é cerca de 2,65% pior que P), +1,76 ponto percentual de acerto de bytes e recursos CPU comparáveis. A evidência lexical é fraca. O dissenso no último minibatch de treino não estabelece especialização útil nem qualidade semântica; não demonstra benefício em GPU. A inferência está restrita à amostra DEV compartilhada, às quatro seeds e ao orçamento de 1.200 atualizações. Esta avaliação anônima foi separada da auditoria de integridade dos oito relatórios.

## Artefatos e integridade

Resultados terminais fixados no commit 559cc64ee2089c3f39efe385a55027e5d7a931c3; [aggregate.json](aggregate.json) registra métricas completas, estatísticas dos pares, SHA-256 dos oito relatórios, digests de inicialização/sorteio e gates. Os oito relatórios brutos auditados estão em [results/](../). Regerar agregação e gráficos sem treino: python aggregate_r18.py --results .. --output . --source-commit 559cc64ee2089c3f39efe385a55027e5d7a931c3 --blind-file BLIND_VERDICT.md.
