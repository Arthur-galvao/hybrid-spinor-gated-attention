# R19-MP2S — Ablação condicional do otimizador (2×2 A/B)

> 8 treinos MP2S novos e 8 controles AdamW congelados da R19; quatro seeds pareadas.

## Pergunta e controle

Adaptação reduzida de MP-2S das seções 8.1/8.2 (pp.50–53) do [paper Spinor Loop Transformer](https://github.com/evaccorp/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf), SHA-256 6905849ac57ccbb7e8247cc299cf2cb765a3478cbd11c86762940ae3fe4ff951. A arquitetura A é o baseline residual, B o bloco esférico bilinear de profundidade fixa R3 da [R19 primária](../../../paper/results/summary/README.md). Aqui, cada arquitetura tem seu próprio controle AdamW já publicado e o novo braço MP2S. Não se alteram arquitetura, profundidade, parâmetros, dados, sorteios ou inicialização. O controle original é reutilizado por digest, sem novo treino. C (profundidade variável) e D (âncora) **não foram testados com MP2S**.

O [protocolo](../../PROTOCOL.md) fixa 251.008 parâmetros por fit, V256 byte/patch4, 1.200 atualizações B8/T64, 614.400 alvos, 3.600 ciclos R3 e as mesmas 240 janelas DEV (15.360 alvos); mesmo LR 0,003 e agenda, decay e clipping. Cada braço MP reconstrói configuração, digest de estado inicial completo/RNG, sorteios e avaliação R3 do passo 0, idênticos ao controle AdamW histórico correspondente. Os hashes dos oito controles congelados estão no agregado e são verificados contra cada relatório MP. Nenhum peso reaproveitado. Sem teste final independente, sem lexical e sem relação causal com R17/R18.

MP2S apenas nas matrizes lineares selecionadas (37 A, 42 B); 20 tensores de cada arquitetura permanecem AdamW. Covariâncias bilaterais das ativações e gradientes capturadas por hook a cada visita, EMA β=0,92, correção da escala do gradiente e clipping global único; raiz inversa Newton–Schulz FP32 com guarda de residual, Muon aproximado de cinco passos, momentum 0,95, graft e ganho 0,45√max(dim). Contagens de hooks progressivas e terminais conferidas. Não inclui as guardas geométricas completas §8.3, W2 floor/Stiefel, kernel GPU, precessão ou Loxo/POVM; não é reprodução exata do paper.

## Métrica primária: BPC R3 em DEV (menor é melhor)

| Seed | A AdamW | A MP2S | ΔA MP−Adam | B AdamW | B MP2S | ΔB MP−Adam | Interação ΔB−ΔA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 913 | 3,242227 | 3,115643 | -0,126584 | 3,759273 | 3,176555 | -0,582718 | -0,456135 |
| 914 | 3,241266 | 3,117818 | -0,123448 | 3,765591 | 3,175639 | -0,589952 | -0,466504 |
| 915 | 3,239887 | 3,128074 | -0,111813 | 3,749656 | 3,179701 | -0,569955 | -0,458141 |
| 916 | 3,258750 | 3,122481 | -0,136269 | 3,771064 | 3,193013 | -0,578051 | -0,441782 |
| Média | 3,245533 | 3,121004 | -0,124529 | 3,761396 | 3,181227 | -0,580169 | -0,455640 |

| Contraste primário | Média | DP amostral | Mediana | Extremos | Seeds melhoraram | Limiar prático |
|---|---:|---:|---:|---:|---:|---|
| ΔA | -0,124529 | 0,010081 | -0,125016 | [-0,136269, -0,111813] | 4/4 | Passou |
| ΔB | -0,580169 | 0,008387 | -0,580385 | [-0,589952, -0,569955] | 4/4 | Passou |
| ΔB−ΔA | -0,455640 | 0,010272 | -0,457138 | [-0,466504, -0,441782] | — | — |

Limiar prático pré-registrado: ≥3/4 seeds com BPC menor e mediana Δ≤−0,01 BPC. Δ negativo favorece MP; interação negativa sugere melhora maior de MP em B do que em A **neste conjunto de seeds e protocolo**. Não é teste estatístico de interação universal.

![Qualidade, ganhos e interação](bpc_e_interacao.svg)

## Generalização de profundidade R1–R12

| Braço | BPC R3 (média) | BPC R4 | BPC R6 | BPC R12 | ΔR6−R3 média ± DP | Finito R1–R12 |
|---|---:|---:|---:|---:|---:|---:|
| A · AdamW | 3,24553 | 3,24707 | 3,27497 | 3,42634 | +0,02944 ± 0,00514 | 48/48 |
| A · MP2S | 3,12100 | 3,13210 | 3,18097 | 3,36193 | +0,05997 ± 0,00710 | 48/48 |
| B · AdamW | 3,76140 | 3,76286 | 3,76523 | 3,76524 | +0,00384 ± 0,00767 | 48/48 |
| B · MP2S | 3,18123 | 3,70935 | 4,51725 | 6,29137 | +1,33602 ± 0,22349 | 48/48 |

![Curvas por profundidade, médias e por seed](curvas_profundidade.svg)

A condição de colapso pré-registrada na R19 primária era ΔR4−R3≥1 BPC ou R4 não finito em ≥3/4 seeds de B. Recalculada aqui **descritivamente** para os braços de otimizador, sem mover a definição, sem escolher outra profundidade após observar dados:
- B · AdamW: 0/4; critério coletivo não atingido.
- B · MP2S: 0/4; critério coletivo não atingido.

| Seed | Braço | ΔR4−R3 | ΔR6−R3 | ΔR12−R3 |
|---:|---|---:|---:|---:|
| 913 | A · AdamW | +0,00063 | +0,02230 | +0,15162 |
| 913 | A · MP2S | +0,00855 | +0,04933 | +0,20673 |
| 913 | B · AdamW | +0,00000 | +0,00000 | +0,00000 |
| 913 | B · MP2S | +0,57560 | +1,37074 | +7,95443 |
| 914 | A · AdamW | +0,00180 | +0,03213 | +0,16450 |
| 914 | A · MP2S | +0,01155 | +0,06296 | +0,26442 |
| 914 | B · AdamW | -0,00000 | -0,00000 | -0,00000 |
| 914 | B · MP2S | +0,67838 | +1,60503 | +1,37936 |
| 915 | A · AdamW | +0,00193 | +0,03403 | +0,22768 |
| 915 | A · MP2S | +0,01353 | +0,06377 | +0,22617 |
| 915 | B · AdamW | +0,00584 | +0,01534 | +0,01537 |
| 915 | B · MP2S | +0,47099 | +1,30693 | +1,45192 |
| 916 | A · AdamW | +0,00179 | +0,02930 | +0,17945 |
| 916 | A · MP2S | +0,01074 | +0,06383 | +0,26640 |
| 916 | B · AdamW | +0,00000 | +0,00000 | +0,00000 |
| 916 | B · MP2S | +0,38752 | +1,06137 | +1,65486 |

![Deterioração em profundidades selecionadas](deterioracao_profundidade.svg)

Deterioração grande mas finita em R6/R12 não implica falha numérica; distingue-se do limiar específico em R4. Não emitir tokens intermediários e manter norma unitária não garantem que os estados refinem representações úteis. Esta extensão não demonstra cura pelo agendamento variável/âncora porque MP2S não foi aplicado a C/D.

## Custo em CPU e buffers analíticos

| Braço | Acerto byte R3 (média, de 15.360) | Tempo CPU médio ± DP (s) | Pico RSS médio ± DP (MiB) | Otimizador persistente (bytes) | Buffer Gram de captura (bytes) |
|---|---:|---:|---:|---:|---:|
| A · AdamW | 5903,00 | 34,49 ± 0,96 | 348,88 ± 1,80 | 2008064 | 0 |
| A · MP2S | 6239,00 | 96,04 ± 0,49 | 358,41 ± 0,59 | 5921088 | 2412032 |
| B · AdamW | 4455,50 | 64,95 ± 0,62 | 362,73 ± 1,44 | 2008064 | 0 |
| B · MP2S | 6063,75 | 125,11 ± 1,03 | 369,16 ± 1,29 | 5508288 | 2205632 |

![Recursos medidos em CPU e buffers analíticos](metricas_e_recursos.svg)

Pesos+gradientes FP32 somam separadamente 2.008.064 bytes por braço. AdamW persistente = dois momentos; MP2S persistente = covariâncias/raízes + momentum + momentos AdamW excluídos; captura Gram é quadro analítico adicional, não medição de pico ou promessa de simultaneidade de todos os buffers. Não inclui ativações, temporários de implementação ou runtime. RSS medido é memória do processo CPU, não VRAM. Tempo concorrente dos controles históricos e novos fits é descritivo, não benchmark isolado, nem iso-FLOPs. Não houve teste de RX7600, equivalência a 4B ou avaliação lexical.

## Interpretação

Na R3, MP2S mudou o BPC médio de A em -0,124529 e de B em -0,580169; interação -0,455640. As quedas relativas de BPC, contra os próprios controles AdamW, são 3,84% (A) e 15,42% (B). A comparação é pareada por seed. O menor BPC médio R3 entre os quatro braços foi A · MP2S. O ganho em R3 não estabelece ganho em profundidade, nem eficiência. Uma próxima comparação controlada contemplaria MP2S em C/D (profundidade variável/âncora), exclusivamente após aprovação explícita e com mesmos controles/orçamento; nenhuma execução C/D MP foi feita nesta etapa. A R19 primária é uma adaptação E2-lite, não reprodução integral; esta extensão isola somente a diferença entre otimizadores nela. Os quatro pares reusam as mesmas janelas DEV, não quatro conjuntos independentes.

## Revisão final de identidade ocultada

O avaliador final recebeu métricas anonimizadas U/V (arquiteturas) e J/K (otimizadores). Identidades reveladas após o parecer: U=A residual, V=B esfera, J=AdamW, K=MP2S. K melhora R3 em ambas arquiteturas nas quatro seeds; o efeito é maior em V (−15,42% BPC; +10,47 pontos percentuais de acerto de bytes) que em U (−3,84%; +2,19 pontos percentuais). U+K permanece melhor BPC absoluto R3 em cada seed. U+K tem deriva moderada ao aumentar profundidade; V+K apresenta deterioração severa de BPC em R6/R12, ainda finita. O limiar pré-registrado de colapso de R4 da R19 primária não foi atingido; isso é distinto da deterioração posterior. Tempo CPU médio K/J ~2,78× (U) e ~1,93× (V), RSS modesto e sem teste GPU. A conclusão limita-se a esta adaptação, amostra DEV compartilhada e orçamento: não demonstra superioridade arquitetural ampla, eficiência GPU, cura por profundidade variável ou replicação integral do paper. Recomenda preservar U+K como referência prática de R3 e analisar condicionalmente C/D com MP2S em protocolo separado se o usuário aprovar. Parecer cego separado da auditoria de integridade.

## Integridade

Oito novos relatórios terminais publicados no commit 9c6fe3242a96c64f4825158c882d560147fd27a8; oito controles históricos congelados em f92a0cab117e76085f18622bd18beff9969d7c7e. O [aggregate.json](aggregate.json) inclui todos os valores completos por seed e profundidade, contagens de finitude, métricas geométricas, deltas e interação, hashes dos 16 relatórios/gates, fonte/paper e buffers analíticos. Regeração sem treinamento: python aggregate_mp2s.py --adam-results ../../../paper/results --mp-results .. --output . --source-commit 9c6fe3242a96c64f4825158c882d560147fd27a8 --blind-file BLIND_VERDICT.md.
