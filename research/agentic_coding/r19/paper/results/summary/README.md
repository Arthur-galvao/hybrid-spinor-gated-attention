# R19 — Spinor Loop Transformer: adaptação E2-lite em escala reduzida

> Resultado terminal: 4 seeds × 4 braços, 16 treinos novos.

## O que foi testado

Referência: [paper Spinor Loop Transformer](https://github.com/evaccorp/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf), SHA-256 6905849ac57ccbb7e8247cc299cf2cb765a3478cbd11c86762940ae3fe4ff951. §§3,6–8, pp.18–23,40–52; tabelas pp.61–62 e 67. É um rascunho conceitual gerado com LLM; esta rodada adapta componentes, não reproduz a arquitetura, a escala ou o protocolo exato. Não inclui precessão giroscópica, atenção Loxo/POVM, preloops destacados de Huginn ou MP-2S. Todos usam AdamW.

| Braço | Variação controlada |
|---|---|
| A | Baseline residual RMSNorm + SwiGLU, profundidade fixa R3 |
| B | Estado sobre esfera, campo linear + bilinear, integrador Möbius e renormalização FP32, R3 |
| C | B com sequência balanceada de profundidades R2/R3/R4 (400 de cada) |
| D | C + âncora pós-prelude diferenciável e imutável dentro dos core loops: λ=0,1 |

A→B troca um conjunto arquitetural (não isola a geometria, a ativação ou normalização separadamente); B→C troca o agendamento de profundidade; C→D testa a âncora. Os cinco blocos únicos (prelude, três core blocks periodicamente compartilhados e coda), dimensão 60, seis heads e 251.008 parâmetros são mantidos. Inicialização de tensores comuns por nome/forma igual; B/C/D integralmente iguais. Não há pesos reaproveitados.

## Dados e orçamento

[Protocolo congelado](../../PROTOCOL.md): corpus NLTK Gutenberg Selections, 1.991.367 bytes ASCII e 2.211 segmentos de treino, 216.152 bytes/240 segmentos de autores distintos em desenvolvimento. V256 byte cru com patch de 4 bytes alinhado aos alvos e scribe causal, x0 não usado igualmente, 64 alvos por janela. Dados congelados e mesmos sorteios por seed; 1.200 atualizações B8 × T64 = 614.400 alvos por execução, 3.600 ciclos de core (10.800 visitas a core blocks). Mesma agenda AdamW (LR 0,003), Torch 2.16.0+cpu, Python 3.12.16 e NumPy 2.3.5. Igual visita total a core blocks, não FLOPs/tempo igual. Eval terminal R1–R12 em 240 janelas DEV fixas (15.360 alvos); core incremental com coda independente em cada profundidade, sem retroalimentar coda. Sem teste final independente ou avaliação lexical. Os diagnósticos usam a média sobre minibatches finitos; valores não finitos ou indefinidos permanecem nulos. V256/patching alteram a tarefa em relação a R17/R18 — não comparar BPC absoluto.

## Resultados de BPC (menor é melhor)

| Braço | R3 média ± DP | R4 média | R6 média | R12 média | ΔR6−R3 média ± DP | Finito R1–R12 |
|---|---:|---:|---:|---:|---:|---:|
| A · Residual R3 | 3,24553 ± 0,00886 | 3,24707 | 3,27497 | 3,42634 | +0,02944 ± 0,00513988 | 48/48 |
| B · Esfera R3 | 3,76140 ± 0,00919 | 3,76286 | 3,76523 | 3,76524 | +0,00384 ± 0,00767180 | 48/48 |
| C · Esfera R2–4 | 3,65197 ± 0,11279 | 3,65620 | 3,66369 | 3,67428 | +0,01173 ± 0,01225627 | 48/48 |
| D · C + âncora | 3,71640 ± 0,00772 | 3,71661 | 3,71721 | 3,71808 | +0,00081 ± 0,00205387 | 48/48 |

![Curva BPC por profundidade, médias e seeds](curvas_profundidade.svg)

| Seed | Braço | R3 | R4−R3 | R6−R3 | R12−R3 | Bytes corretos R3 (de 15.360) |
|---:|---|---:|---:|---:|---:|---:|
| 913 | A | 3,242227 | +0,00063 | +0,02230 | +0,15162 | 5881 |
| 913 | B | 3,759273 | +4,586e-08 | +3,440e-08 | +1,147e-08 | 4451 |
| 913 | C | 3,759622 | +3,096e-07 | +3,210e-07 | +3,554e-07 | 4468 |
| 913 | D | 3,705772 | -0,00090 | -0,00090 | -0,00090 | 4536 |
| 914 | A | 3,241266 | +0,00180 | +0,03213 | +0,16450 | 5916 |
| 914 | B | 3,765591 | -1,147e-08 | -6,879e-08 | -3,440e-08 | 4422 |
| 914 | C | 3,542160 | +0,00354 | +0,01015 | +0,02962 | 4985 |
| 914 | D | 3,721046 | +0,00182 | +0,00379 | +0,00740 | 4518 |
| 915 | A | 3,239887 | +0,00193 | +0,03403 | +0,22768 | 5952 |
| 915 | B | 3,749656 | +0,00584 | +0,01534 | +0,01537 | 4491 |
| 915 | C | 3,567847 | +0,00210 | +0,00784 | +0,02695 | 5017 |
| 915 | D | 3,723035 | +0,00004 | +0,00005 | +0,00005 | 4578 |
| 916 | A | 3,258750 | +0,00179 | +0,02930 | +0,17945 | 5863 |
| 916 | B | 3,771064 | +1,032e-07 | +1,032e-07 | +1,261e-07 | 4458 |
| 916 | C | 3,738232 | +0,01129 | +0,02892 | +0,03268 | 4501 |
| 916 | D | 3,715739 | -0,00013 | +0,00030 | +0,00018 | 4631 |

![Qualidade R3 e desvio por profundidade](bpc_r3_e_deltas.svg)

## Critérios pré-registrados: colapso e estabilidade

O paper relata colapso BPC ao passar de R3 para R4 após treino com profundidade fixa. Aqui: colapso de B exige ΔR4≥1 BPC ou R4 não finito em pelo menos 3/4 seeds. C/D devem ter medianas ΔR4 e ΔR6 ≤0,1, pelo menos 3/4 seeds finitas em R3/R4/R6 e pelo menos 3/4 pares finitos de R3 contra B, com degradação mediana R3−B ≤0,1. Valores não finitos/missing não são imputados.

**B: 0/4** atingiram o critério individual de colapso. O blow-up de profundidade fixa do paper **não foi reproduzido nesta adaptação e escala**. Isso não invalida o paper. C/D podem demonstrar robustez numérica de profundidade sob os limiares definidos, mas não se pode atribuir a elas a resolução de uma instabilidade inexistente.

| Braço | Mediana ΔR4−R3 | Mediana ΔR6−R3 | Mediana degradação R3 vs. B | Seeds finitas R3/R4/R6 | Pares finitos vs. B | Passa limiares numéricos? |
|---|---:|---:|---:|---:|---:|---|
| C | +0,00282 | +0,00900 | -0,10732 | 4/4 | 4/4 | Sim |
| D | -0,00004 | +0,00017 | -0,04902 | 4/4 | 4/4 | Sim |

Contrastes emparelhados R3 (diferença de BPC, alvo menos controle):
- B − A: média +0,51586, DP 0,006396, mediana +0,51468, extremos [+0,50977, +0,52432].
- C − B: média -0,10943, DP 0,109778, mediana -0,10732, extremos [-0,22343, +0,00035].
- D − C: média +0,06443, DP 0,119559, mediana +0,06635, extremos [-0,05385, +0,17889].

A qualidade R3 do baseline residual A foi menor em BPC em 4/4 seeds frente a todos os braços da esfera. Neste orçamento, preservar a esfera e reduzir a deriva não compensou a perda de qualidade. A eventual extensão com MP-2S é um experimento distinto, não incluído nesta rodada.

## Diagnósticos geométricos

Média dos diagnósticos por seed em cada profundidade, a partir das covariâncias centradas por minibatch (não covariância global): rank de participação, fração do maior autovalor, passo angular médio do ciclo e máximo erro de norma unitária. Norma da esfera não se aplica ao braço residual. Não confundir rank de participação com contagem de dimensões semânticas. O integrador usa renormalização unitária FP32 após cada atualização; preservar norma não prova contração nem representação informativa.

![Rank, concentração, dinâmica angular e norma](diagnosticos_geometria.svg)

| Braço | Rank R3 / R6 | Fração maior autovalor R3 / R6 | Passo angular R3 / R6 (rad) | Erro máximo de norma observado R1–R12 |
|---|---:|---:|---:|---:|
| A | 6,270 / 6,776 | 0,3536 / 0,3341 | 0,1518372 / 0,0695299 | Não se aplica |
| B | 4,929 / 5,033 | 0,5272 / 0,4366 | 0,1066863 / 0,0087918 | 1.788e-07 |
| C | 2,352 / 2,805 | 0,6215 / 0,5511 | 0,2026932 / 0,0982952 | 1.788e-07 |
| D | 1,139 / 1,130 | 0,9382 / 0,9412 | 0,0671966 / 0,0272657 | 1.788e-07 |

Uma curva BPC plana pode resultar de estados quase estacionários, anisotrópicos ou concentrados. Passo angular muito baixo e rank efetivo reduzido exigem cautela: estabilidade numérica não garante refinamento útil ou raciocínio latente. Não se mediu competência semântica ou especialização por trajectórias.

## Recursos e acertos

| Braço | Bytes corretos R3, média (de 15.360) | Tempo CPU médio ± DP (s) | Pico RSS médio ± DP (MiB) |
|---|---:|---:|---:|
| A | 5903,00 | 34,49 ± 0,96 | 348,88 ± 1,80 |
| B | 4455,50 | 64,95 ± 0,62 | 362,73 ± 1,44 |
| C | 4742,75 | 65,28 ± 0,48 | 367,91 ± 2,47 |
| D | 4565,75 | 64,79 ± 0,45 | 367,04 ± 2,29 |

![Acertos R3 e recursos medidos em CPU](metricas_e_recursos.svg)

Tempos de execução concorrente e RSS por processo são descritivos, não teste isolado de desempenho/VRAM. A soma analítica de pesos, gradientes e dois momentos AdamW FP32 é 4.016.128 B (~3,830 MiB), sem ativações e runtime. Nenhuma demonstração de qualidade equivalente a um modelo denso de 4B. Nenhum ganho de VRAM ou inferência em GPU foi medido. As quatro seeds reutilizam as mesmas janelas DEV; não representam 4 conjuntos independentes.

## Revisão final de identidade ocultada

O revisor final recebeu métricas anonimizadas W/X/Y/Z; após o parecer, a identidade foi revelada: W = A residual, X = B esfera R3 fixa, Y = C esfera R2–4 balanceada, Z = D com âncora. W é o vencedor prático desta adaptação: melhor qualidade R3 em 4/4 seeds, e a ordenação de médias R3 foi W > Y > Z > X (menor BPC é melhor). Y exibiu maior variação entre seeds; Z apresentou deriva baixa, mas a concentração espectral elevada (~93,8% de fração do maior autovalor em R3) não prova colapso semântico nem refinamento útil. Todos os braços tiveram avaliações finitas até R12. Não há inferência estatística universal, nem evidência de GPU/VRAM. Não se recomenda substituir o baseline residual por esta adaptação com base nestes dados. O teste pré-registrado de blow-up do paper não disparou, então não há demonstração de que C/D curem a instabilidade original. Parecer cego separado da revisão de integridade.

## Artefatos e integridade

Relatórios terminais congelados no commit f92a0cab117e76085f18622bd18beff9969d7c7e, SHA-256 completos por arquivo/gate e digests de inicialização e sorteio no [aggregate.json](aggregate.json), que também inclui todas as 12 profundidades por seed, métricas, estatísticas, contagens finitas e testes dos critérios. Fontes e hashes do paper no mesmo agregado. Relatórios brutos em [results/](../). Regerar (sem treino): python aggregate_r19.py --results .. --output . --source-commit f92a0cab117e76085f18622bd18beff9969d7c7e --blind-file BLIND_VERDICT.md.
