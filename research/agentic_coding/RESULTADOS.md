# Hybrid Spinor — resultados de pesquisa para agentic coding

**Ainda não existe uma arquitetura comprovadamente vencedora nem um modelo treinado capaz de resolver tarefas reais de programação.** Resultados em CPU, comparação controlada por seeds/dados quando indicada, nenhuma avaliação final usada para seleção. O objetivo é eliminar hipóteses fracas e encontrar ganhos empíricos antes de escalar.
 
## O que já foi medido
| Etapa | Intervenção | Evidência | Decisão |
|---|---|---|---|
| R1 | Sete variantes ~250k (Transformer, base Spinor, gated, local, hybrid, selective, FiLM) | 21/21 treinos, todas as 18 comparações Spinor pareadas com NLL menor; todos 0/24 exatos por run | Pareto descritivo: Transformer, base e local; não escolher por NLL isolada |
| R2 | Loss completion + ação, sem mudança da arquitetura | Proxy fácil, 2 seeds: ação irrestrita 63,50%→100%, conclusão 19/48→24/48 | Confirmado efeito no proxy explícito, não capacidade de coding |
| R2 real | Mesma loss em trajetórias de reparo reais HF | Ação irrestrita 9/837→457/837, igual à maioria; macro20% | Não transferiu para decisão real |
| R2 ponderado | CE auxiliar ponderada por frequência inversa | Macro20→21,02% em duas seeds, NLL e acurácia global piores | Rejeitado como avanço importante |
| R2 amostragem | Classe uniforme, registro de treino uniforme | Macro20→27,76%, raw54,60→30,70%, apenas duas minoritárias melhoraram | Rejeitado sob gate; sem retuning |
| R3 | Histórico causal e argumentos em workflow | Loss direcionada: ação40,38→67,75%, conclusão1/24→0/24 | Ação isoladamente insuficiente |
| R3 | 600 passos, base Spinor vs Transformer | 76,125% vs74,5% ação; Spinor NLL código −3,49%, conclusão NLL pior; ambos3/24 exatas | Tradeoff, sem vencedor |
| R3 escala | Transformer 249.681→499.185→1.001.121 parâmetros, 614.400 posições idênticas | Código NLL2,325→2,164→2,055; ação74,5→74,5→81,25%; conclusão3→5→4/24 | 1M real treinado; exact não monotônico; uma seed, sem superioridade robusta |
| R3 tokenizer | BPE512 vs byte260 em código e traces reais dev | ~47% menos posições de código, workflow R3 −0,56% real; 4 braços: BPE512 untied BPC código −3,43%, workflow +7,58%, 0/24 exatas | Não promove agentic coding; tied piora nesta triagem |
| R4 | Reparo fechado (DSL, testes ocultos só na submissão) | 2/24 modelo vs7/24 random-repair, regra/oráculo24/24 | A loss baixa não significou reparo |
| R4 | Inferência restrita por gramática/inventário, mesmo checkpoint | 2→7/24, 44→0 inválidos, custo posições3,93×, não supera random-repair | Ganho de scaffold, não de arquitetura |
| R4 | Currículo 50/50 recuperação | Mesma verba: 0/24 vs clean2/24, inválidos152 vs44 | Rejeitado; argumentos/paths não resolvidos |
| R4 | Pointer-copy aplicado a reparo fechado | Duas seeds: copy12/24 ambas, scrambled0/24 e9/24; 0 inválidos copy; operações12/12, constantes0/12 | Ganho direcional replicado em reparo fechado sintético; não SWE real |
| R4 | Reativar dispatch esparso original top2 | Expert matmul 2× menos aritmética, paridade FP32/64; ranges de CPU incluem piora | Opcional; sem prova de ganho end-to-end ou GPU |
| R5 escala | Pointer-copy 249122→501090→1000002 | Exact 19/24 nos três; baselines vanilla3/5/4, CE muito menor; 500k melhor ação/CE | 250k preserva exatidão neste proxy: não aumentar tamanho só por tamanho |
| R5 real | Transferência copy/scrambled em trajetórias HF | 300 passos: macro20% nos três; 1200: macro20–20,12%, copy arg top1 62,66% vs scramble64,65% | Sem vantagem de identidade-copy nos dois orçamentos reais; não promove |
| R6 | Memória de cópia com kernel positivo | Estado teórico 8KiB/seq; exact19→14/24, valor4→0/6, ação melhora | Rejeitado como substituto de qualidade; hipótese de memória não demonstrada em GPU |
| R5 | Causal pointer-generator para copiar argumentos | Duas seeds: cópia 40/48 exatas vs scrambled18/48; caminhos44/48 vs27; valores8/12 vs1. Mesmos 24 dev reaproveitados | Ganho de grounding replicado; técnica conhecida, escalada até1M preserva 19/24 |

Links para detalhes e gráficos: [R1](r1/observations/), [R2](r2/observations/), [R3](r3/observations/), [R4](r4/observations/), [dispatch](r4/dispatch/), [tokenização](r3/tokenizer/REPORT.md).

## Escala
Os testes de 500k e 1M são treinamento real, não só instanciamento. As dez arquiteturas com ~250M parâmetros foram **somente construídas em meta device** sem alocar pesos, não treinadas ([metadados](r5/scale/meta250m.json)). FP32 peso+gradiente+dois momentos Adam exigem ~3,73 GiB só de tensores de parâmetros/otimizador; exclui ativações, workspaces e dados. A execução atual usa CPU compartilhada. Treinar 250M substancialmente exige orçamento real de GPU e corpus ampliado, não extrapolar um smoke/contagem de parâmetros. Priorizar o menor modelo que melhora ação **e argumentos completos**; a cópia causal replicou melhor grounding a ~249k, versões 500k/1M em treinamento, medir compute/bytes e depois dimensionar.

## Proveniência
Repositório original e main preservados. CodeSearchNet MIT e SWE-at-Scale pinados; registros, atributos, arrays, prompts, pesos/otimizadores e marcadores locais **não publicados**. Licenciamento histórico arquivo-a-arquivo de trajetórias ainda não plenamente verificado. Synthetic dev é proxy, final mantido fechado. Revisão independente e checagem de hashes; tempos compartilhados apenas descritivos. Resultados negativos são parte do processo, não ocultados.


## R7 — Diagnóstico do histórico real

Mesmos 3348 registros de treino e 837 DEV alinhados por trajetória/chamada e rótulo (um único registro T512 extra excluído do treino). TF-IDF char3–5 + word1–2 balanceado, vocabulário/fitting só no treino, configuração fixa: macro recall 30,52% (T256) → **45,72% (T512)**; acurácia global 34,65% → 42,53%, ainda inferior à maioria de 54,60%. Fração de comandos anteriores reconhecidos por heurística 2,63% → 47,19%. O contexto maior contém mais issue e histórico, portanto não isola qual informação causa o ganho, nem demonstra por si só melhora neural ou execução real. [Relatório e gráfico](r7/diagnostic/README.md) · diagnóstico neural abaixo. Nenhum conjunto final acessado.


### R7 — Diagnóstico neural confirmado

Transformer de 249.681 parâmetros, seed701, inicialização idêntica, mesmos 2.400 exemplos balanceados (480 por classe; 1.426 únicos), 300 atualizações, 837 registros DEV alinhados. Apenas cinco logits para classificação de ação; não é geração livre de comandos ou avaliação de reparo.

| Métrica | T256 | T512 |
|---|---:|---:|
| Macro recall | 32,01% | 42,61% |
| Acurácia global | 33,93% | 40,38% |
| Acertos minoritários | 98/380 | 127/380 |
| CE restrita | 1,45385 | 1,27790 |
| Posições processadas | 465.600 | 1.080.000 |

+10,59 pontos percentuais de macro recall, mas 2,32× posições de entrada, não iso-compute. Quatro de cinco classes melhoraram, O piorou. No T512, o TF-IDF clássico ainda supera o neural (macro 45,72% e raw 42,53%); maioria raw 54,60%. Revisão independente das oito matrizes de confusão, hashes, amostragem e controles. Uma seed, DEV reutilizado, sem promoção de arquitetura nem capacidade real. [Relatórios e gráfico de comparação](r7/observations/neural_context/) · [Protocolo](r7/bench/CONTEXT_ACTION_PROTOCOL.md). Próximo teste: escolher informação do histórico dentro do orçamento compacto, sem olhar resultados DEV para ajustar a seleção.

## R8 — Compactação de contexto orientada ao histórico

Política determinística única, pré-registrada antes de avaliar DEV: preservar começo da issue, último comando anterior e última observação visíveis em T512, com aliases locais e ordem cronológica, dentro do limite de bytes de cada prefixo T256 original. Não usa rótulo, ID da chamada-alvo, comando-alvo nem informação futura. Mesmos 3.348 registros train e 837 DEV; controles TF-IDF char+word treinados só em train, receita fixa.

| Classificador | Macro recall | Acurácia global | Média bytes visíveis | Comando anterior reconhecido |
|---|---:|---:|---:|---:|
| T256 original | 30,52% | 34,65% | 185,03 | 22/837 |
| T512 original | 45,72% | 42,53% | 430,62 | 395/837 |
| Compactado no orçamento T256 | 49,63% | 45,28% | 145,63 | 395/837 |

Macro +19,10 pp vs T256 e +3,91 pp vs T512; redução 39,40 bytes visíveis médios vs T256. Todos os registros compactados dentro do limite original. Maioria ainda superior em acurácia global (54,60%); W piora frente a T256. A revisão independente confirma dados restaurados byte a byte após reinício, métricas e cobertura sintática. Não é teste neural, generalização ou execução de comandos. [Relatórios, implementação e gráfico](r7/packing/). Próximo: comparar redes de ~250k (Transformer e Spinor) sob o mesmo protocolo e só aumentar para 500k/1M com evidência.

### R8 — Compactação neural verificada

Mesmo Transformer seed701 de 249.681 parâmetros, mesma inicialização, 2.400 ações balanceadas, 1.426 registros únicos, 300 atualizações; avaliações sobre os mesmos 837 registros, apenas CE restrita a cinco classes.

| Diagnóstico neural | T256 | T512 | T256 compactado |
|---|---:|---:|---:|
| Macro recall | 32,01% | 42,61% | 41,34% |
| Acurácia global | 33,93% | 40,38% | 44,68% |
| Acertos minoritários | 98/380 | 127/380 | 112/380 |
| CE restrita | 1,45385 | 1,27790 | 1,20444 |
| Posições processadas | 465.600 | 1.080.000 | 465.600 |
| Posições visíveis | 457.108 | 1.058.628 | 398.487 |

Pack vs T256 +9,33 pp macro, +10,75 pp raw, CE −17,2%; mesma quantidade de posições processadas devido ao padding. Pack usa 43,11% das posições processadas de T512, macro −1,27 pp e raw +4,30 pp. A classe O piora e a maioria ainda tem maior raw (54,60%). Uma seed, mesmo conjunto DEV; nenhuma execução real de comandos ou prova de velocidade. [Relatório, dados agregados e gráfico](r8/observations/neural_packing/) · [protocolo](r8/bench/NEURAL_PACKING_PROTOCOL.md). Em seguida: campanha arquitetural em pequena escala, com controles de blocos, composição, NNT e Jester, treino de código público e benchmark semântico inédito com dificuldade calibrada.

## R9 — Triagem arquitetural pequena (incremental, ainda sem ranking)

Treinos reais ~250k em duas tarefas separadas: A, classificação restrita de ações nas trajetórias reais compactadas; B, código público CodeSearchNet MIT e workflow sintético, mesmos exemplos/posições por tarefa. Transformer packed real é referência R8; demais relatórios terminais verificados. Uma seed por tarefa, custos computacionais diferentes, sem comparação final ou promoção por loss.

| Modelo | Macro real | Raw real | NLL código | Ação workflow | Exato workflow |
|---|---:|---:|---:|---:|---:|
| Loop Transformer | 41,34% | 44,68% | 2,32495 | 74,50% | 3/24 |
| Spinor + TALA | 42,16% | 38,11% | 2,24386 | 76,13% | 3/24 |
| Spinor no_global | 29,95% | 16,25% | 2,12735 | 81,38% | 0/24 |
| Mamba-style standalone | 42,99% | 32,14% | 1,99339 | 91,00% | 0/24 |

Melhorar NLL e ação isolada não implica respostas completas melhores; nenhum vencedor. Mamba é referência simplificada, não reprodução oficial ou ganho de velocidade. Calibração DEV semântica de cinco alternativas: Transformer 7/30 fácil, 4/30 médio, 4/30 difícil (acaso esperado 6/30); geração livre 0 válidas/exatas de 8 em cada nível (piso). Sem ajuste pós-calibração. [Resultados incrementais](r9/observations/screen/) · [avaliação DEV](r9/semantic/). Novos modelos (NNT, DeltaNet, Spinor puro, combinações e Jester) continuam em treino e revisão. Ranking cego e benchmark selado ainda pendentes.

### R9 — Lote incremental 003

Seis treinos adicionais auditados; resultados de ação restrita real com a mesma amostragem:

| Modelo | Macro real | Raw real | Acertos minoritários/380 |
|---|---:|---:|---:|
| GDN2 × Spinor (decoupled) |43,79%|39,43%|126|
| GDN2 × Spinor (tied) |43,70%|38,23%|133|
| NNT Stack |43,38%|44,21%|117|
| NNT Grid4 |42,81%|36,44%|124|
| Spinor puro |20,00%|maioria|0|

NNT Stack workflow: code NLL2,24988, ação66,875%, completion CE0,53997, exato1/24. Outros braços de workflow pendentes. Não há ranking antes de comparação completa e avaliação inédita. Controle GDN pareado tem mesmos parâmetros/init e diferenças pequenas em uma seed.

Benchmark DEV adicional de continuação genuína de código (139 repos train/37 repos validação disjuntos, 36 exemplos 12 por linguagem, cinco alternativas): Transformer Go2/12, Java4/12, Python3/12, total9/36 (25% vs acaso20%). Geração livre 0 válidas/0 exatas por 8 em cada linguagem. Não prova reparo semântico e o piso de geração livre não discrimina. Sem matches normalizados de span completo no treino; 4/36 linhas-alvo genéricas reaparecem e auditoria aproximada não exaustiva. [Lote 003](r9/observations/screen/batch003/) · [Jester: hipóteses pré-resultados](r9/arch/JESTER.md). O benchmark semântico selado ainda não foi gerado.

### R9 — Lotes 004/005: NNT, Spinor puro, Jester e GDN

| Modelo (braço workflow) | NLL código | Ação workflow | Exato/24 |
|---|---:|---:|---:|
| NNT Grid4 |2,31168|67,75%|1|
| Spinor puro |2,23743|25,00%|0|
| Jester extrema |2,39457|74,38%|0|
| Jester mean control |2,40363|75,63%|1|
| GDN decoupled × Spinor |2,23059|87,63%|1|

Jester extrema vs mean, ambos 250.116 parâmetros e init idêntico: macro real43,76% vs44,28%, raw37,16% vs35,01%, minoritárias136 vs149/380, não houve ganho convincente. Na ação de overwrite sintética, extrema109/129 vs média86/129 (+17,83 pp), oposto à previsão; porém greedy exato0/4 vs1/4. Hipótese de distratores específicos permanece sem teste direto. J2/J3 são propostas não treinadas. [Apêndice Jester auditado](r9/arch/outcomes/JESTER_2026-12-29.md) · [lote 004](r9/observations/screen/batch004/) · [lote 005](r9/observations/screen/batch005/). Sem decisão de escala nem ranking selado.

### R9 — Lote 006 e continuação de código real

GDN standalone (249.968 parâmetros, sem Spinor ou atenção): macro real44,96%, raw43,13%, minoritárias132/380 e CE1,22760; workflow code NLL2,22601, ação82,875%, CE.39706, exato4/24. Contra Loop Transformer 3/24 e Spinor+TALA 3/24, sinal misto de uma seed, não promoção. GDN híbrido tied vs decoupled tem mesmos parâmetros e inicialização: ação workflow84,125% vs87,625%, CE.44541 vs.43198, exato1/24 ambos; macro real43,70% vs43,79%. [Lote 006](r9/observations/screen/batch006/).

Continuação genuína de código DEV, cinco alternativas, mesmos 36 spans de repositórios disjuntos (acaso esperado7,2/36). Modelos com checkpoint de workflow concluído, sem ajuste:

| Modelo | Exato de seleção/36 |
|---|---:|
| Loop Transformer |9|
| Spinor + TALA |14|
| Mamba-style standalone |14|
| Spinor no_global |12|
| NNT Stack |11|
| NNT Grid4 |9|
| Jester extrema |6|

Wilson 95% de 14/36 = 24,8%–55,1%; amostra pequena e demais intervalos largos. Todas as gerações livres exatas 0/24 (piso); linha UTF-8 terminada não equivale a sintaxe ou semântica correta. Resultado secundário, não ranking final nem reparo de código. [Relatórios e intervalos](r9/observations/code_span_dev/). Benchmark semântico selado ainda não gerado.

### R9 — Lote 007: composições SSM/Delta/Spinor

| Modelo ~250k | Macro real | NLL de código | Ação workflow | CE conclusão | Exato/24 |
|---|---:|---:|---:|---:|---:|
| Spinor×SSM seletivo |41,32%|2,21813|72,125%|.47177|3|
| Spinor×SSM controle de leitura |39,92%|2,22417|74,00%|.50693|1|
| Spinor Tangent |41,73%|2,23035|74,50%|.49433|2|
| Loop + Spinor + SSM + Delta |40,87%|2,24681|90,50%|.29615|9|
| Mesmo híbrido, correção aditiva |40,90%|2,29241|76,125%|.31389|11|

Híbridos integrados 249.822 parâmetros, init idêntico dentro de cada tarefa, mesmos dados/posições. Exatos 9/24 e 11/24 vs Loop Transformer e Spinor+TALA 3/24; sinal forte no pequeno workflow sintético, mas macro real não supera controles. Correção delta melhora ação e CE frente à ablação, porém tem menos comandos completos. Não atribuir isoladamente a um bloco, não alegar ganho em código real ou velocidade. SSM seletivo vs controle 249.992 parâmetros, init idêntico, melhor conclusão exata e CE, pior ação workflow. [Lote 007 auditado](r9/observations/screen/batch007/) · [composição](r9/arch/COMPOSITION_PROTOCOL.md).

Continuação genuína de código DEV adicional: Jester mean8/36, GDN decoupled8/36, Spinor puro11/36, GDN tied8/36, standalone GDN9/36. Todos geração livre exata0/24, seleção pequena/noisy, sem ranking. [Lote 002](r9/observations/code_span_dev/batch002/) · [lote 003](r9/observations/code_span_dev/batch003/). Avaliação semântica selada permanece pendente.

### R9 — Lote 008: encerramento dos 35 braços originais

GDN2 aditivo × Spinor: real macro40,81%, raw31,66%, minoritárias152/380, CE1,30130; workflow code NLL2,27422, ação80,25%, CE.46313, exato1/24. [Lote 008](r9/observations/screen/batch008/). Os 35 novos treinos originais foram concluídos (mais o controle real R8, total36 braços de18 modelos). A continuação real DEV dos últimos seis: integrado delta8/36, aditivo9, SSM seletivo/leitura12 cada, tangent10, GDN aditivo8; geração livre exata0/24 todos. [Lote 004](r9/observations/code_span_dev/batch004/) · [lote 005](r9/observations/code_span_dev/batch005/). Todos os18 checkpoints originais avaliados nesta tarefa secundária. Benchmark selado adiado para incluir a expansão solicitada.

## R10 — Expansão LFM3×Spinor e topologia NNT (em andamento)

Arthur solicitou variações da unidade híbrida Spinor:LFM3 3:1, 6:1 e 9:1 com ~250k e depois uso como célula de uma NNT. Referência LFM3 convolucional oficial (13/24 camadas do modelo original), implementada de forma independente; não é reprodução completa ou uso dos pesos oficiais. As três razões têm 250.040 parâmetros e init idêntico; o mesmo estágio Spinor é repetido 3/6/9 vezes antes de uma etapa LFM. Controle LFM conv-only250.016. A profundidade/custo varia mesmo com parâmetros iguais. Dez testes de arquitetura independentes aprovados; os oito braços do protocolo comum estão em execução, sem resultados publicados ainda. [Fonte e protocolo](r9/arch/LFM_SPINOR_RATIO_PROTOCOL.md).

A topologia NNT foi confirmada pelo usuário após apresentar uma imagem: cada quadrado é uma célula H inteira; duas NNTs de 2×2 interconectadas versus uma NNT monolítica 2×4, oito células independentes e duas passagens, com estado próprio, entrada reinjetada, propagação vertical e mensagens no mesmo token, readout médio superior. Seis variantes planejadas (três razões×duas topologias) após a bateria pura e gates individuais. Sem avaliação final até encerrar os novos testes.

### R10 — Oito treinos puros concluídos e auditados

| Modelo | Macro ação real | NLL código | Ação workflow | CE conclusão | Exato/24 |
|---|---:|---:|---:|---:|---:|
| LFM conv-only |23,24%|2,01238|38,625%|.64387|0|
| Spinor:LFM 3:1 |22,97%|2,00740|43,125%|.64095|0|
| Spinor:LFM 6:1 |22,97%|2,00363|43,625%|.64307|0|
| Spinor:LFM 9:1 |22,97%|2,01221|41,00%|.64036|0|

Três razões mesmas matrizes de confusão reais (não evidência de identidade de previsão por registro), raw24,13%, minoritárias127/380; controle raw12,90%, minoritárias34/380. Todos os oito braços terminais, mesmos exemplos por tarefa, init idêntico entre razões e verificação independente. Repetir estágios Spinor não demonstrou ganho convincente de capacidade; NLL de código melhor que Transformer não implica conclusão de comandos. [Relatórios auditados](r9/observations/screen/lfm_ratio/).

### R10 — Passgrid NNT corrigido (fonte apenas, treino em andamento)

Seis arquiteturas, exatamente249.992 parâmetros cada, oito células H independentes, duas passagens: duas malhas 2×2 interconectadas por mensagens de readout versus uma malha 2×4, três proporções iguais. Mesmos índices de parâmetros/init, sem atenção externa, entrada reinjetada a cada passagem e estado por token, acoplamento causal no mesmo token, primeira passagem idêntica e divergência na segunda. 48/96/144 execuções Spinor e16 LFM; igual capacidade não significa igual custo. Cinco testes independentes e 12 sondagens de lote B8 T128/T194 finitos, máximo observado ~1,05 GiB de RSS por processo em referência CPU, não medição de throughput. [Fonte, protocolo e testes](r9/arch/LFM_NNT_PASSGRID_PROTOCOL.md). As quatro primeiras execuções pareadas 3:1 começaram; demais razões aguardam filas. Nenhuma avaliação selada.

### R10 — NNT 3:1 e continuação LFM

| NNT 3:1 | Macro real | Raw real | Minoritárias/380 | NLL código | Ação workflow | Exato/24 |
|---|---:|---:|---:|---:|---:|---:|
| Duas NNTs 2×2 |26,36%|18,64%|81|2,09076|53,75%|0|
| Uma NNT 2×4 |26,53%|21,03%|101|2,09772|56,875%|0|

Mesmos249.992 parâmetros, init e exemplos; nenhuma vantagem de completar comandos. Uma seed. As razões 6:1/9:1 continuam em treino. [Resultados 3:1](r9/observations/screen/nnt_passgrid_ratio3/).

Continuação genuína de código DEV adicional: LFM conv-only13/36, ratios3:1 14,6:1 16,9:1 15 vs Transformer9/36 (acaso20%, amostra pequena). Todos com free exato0/24. [Relatório](r9/observations/code_span_dev/batch006/).

## R11 — Hipótese de Arthur: ramos latentes paralelos (fonte aprovada)

Arthur propôs dividir a razão serial9:1 em três caminhos×três estágios Spinor, depois fundir para uma unidade LFM. Implementação preserva exatamente250.040 parâmetros e init do serial9, três transformações ortogonais fixas de 0/±120° em pares de canais, mesmo Spinor aplicado em batch×3, resíduos retornados ao referencial comum, fusão por concordância média de cossenos (softmax temperatura.25) versus média uniforme dos mesmos ramos. A concordância não implica correção; dois ramos incorretos podem suprimir o terceiro correto. Sete testes independentes aprovados, seis sondagens B8 finitas, pico RSS393 MiB descritivo, sem afirmação de paralelismo físico/velocidade. [Protocolo e controles](r9/arch/LFM_H_PARALLEL_PROTOCOL.md) · [hipótese do Arthur e métricas](r9/arch/ARTHUR_LFM_H_CONSENSUS_PROTOCOL.md). Quatro braços puros iniciados; NNT paralela condicionada à evidência e recursos. Nenhuma avaliação selada aberta.

### R11 — Consenso puro terminado; diagnóstico latente

Mesmos250.040 parâmetros e init do serial9, quatro treinos auditados. Consenso/média real têm matriz de confusão igual à do serial9 (macro22,972%, raw24,134%, minoritárias127/380), CE1,584110/1,584633. Workflow code NLL2,014355/2,016705, ação337/347 de800, CE.640887/.640905, exato0/24 ambos. Serial9 exato0. [Relatórios](r9/observations/screen/lfm_h/). Diagnóstico agregado nos mesmos32 prefixos por tarefa: caminhos residuais realmente distintos (cosseno médio .331/.366 contra cosseno dos estados finais .874/.909), spread .445/.420, pesos efetivos2,870/2,850 de3, peso máximo .411/.416, desvio da média .089/.094. Concordância modifica pouco a fusão e não demonstra ganho semântico. Seleção code-span DEV consenso14/36, média11, serial15, free0; amostra pequena. A extensão NNT paralela não foi treinada.

### R10 — NNT 6:1 encerrada, 9:1 pausada

NNT única/dupla 6:1: real macro23,09%/25,22%, raw18,64%/24,49%, minoritárias81/130; workflow code2,09318/2,09277, ação418/419 de800, CE.599633/.599114, exato0/24 ambos. [Lote 6:1](r9/observations/screen/nnt_passgrid_ratio6/). Continuação DEV 3:1 única11/36, dupla12/36, free0. A razão9:1 foi pausada antes de qualquer treino em resposta à mudança de direção.

## R12 — Aprendizado básico e correção arquitetural

A campanha complexa foi interrompida para investigar a adequação de modelos de250k. Auditorias independentes indicam pesos efetivamente atualizados e ausência de bug crítico de índice/máscara/decodificação. As variantes conv-only tinham influência de bytes distantes praticamente nula: a simplificação omitiu SWA/GQA presentes no LFM3 oficial. Não é reprodução fiel da arquitetura tri-híbrida nem veredito geral sobre Spinor. A referência Hybrid original separa transformações de estado Spinor da atenção explícita. O benchmark final original de WikiText-2 de8.192 passos usa AdamW; NorMuon/WSD pertence ao experimento inicial, e diferenças de otimizador não foram isoladas aqui. Os resultados antigos não serão descartados, mas permanecem diagnósticos limitados.

Novo teste sintético **de linguagem simples**, vocab260/126 palavras ativas, 2016 train/368 DEV, combinações e templates disjuntos, delay4 ausente do treino; sem corpus natural nem alegação de linguagem geral. Mesmo seed901,300 passos, B8 T64, 153.600 posições processadas, 34.235 alvos válidos, 4.800 alvos de resposta. Oracle100%, chance forçada agregada30,43%.

| Modelo | Primeiro token exato/368 | Forçado/368 | Geração livre/32 | CE alvo |
|---|---:|---:|---:|---:|
| Loop Transformer |286 (77,72%)|316 (85,87%)|25|.749927|
| Hybrid Spinor original |143 (38,86%)|224 (60,87%)|14|1.094016|
| LFM mini tri-híbrido |80 (21,74%)|131 (35,60%)|12|1.566142|
| LFM mini + Spinor |58 (15,76%)|141 (38,32%)|5|1.436124|

Transformer/Hybrid: concordância40/80 vs37/80, atributo78 vs48, curto79 vs42, atraso89/128 vs16/128; templates inéditos120/184 vs55/184. Delay4 ainda difícil. Mini-LFM correto Conv→SWA→Conv→GQA, +Spinor residual mantendo ambas atenções, 249.856/249.936 parâmetros; melhora CE alvo e forçado mas reduz exato irrestrito e livre, ambos atrasos16/128. Uma seed, orçamento muito pequeno, não superioridade geral. [Protocolo e fontes](r9/language/) · [baseline, gráficos e curvas](r9/observations/language/baseline001/) · [mini-LFM e gráficos](r9/observations/language/mini002/). Cinco variantes corrigidas 3:1/6:1/9:1 e ramos média/consenso (três transformações Spinor independentes, ciclo LFM preservado, 250.096 parâmetros) em execução no mesmo protocolo; não são os modelos conv-only anteriores. Nenhum teste final aberto.

### R12 — Proporções e ramos corrigidos, linguagem simples

Cinco variantes mantêm as quatro camadas LFM (Conv/SWA/Conv/GQA) e três transformações Spinor independentes, com repetição de ciclos ou ramos paralelos. Exatos250.096 parâmetros e init idêntico, mesmo orçamento e seed901.

| Modelo corrigido | Primeiro token exato/368 | Forçado/368 | Livre/32 | CE alvo |
|---|---:|---:|---:|---:|
| 3:1 serial |61|120|9|1,60418|
| 6:1 serial |70|145|10|1,55673|
| 9:1 serial |60|136|7|1,47412|
| 3×3 paralelo média |64|137|8|1,50836|
| 3×3 paralelo consenso |78|148|11|1,55897|

Consenso melhora discretamente acertos frente à média, mas piora CE e fica abaixo de mini-LFM sem Spinor (80/368 e12/32). Não há ganho monotônico por razão; delay4 permanece4/32 em cada um. Uma seed, orçamento de treino muito curto; não é conclusão geral sobre aprendizado ou coding. [Comparativo de nove modelos, métricas e cinco gráficos auditados](r9/observations/language/ratios003/).

[NNT tri-híbrida corrigida](r9/arch/LFM3_TRICYCLE_PASSGRID_PROTOCOL.md): duas NNTs2×2 versus uma2×4, oito independentemente parametrizadas H, P2, cada Conv→SWA→3 transformações Spinor distintas→Conv→GQA. Exatos250.056 parâmetros, D32/FFN25 estreitos para manter orçamento; mesmo init entre topologias, atenção explícita em cada célula. Cinco testes independentes e B8×T64 shape finite RSS~513 MiB, não treino nem benchmark de velocidade. Gates básicos3:1 para as duas topologias aprovados. A etapa de gramática será seguida por controle de orçamento maior, separado da sessão300, e corpus público simples se disponível. Coding selado ainda pausado.

### R12 — Orçamento de 1.200 passos: aprendizado muda a comparação

Treinos novos do zero, mesma inicialização e primeiras300 amostras/digests que respectivos modelos de300, agenda LR alongada; **não é continuação e não isola somente número de passos**. Mesmo corpus sintético, 136.575 alvos next-token válidos, 19.200 tokens-alvo, 614.400 posições processadas.

| Modelo | Primeiro token exato/368 | Forçado/368 | Livre/32 | CE alvo |
|---|---:|---:|---:|---:|
| Loop Transformer |322|343|22|0,626829|
| Hybrid Spinor original |306|326|23|0,682786|
| LFM mini tri-híbrido |140|200|15|1,088784|
| LFM mini + Spinor |220|267|17|1,241092|

O Hybrid reduz a lacuna de acerto irrestrito para 16 casos e obtém 23/32 vs22/32 no conjunto livre. Atrasos: Transformer122/128 e Spinor106/128; atraso4 inédito26/32 e10/32. A inserção Spinor no mini-LFM ganha80 primeiros tokens e67 escolhas forçadas, mas CE pior; atrasos vistos94/96 vs9/96, atraso4 inédito0/32 vs5/32. O efeito de aprendizado na receita longa é importante, não vitória universal ou prova de generalização. [Curvas, gráfico curto/longo e detalhes](r9/observations/language/long005/).

NNT tri-híbrida 3:1 corrigida, uma NNT2×4 vs duas2×2, exatamente250.056 parâmetros e mesmos dados em300 passos: 36/368 vs34/368 primeiro token,113/117 forçado,2/32 livres cada, CE1,5785/1,5020. Atraso16/128 cada, sem diferença clara. Aprendizado limitado neste orçamento; não há experimento longo NNT que prove subtreino. [Relatório e gráficos](r9/observations/language/nnt004/). Razões adicionais NNT ainda não executadas neste protocolo.

### R13 — TinyStories, linguagem simples de corpus público (em treino)

Dataset [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) versão fixada f54c09fd23315a6f9c86f9dc80f725de7d8f9c64, licença CDLA-Sharing-1.0. Seleção determinística com leitura parcial limitada (6,73 MB), 2.211 histórias ASCII train/240 DEV, 1.991.367 e216.152 bytes, sem duplicatas normalizadas completas nas amostras, janelas fixas dentro de uma história; fonte/arrays e protocolo aprovados. Quatro âncoras ~250k treinam do zero com mesma amostragem614.400 alvos next-byte,1200×B8×T64; BPC e diagnóstico de continuação lexical separado (não compreensão/geração semântica). A avaliação final de coding permanece pausada.

### R13 — TinyStories terminal, quatro controles

1200 passos de treino do zero em cada modelo ~250k, exatos614.400 rótulos ASCII, mesmas janelas/validação de240 histórias, 15.360 bytes avaliados e128 continuações lexicais pré-fixadas. Uma seed912.

| Modelo | BPC validação ↓ | Bytes corretos/15.360 | Palavras exatas/128 |
|---|---:|---:|---:|
| Loop Transformer |1,9674498|8.997|12|
| Hybrid Spinor original |1,9542526|9.008|15|
| LFM mini tri-híbrido |1,8944562|9.256|15|
| LFM mini + Spinor |1,8895080|9.247|13|

Original Hybrid reduz BPC em0,67% frente a Transformer; mini family ~3,7–4%, inserção Spinor reduz0,26% frente ao mini controle mas −9 bytes e−2 palavras. Um pequeno ganho de loss, não superioridade robusta ou compreensão/coding. Maioria treino byte19,32%, palavra6/128. Tempos CPU compartilhada descritivos, sem alegação de aceleração. [Relatórios e gráficos auditados](r9/observations/tinystories/anchors001/). Cinco variantes corrigidas com razões/consenso entram no MESMO protocolo; sem treino final ou escala.


#### R13 — nove arquiteturas corrigidas em linguagem simples (TinyStories)

[Resultados e gráficos comparando as nove arquiteturas](r9/observations/tinystories/ratios002/README.md). Mesmo corpus público fixado, 1200 atualizações B8/T64, seed912, 614.400 alvos ASCII reais, 9.565 janelas únicas; validação fixa 15.360 bytes e 128 continuidades lexicais. Uma seed, parâmetros aproximadamente iguais, **não** FLOPs iguais.

| Arquitetura | BPC ↓ | Bytes corretos /15360 | Palavra exata /128 |
| --- | ---: | ---: | ---: |
| Transformer | 1.967450 | 8997 | 12 |
| Hybrid Spinor/TALA | 1.954253 | 9008 | 15 |
| Mini LFM tri-hybrid | 1.894456 | 9256 | 15 |
| Mini LFM + Spinor | 1.889508 | 9247 | 13 |
| 3:1 | **1.882345** | **9260** | 17 |
| 6:1 | 1.893605 | 9233 | 14 |
| 9:1 serial | 1.893243 | 9259 | 17 |
| Paralelo média | 1.901967 | 9219 | **19** |
| Paralelo consenso | 1.893992 | 9253 | 13 |

3:1 tem o menor BPC observado (−4,33% frente ao Transformer e −0,64% frente ao mini tri-hybrid), sem prova de superioridade robusta nem de causalidade isolada do Spinor. A ampliação 6:1/9:1 não melhora o BPC; consenso reduz BPC em 0,42% frente à média, mas piora palavras exatas. BPC é medida de previsão do próximo byte, não de competência semântica nem agentic coding. O controle mini tri-hybrid é mais rápido em CPU compartilhada; nenhum resultado de GPU. Resultados e arquivos conferidos independentemente, sem exemplos individuais, pesos ou final de código. Teste natural NNT3:1 nas duas malhas segue em separado, mantendo o orçamento de 250k.


#### R13–R14 — fechamento da reavaliação de arquitetura em linguagem

[Relatório consolidado com gráficos](r9/observations/CONSOLIDATED_REDO.md) · [avaliação cega](r9/observations/BLIND_RANKING.md) · [síntese de hipóteses da equipe](r9/arch/LATENT_BRANCH_RESEARCH_NETWORK.md).

Todos os 15 treinos TinyStories terminados e auditados no mesmo orçamento (seed912, 614.400 bytes de treino, 15.360 bytes e 128 palavras de avaliação de desenvolvimento). Seis últimos braços:

| Modelo | BPC ↓ | Bytes corretos /15360 | Palavra exata /128 | CPU s ref. |
|---|---:|---:|---:|---:|
| NNT única 2×4 |2.13564612|8685|16|1382.55|
| NNT duas 2×2 |2.13707753|8713|15|1399.11|
| HexODE inspirado, A/B separados |1.866359195|9378|18|189.51|
| HexODE inspirado, sobrescrita B→A |1.861448781|9369|15|190.48|
| HexODE H serial9 |1.873170563|9325|16|295.66|
| HexODE H paralelo3×3 consenso|1.868504989|9366|14|259.57|

NNTs aprendem mas não alcançam BPC do híbrido puro neste orçamento; comparação topológica mista e largura por célula reduzida. Core HexODE preserva atenção e transformações de representação; compara somente regra de roteamento com mesma inicialização e chamadas. Os dois melhoram BPC frente ao antigo 3:1 com mudanças de grafo/profundidade; a separação em si tem BPC ligeiramente pior (0,264%) e maiores acertos discretos. O paralelo tem BPC 0,249% menor que seu serial pareado e +41 bytes, mas −2 palavras; o contraste agrega organização paralela e fusão, não isola consenso. Tempo CPU compartilhado descritivo, sem garantia GPU / FLOPs iguais.

O revisor final recebeu somente métricas anonimizadas, excluído das conversas da equipe: shortlist pragmática de replicação **HexODE separado, HexODE sobrescrita e mini tri-híbrido**. Não é ranking robusto; recomenda novas seeds antes de escala. O Jester sugeriu preservar sinais minoritários em contrastes latentes e a equipe identificou contraexemplo de cancelamento em três vetores a 120°; hipótese não testada, distinta da proposta de lanes do Arthur. Todos os treinos autorizados concluídos. JEPA, novos diagnósticos, NNT6/9 corrigidas, escala de linguagem e final de coding não foram realizados nesta etapa. R3/R5 anteriores 500k/1M foram realmente treinados em seus respectivos proxies; 250M somente construção meta, não treino. Esta etapa está encerrada. Arthur redirecionou a próxima investigação para células NNT mais enxutas com Spinor e estados latentes persistentes, sem LFM3, na R15; nenhuma evidência da nova etapa é alegada aqui.


#### R15 — NNT Spinor sem emissão intermediária

[Relatórios, gráficos, metodologia de memória](r15/results/README.md) · [protocolo final-only recuperado](r15/composition/R15_FINAL_ONLY_PROTOCOL.md).

NNT mais enxuta: D96 e quatro estados distintos, bloco nativo Spinor + SwiGLU compartilhado (250.123 parâmetros totais), duas rodadas/8 visitas, comunicação Mars, atenções causais pré e pós. Comparação que preserva o estado de cada nó vs sobrescrita agrupada por média, sem emitir tokens intermediários antes de resposta final. Tarefa sintética de permutações não comutativas, todos oito estados em cada cadeia, 984 treino e 488 DEV, composições ≥2 disjuntas das funções de treinamento. Oráculo iterativo a partir das transições de um passo 100%; acaso uniforme 12,5%.

| Variante | Acurácia /488 | Fácil /40 | Cadeias 2 /64 | Cadeias 3 /192 | Cadeias 4 /192 | Pico RSS CPU |
|---|---:|---:|---:|---:|---:|---:|
| Persistente |55 (11,27%)|12|1|20|22|404,195 MiB|
| Sobrescrita |61 (12,50%)|14|3|20|24|402,332 MiB|

Ambas completaram 600 atualizações, 7.200 rótulos, 57.600 posições visíveis/230.400 processadas, seed1501, 937 exemplos únicos, mesmo digest; CE final 2,155197/2,084159, 0/190 pares com ambas respostas corretas e 0/61 grupos completos. Critério prévio de ≥70% fácil não atingido (30%/35%). **Não há evidência de retenção útil nem conclusão sobre topologia em regime aprendido.** Sem comparação CoT textual, não demonstra sua substituição. A recuperação após reset foi uma nova execução integral com treinador reconstruído, aprovado e publicado antes do treino; primeiros checkpoints perdidos e não combinados.

Memória: 4.001.968 B (~3,817 MiB) de parâmetros, gradientes e dois momentos AdamW FP32 em ambos, fora ativações/temporários/runtime. RSS CPU processo inteiro, não VRAM. Nenhuma demonstração de qualidade equivalente a denso4B em 8GB. Não alterar a tarefa nem escalar com base nesta evidência. R15 concluída; decisão de próximos testes a cargo de Arthur (replicação dos candidatos anteriores ou revisitar objetivo/computação latente).


#### R16 — replicação confirmatória TinyStories, NNT descontinuada

[Post-mortem NNT](r15/NNT_POSTMORTEM.md). Decisão de ROI: não abrir novos treinos NNT. [Protocolo registrado](r16/replication/PROTOCOL.md), [relatório e gráficos](r16/replication/README.md), [avaliação cega](r16/replication/BLIND_RANKING.md).

Quatro candidatos/controle ~250k, seed912 descoberta usada para seleção, não entra na confirmação. **16 novos treinos** 4 braços × 4 seeds913–916, todos concluídos e independentemente auditados; mesmos dados públicos TinyStories ASCII, 614.400 alvos por treino, dentro de cada seed mesma amostragem e validação fixa 15.360 bytes/128 palavras. O HexODE pareado preserva inicialização idêntica por seed; demais grafos diferem. Todas as ondas salvas e verificadas na branch.

| Modelo | BPC 913 | 914 | 915 | 916 | média 4 novas | SD amostral | redução média vs T |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer |1.937886|1.922855|1.951602|1.942245|1.938647|.011983|—|
| Mini LFM tri-híbrido |1.884252|1.891652|1.879594|1.876667|1.883041|.006535|2,87%|
| HexODE separado |1.850271|1.874014|1.868791|1.876700|1.867444|.011910|3,67%|
| HexODE sobrescrita |1.872651|1.865912|1.863029|1.860506|1.865525|.005239|3,77%|

Os três candidatos vencem Transformer em BPC nas 4 novas seeds. Sobrescrita vs separado: diferenças pareadas +.022380, −.008102, −.005762, −.016194; média−.001919 ± SD.016805. Não há base sólida para superioridade entre rotas. Acertos por byte médios T/mini/sep/overwrite 9098,25/9276,5/9312,5/9332,5 de15360; palavra 17,5/16,75/14,5/17,25 de128. Não replicou ganho lexical consistente. Mediana tempo CPU ref. 122,77/68,64/177,14/175,08s; RSS 348,17/341,05/371,30/371,51MiB. Pesos+grads+Adam FP32 analítico 3.994.896/3.997.696/4.001.536/4.001.536B (exclui ativações/runtime e temporários; não pico). Sem VRAM/GPU ou iso-FLOP, não equivale a denso4B.

Revisor cego novo seleciona mini tri-híbrido como ponto prático e HexODE overwrite como opção orientada a qualidade, Transformer controle; não prioriza separado dado empate de BPC e acerto lexical menor. Interpretação: evidência direcional consistente nas quatro novas seeds e mesma validação, não significância generalizável ou ganho causal isolado de Spinor. Mini sem Spinor é referência eficiente indispensável. Próxima escala depende de Arthur; não iniciada. Literatura sugerida pelo Arthur: [Tensor Programs](https://arxiv.org/html/2612.43392v1) caracteriza variabilidade/correlação em loops na inicialização; [Polyphase](https://arxiv.org/abs/2612.39608) explora estados paralelos com média de distribuições; [Wait-CS](https://arxiv.org/abs/2612.15632) investiga estados de espera; são referências e hipóteses futuras, não testes deste projeto. Não reabrir NNT/JEPA.


#### R17 — controle aditivo normalizado, replicação pareada em corpus novo

[Protocolo congelado](r17/fresh/PROTOCOL.md) · [relatório consolidado, dados e gráficos](r17/fresh/results/summary/README.md) · [agregado reproduzível](r17/fresh/results/summary/aggregate.json).

Oito treinos novos, 4 seeds pareadas 913–916, 250.096 parâmetros e mesma inicialização por seed; 1.200 updates B8×T64 (614.400 rótulos ASCII por braço). Corpus NLTK Gutenberg independente, domínio público, 1.991.367 bytes treino / 216.152 DEV, autores disjuntos, 240 janelas fixas (15.360 alvos) e 128 tarefas lexicais. Sem comparação absoluta com TinyStories/R16. O controle aditivo retém normalização S² e campo/EMA, substitui o pacote de precessão, não elimina toda geometria.

| Variante | BPC913 | BPC914 | BPC915 | BPC916 | média | SD amostral |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nativa |2.523749|2.529823|2.522604|2.524299|2.525119|.003214|
| Aditiva |2.503858|2.539463|2.521869|2.545357|2.527637|.018731|

Diferença aditiva−nativa +.002518 BPC (SD .017389; 2/4 vitórias para cada); byte 49,8730% / 49,8145%, palavras 9/128 em média nos dois. Tempo CPU concorrente descritivo 90,64/87,23s e RSS 399,35/398,74 MiB. **Nenhuma superioridade robusta demonstrada.** Revisor identity-blind preserva nativa como backbone conservador para próximo contraste de objetivo, pela margem BPC/estabilidade observada; não é superioridade estatística. Sem VRAM, ganho de escala, raciocínio ou inovação comprovada. Todos oito relatórios terminais tecnicamente auditados; nenhuma reutilização de fit R16. R18 ainda não treinada nesta etapa.


#### R18 — objetivo CE médio versus NLL da mistura de três trajetórias

[Protocolo](r18/mixture/PROTOCOL.md) · [relatório consolidado, gráficos e agregação](r18/mixture/results/summary/README.md) · [veredito cego](r18/mixture/results/summary/BLIND_VERDICT.md).

Oito treinos novos, 4 seeds pareadas, 250.096 parâmetros, mesmo corpus NLTK R17, 1.200 updates/614.400 alvos e 1.843.200 alvos por trajetórias em cada fit. Backbone conservador HexODE nativo overwrite, três fases fixas (0,±120°), pesos compartilhados e coda tied. Um bloco de representação com três transformações, oito chamadas de recorrência em batch B×K (24 execuções de lane por amostra) e uma cabeça batched (três avaliações por lane). Ambos braços avaliam exatamente a média aritmética das probabilidades, não média dos logits. Só objetivo ativo muda.

| Objetivo | BPC913 | BPC914 | BPC915 | BPC916 | média |
|---|---:|---:|---:|---:|---:|---:|
| CE médio |2.516405|2.527349|2.523817|2.519652|2.521806|
| NLL mistura |2.565281|2.595764|2.602575|2.590825|2.588611|

Diferença pareada mistura−CE +.066805 BPC (SD .012727; pior em 4/4 seeds), byte 49,9072%/48,1462%, lexical 8,5/8 de128. CPU concorrente descritivo 181,62/180,49s e RSS 496,75/497,98 MiB, sem ganho causal de velocidade ou comparação iso-custo R17. Diagnósticos no último minibatch de treino: gap Jensen .04033/.72398 nat, entropia de responsabilidades normalizada .96806/.68708, K efetivo 2.903/2.220, JSD .04503/.35106 nat. NLL mistura acentuou dispersão e concentração de responsabilidades mas piorou qualidade heldout. **Não promover objetivo mistura**; resultado empírico delimitado, não evidência de raciocínio, inovação ou VRAM/GPU. Todos oito relatórios tecnicamente verificados, veredito cego independente. Sem treino R19 nesta etapa.


#### R19 — adaptação E2-lite de componentes do Spinor Loop Transformer

[Protocolo](r19/paper/PROTOCOL.md) · [relatório consolidado, curvas de profundidade e diagnósticos](r19/paper/results/summary/README.md) · [veredito cego](r19/paper/results/summary/BLIND_VERDICT.md). Paper pin [PDF](https://github.com/evaccorp/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf). Adaptação de componentes, não reprodução integral: omitidos precessão giroscópica, Loxo/POVM, preloops destacados de Huginn e MP2S nesta fase.

16 treinos novos em quatro seeds pareadas, 251.008 parâmetros exatos cada; A residual fixo R3, B esfera/Möbius fixo R3, C mesma esfera com R2/R3/R4 balanceado, D + âncora pós-prelude .1. 1.200 updates, 614.400 bytes por fit e 3.600 ciclos core exatos, C/D 400 passos de cada profundidade. Corpus NLTK congelado, V256 e patch causal de 4 bytes, não comparar BPC absoluto com R17/R18. Avaliação terminal R1–R12 em mesmas 240 janelas, todos os 192 pontos finitos e tecnicamente verificados.

| Braço | BPC R3 média | SD | ΔR6−R3 média | CPU s | RSS MiB |
|---|---:|---:|---:|---:|---:|
| A residual |3.245533|.008864|+.029439|34.49|348.88|
| B esfera fixa |3.761396|.009191|+.003836|64.95|362.73|
| C esfera random |3.651965|.112790|+.011728|65.28|367.91|
| D esfera + âncora |3.716398|.007724|+.000810|64.79|367.04|

A vence BPC R3 em 4/4 seeds e tem menor CPU medido; C melhora B em 3/4, D em 4/4, mas nenhum supera A. Critério de reprodução de colapso em B (ΔR4≥1 ou não-finito) não ocorreu, 0/4. C/D passam baixo drift e penalidade R3, mas **não demonstram cura do colapso não reproduzido**. Diagnósticos de concentração/rank relativo e passos angulares quase nulos em B de algumas seeds não provam computação profunda útil; D concentra média 93,8% na primeira direção (rank 1,139), sem variância absoluta. Parecer cego: A ponto prático, nenhum ganho qualidade–estabilidade robusto dos esféricos. CPU descritivo, não iso-FLOP/VRAM. Etapa de arquitetura/depth concluída; eventual MP2S A/B será contraste separado condicional, não testado aqui.


#### R19 — contraste condicional do otimizador MP2S reduzido (A/B)

[Protocolo](r19/mp2s/PROTOCOL.md) · [custo sintético prévio](r19/mp2s/DRY_TIMING.md) · [relatório consolidado, gráficos, agregação](r19/mp2s/results/summary/README.md) · [parecer cego](r19/mp2s/results/summary/BLIND_VERDICT.md).

Oito treinos novos MP2S, A/B ×4 seeds, 251.008 parâmetros, configuração, inicialização, dados, draw/depth e DEV inicial exatamente verificados contra controles AdamW R19 já treinados. Mesmo 1.200 updates, 614.400 labels, 3.600 ciclos; 37/42 matrizes no MP2S, 20 tensores excluídos em AdamW original, covariâncias e contagens de hooks auditadas. §8.1/8.2 reduzida, root Newton–Schulz12/refresh4, Muon5, sem §8.3 Stiefel/W2/bridge ou GPU. Controles históricos não foram treinados de novo; checkpoints dos oito MP finitos. 192 métricas de profundidade das dezesseis execuções A/B 2×2, 96 nos treinos MP novos.

| Braço | AdamW R3 BPC | MP2S R3 BPC | δ MP−AdamW | SD pareado |
|---|---:|---:|---:|---:|
| A residual |3.245533|3.121004|−.124529|.010081|
| B esférico |3.761396|3.181227|−.580169|.008387|

Cada arquitetura melhora BPC R3 em 4/4 seeds, mediana δA−.125016 e δB−.580385, superando limiar prático pré-registrado. Interação pareada δB−δA média −.455640 (SD .010272, mediana−.457138; negativa nas quatro seeds): benefício do otimizador maior para B neste teste. Byte R3 A38,431→40,618%, B29,007→39,478%. A-MP ainda melhor BPC absoluto em 4/4. CPU AdamW→MP A34,49→96,04s, B64,95→125,11s; RSS A348,875→358,405/B362,734→369,158MiB. Não ganho de velocidade ou VRAM.

**Trade-off de profundidade:** MP A ΔR4/R6/R12 médios +.011094/+.059970/+.240930; MP B +.528119/+1.336020/+3.110143 (R12 médio6.291370, seed913=11.130989), perdas altas mas finitas, sem estados ou métricas não-finitos. Não é cura de colapso. Evidência consistente de interação otimizador–arquitetura nesta adaptação reduzida, não superioridade universal da geometria, reprodução integral do paper ou inovação original. Todos 8 relatórios MP técnicos aprovados; veredito cego e dados/limitações no relatório. Não promote B por R3 isolado; nenhum novo treino além do pré-registro.


#### R20 — profundidade variável e âncora com MP2S reduzido

[Protocolo](r19/mp2s_cd/PROTOCOL.md) · [relatório consolidado, gráficos e auditoria](r19/mp2s_cd/results/summary/README.md) · [parecer cego](r19/mp2s_cd/results/summary/BLIND_VERDICT.md).

Oito treinos novos C/D, 4 seeds pareadas 913–916; B esfera fixa R3+MP2S é controle histórico com fontes, inicialização, RNG, dados, sorteios, orçamento e DEV inicial comparáveis verificados. 251.008 parâmetros, 1.200 atualizações, 614.400 alvos, 3.600 ciclos; C/D exatamente 400 passos R2/R3/R4, D acrescenta apenas âncora diferenciável pós-prelude λ=.1. MP2S reduzido §8.1/8.2, normalização de Gram por visitas/sites reais a cada passo, gradiente compartilhado sem nova divisão pela profundidade; no total 108.000 visitas e 13.824.000 sites em cada direção por fit. Oito checkpoints finitos e 96/96 avaliações terminais novas independentemente reexecutadas com igualdade exata. Dados Gutenberg e DEV reutilizado, nenhum teste final/coding ou GPU.

| Braço | BPC R3 médio | ΔR6−R3 médio | BPC R12 médio | CPU s | RSS MiB |
|---|---:|---:|---:|---:|---:|
| B R3 fixo MP |3.181227|1.336020|6.291370|125.11|369.16|
| C R2–4 MP |3.210128|.034711|3.414740|133.52|376.68|
| D R2–4 + âncora MP |3.193811|.032493|3.307304|133.33|376.94|

C−B e D−B reduzem deriva R6 nas quatro seeds, medianas pareadas −1.303807/−1.304871 BPC, penalidades medianas R3 +.028444/+.011329; ambos passam guardas pré-registradas. C−B isola benefício material da profundidade variável. D−C tem mediana pareada de deriva −.001480, 3/4 favoráveis, abaixo da redução mínima .01; não demonstra benefício incremental material de estabilidade da âncora, embora R3 melhore 4/4 (mediana −.016819) e R12 médio seja menor. D é escolha prática entre esses braços esféricos, não superioridade geral; A residual+MP histórico ainda R3 médio 3.121004. B MP apresentou deterioração tardia R6 ≥1 BPC em 4/4, mas o critério original R4 ≥1 ou não finito ocorreu em 0/4; não é cura do colapso original. CPU/RSS descritivos ligeiramente maiores, nenhuma economia medida de VRAM, equivalência 4B, raciocínio, generalização ou novidade universal. Nenhum treino adicional além deste pré-registro.


#### R21 — replicação em 997.568 parâmetros, profundidade variável e MP2S

[Protocolo](r21/mp2s/PROTOCOL.md) · [relatório consolidado, seis gráficos e auditoria](r21/mp2s/results/summary/README.md) · [parecer cego](r21/mp2s/results/summary/BLIND_VERDICT.md).

16 treinos novos A/B/C/D ×4 seeds 913–916, 997.568 parâmetros exatos cada (D120/H6/E76, FF312/272), mesmo corpus Gutenberg congelado e DEV de 15.360 alvos. A residual Transformer R3, B esfera R3, C esfera com 400 passos de cada R2/R3/R4, D C+âncora diferenciável pós-prelude λ=.1. Todos MP2S reduzido original sem relaxar guardas, 1.200 updates, 614.400 bytes-alvo e 3.600 ciclos por fit. 192/192 avaliações terminais independentes reexecutadas exatamente e finitas, todos checkpoints/modelo/otimizador auditados. Primeira tentativa 913 interrompida por reprovisionamento do ambiente após último passo observado300; nenhuma falha numérica, sem checkpoint sobrevivente; repetição integral idêntica explicitamente autorizada, só os 16 relatórios terminais entram no agregado. Checkpoints privados nos marcos posteriores, não publicados no Git.

| Braço | BPC R3 médio | BPC R6 médio | ΔR6−R3 médio | BPC R12 médio | CPU s | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| A residual R3 |3.019295|3.062907|.043612|3.193058|437.70|394.73|
| B esfera R3 |3.083682|3.935919|.852237|4.886598|448.34|412.19|
| C esfera R2–4 |3.113782|3.156646|.042864|3.330023|450.58|425.75|
| D C + âncora |3.100779|3.140881|.040102|3.263285|449.48|425.83|

C−B e D−B reduzem deriva R6 nas quatro seeds, medianas pareadas −.805795/−.806789 BPC, penalidades medianas R3 +.030877/+.021029; ambos passam guardas de estabilidade relativas. C−B isola efeito material da profundidade variável, replicado em 4× parâmetros. D−C mediana de deriva −.002565, 3/4 favoráveis, não passa limiar mínimo .01; R3 melhora 4/4 (mediana −.012801), D é escolha esférica prática mas âncora não demonstra benefício incremental material de estabilidade. B mostrou deterioração progressiva, porém critérios R4≥1 ou não finito e R6≥1 ou não finito ocorreram ambos 0/4, não se demonstra cura do colapso. **A residual permanece melhor qualidade absoluta R3/R6 nas quatro seeds**; medianas ΔR6 B/C/D−A +.862319/+.094709/+.077241 (0/4 favoráveis). Nenhum braço demonstrou benefício interno de loops extras: S positivo em todas as seeds. CPU/RSS descritivos, sem VRAM/GPU, coding, teste final independente, significância estatística, equivalência 4B ou novidade universal. Resultado de escala não é lei de escala; sem treinos fora do pré-registro.
