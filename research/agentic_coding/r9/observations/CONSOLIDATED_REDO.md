# Reavaliação das arquiteturas Spinor: linguagem antes de coding

**Escopo:** modelos de aproximadamente 250 mil parâmetros inicializados do zero. Investigamos a hipótese do Arthur de Spinor como transformação de representação/aprendizagem dentro de uma arquitetura com atenção; incluímos LFM inspirada, proporções 3:1/6:1/9:1, caminhos paralelos com média ou consenso, e uma NNT única2×4 versus duas NNTs2×2 interconectadas. Resultados anteriores por vezes trataram a dinâmica recorrente como substituta de memória e não devem ser lidos como veredito sobre a hipótese corrigida.

**Conclusão da bateria (todos os experimentos autorizados concluídos):** há aprendizado em linguagem, não superioridade geral de Spinor. A composição corrigida3:1 teve o menor BPC entre nove modelos puros iniciais; o roteamento HexODE-inspired posterior atingiu BPC ainda menor, sem vantagem consistente de um roteamento sobre outro nem controle isolado de todas as mudanças vs puro. Ganhos frente a controles próximos são pequenos e o custo CPU varia. Hybrid Spinor original recuperou boa parte da diferença para Transformer no treino sintético mais longo. Consenso paralelo não trouxe ganho consistente frente à média. NNT corrigida teve aprendizado limitado a300 passos; no TinyStories com mais exposição ambas topologias aprenderam, mas sem vantagem consistente entre elas e BPC pior que modelos puros neste orçamento. A composição HexODE-H paralela também não superou de forma uniforme o controle serial, e ambos ficaram abaixo do core mais simples em BPC.

## 1. O que foi corrigido

- Mini LFM mantém Conv → SWA → Conv → GQA, atenção local/global. Spinor atua como representação residual, não como substituto da memória. É uma construção reduzida inspirada em LFM3, não o modelo oficial1,7B; sem pesos pré-treinados.
- 3/6/9 contam etapas executadas com três transformações independentes reutilizadas em ciclos. Paralelo média/consenso usa os mesmos tensores por tarefa, diferencia fusão. Cinco variantes250.096 parâmetros exatamente iguais, não iso-FLOP.
- NNT com oito H independentes, dois passes, capacidade/init iguais dentro do par250.056, atenção local/global em cada célula: uma2×4 vs duas2×2 interconectadas. D32 e FFN25 por célula, menor largura que backbones puros. Contraste topológico controlado só **dentro do par**.
- Mesmos dados/ordem/orçamento/objetivo por tarefa e validação independente. Na fase corrigida de linguagem deste relatório não houve treino500k/1M/250M, GPU ou benchmark selado de coding. Fases anteriores R3/R5 do projeto tiveram treinos reais500k/1M; 250M foi apenas construção/meta, sem treino. Não misturar as fases. Não prometer equivalência de compute nem velocidade física por contagem de parâmetros.

## 2. Evidências anteriores: tentativas R9, Jester e LFM-H

Os55 treinos anteriores (mais Transformer R8 já existente) usaram dois objetivos diferentes, ação real restrita e loss de código público + workflow sintético. Não demonstram programar livremente. Na primeira bateria de18 arquiteturas, Mamba básico NLL1.99339 com0/24 exatos em workflow versus Transformer2.32495 e3/24; integrado Spinor+SSM+loop+delta9/24 e controle aditivo11/24, sem ganho uniforme em ação real. Não promover exclusivamente por esse subconjunto. Os trechos de código reais ranqueados são métricas auxiliares, não execução semântica. Final de coding não aberto.

**Jester:** extremos assinados vs média assinada não trouxeram melhoria consistente. Macro ação real43,76% vs44,28%; workflow exato0/24 vs1/24. Hipótese criativa útil, evidência negativa/mista, não descoberta comprovada.

**Arthur LFM-H, primeira interpretação:** três referenciais rotacionados de pesos compartilhados mostraram diversidade residual real (cosseno0,331/0,366 e spread0,445/0,420 nos dois objetivos), mas ação do consenso modesta (2,87/2,85 ramos efetivos de3; desvio normalizado0,089/0,094). Consenso/média e serial9:1 idênticos na macro real22,97%, workflow0/24; code-span14/36 vs11/36 (serial15/36), livre0/24. Diversidade não equivale a acerto. Novas versões corrigidas preservam atenção e usam três transformações independentes; não confundir desenhos.

Grades NNT da interpretação anterior Conv/Spinor tiveram resultados fracos e mistos nos ratios3/6; ratio9 anterior não foi treinado após mudança de prioridade. Não interpretar resultados como falha da topologia corrigida.

## 3. Linguagem básica sintética — 300 passos

V260 de palavras (126 ativas),2.016 treino/368 DEV, combinações/templates retidos,34.235 rótulos válidos,4.800 alvo,153.600 posições processadas, seed901 B8/T64, AdamW/cosine e LM CE de todos os tokens válidos. Acaso escolha30,43%; maioria de palavra do treino12,5%. Livre exato requer palavra+pontuação+EOS em32 casos fixos. Transformer quase teto em atributo/frase curta, atraso4 inédito difícil.

| Arquitetura | Primeira palavra /368 | Escolha /368 | Livre /32 | CE alvo ↓ |
|---|---:|---:|---:|---:|
| Transformer |286|316|25|0,750|
| Hybrid Spinor/TALA |143|224|14|1,094|
| Mini LFM tri-híbrido |80|131|12|1,566|
| Mini LFM + Spinor |58|141|5|1,436|
| 3:1 |61|120|9|1,604|
| 6:1 |70|145|10|1,557|
| 9:1 serial |60|136|7|1,474|
| Paralelo média |64|137|8|1,508|
| Paralelo consenso |78|148|11|1,559|
| NNT única 2×4 |36|113|2|1,579|
| Duas NNT 2×2 |34|117|2|1,502|

Consenso melhor em contagens mas pior CE vs média; não superou o controle mini de forma consistente. NNTs aprendizado limitado, escolha perto do acaso, primeira palavra abaixo da maioria. Não é evidência suficiente para dizer que topologia é inadequada.

![Curvas linguagem básica](language/ratios003/01_learning_curves.png)
![Curvas por tarefa](language/ratios003/02_learning_by_task.png)
![Tarefas e atraso](language/ratios003/04_task_delay_heatmap.png)
![NNT corrigida curto](language/nnt004/learning_curves.png)

## 4. Mais exposição: quatro âncoras, 1.200 atualizações do zero

Mesmo conjunto e pesos iniciais correspondentes, primeiros300 sorteios idênticos;136.575 rótulos válidos,19.200 alvo. Cronograma LR estendido do zero: não continuação nem ablação isolada de passos. Um seed e gramática muito pequena.

| Modelo | Primeira palavra /368 | Escolha /368 | Livre /32 | CE alvo ↓ | Template inédito /184 | Atraso4 /32 |
|---|---:|---:|---:|---:|---:|---:|
| Transformer |322|343|22|0,627|140|26|
| Hybrid Spinor/TALA |306|326|23|0,683|133|10|
| Mini LFM tri-híbrido |140|200|15|1,089|52|5|
| Mini LFM + Spinor |220|267|17|1,241|85|0|

Hybrid Spinor aproxima-se do Transformer após maior exposição (306 vs322); ambos80/80 em atributo/frase curta, recuperação atrasada e CE ainda favorecem Transformer. Mini+Spinor reverte desvantagem discreta anterior (+80 primeira e+67 escolha), mas CE pior e atraso4 em piso. Evidência de diferentes curvas de aprendizagem, não mecanismo único ou superioridade geral.

![Curvas 1200](language/long005/01_long_learning_curves.png)
![300 vs1200, cronograma diferente](language/long005/02_short_vs_long.png)
![Tarefa por tarefa](language/long005/03_each_task.png)

## 5. Histórias simples: TinyStories ASCII, mesmo orçamento

Corpus público `roneneldan/TinyStories@f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, CDLA-Sharing-1.0. 2.211 treino/240 validação (1.991.367/216.152 caracteres), 6,46MB recebidos por ranges /6,73MB reservados no teto conservador, ASCII filtrado, sem duplicata exata/normalizada na amostra (não garantia corpus inteiro). 240 janelas de64 alvos (15.360 bytes) e128 continuações lexicais fixas. 1.200 atualizações seed912 B8/T64,614.400 alvos,9.565 janelas únicas, digest idêntico. BPC=CE em bits por caractere com denominador V260, sem especiais como alvos. Palavra exata é uma referência lexical selecionada; podem existir outras continuações válidas. Não é avaliação de escrita livre/semântica.

| Modelo | BPC ↓ | Byte correto /15.360 | Palavra exata /128 | CPU s (descritivo) |
|---|---:|---:|---:|---:|
| Transformer |1,967450|8997|12|148,99|
| Hybrid Spinor/TALA |1,954253|9008|15|221,75|
| Mini LFM tri-híbrido |1,894456|9256|15|89,84|
| Mini LFM + Spinor |1,889508|9247|13|102,04|
| **3:1** |**1,882345**|9260|17|174,35|
| 6:1 |1,893605|9233|14|220,48|
| 9:1 serial |1,893243|9259|17|268,93|
| Paralelo média |1,901967|9219|**19**|221,39|
| Paralelo consenso |1,893992|9253|13|240,13|
| NNT única 2×4 |2,135646|8685|16|1382,55|
| Duas NNT 2×2 |2,137078|8713|15|1399,11|
| HexODE A/B separados |1,866359|9378|18|189,51|
| HexODE B→A overwrite |**1,861449**|9369|15|190,48|
| HexODE-H serial9 |1,873171|9325|16|295,66|
| HexODE-H paralelo consenso |1,868505|9366|14|259,57|

3:1 melhor BPC entre nove puros iniciais,4,33% abaixo de Transformer. Os quatro experimentos HexODE-inspired foram adicionados depois como hipótese distinta; não comparar o gráfico anterior como se os incluísse. Comparado mini LFM tri-híbrido controle, diferença apenas0,64%, +4 bytes e+2 palavras, ~1,94× tempo CPU de referência (host compartilhado, não iso-FLOP). Não atribuir toda diferença vs Transformer ao Spinor; arquitetura e tying também diferem. 6/9 não mostram ganho monotônico. Média melhor contagem lexical, consenso melhor BPC; sem vantagem consistente. Hybrid original BPC0,67% menor que Transformer, mini inserção vs controle apenas0,26% com byte/word ligeiramente inferiores. Diferenças pequenas, um seed, sem significância comprovada.

![Curvas TinyStories](tinystories/ratios002/01_learning_curves.png)
![Métricas finais separadas](tinystories/ratios002/02_terminal.png)
![Qualidade e custo descritivo](tinystories/ratios002/03_tradeoffs.png)

**NNT natural:** ambas aprendem (BPC inicial~8,03→~2,136) e palavras16/15 acima da maioria6/128. Diferença BPC0,067% a favor da única, múltiplas +28 bytes e única +1 palavra: não há vantagem topológica consistente. Ambas BPC pior que puro3:1, capacidade fragmentada D32/FFN25 por célula e profundidade executada maior. Não é veredito universal NNT; contraste controlado dentro do par. CPU de referência ~23min por braço, não iso-FLOP. Nenhum ratio NNT6/9 foi treinado na arquitetura corrigida.

![Curvas NNT natural](tinystories/nnt003/learning_curves.png)
![Terminais NNT natural](tinystories/nnt003/terminal.png)

## 6. Recomendação e fronteira atual

Não há top3 robusto, mas há três candidatos que eu levaria a uma **replicação**: (1) HexODE-inspired overwrite pelo menor BPC observado (1,861449), (2) HexODE-inspired A/B separados pelo melhor número de bytes e forte word18 (controle de roteamento), (3) Spinor3:1 corrigido pelo bom compromisso entre perda/word e menor profundidade. **Conservar mini tri-híbrido e Hybrid Spinor/TALA como controles**, não excluí-los por ranking: mini tri é mais barato em referência CPU e original Hybrid aproxima-se de Transformer no treino maior. Mini inserção individual é ablação útil. Nenhuma dessas escolhas é promoção comprovada; os ganhos próximos são pequenos e faltam várias seeds/intervalos pareados. Média/consenso e maiores profundidades não recebem promoção automática. Se o critério principal for custo do protótipo, mini tri-híbrido é alternativa preferível; se for BPC puro, overwrite lidera. Repetir seeds e dados maiores antes de escalar, controlar atenção/otimizador e não escolher só por loss. Nenhuma prova de VRAM ou aceleração GPU. O par natural NNT completou a comparação controlada dentro da topologia; largura por célula estreita. Não executar ratios NNT6/9, H paralelo em NNT ou coding final sem nova decisão. Escala500k/1M/maior da arquitetura corrigida sujeita à revisão do Arthur; nenhuma ocorreu nesta fase de linguagem.

## 7. Direção HexODE indicada pelo Arthur

O repositório [HexODE na revisão e62e94a](https://github.com/evaccorp/HexODE/tree/e62e94ab0b183ff630d902e62c436748659ec076) apresenta uma arquitetura de aproximadamente175,8 mil parâmetros e dinâmica iterativa em jogo Hex, com mecanismos locais/globais acoplados. O monógrafo/README reporta comparativos próprios em condições específicas (S7 supervisionado com orçamento de bytes comparável, solver/treino comuns):54/64 para KataHex,56/64 LoopedViT e61/64 ConvNeXt; resultado RL9/64 frente a um modelo maior, sem alegação de recorde geral. Relata S² puro mais fraco na primeira etapa, perda+2,1087 ao remover atenção e raio espectral amostral inferior a0,82 em16 tabuleiros — não estabilidade universal. É evidência de jogo específico, não de linguagem. Hipótese relevante: acoplamento local/global e estabilidade iterativa podem favorecer aprendizado, não substituir atenção.

Arthur autorizou uma **nova comparação pareada inspirada** em HexODE (A/B separados vs sobrescrita B→A na atualização local, pesos iniciais e capacidade iguais, duas passagens, atenção causal preservada), no mesmo TinyStories e orçamento. Não é reprodução do modelo/treino HexODE nem evidência derivada de seus pesos. Ambos executaram os mesmos250.096 parâmetros e614.400 alvos ASCII: A/B separados BPC1,866359,9378/15.360 bytes,18/128 palavras; sobrescrita B→A BPC1,861449,9369 bytes,15 palavras. Dentro do par, CE menor na sobrescrita e contagens discretas maiores na separada, diferença pequena e mista. Ambos BPC abaixo de3:1 corrigido, mas mudanças de localização da representação, duas passagens e recorrência impedem atribuir esse ganho ao roteamento isolado.

![Curvas HexODE inspirado](tinystories/hexode_core003/learning_curves.png)

Arthur também pediu fundir a ideia dos três caminhos com essa dinâmica: nove etapas seriais vs três caminhos × três transformações e consenso, mesmos três módulos aprendidos e downstream A/B separados, exatamente250.096 parâmetros. É uma comparação conjunta de profundidade paralela+fusão, não ablação isolada de consenso. Ambos completaram os mesmos614.400 alvos: serial9 BPC1,873171,9325 bytes e16/128 palavras; paralelo consenso BPC1,868505,9366 bytes e14 palavras. Paralelo BPC0,249% menor e +41 bytes, porém −2 palavras; tempo CPU referência295,66→259,57s (−12,2% descritivo, não iso-FLOP ou GPU). Ambos BPC pior que core3-stage overwrite; aumento de profundidade/fusão não trouxe vantagem uniforme. Nenhum terceiro braço ou JEPA, nenhum teste extra.

![Curvas HexODE-H](tinystories/hexode_h004/learning_curves.png)
![Comparação terminal HexODE-H](tinystories/hexode_h004/terminal.png) Não alterou o NNT já completado nem autoriza escala/coding final.

## 8. Visão consolidada dos 15 modelos TinyStories

Todos inicializados do zero no mesmo protocolo ASCII, seed912,1.200 passos,614.400 alvos; a gramática sintética é uma experiência separada, não entra na média. 11 modelos no teste sintético curto,4 âncoras no novo treino sintético longo,15 TinyStories (30 treinos corrigidos ao todo), além dos55 treinos anteriores exploratórios. Uma seed por arquitetura/tarefa; resultados completos e auditados, nenhuma avaliação final selada ou escala.

![Comparativo terminal dos 15](consolidated_graphs/01_terminal_bpc.png)
![Curvas dos principais grupos](consolidated_graphs/02_bpc_curves_by_family.png)
![Perda e palavras exatas](consolidated_graphs/03_loss_word_tradeoff.png)

**Próxima decisão:** Arthur revisa o resultado antes de qualquer escala ou nova hipótese. Não provar memória, raciocínio, confiança, causalidade de consenso, velocidade GPU, ou superioridade geral a partir de pequenos ganhos agregados. A evidência de diversidade latente anterior e a comparação H atual sugerem que convergência angular sozinha não basta. Futuro estudo só com nova aprovação: controlar contribuição preditiva por ramo e energia/escala, com ablação apropriada. Nesta bateria não foram realizados esses probes novos nem regularizadores. O Jester propôs separadamente preservar contraste/dissenso via dois resíduos contrastivos; é **hipótese especulativa não testada**, distinta de extremos vs média (teste anterior) e dos três caminhos do Arthur (testados aqui). O grupo Theorist/Experimentalist/Skeptic/Scout/Jester discutiu a cautela sobre cancelamento, diversidade angular e intervenções pareadas, em [LATENT_BRANCH_RESEARCH_NETWORK](../arch/LATENT_BRANCH_RESEARCH_NETWORK.md). Não há alegação de contribuição preditiva de cada caminho sem teste.

A avaliação de ranking independente com nomes ocultos será anexada pelo responsável após revisão final. As recomendações qualitativas acima são hipóteses de replicação, não ranking robusto nem autorização de escala.

![Tempo CPU descritivo dos 15](consolidated_graphs/04_cpu_time_descriptive.png)
