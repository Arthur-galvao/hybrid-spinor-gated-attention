# Sete modelos pequenos na RTX 5060 Ti

Abra [o painel](results/comparacao.html) para escolher uma tarefa e ver as três rodadas. A aba de detalhes mostra se o resultado se repetiu. As imagens de [qualidade](results/qualidade.png), [aprendizado](results/aprendizado.png) e [custo](results/custo.png) também funcionam sem internet.

## O que muda de um modelo para outro

Todos começam e terminam com uma camada de atenção própria de cada ponta. No meio, repetem um conjunto de camadas com os mesmos pesos. Em cada repetição depois da primeira, recebem novamente uma parte da entrada original.

| Nome no gráfico | Como funciona o trecho repetido |
|---|---|
| Transformer em ciclos | Dois blocos de atenção e de processamento por especialistas. A ideia de repetir o miolo é inspirada em Dory e Inkling. Este é um modelo local treinado do zero. |
| Híbrido TALA | Três camadas de vetores na esfera, uma atenção com memória compacta e uma mistura de especialistas. |
| 4 sem canal direto | Quatro células por posição mantêm seus próprios vetores ao longo das repetições. Todas contribuem para uma média comum. |
| 4 com troca fixa | Além da média, cada célula recebe uma combinação aprendida das outras. Os pesos dessa combinação independem da entrada. |
| 4 ou 9 com troca dinâmica | O quanto uma célula ouve as demais depende dos seus vetores atuais. A inspiração vem das regiões do MarsMV4. |
| 9 com grupos | As nove células também formam três grupos de três. Os grupos trocam informação e devolvem o resultado às células. |

Os modelos com células mantêm estados tridimensionais por posição e por canal. A média também alimenta o contexto local de todas as células, inclusive no controle sem canal direto. O modelo com grupos é inspirado na organização em escalas do Mars. Ele não reproduz a geometria do tabuleiro de Othello. As células compartilham o processamento, diferentemente de uma rede de Transformers completos por célula.

## Como ler as tarefas

- **Inglês.** O modelo vê até 48 caracteres e tenta prever o seguinte. O conjunto [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) tem 65 símbolos. Os primeiros 900 mil caracteres alimentam o treino. O teste usa mil janelas amostradas a partir do caractere de índice 1 milhão. Janelas podem se sobrepor dentro do teste. Mais acertos e menos bits por caractere são melhores. O teste mede previsão de texto inglês nesse estilo.
- **Memória.** Cada exemplo contém oito pares de chave e valor e quatro perguntas. Os mil exemplos de teste têm duas versões com os mesmos pares e perguntas. Uma usa 16 distrações como no treino e a outra usa 64. A sequência cresce de 40 para 88 símbolos. Escolher um entre 16 valores ao acaso acerta em média 6,25%. Como valores podem se repetir, escolher o mais frequente já ajuda muito. Em caso de empate, a regra escolhe o menor valor.
- **Raciocínio espacial.** Há 2.400 mapas de treino de 9 × 9. O objetivo é marcar as casas do menor caminho. No teste, o navegador segue a casa vizinha livre ainda não visitada com maior pontuação e entra na saída se estiver ao lado. São até 45 iterações. Há mil mapas inéditos por faixa. Os caminhos curtos usam 6 a 14 passos como no treino. Os longos usam 18 a 34. O tamanho do mapa permanece igual. A regra de comparação escolhe o vizinho mais próximo do destino em distância horizontal mais vertical, sem prever obstáculos futuros. A taxa de chegada depende do modelo e dessa maneira de seguir o mapa. Ela não mede raciocínio geral.

## Como mantivemos a comparação

- Três inicializações, 42, 43 e 44. Cada tarefa treina modelos novos. Dentro de cada rodada todos recebem os mesmos lotes na mesma ordem. Os testes permanecem fixos. As medições antes, durante e depois do treino usam o mesmo conjunto sem selecionar a melhor etapa.
- Largura 80, quatro cabeças, quatro especialistas, dois selecionados por posição. A largura interna dos especialistas varia para aproximar 250 mil parâmetros treináveis. A implementação calcula os quatro e combina os dois selecionados para manter os tamanhos fixos na GPU.
- Inglês e memória usam duas repetições e 300 atualizações, com lotes de 24 e 32. Labirintos usam quatro repetições, duas passagens pelos mapas e 150 atualizações com lote de 32.
- AdamW para todos, taxa máxima 0,003, penalidade de pesos 0,01 e limite de gradiente 1. A taxa sobe nos primeiros 10%, fica estável e cai por cosseno nos últimos 20%. Pesos em FP32 com TF32 habilitado. A receita difere daquela dos resultados antigos de 140 mil parâmetros.
- Os sete treinos usam fluxos CUDA independentes na mesma placa. A duração no JSON é a do grupo, sem avaliações. A velocidade isolada usa 20 passos extras com taxa zero depois da última avaliação. O pico de memória é o aumento de alocação do PyTorch durante preparação e captura de cada treino. Exclui o ambiente CUDA e os dados comuns. Os GFLOPs por exemplo são uma estimativa parcial do `FlopCounterMode` na previsão. Operações sem contador, como várias operações vetoriais, não entram. Igualar parâmetros e exemplos não iguala tempo nem operações.
- A média usa as três rodadas. As barras de variação mostram extremos observados. Três rodadas não bastam para afirmar que diferenças pequenas são estáveis.

## Como repetir no PowerShell

Execute na pasta deste repositório com uma GPU compatível. Os dados de inglês são baixados na primeira execução e conferidos por SHA-256. As outras tarefas são geradas localmente.

```powershell
uv venv .gpu --python 3.12
uv pip install --python .gpu torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .gpu numpy==2.5.5 matplotlib==3.11.2
$env:OMP_NUM_THREADS = '2'
.gpu\Scripts\python -m unittest test_nns
.gpu\Scripts\python check_replay.py
.gpu\Scripts\python nns_run.py --quick --seeds 42
.gpu\Scripts\python nns_run.py
.gpu\Scripts\python nns_control.py
.gpu\Scripts\python maze_control.py
.gpu\Scripts\python nns_plot.py
.gpu\Scripts\python nns_report.py
```

O teste rápido grava em `smoke`. O treino completo retoma pelos arquivos já existentes em `results`. Para uma rodada nova, use uma cópia do projeto sem os resultados anteriores. Reduza `--parallel` se houver menos memória disponível. A ordem de execução e a placa podem afetar as medições. A pasta de resultados guarda as métricas e não os pesos.

O teste de repetição compara três atualizações com taxas diferentes usando os dois modos de execução da GPU. Ele verifica as perdas e os pesos finais nos 21 pares de modelo e tarefa. As três rodadas publicadas de labirintos foram executadas com o peso da classe positiva mantido em memória durante todo o treino.
