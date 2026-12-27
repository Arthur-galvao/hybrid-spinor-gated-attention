# Treinos ampliados na RTX 5060 Ti

[Resultados interativos](results_v2/painel.html) · [Qualidade](results_v2/qualidade.png) · [Aprendizado](results_v2/aprendizado.png) · [Custo](results_v2/custo.png) · [Dados em CSV](results_v2/medias.csv)

## O que mudou

Recomeçamos do zero e incluímos o controle de nove células sem troca direta. A comparação tem oito modelos, três tarefas independentes e três inicializações por tarefa, 101, 102 e 103. Os testes anteriores usavam menos exemplos, dados de inglês diferentes e valores repetidos nos pares de memória. As diferenças em relação à primeira versão também refletem essas mudanças.

Cada modelo tem aproximadamente 250 mil parâmetros. O Transformer repete dois blocos no meio da rede, seguindo a ideia de Dory e Inkling em escala reduzida. As outras sete variantes usam a mesma base híbrida. Os modelos de quatro e nove células têm um estado próprio por célula, posição e canal. Todos compartilham uma média, inclusive quando se retira o canal de mensagens diretas. Os controles com e sem troca dinâmica começam com pesos idênticos nas partes comuns, para cada contagem de células. Em [EXPERIMENTO.md](EXPERIMENTO.md) estão os detalhes das arquiteturas.

## Dados por modelo e rodada

| Tarefa | Treino | Validação | Teste |
|---|---|---|---|
| Inglês | 65.536 trechos, 5.242.880 previsões | 512 trechos | 4.096 trechos |
| Memória | 38.400 sequências, 153.600 respostas | 512 sequências | 2.048 sequências em duas distâncias |
| Labirintos | 38.400 mapas | 512 mapas | 2.000 curtos e 2.000 longos |

**Inglês.** Usamos uma amostra de [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext), de Merity et al., com as divisões originais. O código confere os arquivos por SHA-256, converte o texto para 96 símbolos, substitui caracteres fora do conjunto e elimina janelas idênticas entre divisões. A amostra usa blocos de 81 caracteres sem sobreposição. Cada entrada de 80 caracteres tem como alvo o texto deslocado em um caractere. Trata-se de previsão de texto, sem medir compreensão ou diálogo.

**Memória.** Cada caso tem oito chaves distintas e oito valores distintos, seguidos de 16 distrações e quatro perguntas diferentes. Repetir a mesma resposta não pode acertar todas. O teste longo conserva os pares e perguntas e insere 48 distrações extras. O teste adicional aumenta a lista para 12 e 16 pares mantendo as mesmas perguntas e 64 distrações. São exemplos novos e não participam da seleção de pesos. O painel mostra também a fração de sequências com quatro respostas corretas. Um palpite entre os oito valores exibidos acerta 12,5% das perguntas em média.

**Labirintos.** Os mapas medem 9 × 9. O caminho mínimo tem de 6 a 14 passos no treino, na validação e no teste curto. O teste longo exige de 18 a 34 passos. Os 42.912 mapas são únicos e não aparecem no estudo anterior. O modelo aprende a identificar o caminho mínimo. O avaliador segue o vizinho livre ainda não visitado com maior pontuação e entra no destino se ele estiver ao lado. Uma regra que escolhe a direção do destino pela distância horizontal mais vertical serve de referência. Isso mede navegação espacial específica, não raciocínio geral.

## Seleção e comparação

Os modelos recebem os mesmos exemplos na mesma ordem dentro de cada tarefa e rodada. Os exemplos de memória são gerados novamente a cada rodada. Para inglês e labirintos só muda a ordem de treino. Os dados de avaliação ficam fixos. As condições incluem lote de 32, AdamW com taxa máxima de 0,002, 5% de aquecimento e redução por cosseno nos últimos 35% até 10% da taxa. Há duas repetições do bloco no inglês e na memória e quatro nos mapas. A comparação iguala dados e atualizações dentro de cada tarefa. Custo de processamento e velocidade variam.

Cada treino mede o erro na validação antes de começar e em oito intervalos iguais. O programa grava os pesos com menor erro de validação, recarrega o arquivo e confere se reproduz esse erro antes de avaliar no teste. Para labirintos, o erro dá peso 3 às casas do caminho. A medida publicada é chegada ao destino, que pode ter seu melhor valor em outro instante. O protocolo não escolhe o melhor resultado de teste.

Os arquivos em `results_v2` usam o formato `tarefa_rodada_modelo`. Cada arquivo `.pt` contém os pesos que venceram na validação. O `.json` correspondente contém os parâmetros, a curva, o momento escolhido, as métricas de teste e o custo. Os arquivos `.stress` contêm o teste adicional de memória. Os testes de velocidade usam dez passos isolados com taxa zero depois da avaliação, com o mesmo lote. A memória mede o aumento do pico de alocação do PyTorch durante a preparação do treino. O tempo do grupo exclui a avaliação. Três rodadas permitem observar variação, mas não justificam afirmar que uma vantagem pequena será estável. A quantidade de dados foi fixada antes da execução e não garante convergência.

## Desafio calibrado

Os modelos usam os mesmos pesos congelados. Aumentamos de oito para até 16 pares. Depois movemos parte das 64 distrações para dentro de pares sorteados, uma por par, entre chave e valor. Removê-las permite recuperar todas as respostas. A quantidade total de distrações permanece igual.

Em 512 exemplos de calibração, escolhemos um nível comum que aproximasse de 70% a maior média entre modelos, considerando três rodadas de cada um. A busca por intervalos guarda o nível mais próximo entre os avaliados. A configuração escolhida usou 16 pares, sete deles com uma distração interna. O teste final usa outras 4.096 sequências com quatro perguntas cada. Veja a [calibração](results_v2/calibracao.txt) e o [teste](results_v2/desafio.txt).

## Alucinação em memória

Para cada uma das 2.048 listas fazemos duas consultas com contexto idêntico, uma para uma chave presente e outra para uma chave ausente. Repetimos com 16 e 64 distrações. O modelo tem 16 saídas de valor e nenhuma saída para “não sei”. Quando é obrigado a escolher, toda resposta à chave ausente é inventada.

- **Invenção confiante** mede a fração de perguntas sem resposta que recebem pelo menos 90% de probabilidade para um valor.
- **Filtro de recusa** usa 1.024 consultas válidas separadas para estabelecer um limite por modelo, rodada e distância. O limite corresponde ao décimo percentil de confiança nessas consultas. O objetivo é responder a cerca de 90% das perguntas válidas. O filtro é externo ao modelo.
- **Invenções após filtro** mede a fração das perguntas sem resposta que passa pelo limite. **Válidas certas após filtro** divide o número de respostas aceitas e corretas pelo total de perguntas válidas. A combinação das duas medidas ajuda a ver o custo de recusar respostas.

Este teste avalia respostas sem evidência nos modelos de memória. Os modelos de inglês preveem caracteres e não foram treinados para responder perguntas factuais. Os arquivos `.missing` guardam os dois cenários. O desafio e os testes de alucinação usam CPU.

## Repetição

No PowerShell, com o ambiente CUDA descrito em [EXPERIMENTO.md](EXPERIMENTO.md), execute os comandos na pasta do projeto. A primeira execução baixa os dados de inglês e gera os mapas.

```powershell
uv pip install --python .gpu pyarrow==27.0.0
.gpu/Scripts/python.exe -m unittest test_v2 test_nns
.gpu/Scripts/python.exe v2_run.py
.gpu/Scripts/python.exe v2_stress.py
.gpu/Scripts/python.exe v2_challenge.py
.gpu/Scripts/python.exe v2_hallucination.py
.gpu/Scripts/python.exe v2_baselines.py
.gpu/Scripts/python.exe v2_report.py
```

O programa pula resultados já salvos. Para um novo experimento independente, use uma cópia sem a pasta de resultados. Para recarregar um modelo, substitua o nome pelo do arquivo desejado.

```python
import json
from pathlib import Path
import torch
from nns import build

path = Path('results_v2/mqar_101_mars9.pt')
info = json.loads(path.with_suffix('.json').read_text())
model = build(info['variant'], info['task'], info['vocab'])
model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
model.eval()
```
