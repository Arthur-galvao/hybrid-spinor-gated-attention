# R15: estado latente persistente vs sobrescrita agrupada

Comparação exploratória em CPU, seed1501, 250.123 parâmetros treináveis em cada braço, quatro estados de nó, duas rodadas e oito visitas ao mesmo bloco compartilhado. Não há tokens de raciocínio intermediário supervisionados, LFM3 ou reinjeção inicial. Objetivo: prever apenas a resposta final de uma cadeia de permutações. Treino 984 exemplos; desenvolvimento 488 exemplos. 600 atualizações, 7.200 respostas, 230.400 posições processadas, 57.600 visíveis e 937 registros únicos por braço. Mesmo sampler, inicialização e orçamento.

| Métrica | Persistente | Sobrescrita |
|---|---:|---:|
| Acertos livres /488 |55 (11,27%)|61 (12,50%)|
| CE global (nats) |2,155197|2,084159|
| Fácil 1 operação /40 |12|14|
| Cadeias inéditas de 2 operações /64 |1|3|
| Cadeias inéditas de 3 operações /192 |20|20|
| Cadeias inéditas de 4 operações /192 |22|24|
| Pares de ordem ambos corretos /190 |0|0|
| Grupos completos /61 |0|0|
| Pico CPU RSS (MiB) |404,195|402,332|
| Tempo de treino+avaliação (s) |122,749|122,794|

Acertos forçados em 8 estados iguais aos livres no fim; 488/488 saídas válidas. O acaso uniforme entre 8 estados é 12,5%; o oráculo iterativo aprendido das transições de um passo acerta 100%. Ambos falham o critério pré-fixado de ≥70% na calibração de uma operação. Não há evidência de benefício da persistência, mas tampouco uma conclusão sobre topologia em regime aprendido. O teste não demonstra raciocínio geral, nem comparação com CoT textual.

Memória: 250.123 parâmetros FP32 = 1.000.492 bytes; gradientes idem; momentos AdamW = 2.000.984 bytes; subtotal analítico = 4.001.968 bytes (~3,817 MiB), exclui ativações, temporários, estados escalares e runtime. Um tensor lógico de estado B12×T32×4×96 FP32 contém 589.824 bytes, não pico total. O RSS é o máximo do processo inteiro Linux (ru_maxrss, KiB/1024), inclui runtime, avaliação e checkpoints; tempo concorrente descritivo, não benchmark de velocidade. Sem GPU/VRAM medidos e sem extrapolação para 4B/8GB. Visitas a blocos compartilhados não equivalem a parâmetros densos independentes.

Recuperação: ambiente anterior caiu após 100 atualizações, sem terminal. Os pesos/checkpoints anteriores foram perdidos; o treinador foi reconstruído sob nova revisão e publicado antes do novo treino. Arquitetura, dados, inicialização e digest de amostragem exatos foram recuperados. Não se trata de continuação. Os relatórios abaixo são exclusivamente da nova execução integral. Sem novo treino, teste final, escalonamento, pesos ou dados brutos nesta publicação.

![Curvas, avaliação e memória](r15_comparison.png)
