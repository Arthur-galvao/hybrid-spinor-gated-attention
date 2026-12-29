# Avaliação cega de arquiteturas — TinyStories, 29/12/2026

O avaliador recebeu apenas identificadores opacos e métricas agregadas dos 15 treinos concluídos (uma seed, 614.400 rótulos, mesmos dados/validação, parâmetros próximos, compute desigual, tempo CPU descritivo). Não recebeu identidades, código, resultados históricos, hipóteses da equipe nem participou de sua discussão.

**Shortlist prática do avaliador, sem alegação de superioridade estatística: L4, R6 e Q3.**

- L4: melhor equilíbrio observado, maior acurácia por byte (61,05%) e 18/128 palavras exatas.
- R6: menor BPC (1,86145), vantagem de apenas 0,26% sobre L4.
- Q3: menor tempo CPU observado (89,84 s), aproximadamente 2,1 vezes menos tempo de referência que L4, com diferença inferior a 0,8 ponto percentual na acurácia por byte. Cronometragem compartilhada, não evidência de aceleração intrínseca.
- V9 lidera em palavras exatas, por apenas uma palavra sobre L4, com resultados inferiores nas demais métricas.

O avaliador recomenda replicação com pelo menos cinco seeds antes de escalar; nenhum teste novo foi autorizado nesta etapa. A fronteira é descritiva; uma seed e 128 continuações não permitem declarar um vencedor robusto.

## Identidades reveladas **após** a resposta

| ID | Arquitetura | BPC | Acertos byte /15360 | Palavra /128 | Tempo CPU s (ref.) |
|---|---|---:|---:|---:|---:|
| L4 | HexODE inspirado com A/B separados | 1.866359195 | 9378 | 18 | 189.51 |
| R6 | HexODE inspirado com sobrescrita B→A | 1.861448781 | 9369 | 15 | 190.48 |
| Q3 | Mini LFM tri-híbrido | 1.89445618 | 9256 | 15 | 89.84 |
| V9 | Paralelo média | 1.90196693 | 9219 | 19 | 221.39 |

A recomendação favorece investigar o efeito do gráfico iterativo mantendo o mini LFM como controle eficiente, não afirmar que a separação de estados ou a técnica Spinor é por si só responsável. As duas variantes HexODE diferem em roteamento, não em número de operações. Os pares paralelos têm benefícios mistos. O avaliador não recebeu dados por amostra; nenhuma significância inferida.
