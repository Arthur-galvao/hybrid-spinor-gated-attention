# R16 — avaliação cega dos quatro modelos

Um avaliador novo recebeu apenas identificadores opacos, quatro resultados por arquitetura, uma seed de descoberta separada, acertos por byte e palavra, mediana de tempo/RSS CPU e bytes estáticos FP32. Sem acesso ao repositório, identidade dos modelos ou conversa da equipe. A identificação foi revelada somente após resposta. O avaliador não executou treinamentos.

## Recomendação recebida (identidades ocultas)

- **X7, opção prática:** BPC médio 1,8830 contra 1,9386 do controle Q2 (−2,87%), menor BPC e mais bytes corretos em cada uma das quatro seeds. Tempo mediano de referência CPU 68,64 s vs 122,77 s; RSS mediana 341,05 vs 348,17 MiB. Palavras exatas 67 vs 70 (512 referências reutilizadas entre seeds).
- **M4, opção orientada a qualidade:** BPC médio 1,8655 (−3,77% vs Q2), menor BPC e mais bytes corretos que Q2 nas quatro seeds; maior média de acertos por byte. Palavras exatas 69 vs 70. Tempo mediano de referência 175,08 s, RSS 371,51 MiB.
- **Z9:** BPC 1,8674 praticamente empatado com M4, menos palavras exatas no agregado e recursos similares. M4 vence três de quatro, sem evidência suficiente para afirmar superioridade estatística robusta.

Recomendação de eventual teste em escala: X7 como candidato principal, M4 como alternativa de qualidade, Q2 como controle; não priorizar Z9. Nenhuma escala autorizada por esta avaliação. Quatro novas seeds compartilham a validação; tempos CPU concorrentes são descritivos, não prova de aceleração nem iso-FLOP. Bytes estáticos não representam toda a memória de treino. Nada prova equivalência em qualidade a um denso4B ou VRAM na RX7600.

## Revelação após resposta

| ID | Arquitetura |
|---|---|
| Q2 | Transformer v3 loop |
| X7 | Mini LFM tri-híbrido (sem Spinor) |
| Z9 | HexODE inspirado, estados A/B separados |
| M4 | HexODE inspirado, sobrescrita B→A |

A seleção prática favorece manter um **controle eficiente sem Spinor** e uma candidata Spinor de maior qualidade, não descartar a investigação geométrica. As duas arquiteturas HexODE diferem apenas na rota de estado dentro de seu par; o ganho frente ao mini tri/Transformer confunde outros elementos do grafo e custo. O objetivo de arquitetura eficiente exige comparar qualidade, FLOPs/tempo e memória de treino medida em hardware pertinente.
