# R21 — replicação em ~1M de parâmetros

16 treinos novos e auditados (4 braços × 4 seeds). A residual Transformer R3, B esfera R3, C esfera com R2/3/4 balanceado, D C + âncora latente λ=0,1. Todos 997.568 parâmetros, MP-2S reduzido, 1.200 updates, 614.400 alvos, 3.600 ciclos, DEV Gutenberg de 15.360 alvos. Cada braço de cada seed é treinado do zero; nenhuma referência 251k substitui o baseline A.

Fonte `8b8c0e3688eff4bfc293fa70aeec743dd52fabc4`; resultados brutos `72cb9f1d6f19d74477ef9d4a4d624da9fa4c7fd5`. Método e critérios congelados em [PROTOCOL.md](../../PROTOCOL.md).

## BPC e estabilidade por braço

| Braço | R3 BPC | R6 BPC | R12 BPC | S = R6−R3 | Tempo CPU (s) | Pico RSS (MiB) | R4≥1 / não finito | R6≥1 / não finito |
|---|---|---|---|---|---|---|---|---|
| A · Transformer R3 | 3,019295 ± 0,003378; med 3,020790 (n=4) | 3,062907 ± 0,004883; med 3,062722 (n=4) | 3,193058 ± 0,006639; med 3,193766 (n=4) | 0,043612 ± 0,003154; med 0,043457 (n=4) | 437,704911 ± 9,167300; med 436,919835 (n=4) | 394,729492 ± 2,342359; med 394,558594 (n=4) | 0/4 | 0/4 |
| B · esfera R3 | 3,083682 ± 0,011226; med 3,086459 (n=4) | 3,935919 ± 0,087061; med 3,921596 (n=4) | 4,886598 ± 0,721553; med 4,686995 (n=4) | 0,852237 ± 0,085627; med 0,846309 (n=4) | 448,343565 ± 9,015926; med 448,617250 (n=4) | 412,194336 ± 1,973705; med 412,457031 (n=4) | 0/4 | 0/4 |
| C · esfera R2/3/4 | 3,113782 ± 0,006077; med 3,112274 (n=4) | 3,156646 ± 0,007351; med 3,155453 (n=4) | 3,330023 ± 0,006502; med 3,331892 (n=4) | 0,042864 ± 0,003887; med 0,043349 (n=4) | 450,583423 ± 9,253392; med 450,647448 (n=4) | 425,747070 ± 2,737714; med 425,925781 (n=4) | 0/4 | 0/4 |
| D · C + âncora | 3,100779 ± 0,012089; med 3,100890 (n=4) | 3,140881 ± 0,011185; med 3,136752 (n=4) | 3,263285 ± 0,012687; med 3,264865 (n=4) | 0,040102 ± 0,005537; med 0,040685 (n=4) | 449,481731 ± 7,494298; med 451,141706 (n=4) | 425,833984 ± 3,445343; med 425,791016 (n=4) | 0/4 | 0/4 |

**Leitura dos resultados:** C e D passaram o gate de estabilidade relativa contra B em 4/4 seeds. A redução média da deriva em relação a B foi 94,970357% para C e 95,294477% para D. A âncora não atingiu o limiar de ganho isolado de estabilidade, embora D tenha menor BPC em R3 e R6 que C em todas as seeds. A continua melhor em qualidade absoluta R3 e R6 nas quatro seeds; nenhum braço melhora do próprio R3 ao R6. B não satisfaz os critérios de colapso R4 ou de deterioração ≥1 BPC em R6, mas se deteriora progressivamente em profundidades posteriores.

A unidade BPC é bits por caractere/byte alvo; menor é melhor. ± DP amostral, n = seeds finitas. Valores de R4/R6 no quadro indicam deterioração em relação a R3, não BPC absoluto.

![Curvas](01_curvas_profundidade.png)

![Deriva](02_deriva_e_qualidade.png)

| Seed | Braço | R3 | R6 | R12 | S | R4−R3 | R12−R3 |
|---|---|---:|---:|---:|---:|---:|---:|
| 913 | A | 3,020295 | 3,064189 | 3,190272 | 0,043894 | 0,007408 | 0,169977 |
| 913 | B | 3,093342 | 4,054062 | 5,905686 | 0,960720 | 0,281072 | 2,812344 |
| 913 | C | 3,112297 | 3,159389 | 3,332123 | 0,047091 | 0,011224 | 0,219826 |
| 913 | D | 3,094907 | 3,133515 | 3,263961 | 0,038608 | 0,007761 | 0,169055 |
| 914 | A | 3,014278 | 3,057300 | 3,197260 | 0,043021 | 0,007076 | 0,182982 |
| 914 | B | 3,068467 | 3,935026 | 4,514601 | 0,866559 | 0,394774 | 1,446134 |
| 914 | C | 3,108160 | 3,151517 | 3,331660 | 0,043358 | 0,009881 | 0,223500 |
| 914 | D | 3,087125 | 3,133047 | 3,265769 | 0,045922 | 0,010909 | 0,178644 |
| 915 | A | 3,021322 | 3,061256 | 3,185076 | 0,039934 | 0,006914 | 0,163754 |
| 915 | B | 3,082109 | 3,908167 | 4,266717 | 0,826058 | 0,339998 | 1,184608 |
| 915 | C | 3,112251 | 3,149920 | 3,320645 | 0,037669 | 0,007973 | 0,208394 |
| 915 | D | 3,106874 | 3,139990 | 3,246354 | 0,033116 | 0,007923 | 0,139480 |
| 916 | A | 3,021285 | 3,068883 | 3,199623 | 0,047598 | 0,008886 | 0,178338 |
| 916 | B | 3,090809 | 3,846420 | 4,859388 | 0,755611 | 0,290700 | 1,768580 |
| 916 | C | 3,122420 | 3,165759 | 3,335663 | 0,043340 | 0,008331 | 0,213243 |
| 916 | D | 3,114209 | 3,156971 | 3,277055 | 0,042763 | 0,010422 | 0,162847 |

## Contrastes pareados e gates pré-registrados

Relativa vs B: ≥3/4 pares finitos em R3/R4/R6, ≥3/4 com S menor, mediana do S candidato ≤0,1 e penalidade mediana em R3 ≤0,1. Redução isolada: ≥3/4 favoráveis, mediana ΔS≤−0,01, com os mesmos guardas de pares finitos e qualidade R3. A mediana S candidato também consta abaixo.

| Contraste | ΔS | ΔR3 | Mediana S candidato | Pares finitos | Favoráveis | Estabilização vs B | Redução isolada |
|---|---|---|---:|---:|---:|---|---|
| C−B | -0,809373 ± 0,083526; med -0,805795 (n=4) | 0,030100 ± 0,008534; med 0,030877 (n=4) | 0,043349 | 4/4 | 4/4 | PASSOU | PASSOU |
| D−B | -0,812135 ± 0,086398; med -0,806789 (n=4) | 0,017097 ± 0,010680; med 0,021029 (n=4) | 0,040685 | 4/4 | 4/4 | PASSOU | n.a. |
| D−C | -0,002762 ± 0,004799; med -0,002565 (n=4) | -0,013003 ± 0,007413; med -0,012801 (n=4) | 0,040685 | 4/4 | 3/4 | n.a. | NÃO PASSOU |

![Contrastes](03_pares_isolados.png)

| Contraste | Seed | ΔS | ΔR3 |
|---|---|---:|---:|
| C−B | 913 | -0,913629 | 0,018955 |
| C−B | 914 | -0,823202 | 0,039693 |
| C−B | 915 | -0,788388 | 0,030142 |
| C−B | 916 | -0,712272 | 0,031611 |
| D−B | 913 | -0,922113 | 0,001565 |
| D−B | 914 | -0,820637 | 0,018659 |
| D−B | 915 | -0,792941 | 0,024765 |
| D−B | 916 | -0,712848 | 0,023400 |
| D−C | 913 | -0,008484 | -0,017391 |
| D−C | 914 | 0,002565 | -0,021034 |
| D−C | 915 | -0,004553 | -0,005377 |
| D−C | 916 | -0,000577 | -0,008211 |

## Qualidade absoluta R6 contra A recém-treinado

Exigência: mediana ΔR6≤−0,01, ≥3/4 favoráveis e finitos conjuntamente em R3/R6, guarda mediana ΔR3≤0,1. R3/R12 são descritivos. Benefício interno dos próprios loops: ≥3/4 S negativo e mediana S≤−0,01; uma curva plana não é benefício.

| Candidato−A | ΔR3 | ΔR6 | ΔR12 | Finitos | Favoráveis R6 | Gate |
|---|---|---|---|---:|---:|---|
| B−A | 0,064387 ± 0,008531; med 0,065156 (n=4) | 0,873012 ± 0,088460; med 0,862319 (n=4) | 1,693541 ± 0,721414; med 1,488553 (n=4) | 4/4 | 0/4 | NÃO PASSOU |
| C−A | 0,094487 ± 0,004597; med 0,092942 (n=4) | 0,093740 ± 0,003557; med 0,094709 (n=4) | 0,136965 ± 0,003329; med 0,135805 (n=4) | 4/4 | 0/4 | NÃO PASSOU |
| D−A | 0,081484 ± 0,009474; med 0,080082 (n=4) | 0,077974 ± 0,007802; med 0,077241 (n=4) | 0,070227 ± 0,006999; med 0,071099 (n=4) | 4/4 | 0/4 | NÃO PASSOU |

| Contraste | Seed | ΔR3 | ΔR6 | ΔR12 |
|---|---|---:|---:|---:|
| B−A | 913 | 0,073047 | 0,989874 | 2,715414 |
| B−A | 914 | 0,054188 | 0,877727 | 1,317341 |
| B−A | 915 | 0,060787 | 0,846911 | 1,081641 |
| B−A | 916 | 0,069524 | 0,777537 | 1,659766 |
| C−A | 913 | 0,092002 | 0,095200 | 0,141851 |
| C−A | 914 | 0,093881 | 0,094218 | 0,134400 |
| C−A | 915 | 0,090929 | 0,088664 | 0,135569 |
| C−A | 916 | 0,101135 | 0,096877 | 0,136041 |
| D−A | 913 | 0,074612 | 0,069326 | 0,073689 |
| D−A | 914 | 0,072847 | 0,075748 | 0,068509 |
| D−A | 915 | 0,085553 | 0,078734 | 0,061278 |
| D−A | 916 | 0,092924 | 0,088089 | 0,077433 |

| Braço | Mediana S | Favoráveis | Benefício interno R6 |
|---|---:|---:|---|
| A | 0,043457 | 0/4 | NÃO PASSOU |
| B | 0,846309 | 0/4 | NÃO PASSOU |
| C | 0,043349 | 0/4 | NÃO PASSOU |
| D | 0,040685 | 0/4 | NÃO PASSOU |

![Qualidade absoluta](04_qualidade_absoluta.png)

## Custo e estado

![Custo e diagnósticos](05_custo_estado.png)

Pico RSS e tempo decorrido são do processo CPU, não VRAM, throughput ou tempos GPU. Subtotais analíticos excluem runtime/ativações: A 41.860.352 bytes; esfera 39.383.552 bytes. Rank/concentração/ângulo são diagnósticos relativos a minibatches, não medida absoluta de variância ou semântica.

## Contexto histórico 251k (descritivo)

![Escala](06_contexto_escala.png)

Comparação histórica no mesmo DEV e orçamento de alvos, com parâmetros de arquitetura diferentes; não é lei de escala, não é controle novo, não é prova de generalização.

## Auditoria e limites

Todos os 16 relatórios terminais e 192 avaliações terminais de profundidade passaram por reavaliação exata e auditoria dos checkpoints. A primeira tentativa seed 913 sofreu reinicialização de infraestrutura após a última observação finita em 300/1.200; não havia checkpoint recuperável. Reinício explicitamente autorizado com fonte, configuração e gates idênticos desde passo zero. Checkpoints privados preservados nos marcos posteriores; nenhum retry numérico, só relatórios terminais auditados entram no agregado.

Critério de colapso R4−R3≥1 ou não finitude é distinto de deterioração tardia R6. Se o controle não atende ao critério, não se reivindica cura. Sem teste final independente, benchmark de coding, prova de pensamento latente/colapso semântico ou GPU/VRAM; adaptação reduzida dos componentes, não reprodução integral do paper. Quatro seeds emparelhadas, estatística descritiva, sem p-valores ou imputação.

[Dados completos](aggregate.json) · [Auditorias](checkpoint_audits.json) · [Revisor cego](BLIND_VERDICT.md)
