# R3 tokenizer: byte vs byte-level BPE pequeno (diagnóstico agregado)
**Resultado:** vocabulário 512 é a primeira hipótese de alto ROI no tamanho tiny. Reduz aproximadamente 47% das posições de corpus dev, melhora cobertura de contexto, tem custo denso de head por byte praticamente empatado. Não é evidência de melhora de qualidade, tempo real ou capacidade agentic coding. BPE 1024+ tem tradeoff substancial de embedding/head no orçamento de 250k.

## Protocolo e verificações
- Código executável local `measure.py`, métricas `aggregate.json`; tokenizers 0.22.1 isolado, RAYON/OMP 1 thread, nice 15, sem treino de modelos. Não persistimos tokenizer, vocabulário aprendido, merges, texto ou IDs tokenizados (poderiam conter elementos do corpus). Não publicar os insumos locais.
- HFs R1 code train e R2 approved compact real traces train_512 apenas. SHA256 de arrays R1 validado contra code_stats, quatro arquivos train/dev R2 512 contra reviewer approval. Cada trace JSONL reconstruída exatamente para NPY. Frames explícitos por registro (BOS/EOS); R2 prompt/target separados, nunca BPE atravessa fronteira, SEP explícito igualmente contabilizado na baseline deste experimento (um token adicional comparado ao antigo array do trainer R2).
- Treino BPE em amostra de registros completos com shuffle determinístico seed 20261229: R1 1.199.974 B/1.137 registros; R2 1.199.791 B/2.504 registros. 2.399.765 bytes totais. Exclusão preventiva dos repos code-val e trajectory-dev de ambos os conjuntos de treino; overlap cruzado detectado zero. Antes do fit, lemos apenas metadata de repo dev (sem usar payload no treino). Todos os quatro tokenizers fitados antes de avaliar a carga dev.
- UTF8 não é requisito de reversibilidade: bijeção byte b→U+0100+b, BPE sobre sentenças separadas por frame (e por SEP), min_frequency=2, max_token_length=16 bytes, sem normalizador, truncador ou pretokenizer que destrua informação. Alfabetos 256 bytes e IDs remapeados para reservar 256 PAD/257 BOS/258 EOS/259 SEP; aprendidos >=260. Teste de todos bytes em ambas direções, dados binários não UTF8 e 600 code-dev +837 trace-dev registros com roundtrip byte a byte para cada BPE. Todos passaram. Sem loops cruzando documentos. Tempo de fit ~2.76–5.14s por vocab (não throughput modelo).
- Nenhum final/proxy-final, SWE-bench ou official validation foi acessado. Os dev são estimativas de compressão, não validação de eficácia de modelo. Não há garantia de ausência universal de near-dup/benchmark, dependemos dos protocolos R1/R2 + filtro de repo.
- V=260 baseline igual byte + quatro especiais. A BPE independente por vocab usa tokenizers nativo; não alegamos bitwise determinismo multi-plataforma sem validar novamente. Sem publicar merges, não temos artefato que impeça diferenças de tie-break em nova execução.

## Resultados de compressão e contexto
Posições/byte incluindo frame; quanto menor melhor. Cobertura é prefixo do payload que cabe na janela por registro, não número de tokens previstos corretamente. 600 heldout code / 462.856 bytes e 837 heldout trace / 400.213 bytes.

| Vocabulary | Code positions/byte | Trace positions/byte | Trace target positions/byte | Code registros inteiros cabem 512 | Trace registros inteiros cabem 256 |
|---:|---:|---:|---:|---:|---:|
|260|1,00259|1,00627|1,00000|49,00%|0,96%|
|512|0,52851|0,52622|0,47787|77,17%|41,94%|
|1024|0,42796|0,40423|0,34897|82,67%|99,40%|
|2048|0,35988|0,31676|0,27024|88,00%|99,88%|
|4096|0,30519|0,26298|0,22912|90,83%|100,00%|

- 512 dá -47.3% posições code e -47.7% trace vs 260 (1.90–1.91× menos posições), e -52.2% posições target. Em janela 256, % bytes do prefixo code 32.1→51.7; trace 53.3→96.8. p95 de comprimento em posições code 2278→1157; trace 500→289.
- 1024 dá -57.3% code e -59.8% trace; janela 256 payload trace 99.96%. 2048 e 4096 aproximam 100%. Note os traces já foram truncados a 512 bytes pelo pipeline R2, portanto isso mede cobertura **desses traces compactos**; não demonstra long-context em sessões completas.
- Atenção full, a custo por posição fixo: trabalho de pares para a mesma sequência de bytes idealmente ~c², 512 c=0.527/0.523, logo ~27–28% dos pares (não medição de tempo); recorrência/projeções lineares ~c. Janelas fixas em tokens enxergam mais bytes; equivalência de contexto em bytes requer ajustar T/W por tratamento, assim como comparar bytes do corpus já truncado. Não confundir menos posições com menos informação.

## Capacidade de parâmetros
Embeddings e matriz de logits d×V cada. Valores abaixo são parâmetros dessas matrizes (tied/untied), excluem bias, norms e todo o core. Os builders R1/R2 usam literalmente `tied_embeddings=False`, portanto coluna após '/' é a relevante. d segue fórmula atual sqrt(P/250k) com cap 1536, não promete configuração final factível em 250M.

| Parâmetros alvo, d | V260 tied/untied | V512 tied/untied | V1024 tied/untied | V2048 tied/untied | V4096 tied/untied |
|---|---:|---:|---:|---:|---:|
|250k,80|20.800/41.600|40.960/81.920|81.920/163.840|163.840/327.680|327.680/655.360|
|500k,112|29.120/58.240|57.344/114.688|114.688/229.376|229.376/458.752|458.752/917.504|
|1M,160|41.600/83.200|81.920/163.840|163.840/327.680|327.680/655.360|655.360/1.310.720|
|250M,1536|399.360/798.720|786.432/1.572.864|1.572.864/3.145.728|3.145.728/6.291.456|6.291.456/12.582.912|

Untied V512 usa 32.8% dos parâmetros já em 250k vs 16.6% do V260. V1024 tomaria 65.5%; V2048 impossível neste d, e o builder talvez reduza d ou MLP, criando confound. Em 500k, V1024 toma 45.9%; em 1M 32.8%. V4096 somente é razoável com tying ou orçamento maior, não como padrão. Tying pode mudar qualidade e deve ser ablação independente.

## Custo do LM head e teto de compute
Em d fixo, dense logits forward custa ≈2dV por posição. Para o mesmo número de bytes, razão f_head ≈ c·V/260, com c a razão de posições (incluindo frames). Se head era fração f do custo total do byte baseline e restante core escala linearmente com posições, total ideal ≈ c·[(1−f)+f·V/260]. Isto implica break-even no head fraction f < (1/c−1)/(V/260−1); não inclui mudança de largura, treino softmax/attention, hardware, kernels. Se a perda é apenas target mas computa logits sobre prefixo inteiro, o compute ainda depende de todas as posições; head seletivo pode alterar resultados.

| V | Head FLOPs/byte code relativo | Head FLOPs/byte trace relativo | Break-even f (code / trace) |
|---:|---:|---:|---:|
|512|1,038×|1,030×|92,6% / 94,1%|
|1024|1,681×|1,582×|45,7% / 50,7%|
|2048|2,827×|2,480×|26,0% / 31,7%|
|4096|4,796×|4,117×|15,5% / 19,2%|

Head somente target em R2, V512 ≈0,941×, V1024≈1,374×. Desempenho real precisa sincronizar profiler e registrar tempo/byte, pico alocação e quantidade de posições; não inferir aceleração do modelo a partir da tokenização.

## Recomendação e ablações futuras
1. R3 próximo treino: V260 e V512, mesmos dados/prefixos/bytes de supervisão, d_n (fixo) se possível e FFN compensado para iso-parâmetro; além do run iso-estrutura com mais parâmetros, para isolar perda de core. Se quiser tying, executar byte tied primeiro como controle. No vs token-count pareado, treinar mesma #bytes em ordem das mesmas janelas; avaliar também orçamento FLOP pareado separadamente. R2 prompt/completion segmentadas, SEP no modelo para garantir que os IDs de prompt não mudem quando target futuro é revelado; testes de máscara e decode obrigatórios.
2. Compare **bits por byte** / NLL por byte alvo, nunca loss por token entre tokenizers. Use task/action correctness por string decodificada e tool args, não exact-match IDs. Congele o fim de janela em bytes para comparação principal, e use janela de igual número de posições para medir cobertura de contexto secundária.
3. V1024 só se V512 passa e o modelo sobe para 500k/1M (comparar capacidade do head e core). 2048–4096 têm potencial em 250M, mas antes precisa amostras novas/maiores permitidas e avaliação de OOD/código multilíngue. Corpus/masks distintos de test cego; não adotar automaticamente melhor compressão.

**Arquivos seguros para revisão:** measure.py, aggregate.json, REPORT.md. Nenhum tokenizer, merges ou IDs de dev/train salvos. Sem exposição de corpus, sem comandos de trajetórias executados, sem modelos treinados.

## Reprodução local sem dados publicados

Dependências: Python 3.12, NumPy e `tokenizers==0.22.1`. A partir do diretório da rodada 3, depois de reconstruir localmente os dados autorizados e a aprovação R2, executar:

```sh
python tokenizer/measure.py --r1-data ../r1/data --r2-data ../r2/data --output tokenizer/aggregate.replay.json
```

Na árvore de trabalho em que as rodadas se chamam `spinor-r1`, `spinor-r2` e `spinor-r3`, usar respectivamente `../spinor-r1/data` e `../spinor-r2/data`, ou omitir ambos para detecção de irmãos. O script só lê os arquivos de treino/dev e proveniência autorizados, verifica seus hashes e falha se não estiverem disponíveis. Não baixa corpus, não acessa finais/validação oficial, não serializa tokenizers ou merges e não escreve nos diretórios de dados. A saída é criada exclusivamente sob um nome novo, para preservar o agregado original. Não inclua dados locais, JSONL, NPY, tokenizers/merges ou dependências baixadas na publicação.

### Adendo de auditoria de proveniência (sem repetir fits)

O agregado histórico contém os seis hashes dos arrays/JSONL de treino/dev usados originalmente; todos foram conferidos novamente. O hash dos arquivos R1 de atribuição de repo não havia sido registrado no verificador inicial. Acrescentamos dois pins agregados retrospectivos, sem publicar linhas de atribuição:

| Split R1 | Registros/frames | Repos | SHA256 do JSONL de atribuição | SHA256 da sequência de URLs, já registrado por R1 |
|---|---:|---:|---|---|
| train | 2400 | 139 | `9c54e5b7ba3a2010f93fe63fb68aa7884ce857b0b4eeddd50ba2ee1603d81540` | `513f1899fcce4906329a4bfc8b489b56e33c32da9af9bca18195ebfd4cd29f3b` |
| val | 600 | 37 | `052943044026c5c412974f3f121ae9eac209c74cc807b42a427f54b53d5afcb0` | `3b9d3e9fa140001d03493152495eb97bf44317c16c0ebb0320965c17c2453e58` |

O script agora exige identidade integral dos JSONLs (pins acima), verifica sequência de URLs contra o digest de proveniência R1 já existente, alinhamento de frames BOS/EOS e contagem de registros/tokens/repos, consistência do repo com a URL GitHub, formato de SHA por registro e ausência de repos em comum entre os splits R1. Qualquer divergência interrompe o replay antes de treino BPE. Os metadados de arquivo observados eram anteriores ao fit original; os digests de URL preexistentes concordam integralmente, todos os seis hashes históricos concordam e a seleção determinística reproduz o mesmo agregado de amostras por domínio. Isso não equivale a ter registrado os dois hashes completos novos no instante do experimento original. Nenhum fit foi refeito. O `aggregate.json` histórico permanece byte a byte inalterado; um replay futuro incluirá os dois hashes extras.

O teste de portabilidade criou duas árvores temporárias vazias, com nomes `r1/r2/r3` e `spinor-r1/spinor-r2/spinor-r3`; ambas resolveram os irmãos corretamente. Seis tentativas de saída dentro dos diretórios de entrada ou sobre arquivo existente foram rejeitadas. Os testes não acessaram dados finais.
