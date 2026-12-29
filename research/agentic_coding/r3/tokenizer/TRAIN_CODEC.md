# Codec R3 para experimentar Byte260 vs BPE512
Biblioteca `train_codec.py` e testes `test_train_codec.py`; independente do treino de modelos. Integração futura com o treino R2/R3, ainda não executada.

## API e invariantes

- `fit_approved(260)`: byte codec sem ler dados; `fit_approved(512, r1_data=..., r2_data=...)`: refit BPE em memória nas amostras train-only aprovadas, com os hashes, contagens, exclusão cruzada por repo e amostragem determinística de `measure.py`. Confere os hashes históricos e os pins retrospectivos de atribuição; reprova ausência de aprovação R2 ou mudança no agregado da amostragem. Não abre dados finais ou validação oficial. Lê hash/frames e metadados dos splits dev para a verificação e exclusão de repos; nunca usa seu payload no BPE. BPE do treino aqui difere propositalmente do diagnóstico previo: cada completion é dividida entre byte inicial de ação e seu restante **durante o fit e encode**.
- Vocabulário 260/512, IDs byte 0–255; PAD=256, BOS=257, EOS=258, SEP=259; aprendidos >=260. `encode_code(codec, b)` → BOS+encode(b)+EOS. `encode_agent(codec, prompt, completion)` → BOS+encode(prompt)+SEP+raw_action_byte+encode(argument_tail)+EOS. Ações válidas R,W,T,S,O; argumentos podem ser vazios. Nenhuma fusão entre prompt/ação/tail/frames/documentos. `encode_prefix(codec,prompt)` independente do futuro. `decode_record` retorna exatamente bytes originais. `EncodedRecord.byte_lengths` dá o comprimento original de cada posição (frame=0).
- `batch_records(records, context)`: `context` = comprimento x/y deslocados, portanto o record completo pode ter context+1 IDs. Cada registro sua linha, padding só à direita, não concatena documentos; se não couber, dá erro (não truncar/descarregar silenciosamente). Arrays x/y int64 e masks bool: valid (todos os targets até EOS), payload (sem frames), completion (ação/argumento e EOS, sem prompt/SEP), completion_payload (ação/argumento), action (uma posição). target_bytes exato por y. Na avaliação de próxima ação, o ID correto é ord(ação) e não token BPE que misture a chamada.
- `same_record_indices(n,limit,seed)` seleciona índices fixos sem depender do codec. `matched_records(rows, codecs, context, indices=...)` aplica os mesmos índices e bytes para cada braço; falha em overflow de qualquer braço, valida roundtrip. Contexto igual em posições e em bytes deve ser reportado separadamente. Usar estas mesmas janelas em todos os braços tied/untied, com splits e ordem de treino congelados.
- `normalized_bpb(nll,batch,scope="completion",include_frames=False)`: nll natural-log por posição y, **não ponderado**. Soma nats/(ln(2)×bytes originais de payload do objetivo). Com frames=true: EOS entra no numerador do completion; SEP/EOS entram no numerador de all. BOS nunca target, PAD nunca conta, frames têm zero bytes no denominador. Reportar tanto versão payload-only quanto framed, explicitar convenção. Auxiliary action loss não entra no BPB. Não calcular média de médias por registro: agregue sum_nats e original_payload_bytes de batches antes da divisão.
- `resume_identity()` é o objeto **completo** de identidade para comparar checkpoint/replay, não apenas `mapping_digest()`. Inclui arquitetura do codec, versão e hash do código do codec, layout explícito de IDs e segmentos, tamanho do vocab, hash da tabela de IDs→payload e, para BPE, SHA256 da serialização nativa completa (calculada em memória, descartada sem exportar; inclui ranks/ordem das fusões e configurações de normalizer/pretokenizer/etc.), versão tokenizers e hash do código de fit. A identidade byte tem digest nativo nulo e é estável sob código/layout iguais, independentemente do modelo nativo. Ao retomar, comparar os objetos inteiros e rejeitar divergência; também fixar pesos/config/versão da arquitetura **do modelo**, que são responsabilidade do trainer. Nenhuma tabela, serialização ou merge integra a identidade. Refits não thread-safe simultaneamente no mesmo processo (helper de proveniência configura caminhos por execução e restaura globals).
- `action_token_metrics(codec, predicted_id, expected_action)` distingue `raw_action_token_valid/correct` (ID singleton em R/W/T/S/O, correto se igual ao byte esperado) de `decoded_leading_byte_valid/correct` (primeiro byte produzido pelo ID decodificado). Um token BPE que começa com R e inclui mais bytes pode passar no segundo e **falhar no primeiro**; reportar como métricas independentes. Avaliar no primeiro ID após a SEP. Um marcador reservado não é ação em nenhuma das duas. Não equivale à validade do comando completo nem a sucesso de execução.
- Não salva tokenizer, merges, textos, IDs tokenizados ou checkpoint. Artefatos brutos locais não devem ser republicados. Não executa comandos extraídos dos dados. Treino BPE sem treino do modelo não comprova qualidade, economia de FLOPs ou velocidade de agentic coding.

## Exemplo mínimo sintético (não corpus)

```python
from train_codec import fit_approved, matched_records, batch_records, normalized_bpb
import numpy as np
byte = fit_approved(260)
# bpe = fit_approved(512) # exige inputs train-only verificados + approval R2
rows = [(b"stub", b"R:read"), (b"stub", b"T:test")]
(records,) = matched_records(rows, [byte], context=128)
batch = batch_records(records, 128)
# Para treino, converter x/y/masks em tensores; obter CE sem redução (nats).
nll = np.zeros_like(batch.y, dtype=float) # apenas exemplo matemático, não avaliação real
metric = normalized_bpb(nll, batch, scope="completion", include_frames=True)
```

Executar testes da pasta tokenizer com dependências NumPy e tokenizers 0.22.1:

```sh
python -m unittest -v test_train_codec
```

## Evidência desta entrega
10 testes sintéticos passaram: roundtrip de todos bytes e UTF-8, singleton da ação para R/W/T/S/O (incluindo tails vazios e binários), invariância do prefixo ao alvo futuro, fronteiras SEP e frames, máscaras/padding por posição, BPB artificial (1 bit/byte + frame overhead analítico), indexação casada e falha em overflow, digest toy repetido, caminho byte sem dados, alteração do normalizer nativo com tabela ID→payload idêntica (a identidade completa muda), e token BPE multi-byte com prefixo de ação válido mas métrica singleton inválida. Dois refits BPE512 aprovados na amostra real train-only produziram mapeamentos idênticos no ambiente local (digest em memória). Nenhum exemplo de dev/final foi utilizado para ajustar vocabulário. Não se atribui a este codec as taxas exatas de compressão do diagnóstico anterior; medir novamente com a segmentação da ação no próximo benchmark.

A extensão de identidade completa foi verificada em duas pequenas instâncias toy idênticas, não em novo refit real. O digest da serialização nativa nunca foi salvo como string, e o script não exporta as peças aprendidas.
