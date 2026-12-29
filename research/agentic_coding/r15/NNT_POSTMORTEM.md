# NNT postmortem — R15 (encerrado)

**Decisão:** descontinuar esta linha de NNT no orçamento atual. Não iniciar novos treinos NNT. É uma decisão prática de priorização, não uma refutação da arquitetura em geral. O próximo trabalho é replicar somente os modelos de linguagem selecionados contra Transformer.

## Proveniência e arquitetura

[Artigo NNT original](https://www.alphaxiv.org/abs/2612.nnt.pdf), §§3.1–3.4: estados por célula, autoestado, mensagens lineares aprendidas, entrada embutida reaparece na base a cada passagem, atualização RMS, média superior. O LM publicado opera em passagem ascendente única com skips; não demonstra ganhos automáticos de recorrência multi-pass em LM a 250k. R15 testa persistência vs sobrescrita, não reproduz aquela NNT. ‘Token âncora’ neste projeto refere-se a tokens intermediários emitidos externamente, não embedding de entrada ou posição especial. Não emitir/supervisionar intermediários não demonstra, por si, raciocínio latente.

Evidência: [commit de resultados 0c006573](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/tree/0c00657333bce5c936be1ad22752a53126bf6ce1/research/agentic_coding/r15); [fonte R15 8b025905](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/tree/8b025905a25c130ae5b493ca49e9af6dfda90ec4/research/agentic_coding/r15). [Persistente](results/persistent.json) Git blob fc1114e42e0f1c6925543804370ebc99e295317f; [sobrescrita](results/overwrite.json) e4933585d717b32160c7ab74204d1c18e67c13f3; [README](results/README.md) a433b40f5b382bc5a199d4882de6295de9f14d3a. SHA256 célula `../r9/arch/nnt_shared_state.py` 516a10b815320a8fbfe46a0c46d29471258fd5c9107c1858cc6d3d375f157747; testes 324445b25bb9d27ff488156edde852d2448024f7528f3c813c2f703f0bbfc62e; treinador `composition/train_final_state.py` 237ea6113171b83b1a49e7a1a06fb34b9eb6bf4b2914db1b632a5637e4561c91; preparação 113ac13f7711d17cd718b03f4a64e5b33537a2bc93e7f6b3ad10d2902aeac311; protocolo be788409054b0cd0941935c303a22d109b381d0f8372e0233aecd04ae0e604b4. Processos iniciais perdidos após 100 passos; treinador reconstruído, revisado e publicado antes de novo treino integral. Não é continuação.

## R15: comparação efetivamente executada

Seed1501, CPU PyTorch2.7.1, ambos 250.123 parâmetros, D96, FFN479, 19 spinors, 4 estados, 2 rodadas, 8 visitas à mesma célula, mensagens dimensão16, embeddings atados. GQA causal pre/coda; mensagens mesma posição; Spinor/SwiGLU compartilhados, RMS e amortecimento fixo .5 (não prova contração). Ambos usam o mesmo readout final por soma ponderada aprendida; persistente mantém contrastes, controle sobrescreve com média e offsets de identidade aprendidos (constantes ao longo do tempo para uma passagem) depois da primeira rodada. Sem célula LFM3, reinjeção repetida do input após a inicialização ou tokens intermediários emitidos. Compartilhamento não equivale a 8 blocos independentes.

600 passos B12/T32, LR pico.003, 984 treino/488 dev; 937 registros únicos amostrados, 7200 rótulos de resposta final, 230400 posições processadas, 57600 visíveis, 900 rótulos por estado e 2400 por profundidade. Mesmo init digest b81ccb1934fb666848bd6e611eeadc7199bd0d862d248808dd7aedb142e2ec7a e sampler 243565682cded0411f82baf736eadb0419204bff3064d4c5de4178931aa1209e. Train/dev SHA256 8f29651b568893c61798560a584bc8c7fa124ae228741ab5a5e4bdbab34e2d09 / 6b1899118f1a3ecf9e579b3853b79fcc418ecb4e3a3902b0b85de3f548bf3cb4. CE de vocabulário completo em um local: resposta final de cadeia de permutações.

| Dev final | Persistente | Sobrescrita |
|---|---:|---:|
| Acertos livres /488 |55 (11,27%)|61 (12,50%)|
| CE global nats |2,155197|2,084159|
| CE forçada 8 estados |2,154672|2,083920|
| Calibração 1 operação /40 |12 (30%)|14 (35%)|
| Cadeias inéditas de 2 operações /64 |1|3|
| Cadeias inéditas de 3 operações /192 |20|20|
| Cadeias inéditas de 4 operações /192 |22|24|
| Pares ordem ambos corretos /190 |0|0|
| Pares ordem previsão mudou /190 |10|0|
| Grupos completos /61 |0|0|
| Saídas válidas /488 |488|488|

A calibração pré-fixada ≥70% não foi atingida; melhores pontos observados da curva: 14/40 e 15/40. Excluindo tier fácil, 43/448 (9,60%) vs 47/448 (10,49%). Acaso uniforme de 8 estados é 12,5%, CE ln8=2,079442. Oráculo de transições derivado do treino=100%; atalho de ordem canônica=136/448 (30,36%), com 57,8/26,0/25,5% em profundidades 2/3/4: ambos modelos abaixo. Tier fácil usa ordem alternativa de marcadores e exige transferência de formato; não isola aprendizado da operação primitiva. Mudança de previsão em 10 pares não significa aprendizado da ordem correta.

| Passo | CE livre persistente | CE livre sobrescrita | Acertos persistente /488 | Acertos sobrescrita /488 |
|---:|---:|---:|---:|---:|
|0|5,6264|5,6236|0|0|
|100|2,0901|2,0833|58|60|
|200|2,1062|2,0869|61|59|
|300|2,1048|2,1118|63|59|
|400|2,1252|2,1074|67|60|
|500|2,1431|2,0864|62|57|
|600|2,1552|2,0842|55|61|

Aprenderam símbolos válidos e reduziram CE global, mas não demonstraram composição. Um contraste entre modelos no piso não identifica o efeito da persistência em regime aprendido. Não houve baseline Transformer neste mesmo teste, acurácia de treino, nem comparação CoT textual. Não houve diagnóstico latente que comprove homogeneização. Não sabemos se causa dominante é orçamento/otimização, acesso à informação, partilha de célula, formato do prompt ou topologia.

| Recursos | Persistente | Sobrescrita |
|---|---:|---:|
| Tempo de processo reportado (s) |122,749|122,794|
| Pico CPU RSS MiB |404,195|402,332|
| Parâmetros FP32 bytes |1.000.492|1.000.492|
| Gradientes bytes |1.000.492|1.000.492|
| AdamW momentos bytes |2.000.984|2.000.984|
| Subtotal analítico bytes |4.001.968|4.001.968|

Estado lógico B12×T32×4×96 FP32 =589.824 bytes, não pico. Subtotal exclui ativações, temporários, escalares/runtime. RSS inclui runtime/avaliação/checkpoints; tempo concorrente descritivo, não benchmark. Nenhuma GPU/VRAM medida ou extrapolação a 4B/8GB. [Gráfico existente](results/r15_comparison.png).

## Decisão e limites

R10 NNT conv-only (ablação primitiva insuficiente como LFM3) teve 0/24 conclusões exatas workflow, com confusor de memória. R13 grades corrigidas 2×4 e 2×2+2×2, ambas D32 FFN25, 8 células P2, 250056 parâmetros, 16 visitas, 64 execuções LFM+48 Spinor, seed912 614400 alvos supervisionados: TinyStories BPC2,135646/2,137078, contra puro 3:1 D64 FFN198 BPC1,882345 e Transformer1,967450. Comparação confunde largura, FFN, profundidade e compute; não prova que grade falhou por si. R15 remove célula LFM e isola melhor persistência vs sobrescrita, ainda ambos no piso. Consenso entre Teorista, Jester e Cético: resultado negativo para priorização, não explicação causal nem conclusão universal. Sem novos experimentos NNT. Próxima fase apenas replicação de linguagem já aprovada; seed912 descoberta, novos seeds913–916 confirmação separada, cinco combinados descritivos.
