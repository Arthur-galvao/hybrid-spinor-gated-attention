"""Create an offline, responsive results explorer."""
import json
from nns_plot import load,ROOT,NAMES,METRICS,controls

data,seeds=load(ROOT)
metrics = {**METRICS,'examples_s':('lm','Inglês · exemplos por segundo'),
           'peak_mb':('maze','Labirintos · memória de treino em MiB')}
series={}
refs=controls()
for key,(task,title) in metrics.items():
    series[key]=dict(title=title,rows=[
        dict(name=name, values=[data[v,task,s][key] for s in seeds])
        for v,name in NAMES.items()])
    if key in refs:
        name='Valor mais frequente' if task=='mqar' else 'Direção do destino'
        series[key]['rows'].append(dict(name=name,values=[refs[key]]*len(seeds),rule=True))

html="""<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sete modelos de 250 mil parâmetros</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#142a40);font:15px/1.4 var(--font-sans,system-ui)}
main{max-width:960px;margin:auto}h2{font-size:21px;letter-spacing:-.4px;margin:6px 0}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
button{background:transparent;border:1px solid var(--border,#aec2cf);border-radius:8px;padding:7px 11px;color:inherit;font:inherit;cursor:pointer}
button[aria-pressed=true]{color:var(--primary-foreground,white);background:var(--primary,#18499a);border-color:transparent}
small{display:block;font-size:13px;opacity:.83}#bars{margin:16px 0}
.row{display:grid;align-items:center;grid-template-columns:190px 1fr 77px;gap:10px;padding:7px 0}
.rail{position:relative;background:var(--secondary,#e8eef2);border-radius:4px;height:17px}
.bar{height:100%;border-radius:4px;background:var(--chart-2,#007c75)}
.ref{background:var(--chart-1,#2356ad)}
.rule{background:var(--chart-3,#ba5616)}
b{text-align:right;font-variant-numeric:tabular-nums}
#legend{margin:6px 0 12px}#legend span{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px}
details{margin-top:14px}summary{cursor:pointer;font-weight:600}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{padding:7px;text-align:right;border-bottom:1px solid var(--border,#d3dbe4)}
td:first-child,th:first-child{text-align:left}
@media(max-width:560px){body{font-size:13px}.row{grid-template-columns:135px 1fr 57px;gap:5px}button{padding:6px 8px}td,th{padding:4px}}
</style><main>
<h2>Sete modelos com cerca de 250 mil parâmetros</h2>
<small>Escolha uma medida para comparar os resultados na RTX 5060 Ti.</small>
<nav id="tabs"></nav><strong id="title"></strong><small id="note"></small>
<div id="bars"></div>
<small id="legend"><span class="ref"></span>Transformer　 <span class="bar"></span>Híbridos　 <span class="rule"></span>Regra sem treino　 ·　 Média de três treinos por modelo</small>
<small id="desc"></small>
<details><summary>Ver cada treino</summary><div style="overflow:auto"><table id="raw"></table></div></details>
</main><script>
const data=DATASET, labels={ood:'Caminhos longos',id:'Caminhos curtos',acc:'Inglês',bpc:'Erro em inglês',recall:'Memória',long:'Memória longa',examples_s:'Velocidade',peak_mb:'Memória da placa'};
const el=id=>document.getElementById(id);
const desc={ood:'O treino usou caminhos de 6 a 14 passos. Aqui, o modelo precisa chegar ao destino em mapas inéditos com caminhos de 18 a 34 passos.',id:'Novos labirintos com a mesma faixa de distância do treino.',acc:'Previsão do próximo caractere em trechos de Shakespeare separados para teste.',bpc:'Quanto menos bits o modelo precisa para representar o próximo caractere, melhor sua previsão.',recall:'O modelo viu oito pares. Depois de 16 distrações, ele deve lembrar o valor ligado a cada chave.',long:'Mesmos pares e perguntas. O intervalo aumenta de 16 para 64 distrações.',examples_s:'Velocidade de treino isolada em lotes de 24 sequências de 48 caracteres.',peak_mb:'Pico adicional alocado pelo PyTorch durante a preparação do treino de labirintos.'};
for(const [id,label] of Object.entries(labels)){const b=document.createElement('button');b.textContent=label;b.onclick=()=>draw(id);b.id='btn'+id;el('tabs').append(b)}
function draw(k){
 for(const id in labels)el('btn'+id).setAttribute('aria-pressed',id===k);
 const d=data[k],lower=['bpc','peak_mb'].includes(k), pct=!lower&&k!=='examples_s';
 const format=n=>n.toLocaleString('pt-BR',{minimumFractionDigits:k==='bpc'?3:pct?1:0,maximumFractionDigits:k==='bpc'?3:pct?1:0})+(pct?'%':'');
 const means=d.rows.map(r=>r.values.reduce((a,b)=>a+b,0)/r.values.length);
 const max=Math.max(...means)*1.04;
 el('title').textContent=d.title;el('note').textContent=(lower?'Menor':'Maior')+' é melhor. As barras começam em zero.';
 el('bars').innerHTML=d.rows.map((r,i)=>'<div class="row"><div>'+r.name+'</div><div class="rail"><div class="bar '+(r.rule?'rule':i?'':'ref')+'" style="width:'+100*means[i]/max+'%"></div></div><b>'+format(means[i])+'</b></div>').join('');
 el('desc').textContent=desc[k]+' Os números 4 e 9 indicam quantas células o modelo usa.';
 el('raw').innerHTML='<tr><th>Modelo</th><th>Treino 1</th><th>Treino 2</th><th>Treino 3</th></tr>'+d.rows.map(r=>'<tr><td>'+r.name+'</td>'+r.values.map(v=>'<td>'+format(v)+'</td>').join('')+'</tr>').join('');
}
draw('ood');
</script></html>"""
assert len(seeds)==3
(ROOT/'comparacao.html').write_text(html.replace('DATASET',json.dumps(series,ensure_ascii=False)),encoding='utf-8')
