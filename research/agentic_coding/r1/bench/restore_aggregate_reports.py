"""Restore reviewed aggregate run reports after a workspace reset.

Does not restore model/optimizer checkpoints or per-example predictions.
The R1 runner skips these independently published completed runs. Use
aggregate.py and report/pareto.py, not per-case pairwise.py, for mixed reports.
"""
import argparse,hashlib,json,re
from pathlib import Path

PAT=re.compile(r'(transformer|spinor|spinor_gated|spinor_local|spinor_hybrid|spinor_selective|spinor_loopfilm)-250000-s(101|102|103)\.json')
FROZEN_MODEL='84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891'
FROZEN_HARNESS='d2253585cac403e7d424be00d81ae1d4f54da46624a17eb94cafae5e7b97c2f3'
FROZEN_DATA={'code_train.npy': '1cd06ebf2da6b7d8c9551fcac0c5f4d7d54b7341d60db13ae07bfef427ebac8e', 'code_val.npy': 'cc38e2ddf22e05d823b0a3c44b6236e1a911df7c6f8f03419dff2827c9bc39b3', 'agent_train.npy': 'eaf95415ec4b430b02e7f37e04a75addf0c08d16583bbf54010b6fdb33c9581f', 'agent_val.npy': '7fc0f1b8a568b9e536b3c33ff9be1cbf15e5cd178b79ed45649b5f2e68b329bf', 'agent_eval.jsonl': '264a3a77076ac3bba4426affab3b8e0c73cab5423cc431da475ea39b0392389a'}
FROZEN_UPSTREAM={'hybrid_attention_benchmark.py': '1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c', 'nns.py': '0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567', 'nns_v3.py': '9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1'}
FROZEN_EVAL={'lr': 0.003, 'val_batches': 12, 'eval_every': 25, 'decode_cases': 24, 'decode_limit': 32}

def validate(p):
    m=PAT.fullmatch(p.name)
    if not m:raise ValueError(p.name)
    d=json.loads(p.read_text());c=d['config']; n,s=m.groups()
    if (c['name'],str(c['seed']),c['target'],c['steps'],c['context'],c['batch'],c['threads'])!=(n,s,250000,100,128,8,2):
        raise ValueError(f'mismatched run schema {p.name}')
    if c['model_code_sha256']!=FROZEN_MODEL or c['harness_sha256']!=FROZEN_HARNESS:
        raise ValueError('frozen source mismatch')
    if c['data_hashes']!=FROZEN_DATA or c['upstream_code_hashes']!=FROZEN_UPSTREAM or any(c[k]!=v for k,v in FROZEN_EVAL.items()):
        raise ValueError('frozen data, upstream or evaluation mismatch')
    if d['trace'][-1]['step']!=100 or d['training_positions']!=102400:
        raise ValueError('incomplete run')
    if d['agent_eval']['n']!=1200 or d['agent_eval']['decoded']!=24 or any(k in d['agent_eval'] for k in ('details','score_rows')):
        raise ValueError('invalid aggregate coverage or raw predictions')
    return d

def verify_data(data):
    for name,want in FROZEN_DATA.items():
        p=data/name
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
        if h.hexdigest()!=want:raise ValueError(f'local data mismatch: {name}')

def restore(src,dst):
    out=[]
    for p in sorted(src.glob('*.json')):
        if not PAT.fullmatch(p.name):continue
        d=validate(p)
        loc=dst/p.stem/'report.json';loc.parent.mkdir(parents=True,exist_ok=True)
        if loc.exists():
            old=json.loads(loc.read_text())
            # Do not overwrite live raw-scoring records or conflicting reports.
            if old['config'].get('name')!=d['config']['name'] or old['config'].get('seed')!=d['config']['seed'] or old['trace']!=d['trace']:
                raise ValueError(f'conflicting local run {p.stem}')
            continue
        with loc.open('x') as f:f.write(json.dumps(d,indent=2)+'\n')
        out.append(p.stem)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('observations',type=Path);p.add_argument('results',type=Path);p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data');a=p.parse_args();verify_data(a.data);print(json.dumps({'restored':restore(a.observations,a.results),'note':'Reviewed metrics only; no checkpoint or case predictions reconstructed.'},indent=2))
