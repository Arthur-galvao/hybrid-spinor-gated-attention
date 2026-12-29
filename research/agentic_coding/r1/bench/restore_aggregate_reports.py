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

def validate(p):
    m=PAT.fullmatch(p.name)
    if not m:raise ValueError(p.name)
    d=json.loads(p.read_text());c=d['config']; n,s=m.groups()
    if (c['name'],str(c['seed']),c['target'],c['steps'],c['context'],c['batch'],c['threads'])!=(n,s,250000,100,128,8,2):
        raise ValueError(f'mismatched run schema {p.name}')
    if c['model_code_sha256']!=FROZEN_MODEL or c['harness_sha256']!=FROZEN_HARNESS:
        raise ValueError('frozen source mismatch')
    if len(c['data_hashes'])!=5 or any(not re.fullmatch('[0-9a-f]{64}',v) for v in c['data_hashes'].values()):
        raise ValueError('invalid data pins')
    if d['trace'][-1]['step']!=100 or d['training_positions']!=102400:
        raise ValueError('incomplete run')
    if d['agent_eval']['n']!=1200 or d['agent_eval']['decoded']!=24 or any(k in d['agent_eval'] for k in ('details','score_rows')):
        raise ValueError('invalid aggregate coverage or raw predictions')
    return d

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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('observations',type=Path);p.add_argument('results',type=Path);a=p.parse_args();print(json.dumps({'restored':restore(a.observations,a.results),'note':'Reviewed metrics only; no checkpoint or case predictions reconstructed.'},indent=2))
