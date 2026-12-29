"""Descriptive paired-seed Pareto screen. No inferential claims with n=3."""
import argparse,json,statistics
from pathlib import Path

def report(root):
    files=sorted(root.glob('*/report.json'))
    by={}
    for f in files:
        d=json.loads(f.read_text())
        c=d['config'];k=(c['name'],c['seed'])
        if k in by: raise ValueError(f'duplicate run {k}')
        by[k]=d
    seeds=(101,102,103)
    names=sorted({name for name,_ in by})
    baseline='transformer'
    metrics={}
    for name in names:
        matching=[s for s in seeds if (name,s) in by and (baseline,s) in by]
        rows=[]
        for s in matching:
            v,b=by[(name,s)],by[(baseline,s)]
            for key in ('target','steps','context','batch','lr','threads','val_batches','eval_every','decode_cases','decode_limit','data_hashes','model_code_sha256','harness_sha256','upstream_code_hashes'):
                if b['config'][key]!=v['config'][key]:raise ValueError(f'drift of {key} at {name}:{s}')
            a=v['trace'][-1];bb=b['trace'][-1];ev=v['agent_eval'];be=b['agent_eval']
            if (ev['n'],ev['decoded'])!=(be['n'],be['decoded']):raise ValueError('coverage drift')
            rows.append(dict(seed=s,code_nll_delta=a['code_val_nll']-bb['code_val_nll'],
              trace_nll_delta=a['agent_val_nll']-bb['agent_val_nll'],
              train_throughput_ratio=v['steady_median_tokens_s']/b['steady_median_tokens_s'],
              rss_ratio=v['peak_process_rss_mib']/b['peak_process_rss_mib'],
              choice_delta=ev['constrained_action_correct']/ev['n']-be['constrained_action_correct']/be['n'],
              unrestricted_delta=ev['unrestricted_first_byte_correct']/ev['n']-be['unrestricted_first_byte_correct']/be['n'],
              exact_delta=ev['completion_exact']/ev['decoded']-be['completion_exact']/be['decoded'] if ev['decoded'] else None))
        if rows:
            med={k:statistics.median([r[k] for r in rows]) for k in rows[0] if k!='seed' and all(r[k] is not None for r in rows)}
            metrics[name]={'paired_seeds':matching,'runs':rows,'median':med,'all_seeds_lower_code_nll':all(r['code_nll_delta']<0 for r in rows)}
    complete={n:m for n,m in metrics.items() if len(m['paired_seeds'])==len(seeds)}
    axes=('code_nll_delta','trace_nll_delta','train_throughput_ratio')
    directions=(1,1,-1)
    def vec(m):return tuple(d*m['median'][k] for k,d in zip(axes,directions))
    def dominates(a,b):return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
    front=[n for n,m in complete.items() if not any(dominates(vec(o),vec(m)) for x,o in complete.items() if x!=n)]
    return {'runs_complete':len(by),'runs_expected':21,'paired':metrics,'complete_seed_only_descriptive_pareto':front,
            'pareto_axes':list(axes),'note':'Descriptive paired seed medians, not inferential evidence; 3 seeds cannot establish robust statistical superiority. Timing in shared CPU environment is not optimized or GPU timing. Synthetic action metrics separate; promote no architecture based on this Pareto front alone.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(report(a.root),indent=2)+'\n')
