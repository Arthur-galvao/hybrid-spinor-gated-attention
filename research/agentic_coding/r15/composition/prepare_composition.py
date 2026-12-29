"""R15 one controlled final-state-only compositional navigation task.
Fixed eight states / five noncommuting permutations; train-only one-hop
mapping can solve all dev compositions. No CoT targets, no final generation.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,random
from pathlib import Path
from collections import Counter,defaultdict

OP_SEED=150021;SPLIT_SEED=150022;ORDER_SEED=150023
BOS=257;PAD=256;EOS=258;SEP=259;V=260;CONTEXT=32
STATE_IDS=list(range(8));OP_NAMES=('alpha','beta','gamma','delta','epsilon')
OP_IDS={o:8+i for i,o in enumerate(OP_NAMES)}
START=13;MOVES=14;END=15;ANSWER=16
TOKENS=[f'state_{i}' for i in STATE_IDS]+list(OP_NAMES)+['start','moves','end','answer']
VOCAB=TOKENS+[f'<unused_{i}>' for i in range(len(TOKENS),256)]+['<pad>','<bos>','<eos>','<sep>']


def stable(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def sha(x):return hashlib.sha256(x).hexdigest()

def compose(perms,ops):
    """Full function signature over all eight inputs; left-to-right commands."""
    z=tuple(STATE_IDS)
    for op in ops:z=tuple(perms[op][j] for j in z)
    return z

def fixed_permutations():
    rng=random.Random(OP_SEED);out={}
    for op in OP_NAMES:
        for _ in range(10000):
            z=STATE_IDS.copy();rng.shuffle(z);p=tuple(z)
            if any(i==p[i] for i in STATE_IDS) or p in out.values():continue
            if any(tuple(p[q[i]] for i in STATE_IDS)==tuple(q[p[i]] for i in STATE_IDS) for q in out.values()):continue
            out[op]=p;break
        else:raise RuntimeError('could not obtain fixed noncommuting derangements')
    return out

PERMS=fixed_permutations()

def all_chains(depth):return list(itertools.product(OP_NAMES,repeat=depth))

def order_pairs(depth):
    """Adjacent nonidentical swap pairs with distinct entire functions."""
    p=set()
    for a in all_chains(depth):
        for j in range(depth-1):
            if a[j]==a[j+1]:continue
            b=list(a);b[j],b[j+1]=b[j+1],b[j];b=tuple(b)
            if compose(PERMS,a)!=compose(PERMS,b):p.add(tuple(sorted((a,b))))
    return sorted(p)

def choose_pairs(depth,n,rng,forbidden_functions):
    ps=order_pairs(depth);rng.shuffle(ps);used=set();out=[];f=set(forbidden_functions)
    for a,b in ps:
        x,y=compose(PERMS,a),compose(PERMS,b)
        if a in used or b in used or x in f or y in f or x==y:continue
        out.extend((a,b));used.update((a,b));f.update((x,y))
        if len(out)==2*n:return out
    raise RuntimeError(f'insufficient disjoint heldout order-pairs depth {depth}')

def split_chains():
    rng=random.Random(SPLIT_SEED);d1=all_chains(1);d1func={compose(PERMS,c) for c in d1}
    d2=choose_pairs(2,4,rng,d1func);held_func={compose(PERMS,c) for c in d2}
    d3=choose_pairs(3,12,rng,d1func|held_func);held_func.update(compose(PERMS,c) for c in d3)
    # Exclude train candidates matching heldout *function*, not merely exact string.
    candidates=d1+all_chains(2)+all_chains(3);train=[c for c in candidates if compose(PERMS,c) not in held_func];removed=[c for c in candidates if c not in train and c not in set(d2+d3)]
    trainfunc={compose(PERMS,c) for c in train};assert not trainfunc&held_func
    d4=choose_pairs(4,12,rng,trainfunc|held_func)
    assert not {compose(PERMS,c) for c in d4}&(trainfunc|held_func)
    assert all(d in {len(c) for c in train} for d in (1,2,3)) and all(c in train for c in d1)
    return train,{'depth_1_easy':d1,'depth_2_heldout':d2,'depth_3_heldout':d3,'depth_4_unseen':d4},removed

def row(chain,start,tier,easy=False):
    ids=[OP_IDS[o] for o in chain]
    p=[BOS,MOVES,*ids,START,start,END,ANSWER] if easy else [BOS,START,start,MOVES,*ids,END,ANSWER]
    g='calibration_' if easy else 'chain_';g+=sha(stable(chain).encode())[:16]
    target=compose(PERMS,chain)[start]
    return {'prompt_tokens':p,'target_id':target,'chain_len':len(chain),'group_id':g,'tier':tier,'choices':STATE_IDS.copy(),'ops':list(chain),'start_id':start,'template_regime':'easy_alt' if easy else 'standard'}

def generate():
    train,dev,removed=split_chains();r=random.Random(ORDER_SEED)
    tr=[row(c,s,f'depth_{len(c)}_train') for c in train for s in STATE_IDS]
    dv=[row(c,s,tier,tier=='depth_1_easy') for tier,cs in dev.items() for c in cs for s in STATE_IDS]
    r.shuffle(tr);r.shuffle(dv)
    if len({tuple(z['prompt_tokens']) for z in tr+dv})!=len(tr)+len(dv):raise RuntimeError('prompt duplicate')
    return tr,dv,removed

def train_mapping(train):
    """Learn complete op-state transition table solely from one-hop train labels."""
    m={op:{} for op in OP_NAMES}
    for r in train:
        if r['chain_len']!=1:continue
        a=r['ops'][0];s=r['start_id'];y=r['target_id']
        if s in m[a] and m[a][s]!=y:raise ValueError('conflicting training transition')
        m[a][s]=y
    assert all(set(z)==set(STATE_IDS) and set(z.values())==set(STATE_IDS) for z in m.values())
    return m

def apply_learned(table,ops,start):
    for op in ops:start=table[op][start]
    return start

def edit_dist(a,b):
    d=list(range(len(b)+1))
    for x in a:
        q=[d[0]+1]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=q
    return d[-1]

def baseline_predictions(train,dev):
    table=train_mapping(train);freq=Counter(r['target_id'] for r in train);bybag=defaultdict(Counter);by_start=defaultdict(list)
    for r in train:
        bybag[(r['start_id'],tuple(sorted(r['ops'])))][r['target_id']]+=1
        by_start[r['start_id']].append((tuple(r['ops']),r['target_id']))
    def top(c):return max(STATE_IDS,key=lambda k:(c[k],-k))
    majority=top(freq);out=[]
    for r in dev:
        s=r['start_id'];o=tuple(r['ops']);bag=bybag.get((s,tuple(sorted(o))))
        choices=by_start[s];dist=[edit_dist(o,c) for c,_ in choices];best=min(dist);near=Counter(t for (c,t),d in zip(choices,dist) if d==best)
        out.append({'uniform_majority':majority,'copy_start':s,'first_op_only':table[o[0]][s],'last_op_only':table[o[-1]][s],
                    'bag_lookup_with_majority_fallback':top(bag) if bag else majority,'canonical_sorted_ops':apply_learned(table,sorted(o),s),
                    'ordered_edit_nearest':top(near),'iterative_onehop_oracle':apply_learned(table,o,s),'bag_key_seen':bool(bag)})
    return out

def paired_order(rows,preds=None):
    """Aggregate distinct order pairs with same start, same op multiset, differing answer."""
    b=defaultdict(list)
    for j,r in enumerate(rows):b[(r['tier'],r['start_id'],tuple(sorted(r['ops'])))].append(j)
    sums=defaultdict(Counter)
    for (tier,_,_),idx in b.items():
        for a,c in itertools.combinations(idx,2):
            if rows[a]['target_id']==rows[c]['target_id']:continue
            sums[tier]['different_target_order_pairs']+=1
            if preds:
                for k in preds[a]:
                    if k=='bag_key_seen':continue
                    sums[tier][k+'_both_correct']+=int(preds[a][k]==rows[a]['target_id'] and preds[c][k]==rows[c]['target_id'])
    return {k:dict(v) for k,v in sorted(sums.items())}

def stats(tr,dv,removed):
    trainchains={tuple(r['ops']) for r in tr};trainfunc={compose(PERMS,c) for c in trainchains};preds=baseline_predictions(tr,dv)
    tiers={}
    for tier in sorted({r['tier'] for r in dv}):
        idx=[j for j,r in enumerate(dv) if r['tier']==tier];rows=[dv[j] for j in idx];cs={tuple(r['ops']) for r in rows};f={compose(PERMS,c) for c in cs}
        scores={k:sum(preds[j][k]==dv[j]['target_id'] for j in idx) for k in preds[0] if k!='bag_key_seen'}
        tiers[tier]={'n':len(idx),'chain_groups':len(cs),'unique_composite_functions':len(f),'exact_train_chain_overlap':len(cs&trainchains),'train_composite_function_overlap':len(f&trainfunc),'uniform_chance':.125,'target_counts':dict(Counter(r['target_id'] for r in rows)),'bag_keys_seen':sum(preds[j]['bag_key_seen'] for j in idx),'baseline_correct':scores}
    return {'vocab_size':V,'state_ids':STATE_IDS,'op_names':OP_NAMES,'op_permutations':PERMS,'seed_op':OP_SEED,'seed_split':SPLIT_SEED,'seed_row_order':ORDER_SEED,'context':CONTEXT,'train_records':len(tr),'dev_records':len(dv),'train_groups_by_depth':{str(k):len({tuple(r['ops']) for r in tr if r['chain_len']==k}) for k in (1,2,3)},'train_target_counts_by_depth':{str(k):dict(Counter(r['target_id'] for r in tr if r['chain_len']==k)) for k in (1,2,3)},'train_composite_unique':len(trainfunc),'train_chain_groups_removed_to_avoid_function_overlap':len(removed),'dev_by_tier':tiers,'order_pairs':paired_order(dv,preds),'uniform_chance_all':.125,'max_prompt_tokens':max(len(r['prompt_tokens']) for r in tr+dv),'final_generated':False,'train_record_digest':sha(stable(tr).encode()),'dev_record_digest':sha(stable(dv).encode()),'scope':'Synthetic final-only ordered permutations; all8 starts per chain balanced. Depth1 dev intentionally shares learned op but alternate template; no heldout composition claim for easy1. Exact chain AND whole function disjoint on depth2/3/4. No emitted intermediate states; initial start may equal final by a composite fixed point, copy-start baseline reports this.'}

def write(out):
    out.mkdir(parents=True,exist_ok=True);tr,dv,removed=generate();ag=stats(tr,dv,removed)
    for split,rows in [('train',tr),('dev',dv)]:
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
    (out/'vocab.json').write_text(json.dumps({'id_to_token':VOCAB,'state_ids':STATE_IDS,'operation_ids':OP_IDS,'special':{'BOS':BOS,'EOS':EOS,'PAD':PAD,'SEP':SEP}},indent=2)+'\n')
    ag['file_sha256']={f:sha((out/f).read_bytes()) for f in ('train.jsonl','dev.jsonl','vocab.json')}
    (out/'stats.json').write_text(json.dumps(ag,indent=2)+'\n');return ag
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();print(json.dumps(write(a.out),indent=2))
