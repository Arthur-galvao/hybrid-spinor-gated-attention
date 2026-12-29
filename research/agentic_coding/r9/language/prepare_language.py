"""Tiny deterministic synthetic English sanity curriculum. Train/dev ONLY.
Fixed authored vocab, word-level next-token training, no external text or code.
No final generator/records; reserve compositional groups for later sealed gate.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np

TRAIN_SEED=925301;DEV_SEED=925302;FINAL_RESERVED_SEED=925309
CONTEXT=64;PAD=256;BOS=257;EOS=258;SEP=259
NAMES='mia liam nora leo amy ben ivy jack ava sam zoe noah lily max ella kai ruby tom emma finn'.split()
ANIMALS=[('cat','cats'),('dog','dogs'),('bird','birds'),('duck','ducks'),('cow','cows'),('horse','horses'),('rabbit','rabbits'),('goat','goats')]
ADJ='small big happy calm young quiet'.split()
PERIODS={'night':('sleeps','sleep'),'morning':('wakes','wake'),'afternoon':('plays','play'),'evening':('rests','rest')}
COLORS='red blue green yellow black white pink brown'.split()
OBJECTS='hat shoe cup book bed key ball pen'.split()
TIMES=['today','this morning','at night','after lunch','this evening','at noon']
CUES={'hat':['has a cold head','wants to warm their head'],'shoe':['has a sore foot','wants to protect a foot'],'cup':['is thirsty','wants a drink'],'book':['likes reading','wants to read'],'bed':['is tired','wants to sleep'],'key':['wants to open the door','cannot open the lock'],'ball':['wants to play outside','likes throwing things'],'pen':['wants to write','needs to draw']}
BASE_WORDS='the a every each in to has holds belongs its color is what it so did choose chose does have took take was after at this can small big happy calm young quiet . ?'.split()
WORDS=sorted(set(BASE_WORDS+NAMES+[x for p in ANIMALS for x in p]+ADJ+list(PERIODS)+[x for p in PERIODS.values() for x in p]+COLORS+OBJECTS+[w for s in TIMES for w in s.split()]+[w for z in CUES.values() for s in z for w in s.split()]))
assert len(WORDS)<=256
VOCAB=WORDS+[f'<unused_{i}>' for i in range(len(WORDS),256)]+['<pad>','<bos>','<eos>','<sep>']
IDS={w:i for i,w in enumerate(VOCAB)}

def sha(x):return hashlib.sha256(x).hexdigest()
def stable(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def rank_key(task,label,key):return sha(stable([task,label,list(key)]).encode())

def groups(task,label,split):
    """Deterministic disjoint composition groups stratified by target semantics.
    Agreement group independent of singular/plural. Future groups reserved only.
    """
    if task=='agreement':keys=list(itertools.product(range(len(ANIMALS)),ADJ))
    elif task=='attribute':keys=list(itertools.product(NAMES,OBJECTS))
    elif task=='short':keys=list(itertools.product(NAMES,TIMES))
    elif task=='delay':keys=[(n,) for n in NAMES]
    else:raise ValueError(task)
    keys.sort(key=lambda k:rank_key(task,label,k));n=len(keys);a=int(.7*n);b=a+max(1,int(.15*n))
    if split=='train':return keys[:a]
    if split=='dev':return keys[a:b]
    if split=='reserved':return keys[b:]
    raise ValueError('no final generation route')

def choose_template(rng,split,i):
    # Exactly half dev in an entirely withheld surface template (ID3), rest
    # familiar templates but unseen compositions. Every word known globally.
    return (3 if i%2==0 else rng.randrange(3)) if split=='dev' else rng.randrange(3)

def encode(text):return [IDS[w] for w in text.split()]
def decode(ids):return [VOCAB[i] for i in ids]

def make_row(task,label,key,template,rng,delay=None,split=None):
    if task=='agreement':
        period,number=label;animal,adj=key;n=ANIMALS[animal][number];forms=PERIODS[period];target=forms[number];choices=list(forms)
        prompt=[f'every {period} the {adj} {n}',f'each {period} the {adj} {n}',f'in the {period} the {adj} {n}',f'the {adj} {n} every {period}'][template]
        tier='plural' if number else 'singular';g_label=period
    elif task=='attribute':
        color=label;name,obj=key;target=color;choices=[target]+rng.sample([x for x in COLORS if x!=target],3)
        prompt=[f'{name} has a {color} {obj} . what color is the {obj} ? it is',f'{name} holds a {color} {obj} . the {obj} is',f'the {color} {obj} belongs to {name} . its color is',f'{name} holds a {color} {obj} . it is'][template]
        tier='color';g_label=color
    elif task=='short':
        target=label;name,time=key;cue=rng.choice(CUES[target]);choices=[target]+rng.sample([x for x in OBJECTS if x!=target],3)
        prompt=[f'{time} {name} {cue} . {name} needs a',f'{name} {cue} {time} . so {name} needs a',f'{name} {cue} . {time} {name} needs a',f'{name} {cue} . so {time} {name} needs a'][template]
        tier='semantic_clue';g_label=target
    elif task=='delay':
        target=label;(name,)=key;verbs=['chose','has','took','chose'];verb=verbs[template];other_objs=rng.sample([x for x in OBJECTS if x!=target],delay);other_names=[]
        # Distractor associations are also restricted to their own split, so
        # a dev focal name/object pair never appears as a training distractor.
        for o in other_objs:
            allowed=[n for (n,) in groups('delay',o,split) if n!=name and n not in other_names]
            if not allowed:return None
            other_names.append(rng.choice(allowed))
        prefix=f'{name} {verb} a {target} .'
        if delay:prefix+=' '+' '.join(f'{n} {verb} a {o} .' for n,o in zip(other_names,other_objs))
        query=[f'what did {name} choose ? {name} chose a',f'what does {name} have ? {name} has a',f'what did {name} take ? it was a',f'what did {name} choose ? it was a'][template]
        prompt=prefix+' '+query;neg=other_objs[:];rng.shuffle(neg);neg=neg[:3];neg+=rng.sample([x for x in OBJECTS if x!=target and x not in neg],3-len(neg));choices=[target]+neg
        tier=f'delay_{delay}';g_label=target
    else:raise ValueError(task)
    rng.shuffle(choices);p=[BOS,*encode(prompt)];target_id=IDS[target];c=encode(' '.join(choices));completion=[target_id,IDS['.']];all_tokens=[*p,*completion,EOS]
    if len(all_tokens)>CONTEXT+1:raise RuntimeError('context overflow, no truncation')
    group=rank_key(task,g_label,key)
    return dict(id=sha(stable(p).encode())[:20],task=task,tier=tier,template_id=template,template_regime='withheld' if template==3 else 'familiar',group_id=group,prompt_tokens=p,target_tokens=completion,target_id=target_id,choices=c,correct_index=c.index(target_id),all_tokens=all_tokens)

def oracle(row):
    """Prompt-only deterministic grammar/semantic reference; no label metadata."""
    assert row['prompt_tokens'][0]==BOS
    w=decode(row['prompt_tokens'][1:]);task=row['task']
    if task=='agreement':
        period=[x for x in w if x in PERIODS];animals=[(i,num) for i,p in enumerate(ANIMALS) for num,x in enumerate(p) if x in w];assert len(period)==len(animals)==1
        ans=PERIODS[period[0]][animals[0][1]]
    elif task=='attribute':
        vals=[x for x in w if x in COLORS];assert len(vals)==1;ans=vals[0]
    elif task=='short':
        text=' '+' '.join(w)+' ';matches=[o for o,z in CUES.items() if any(' '+cue+' ' in text for cue in z)];assert len(matches)==1;ans=matches[0]
    elif task=='delay':
        q=w.index('?');last=max(i for i in range(q) if w[i]=='.');names=[x for x in w[last+1:q] if x in NAMES];assert len(names)==1;owner=names[0]
        # Find subject's earlier complete 5-token statement before query.
        ans=None;start=0
        for j in range(last+1):
            if w[j]=='.':
                sentence=w[start:j];start=j+1
                if sentence[0]==owner:assert len(sentence)==4 and sentence[3] in OBJECTS;ans=sentence[3]
        assert ans is not None
    else:raise ValueError(task)
    return IDS[ans]

def generate(split):
    if split not in ('train','dev'):raise ValueError('no final generation')
    rng=random.Random(TRAIN_SEED if split=='train' else DEV_SEED);seen=set();rows=[]
    # Balance each verb family x number, each color, each semantic object,
    # each delay tier x object. Delay4 unseen in training, explicit stress.
    plan=[('agreement',(p,n),None,60 if split=='train' else 10) for p in PERIODS for n in (0,1)]
    plan += [('attribute',c,None,60 if split=='train' else 10) for c in COLORS]
    plan += [('short',o,None,60 if split=='train' else 10) for o in OBJECTS]
    plan += [('delay',o,d,24 if split=='train' else 4) for d in ((0,1,2) if split=='train' else (0,1,2,4)) for o in OBJECTS]
    for task,label,delay,n in plan:
        glabel=label[0] if task=='agreement' else label;pool=groups(task,glabel,split)
        for i in range(n):
            for _ in range(2000):
                key=rng.choice(pool);template=choose_template(rng,split,i);r=make_row(task,label,key,template,rng,delay,split)
                if r is None or r['id'] in seen:continue
                assert oracle(r)==r['target_id'];seen.add(r['id']);rows.append(r);break
            else:raise RuntimeError(f'composition scarcity {split}/{task}/{label}/{delay}')
    rng.shuffle(rows);return rows

def digest_rows(rows):return sha(stable(rows).encode())
def ngram_calibration(train,dev):
    """Train-only fixed maximum 3-word context count model; no dev fit.
    Back off to the longest observed suffix; ties by numeric token ID.
    All train sentence positions including EOS count, never dev or labels.
    """
    table=defaultdict(Counter)
    for row in train:
        seq=row['all_tokens']
        for j in range(1,len(seq)):
            for n in range(0,min(3,j)+1):
                key=tuple(seq[j-n:j]) if n else ()
                table[key][seq[j]]+=1
    scored=defaultdict(lambda:[0,0,0])
    for r in dev:
        p=r['prompt_tokens'];freq=next(table[tuple(p[-n:]) if n else ()] for n in range(min(3,len(p)), -1,-1) if (tuple(p[-n:]) if n else ()) in table)
        pred=max(freq,key=lambda a:(freq[a],-a));rank=max(r['choices'],key=lambda a:(freq[a],-a))
        for k in ('overall',r['task'],r['task']+'/'+r['tier'],r['task']+'/'+r['template_regime']):
            z=scored[k];z[0]+=1;z[1]+=int(rank==r['target_id']);z[2]+=int(pred==r['target_id'])
    return {'method':'max 3 prior word context, longest seen suffix backoff, train only counts, deterministic token-ID tie break','groups':{k:{'n':v[0],'forced_correct':v[1],'free_first_word_correct':v[2]} for k,v in sorted(scored.items())}}

def stats(train,dev):
    tc=defaultdict(Counter)
    for r in train:tc[r['task']][r['target_id']]+=1
    out={'train_seed':TRAIN_SEED,'dev_seed':DEV_SEED,'final_reserved_seed':FINAL_RESERVED_SEED,'final_generated':False,'vocab_size':len(VOCAB),'active_words':len(WORDS),'context':CONTEXT,'split_unit':'task+semantic-label+entity/attribute composition, disjoint independent of template','template_holdout_dev':'template ID3 absent train; 50% dev, delay4 also absent train','counts':{},'digest':{},'oracle_dev':1.,'dev_by_task_tier':{}}
    for name,rows in [('train',train),('dev',dev)]:
        out['counts'][name]={'records':len(rows),'tasks':dict(Counter(r['task'] for r in rows)),'template_regimes':dict(Counter(r['template_regime'] for r in rows)),'all_tokens':sum(len(r['all_tokens']) for r in rows),'max_record_tokens':max(len(r['all_tokens']) for r in rows),'distinct_groups':len({r['group_id'] for r in rows})}
        out['digest'][name]=digest_rows(rows)
    for task,tier in sorted({(r['task'],r['tier']) for r in dev}):
        rr=[r for r in dev if r['task']==task and r['tier']==tier];maj=sum(max(r['choices'],key=lambda a:(tc[task][a],-a))==r['target_id'] for r in rr)
        out['dev_by_task_tier'][f'{task}/{tier}']={'n':len(rr),'uniform_candidate_chance':sum(1/len(r['choices']) for r in rr)/len(rr),'train_frequency_candidate_majority_correct':maj,'oracle_correct':sum(oracle(r)==r['target_id'] for r in rr),'target_counts':{VOCAB[z]:n for z,n in sorted(Counter(r['target_id'] for r in rr).items())}}
    out['dev_by_task']={}
    for task in sorted({r['task'] for r in dev}):
        rr=[r for r in dev if r['task']==task]
        out['dev_by_task'][task]={'n':len(rr),'uniform_candidate_chance':sum(1/len(r['choices']) for r in rr)/len(rr),'train_frequency_candidate_majority_correct':sum(max(r['choices'],key=lambda a:(tc[task][a],-a))==r['target_id'] for r in rr),'oracle_correct':sum(oracle(r)==r['target_id'] for r in rr)}
    out['ngram_calibration']=ngram_calibration(train,dev)
    out['dev_words_not_seen_train']=len({z for r in dev for z in r['all_tokens']}-{z for r in train for z in r['all_tokens']})
    return out

def write(data):
    data.mkdir(parents=True,exist_ok=True);train=generate('train');dev=generate('dev');assert not {r['id'] for r in train}&{r['id'] for r in dev};assert not {r['group_id'] for r in train}&{r['group_id'] for r in dev}
    ag=stats(train,dev);ag['file_sha256']={}
    (data/'vocab.json').write_text(json.dumps({'id_to_token':VOCAB,'special':{'PAD':PAD,'BOS':BOS,'EOS':EOS,'SEP':SEP}},indent=2)+'\n')
    for split,rows in [('train',train),('dev',dev)]:
        f=data/f'{split}.jsonl';f.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
        # Record-padded [N,65], x=seq[:-1], y=seq[1:], mask y!=PAD; no cross-record windows.
        a=np.full((len(rows),CONTEXT+1),PAD,dtype=np.uint16)
        for i,r in enumerate(rows):a[i,:len(r['all_tokens'])]=r['all_tokens']
        np.save(data/f'{split}.npy',a,allow_pickle=False)
    for name in ('vocab.json','train.jsonl','dev.jsonl','train.npy','dev.npy'):ag['file_sha256'][name]=sha((data/name).read_bytes())
    (data/'stats.json').write_text(json.dumps(ag,indent=2)+'\n');return ag
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();print(json.dumps(write(a.out),indent=2))
