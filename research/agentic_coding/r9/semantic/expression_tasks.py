"""Deterministic DEVELOPMENT-only finite expression benchmark; no eval/exec.

Generated expressions are inputs to the restricted interpreter below.  Nothing
is executed by Python, subprocesses, or a tool.  The finite hidden suite is not
part of the model prompt.  Sealed split is NOT implemented/materialized here.
"""
from __future__ import annotations
import ast, hashlib, itertools, random, json
from collections import Counter

DEV_SEED=914083
SEALED_SEED=914097 # reserved for independently frozen generation; never consumed here
TIERS=('easy','medium','hard')
CONTEXT=128
MAX_ABS=10**6
MAX_EXPR_BYTES=70
MAX_NODES=48
MAX_DEPTH=12
N_PER_TIER=30
DOMAIN=list(itertools.product(range(-5,6),repeat=2))

class InvalidExpression(ValueError):pass

def bounded(n):
    if type(n) is not int or abs(n)>MAX_ABS:raise InvalidExpression('integer bound')
    return n

def parse(text):
    if not isinstance(text,str) or '\n' in text.strip() or '\r' in text.strip() or len(text.encode('utf-8'))>MAX_EXPR_BYTES:raise InvalidExpression('length/line')
    try:tree=ast.parse(text.strip(),mode='eval')
    except (SyntaxError,ValueError,OverflowError,RecursionError,MemoryError) as e:raise InvalidExpression('syntax') from e
    if sum(1 for _ in ast.walk(tree))>MAX_NODES:raise InvalidExpression('node bound')
    def check(n,d=0):
        if d>MAX_DEPTH:raise InvalidExpression('depth')
        if isinstance(n,ast.Constant):bounded(n.value)
        elif isinstance(n,ast.Name) and n.id in ('x','y'):pass
        elif isinstance(n,ast.UnaryOp) and type(n.op) in (ast.UAdd,ast.USub):check(n.operand,d+1)
        elif isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.Mod):check(n.left,d+1);check(n.right,d+1)
        elif isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in (ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.Eq,ast.NotEq):check(n.left,d+1);check(n.comparators[0],d+1)
        elif isinstance(n,ast.IfExp):check(n.test,d+1);check(n.body,d+1);check(n.orelse,d+1)
        elif isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('min','max') and len(n.args)==2 and not n.keywords:
            for a in n.args:check(a,d+1)
        else:raise InvalidExpression('unsupported syntax')
    check(tree.body)
    return tree.body

def interpret(node,x,y):
    x,y=bounded(x),bounded(y)
    def ev(n):
        if isinstance(n,ast.Constant):return bounded(n.value)
        if isinstance(n,ast.Name):return x if n.id=='x' else y
        if isinstance(n,ast.UnaryOp):
            v=ev(n.operand);return bounded(v if isinstance(n.op,ast.UAdd) else -v)
        if isinstance(n,ast.BinOp):
            a,b=ev(n.left),ev(n.right);op=type(n.op)
            if op is ast.Add:return bounded(a+b)
            if op is ast.Sub:return bounded(a-b)
            if op is ast.Mult:return bounded(a*b)
            if b==0:raise InvalidExpression('division by zero')
            return bounded(a//b if op is ast.FloorDiv else a%b)
        if isinstance(n,ast.Compare):
            a,b=ev(n.left),ev(n.comparators[0]);op=type(n.ops[0]);return int({ast.Lt:a<b,ast.LtE:a<=b,ast.Gt:a>b,ast.GtE:a>=b,ast.Eq:a==b,ast.NotEq:a!=b}[op])
        if isinstance(n,ast.IfExp):return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n,ast.Call):
            a,b=(ev(v) for v in n.args);return min(a,b) if n.func.id=='min' else max(a,b)
        raise InvalidExpression('unsupported AST')
    return bounded(ev(node))

def evaluate_candidate(row,text):
    cases=row['hidden_cases'];passed=0
    try:n=parse(text)
    except InvalidExpression:return {'passed':0,'total':len(cases),'valid':False}
    valid=True
    for x,y,z in cases:
        try:passed+=int(interpret(n,x,y)==z)
        except InvalidExpression:valid=False
    return {'passed':passed if valid else 0,'total':len(cases),'valid':valid}

# Disjoint, predefined development families. The sealed design will use other
# skeletons (unary-variable/literal, two-variable mod/div nesting, conditional
# comparison over products) and independently review before generation.
def family(tier,i,rng):
    a=rng.choice([1,2,3,4]); b=rng.choice([1,2,3,4]); c=rng.choice([-2,-1,0,1,2]); k=rng.choice([2,3,4,5])
    if tier=='easy':
        name='binary_shift' if i%2==0 else 'binary_select'
        candidates=([f'x+y+{a}',f'x-y+{a}',f'y-x+{a}',f'x*y+{a}',f'x+y-{a}'] if i%2==0 else [f'min(x,y)+{a}',f'max(x,y)+{a}',f'min(x,y)-{a}',f'max(x,y)-{a}',f'x+y+{a}'])
    elif tier=='medium':
        name='nested_linear' if i%2==0 else 'nested_residue'
        candidates=([f'(x+{a})*y-{b}',f'(x-{a})*y-{b}',f'(x+{a})*y+{b}',f'x+{a}*(y-{b})',f'(y+{a})*x-{b}'] if i%2==0 else [f'(x+y*{a})%{k}',f'(x-y*{a})%{k}',f'(x*{a}+y)%{k}',f'(x+y*{a})//{k}',f'(x+y*{a}+1)%{k}'])
    elif tier=='hard':
        name='branch_linear' if i%2==0 else 'branch_residue'
        candidates=([f'x*{a}+y if x+y>{c} else y-{b}',f'x*{a}-y if x+y>{c} else y-{b}',f'x*{a}+y if x+y<{c} else y-{b}',f'x*{a}+y if x+y>{c} else x-{b}',f'x*{a}+y if x+y>{c} else y+{b}'] if i%2==0 else [f'(x+y)%{k} if x>y else x*{a}-{b}',f'(x-y)%{k} if x>y else x*{a}-{b}',f'(x+y)%{k} if x<y else x*{a}-{b}',f'(x+y)%{k} if x>y else y*{a}-{b}',f'(x+y)%{k} if x>y else x*{a}+{b}'])
    else:raise ValueError('tier')
    return name,candidates

def choose_cases(nodes,target,rng):
    # All candidate semantics computed on finite domain. Select *visible* cases
    # as task specification, with fixed greedy discrimination tie-breaking.
    scores={p:tuple(interpret(n,*p) for n in nodes) for p in DOMAIN}
    if len({tuple(scores[p][j] for p in DOMAIN) for j in range(len(nodes))})!=len(nodes):return None
    shuffled=list(DOMAIN);rng.shuffle(shuffled);remaining=set(range(len(nodes)))-{target};visible=[]
    while remaining:
        p=max((p for p in shuffled if p not in visible),key=lambda p:sum(scores[p][j]!=scores[p][target] for j in remaining))
        gone={j for j in remaining if scores[p][j]!=scores[p][target]}
        if not gone:return None
        visible.append(p);remaining-=gone
    # Exactly 3 visible cases (so # examples not a target-dependent hint).
    if len(visible)>3:return None
    visible+=( [p for p in shuffled if p not in visible][:3-len(visible)] )
    # 12 distinct independent hidden cases, first discriminate all wrong
    # alternatives then fixed random remaining. No hidden outputs in prompt.
    hidden=[];remaining=set(range(len(nodes)))-{target}
    while remaining:
        p=max((p for p in shuffled if p not in visible and p not in hidden),key=lambda p:sum(scores[p][j]!=scores[p][target] for j in remaining))
        gone={j for j in remaining if scores[p][j]!=scores[p][target]}
        if not gone:return None
        hidden.append(p);remaining-=gone
    hidden += [p for p in shuffled if p not in visible and p not in hidden][:12-len(hidden)]
    rng.shuffle(visible);rng.shuffle(hidden)
    return [(x,y,scores[(x,y)][target]) for x,y in visible],[(x,y,scores[(x,y)][target]) for x,y in hidden]

def generate_dev():
    rng=random.Random(DEV_SEED);out=[];seen=set();target_labels=set();behaviors=set();prompt_seen=set()
    for tier in TIERS:
        for i in range(N_PER_TIER):
            for _ in range(1000):
                f,exprs=family(tier,i,rng);nodes=[parse(x) for x in exprs]
                # Independently random correct option, later randomly permute display order.
                target=rng.randrange(5);key=ast.dump(nodes[target],include_attributes=False)
                behavior=tuple(interpret(nodes[target],*p) for p in DOMAIN)
                if key in target_labels or behavior in behaviors:continue
                pair=choose_cases(nodes,target,rng)
                if pair is None:continue
                visible,hidden=pair
                # Compact Python-like problem, no hidden cases/choices.
                prompt='# f(x,y): '+ ';'.join(f'({x},{y})={z}' for x,y,z in visible)+'\ndef f(x,y):return '
                if prompt in prompt_seen or len(prompt.encode())+max(len(x.encode()) for x in exprs)+2>CONTEXT:continue
                order=list(range(5));rng.shuffle(order);candidates=[exprs[j] for j in order];idx=order.index(target)
                ident=hashlib.sha256((tier+'|'+f+'|'+key+'|'+prompt).encode()).hexdigest()[:16]
                if ident in seen:continue
                row=dict(id=ident,tier=tier,family=f,prompt=prompt,candidates=candidates,correct_index=idx,visible_cases=visible,hidden_cases=hidden)
                seen.add(ident);target_labels.add(key);behaviors.add(behavior);prompt_seen.add(prompt);out.append(row);break
            else:raise RuntimeError(f'could not generate {tier} row {i}')
    rng.shuffle(out)
    return out

def stats(rows):
    return {'dev_seed':DEV_SEED,'sealed_seed_RESERVED':SEALED_SEED,'sealed_generated':False,'context':CONTEXT,'rows':len(rows),'tiers':dict(Counter(z['tier'] for z in rows)),'families':dict(Counter(z['family'] for z in rows)),'correct_positions':dict(Counter(z['correct_index'] for z in rows)),'max_combined_bytes_including_BOS_EOS':max(len(z['prompt'].encode())+max(map(lambda x:len(x.encode()),z['candidates']))+2 for z in rows),'hidden_cases_per_task':12,'visible_cases_per_task':3,'candidate_chance':.2,'rows_digest':hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
