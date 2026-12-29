"""Bounded synthetic repair DSL. Never evaluates or executes source/user strings."""
from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Mapping
from types import MappingProxyType

OPS=("ADD","SUB","MUL","MIN","MAX")
KS=(1,2,3,4)
PUBLIC_X=(-5,0,5)
HIDDEN_X=(-6,-4,-3,-2,-1,1,2,3,4,6)
MAX_STEPS=12
FILE_RE=r"[a-z]\.py"
READ=re.compile(rf"R:({FILE_RE})")
WRITE_OP=re.compile(rf"W:({FILE_RE}):op:({'|'.join(OPS)})")
WRITE_K=re.compile(rf"W:({FILE_RE}):k:([1-4])")
PROJECT=re.compile(r"p[0-9a-f]{7}")

@dataclass(frozen=True)
class Expr:
    op:str
    k:int
    def __post_init__(self):
        if self.op not in OPS or type(self.k) is not int or self.k not in KS:
            raise ValueError("Expression outside finite DSL")

def apply(expr:Expr,x:int)->int:
    """Total on bounded domain of declared finite DSL, explicit arithmetic switch."""
    if type(x) is not int or not -6<=x<=6:raise ValueError("Input domain outside finite DSL")
    k=expr.k
    match expr.op:
        case "ADD":return x+k
        case "SUB":return x-k
        case "MUL":return x*k
        case "MIN":return min(x,k)
        case "MAX":return max(x,k)
        case _:raise ValueError("Unknown op")

@dataclass(frozen=True)
class Task:
    project:str
    split:str
    category:str
    initial:Mapping[str,Expr]
    goals:Mapping[str,Expr]
    targets:tuple[str,...]
    def __post_init__(self):
        if not PROJECT.fullmatch(self.project) or self.split not in ("train","dev","final"):
            raise ValueError("Invalid project/split")
        if not 1<=len(self.targets)<=2 or not 1<=len(self.initial)<=4:
            raise ValueError("File/target bound")
        if self.initial.keys()!=self.goals.keys() or not set(self.targets)<=self.initial.keys():
            raise ValueError("Inventory mismatch")
        if len(set(self.targets))!=len(self.targets) or any(not re.fullmatch(FILE_RE,k) for k in self.initial):
            raise ValueError("Invalid file names")
        if any(not isinstance(e,Expr) for e in (*self.initial.values(),*self.goals.values())):
            raise ValueError("Invalid expression")
        if any(self.initial[k]==self.goals[k] for k in self.targets) or any(
            self.initial[k]!=self.goals[k] for k in self.initial if k not in self.targets):
            raise ValueError("Target/distractor contract")
        object.__setattr__(self,"initial",MappingProxyType(dict(self.initial)))
        object.__setattr__(self,"goals",MappingProxyType(dict(self.goals)))
    def public_specs(self):
        # Only public cases. No hidden expected values or initial expressions in issue.
        return {f:tuple((x,apply(self.goals[f],x)) for x in PUBLIC_X) for f in self.targets}

def issue(task:Task)->str:
    inventory=",".join(task.initial)
    specs=";".join(f"{f}:"+",".join(f"{x}>{y}" for x,y in rows) for f,rows in task.public_specs().items())
    return f"P={task.project};files={inventory};fix={specs};H=;N="

def parse_command(raw):
    if not isinstance(raw,str) or len(raw)>40 or not raw.isascii():return None
    # Exact one command, permit one final newline; prohibit other whitespace.
    cmd=raw[:-1] if raw.endswith("\n") else raw
    if any(x in cmd for x in "\r\n\t "):return None
    if cmd=="T:all":return ("T",)
    if cmd=="S:all":return ("S",)
    m=READ.fullmatch(cmd)
    if m:return ("R",m[1])
    m=WRITE_OP.fullmatch(cmd)
    if m:return ("W",m[1],"op",m[2])
    m=WRITE_K.fullmatch(cmd)
    if m:return ("W",m[1],"k",int(m[2]))
    return None

class RepairEnv:
    """Agent-visible API: prompt() and step(command)->observation. Keep object
    in trusted host; model receives only prompt text, never Python objects.
    """
    def __init__(self,task:Task,max_steps=MAX_STEPS):
        if not 1<=max_steps<=MAX_STEPS:raise ValueError("Step limit")
        self._task=task;self._files=dict(task.initial);self._goal=dict(task.goals)
        self._public=task.public_specs();self._events=[]
        self.max_steps=max_steps;self.steps=0;self.invalid=0;self.tests=0
        self.done=False;self._score=None;self.submitted=False
    def prompt(self):
        # Delimiters occur only in host-controlled finite grammar or sanitized
        # invalid-command label. Raw invalid strings never enter prompt.
        h=";".join(self._events)
        return issue(self._task).replace(";H=;N=",f";H={h};N=")
    def _finalize(self,submitted:bool,reason:str="step_limit"):
        self.done=True;self.submitted=submitted
        # Hidden tests evaluated ONLY at submit. No per-case hidden values exposed.
        passed=total=0
        if submitted:
            for key,goal in self._goal.items():
                for x in HIDDEN_X:
                    total+=1;passed+=apply(self._files[key],x)==apply(goal,x)
        self._score={"submitted":submitted,"hidden_pass":submitted and passed==total,
                     "hidden_pass_count":passed if submitted else None,
                     "hidden_total":total if submitted else None,
                     "exact_patch":submitted and self._files==self._goal,
                     "steps":self.steps,"invalid_commands":self.invalid,"tests_run":self.tests,
                     "terminal":"submit" if submitted else reason}
    def abort_context(self):
        """Host ends run before model sees an oversized prompt, without hidden tests."""
        if self.done:raise RuntimeError("Terminal environment cannot be resumed")
        self._finalize(False,"context_limit")
    def score(self):
        if not self.done:raise RuntimeError("No score before terminal")
        return dict(self._score)
    def _public_test(self):
        # Actual outputs visible only from explicit T:all command.
        parts=[];passed=0;total=0
        for file,cases in self._public.items():
            actual=[]
            for x,y in cases:
                v=apply(self._files[file],x);actual.append(str(v));passed+=v==y;total+=1
            parts.append(f"{file}="+",".join(actual))
        return f"T:{passed}/{total}:"+"|".join(parts)
    def step(self,raw):
        if self.done:raise RuntimeError("Terminal environment cannot be resumed")
        self.steps+=1
        c=parse_command(raw)
        if c is None:
            self.invalid+=1;obs="E:command"
        elif c[0] in ("R","W") and c[1] not in self._files:
            self.invalid+=1;obs="E:path:"+c[1]
        elif c[0]=="R":
            f=c[1];e=self._files[f];obs=f"R:{f}:{e.op}:{e.k}"
        elif c[0]=="W":
            _,f,field,value=c;e=self._files[f]
            self._files[f]=Expr(value,e.k) if field=="op" else Expr(e.op,value)
            obs=f"W:{f}:{field}:{value}:ok"
        elif c[0]=="T":
            self.tests+=1;obs=self._public_test()
        else:
            self._finalize(True)
            return "S:pass" if self._score["hidden_pass"] else "S:fail"
        self._events.append(obs)
        if self.steps>=self.max_steps:self._finalize(False)
        return obs
