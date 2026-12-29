"""Finite-state, observation-only synthetic next coding-tool oracle.

Aliases are one lowercase letter for files <letter>.py. Patch variants are
single uppercase letters. No filesystem or shell command is ever executed.
"""
from dataclasses import dataclass
from collections import defaultdict
import re

ACTIONS="RWTS"
@dataclass
class File:
    revision:int=-1
    value:str|None=None
    missing:bool=False
    result:str|None=None  # pass p, fail f, transient e

def infer(primary, fallback, variants, observations):
    """Return exact next command by replaying *only* visible prior observations."""
    state=defaultdict(File)
    for event in observations:
        typ,k,*fields=event.split(":")
        s=state[k]
        if typ=="e":
            s.missing=True;s.value=None;s.result=None
            continue
        if typ not in ("r","m","x","w","t"):raise ValueError("bad event")
        revision=int(fields[0])
        if revision<s.revision:continue # delayed old observations, including test success
        if typ=="r":
            val=fields[1]
            if revision>s.revision or val!=s.value:
                s.result=None
            s.revision=revision;s.value=val;s.missing=False
        elif typ in ("m","x"):
            s.revision=revision;s.value=None;s.result=None;s.missing=False
        elif typ=="w":
            s.revision=revision;s.value=fields[1];s.result=None;s.missing=False
        elif typ=="t":
            # A test observation is usable only for a known matching revision.
            if revision==s.revision and s.value is not None:
                s.result=fields[1]
    path=fallback if state[primary].missing else primary
    s=state[path]
    if s.missing:raise ValueError("both candidates unavailable")
    label=path+".py"
    if s.value is None:return ("R",label)
    if s.value not in variants:return ("W",label,str(s.revision),variants[0])
    if s.result=="f":
        return ("W",label,str(s.revision),variants[1] if s.value==variants[0] else variants[0])
    if s.result=="p":return ("S",label,str(s.revision))
    return ("T",label,str(s.revision))

def encode_prompt(project,primary,fallback,variants,observations):
    # Fixed schema; no target class or length enters the prompt.
    return f"P={project};G={primary}{fallback}/{''.join(variants)};H=" + ";".join(observations) + ";N="

def parse_prompt(prompt):
    m=re.fullmatch(r"P=([a-z0-9]+);G=([a-z])([a-z])/([A-Z])([A-Z]);H=(.*);N=",prompt)
    if not m:raise ValueError("invalid prompt")
    project,primary,fallback,v1,v2,history=m.groups()
    return project,primary,fallback,(v1,v2),history.split(";") if history else []

def answer(prompt):
    _,p,f,v,h=parse_prompt(prompt)
    return ":".join(infer(p,f,v,h))+"\n"
