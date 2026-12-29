"""Fixed genuine repo-disjoint code continuation ranking, no execution.
Inputs are original pinned byte arrays and local attribution metadata only.
Return rows to local evaluator; reports contain counts/digests, never text.
"""
from __future__ import annotations
import hashlib, json, re, random, collections
from pathlib import Path
import numpy as np
from expression_tasks import generate_dev, stats as expression_stats

PIN={'train':'1cd06ebf2da6b7d8c9551fcac0c5f4d7d54b7341d60db13ae07bfef427ebac8e','val':'cc38e2ddf22e05d823b0a3c44b6236e1a911df7c6f8f03419dff2827c9bc39b3'}
SOURCE_PIN={'train':'513f1899fcce4906329a4bfc8b489b56e33c32da9af9bca18195ebfd4cd29f3b','val':'3b9d3e9fa140001d03493152495eb97bf44317c16c0ebb0320965c17c2453e58'}
SEED=914121;N_PER_LANGUAGE=12;CONTEXT=128
LEX=re.compile(r'\w+|[^\s\w]',re.UNICODE)

def norm(s):return re.sub(r'\s+','',s)
def tokens(s):return tuple(LEX.findall(s))
def shingle(s):return tuple(s[i:i+5] for i in range(max(0,len(s)-4)))
def digest(x):return hashlib.sha256(x).hexdigest()

def load(data_dir,split):
 p=Path(data_dir)/f'code_{split}.npy';assert digest(p.read_bytes())==PIN[split]
 a=np.load(p,allow_pickle=False);assert a.ndim==1 and a.dtype==np.uint16
 at=[json.loads(x) for x in (Path(data_dir)/f'attribution_{split}.jsonl').read_text().splitlines()]
 assert digest('\n'.join(x['url'] for x in at).encode())==SOURCE_PIN[split]
 st=np.flatnonzero(a==257);en=np.flatnonzero(a==258)
 assert len(st)==len(en)==len(at) and np.all(st<en) and np.all(st[1:]==en[:-1]+1) and st[0]==0 and en[-1]==len(a)-1
 rows=[]
 for k,(s,e) in enumerate(zip(st,en)):
  q=a[s+1:e];assert (q<256).all();text=bytes(q.tolist()).decode('utf-8');lang=at[k]['url'].split('#')[0].rsplit('.',1)[-1]
  rows.append((at[k]['repo'].lower(),lang,text))
 return rows

def kind(line):
 if re.match(r'return\b',line):return 'return'
 if re.match(r'(if|for|while|elif|else|switch|case)\b',line):return 'control'
 if re.search(r'(?<![=!<>])=(?!=)',line) or ':=' in line:return 'assignment'
 if re.search(r'\w\s*\([^)]*\)',line):return 'call'
 return None

def pool(rows):
 pool=[]
 for i,(repo,lang,text) in enumerate(rows):
  # Source prep concatenated docstring+'\n\n'+code; docs may have blank lines.
  # Only code-shaped lines after first separator, not claim a perfect parser.
  split=text.find('\n\n');lines=text[split+2:].splitlines(keepends=True) if split>=0 else []
  history=''
  for line in lines:
   line=line.rstrip('\r\n');stripped=line.lstrip(' \t');k=kind(stripped)
   b=line.encode();indent=line[:len(line)-len(stripped)]
   if k and 10<=len(b)<=38 and len(history.encode())>=40 and history.strip() and not stripped.startswith(('#','//','/*','*','"','\'')):
    # Last <=76 visible bytes, preserve UTF-8 validity and end of prior line.
    prompt=history.encode()[-76:].decode('utf-8','ignore')
    if len(prompt.encode())>=40 and len(tokens(prompt+line))>=10:
     pool.append((i,repo,lang,k,indent,line,prompt))
   history+=line+'\n'
 return pool

class NearAudit:
 """Bounded 5-token shingle retrieval; not exhaustive decontamination.
 Candidate windows from up to 4 least common query shingles (max256 postings
 each), equal token length, exact Jaccard over 5-token shingle sets.
 """
 def __init__(self,train):
  self.ts=[tokens(x[2]) for x in train];self.idx=collections.defaultdict(list)
  for ri,t in enumerate(self.ts):
   for j,g in enumerate(shingle(t)):
    p=self.idx[g]
    if len(p)<257:p.append((ri,j))
 def closest(self,text):
  t=tokens(text);groups=shingle(t);s=set(groups)
  if not s:return 0.,False
  picks=sorted(((j,g) for j,g in enumerate(groups) if g in self.idx),key=lambda a:(len(self.idx[a[1]]),a[0]));best=0.;checked=set();clipped=False
  for j,g in picks[:4]:
   posts=self.idx.get(g,());clipped|=len(posts)>256
   for ri,at in posts[:256]:
    k=max(0,at-j);v=(ri,k)
    if v in checked:continue
    checked.add(v);cand=set(shingle(self.ts[ri][k:k+len(t)]));best=max(best,len(s&cand)/len(s|cand))
  return best,clipped

def generate_dev_code(data_dir):
 train=load(data_dir,'train');val=load(data_dir,'val');tr_repos={x[0] for x in train};va_repos={x[0] for x in val};assert not tr_repos&va_repos
 p=pool(val);rng=random.Random(SEED);rng.shuffle(p);norm_train='\0'.join(norm(x[2]) for x in train);near=NearAudit(train)
 by=collections.defaultdict(list)
 for item in p:by[(item[2],item[3],len(item[5].lstrip(' \t').encode()))].append(item)
 result=[];counts=collections.Counter();repo_count=collections.Counter();seen=set();excluded=collections.Counter();closest=[];clipped=0
 for i,repo,lang,k,indent,true,prompt in p:
  if counts[lang]>=N_PER_LANGUAGE or repo_count[repo]>=6 or i in seen:continue
  span=prompt+true
  if norm(span) in norm_train:excluded['exact_normalized_span']+=1;continue
  score,clip=near.closest(span)
  if score>=.8:excluded['near_span_ge_.8']+=1;continue
  # Matching exact byte length avoids length shortcut; same language, apparent
  # code kind & indentation. Other validation repository/function only.
  other=by[(lang,k,len(true.lstrip(' \t').encode()))][:];rng.shuffle(other);choices=[true];used={i}
  for j,r,_,_,_,line,_ in other:
   line=indent+line.lstrip(' \t')
   if j in used or r==repo or line in choices:continue
   choices.append(line);used.add(j)
   if len(choices)==5:break
  if len(choices)!=5:excluded['no_four_matched_distractors']+=1;continue
  assert len(prompt.encode())+len(true.encode())+2<=CONTEXT
  rng.shuffle(choices);result.append({'tier':lang,'prompt':prompt,'candidates':choices,'correct_index':choices.index(true)});seen.add(i);counts[lang]+=1;repo_count[repo]+=1;closest.append(score);clipped+=int(clip)
  if all(counts[x]>=N_PER_LANGUAGE for x in ('py','go','java')):break
 assert all(counts[x]==N_PER_LANGUAGE for x in ('py','go','java')),dict(counts)
 rng.shuffle(result)
 # Return local rows only to scorer, aggregate does not include raw records.
 ag={'seed':SEED,'code_array_sha256':PIN,'attribution_url_digest':SOURCE_PIN,'train_repos':len(tr_repos),'val_repos':len(va_repos),'repo_overlap':0,'selected_true_repos':len(repo_count),'max_true_rows_per_repo':6,'distractors_from_other_repos_distinct_records':True,'n':len(result),'tiers':dict(counts),'candidate_chance':.2,'all_distractors_same_language_kind_and_byte_length_after_indent_normalization':True,'max_combined_bytes_BOS_EOS':max(len(r['prompt'].encode())+len(r['candidates'][0].encode())+2 for r in result),'excluded':dict(excluded),'exact_normalized_selected_full_spans':sum(norm(r['prompt']+r['candidates'][r['correct_index']]) in norm_train for r in result),'normalized_target_line_substring_count':sum(norm(r['candidates'][r['correct_index']]) in norm_train for r in result),'max_bounded_near_jaccard':max(closest),'mean_bounded_near_jaccard':sum(closest)/len(closest),'rows_with_truncated_near_postings':clipped,'rows_digest':digest(json.dumps(result,sort_keys=True,separators=(',',':')).encode()),'scope':'Held-out code-shaped lines from repo-disjoint original validation; true source continuation, not semantic correctness. Candidate choices matched exact byte length after copying prompt-compatible true indentation. Bounded shingle audit is not exhaustive.'}
 return result,ag

def expression_overlap(data_dir):
 train=load(data_dir,'train');records=[x[2] for x in train];raw='\0'.join(records);normal='\0'.join(norm(x) for x in records);rows=generate_dev();near=NearAudit(train);by={}
 for tier in ('easy','medium','hard'):
  zz=[r for r in rows if r['tier']==tier];target=[r['candidates'][r['correct_index']] for r in zz];spans=[r['prompt']+x for r,x in zip(zz,target)];sim=[near.closest(x)[0] for x in spans]
  by[tier]={'n':len(zz),'exact_full_task_substring':sum(x in raw for x in spans),'normalized_full_task_substring':sum(norm(x) in normal for x in spans),'target_expression_raw_substring':sum(x in raw for x in target),'target_expression_normalized_substring':sum(norm(x) in normal for x in target),'bounded_near_full_span_ge_.8':sum(x>=.8 for x in sim),'max_bounded_near_jaccard':max(sim)}
 return {'expression_stats':expression_stats(rows),'overlap_by_tier':by,'scope':'Checks original train-only corpus; generic expressions may overlap, no universal contamination guarantee.'}

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);a=ap.parse_args()
 _,ag=generate_dev_code(a.data);print(json.dumps({'code_span':ag,'expression_overlap':expression_overlap(a.data)},indent=2))
