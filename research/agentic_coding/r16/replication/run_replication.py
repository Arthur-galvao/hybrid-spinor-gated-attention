"""Bounded, per-seed wave launcher. Proposal mode has no actual fit."""
import argparse,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]
ARCH=BASE/'r9/arch'; DATA_SOURCE=BASE/'r9/tinystories'
TRAINER=BASE/'r9/language/tinystories/train_tinystories_replication.py'
ARMS=('transformer','lfm3_mini_trihybrid','hexode_local_global_separate','hexode_local_global_overwrite')
OLD=BASE/'r9/observations/tinystories'
REPORT912={m:OLD/('hexode_core003' if m.startswith('hexode') else 'anchors001')/(m+'.json') for m in ARMS}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def args(m,s,data):
 a=[sys.executable,'-u',str(TRAINER),'--name',m,'--seed',str(s),'--data',str(data),'--dataset-source',str(DATA_SOURCE/'prepare_tinystories.py'),'--dataset-converter',str(DATA_SOURCE/'prepare_local_ascii.py'),'--dataset-test',str(DATA_SOURCE/'test_prepare_tinystories.py')]
 if m=='transformer':return a
 if m=='lfm3_mini_trihybrid':source='lfm3_mini';deps=('lfm3_reference.py','delta_spinor.py')
 else:source='hexode_local_global';deps=('lfm3_mini_spinor_ratios.py','lfm3_mini.py','lfm_h_parallel.py','lfm3_reference.py','lfm_spinor.py','delta_spinor.py')
 a+=['--module',str(ARCH/(source+'.py')),'--candidate-test',str(ARCH/('test_'+source+'.py'))]
 for d in deps:a+=['--dependency',str(ARCH/d)]
 return a
def mem_kib():
 for line in Path('/proc/meminfo').read_text().splitlines():
    if line.startswith('MemAvailable:'):return int(line.split()[1])
 raise ValueError('memory unavailable')
def check_proposal(m,seed,path):
 new=json.loads(path.read_text());old=json.loads(REPORT912[m].read_text())['config']
 ignore={'approved','scope','seed','sampler','initialization_digest','source_pins','review_sha256'}
 if {k:v for k,v in new.items() if k not in ignore}!={k:v for k,v in old.items() if k not in ignore}:raise ValueError('baseline config mismatch')
 oldp=old['source_pins'];newp=new['source_pins']
 if newp['original_trainer']!=oldp['trainer'] or newp['original_trainer_test']!=oldp['trainer_test']:raise ValueError('original trainer pin mismatch')
 for k in set(oldp)-{'trainer','trainer_test'}:
    if newp[k]!=oldp[k]:raise ValueError('source pin mismatch: '+k)
 if seed==912 and (new['sampler']!=old['sampler'] or new['initialization_digest']!=old['initialization_digest']):raise ValueError('historical seed dry mismatch')
 if new['sampler']['1200']['ascii_labels']!=614400 or new['validation_digest']!='da8e82493fbe911b5414117d9593c603d00c0973cfe1a217587406ccf5d98ebd':raise ValueError('budget/val mismatch')
 return new
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--seed',type=int,required=True,choices=(912,913,914,915,916));p.add_argument('--propose',action='store_true');p.add_argument('--gates',type=Path);a=p.parse_args()
 w=a.work/f's{a.seed}';w.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if a.propose:
    ps=[]
    for m in ARMS:
        dest=w/(m+'.proposal.json');subprocess.run(args(m,a.seed,a.data)+['--propose-only','--out',str(dest)],check=True,env=env);ps.append(check_proposal(m,a.seed,dest))
    if any(q['sampler']!=ps[0]['sampler'] for q in ps) or ps[2]['initialization_digest']!=ps[3]['initialization_digest']:raise ValueError('within-seed mismatch')
    print(a.seed,ps[0]['sampler']['1200'],ps[0]['validation_digest'])
    return
 if a.seed==912 or a.gates is None:raise ValueError('seed912 dry only; review gates required')
 if not set((2,3,4,5))<=os.sched_getaffinity(0):raise ValueError('CPU lanes missing')
 # 4 x ~0.5 GiB estimated plus 2 GiB free after launches.
 if mem_kib()<4*1024*1024:raise MemoryError('less than 4GiB available before wave')
 lock=(a.work/'wave.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for s in (913,914,915,916):
    for m in ARMS:
        q=check_proposal(m,s,a.work/f's{s}'/(m+'.proposal.json'));q['approved']=True
        if json.loads((a.gates/f's{s}-{m}.json').read_text())!=q:raise ValueError('gate mismatch '+m+str(s))
 procs=[]
 try:
    for cpu,m in zip((2,3,4,5),ARMS):
        r=w/m
        if (r/'report.json').exists():continue
        if mem_kib()<2*1024*1024:raise MemoryError('available memory <2GiB')
        resume=['--resume'] if (r/'checkpoint.pt').exists() else []
        f=(w/(m+'.log')).open('ab')
        cmd=['taskset','-c',str(cpu)]+args(m,a.seed,a.data)+['--approval',str(a.gates/f's{a.seed}-{m}.json'),'--out',str(w)]+resume
        procs.append((m,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env),f))
    errors=[]
    for m,p,f in procs:
        rc=p.wait();f.close()
        if rc:errors.append((m,rc))
    if errors:raise RuntimeError(str(errors))
 finally:
    for m,p,f in procs:
        if p.poll() is None:p.wait()
        if not f.closed:f.close()
 if any(not (w/m/'report.json').is_file() for m in ARMS):raise ValueError('missing terminal reports')
 print('terminal wave',a.seed)
if __name__=='__main__':main()
