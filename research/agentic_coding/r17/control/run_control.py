"""R17 bounded control-only launcher; four old reference dry proposals, no reference fits."""
import argparse,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]
ARCH=BASE/'r9/arch'; DATA_SOURCE=BASE/'r9/tinystories'; TRAIN_DIR=BASE/'r9/language/tinystories'
REF='hexode_local_global_overwrite'; CONTROL=REF+'_additive'; SEEDS=(913,914,915,916)
REF_SHA={913:'aaa322822762b0fe007930e39a50a7a5c6947768100d73350465ad082e325835',914:'a12274f69a233302f1a2fb8b2020ec3ce5f5714e3c3275f07994e03c437e8615',915:'732c0d88f0fb6982eb4a3f7fe807b4b1f41b239615cba404d81b0bd3506e54f9',916:'f68d1990c92ce98099905ed96c45429dd3eb714b0a3e3247e2787000fb8a7231'}
COMMON_DEPS=('lfm3_mini_spinor_ratios.py','lfm3_mini.py','lfm_h_parallel.py','lfm3_reference.py','lfm_spinor.py','delta_spinor.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def args(m,s,data):
 if m not in (REF,CONTROL):raise ValueError('arm')
 source='hexode_local_global' if m==REF else 'hexode_additive_control'
 deps=COMMON_DEPS if m==REF else ('hexode_local_global.py',*COMMON_DEPS)
 trainer=TRAIN_DIR/('train_tinystories_replication.py' if m==REF else 'train_tinystories_spinor_control.py')
 a=[sys.executable,'-u',str(trainer),'--name',m,'--seed',str(s),'--data',str(data),'--dataset-source',str(DATA_SOURCE/'prepare_tinystories.py'),'--dataset-converter',str(DATA_SOURCE/'prepare_local_ascii.py'),'--dataset-test',str(DATA_SOURCE/'test_prepare_tinystories.py'),'--module',str(ARCH/(source+'.py')),'--candidate-test',str(ARCH/('test_'+source+'.py'))]
 for d in deps:a+=['--dependency',str(ARCH/d)]
 return a
def read(p):return json.loads(p.read_text())
def mem_kib():
 for line in Path('/proc/meminfo').read_text().splitlines():
    if line.startswith('MemAvailable:'):return int(line.split()[1])
 raise ValueError('memory unavailable')
def verify_pair(s,w):
 refp=BASE/f'r16/replication/results/s{s}/{REF}.json'
 if sha(refp)!=REF_SHA[s]:raise ValueError('historical reference report drift')
 report=read(refp);old=dict(report['config']);old.pop('review_sha256');old['approved']=False
 a=read(w/(REF+'.proposal.json'));b=read(w/(CONTROL+'.proposal.json'))
 if old!=a or not report['source_data_rechecked'] or report['trace'][-1]['step']!=1200 or report['actual_train_budget']!=a['sampler']['1200']:raise ValueError('R16 reference dry/report mismatch')
 ignore={'name','scope','source_pins','model_config'}
 if {k:v for k,v in a.items() if k not in ignore}!={k:v for k,v in b.items() if k not in ignore}:raise ValueError('control common config mismatch')
 if b['name']!=CONTROL or b['params']!=250096 or b['approved'] or b['validation_digest']!='da8e82493fbe911b5414117d9593c603d00c0973cfe1a217587406ccf5d98ebd' or b['sampler']['1200']['ascii_labels']!=614400:raise ValueError('control arm/budget/validation')
 ap=a['source_pins'];bp=b['source_pins']
 for k in ('original_trainer','original_trainer_test','dataset_source','dataset_converter','dataset_test','common_language_trainer','common'):
    if ap[k]!=bp[k]:raise ValueError('source drift '+k)
 if bp['r16_trainer']!=ap['trainer'] or bp['r16_trainer_test']!=ap['trainer_test']:raise ValueError('R16 trainer drift')
 if bp['candidate']['dependency_hashes']!={'hexode_local_global.py':ap['candidate']['module_sha256'],**ap['candidate']['dependency_hashes']}:raise ValueError('control transitive source mismatch')
 return b
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--propose',action='store_true');p.add_argument('--gates',type=Path);a=p.parse_args()
 a.work.mkdir(parents=True,exist_ok=True);env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if a.propose:
    for s in SEEDS:
        w=a.work/f's{s}';w.mkdir(exist_ok=True)
        for m in (REF,CONTROL):subprocess.run(args(m,s,a.data)+['--propose-only','--out',str(w/(m+'.proposal.json'))],check=True,env=env)
        b=verify_pair(s,w);print(s,b['initialization_digest'],b['sampler']['1200'],flush=True)
    return
 if a.gates is None:raise ValueError('review gates required')
 if not set((2,3,4,5))<=os.sched_getaffinity(0):raise ValueError('CPU lanes missing')
 if mem_kib()<4*1024*1024:raise MemoryError('less than 4GiB available before wave')
 lock=(a.work/'wave.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for s in SEEDS:
    q=verify_pair(s,a.work/f's{s}');q['approved']=True
    if read(a.gates/f's{s}-{CONTROL}.json')!=q:raise ValueError('gate mismatch '+str(s))
 procs=[]
 try:
    for cpu,s in zip((2,3,4,5),SEEDS):
        w=a.work/f's{s}';r=w/CONTROL
        if (r/'report.json').exists():continue
        if mem_kib()<2*1024*1024:raise MemoryError('available memory <2GiB')
        resume=['--resume'] if (r/'checkpoint.pt').exists() else []
        f=(w/(CONTROL+'.log')).open('ab')
        cmd=['taskset','-c',str(cpu)]+args(CONTROL,s,a.data)+['--approval',str(a.gates/f's{s}-{CONTROL}.json'),'--out',str(w)]+resume
        procs.append((s,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env),f))
    errors=[]
    for s,p,f in procs:
        rc=p.wait();f.close()
        if rc:errors.append((s,rc))
    if errors:raise RuntimeError(str(errors))
 finally:
    for s,p,f in procs:
        if p.poll() is None:p.wait()
        if not f.closed:f.close()
 if any(not (a.work/f's{s}'/CONTROL/'report.json').is_file() for s in SEEDS):raise ValueError('missing terminal reports')
 print('terminal R17 four controls')
if __name__=='__main__':main()
