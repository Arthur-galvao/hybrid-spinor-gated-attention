"""Fresh paired R17 launcher. Dry gates cannot start optimizer."""
import argparse,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]
ARCH=BASE/'r9/arch';TRAIN_DIR=BASE/'r9/language/tinystories'
REF='hexode_local_global_overwrite';CONTROL=REF+'_additive';SEEDS=(913,914,915,916)
COMMON_DEPS=('lfm3_mini_spinor_ratios.py','lfm3_mini.py','lfm_h_parallel.py','lfm3_reference.py','lfm_spinor.py','delta_spinor.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def args(m,s,a):
 source='hexode_local_global' if m==REF else 'hexode_additive_control'
 deps=COMMON_DEPS if m==REF else ('hexode_local_global.py',*COMMON_DEPS)
 z=[sys.executable,'-B','-u',str(TRAIN_DIR/'train_r17_fresh_pair.py'),'--name',m,'--seed',str(s),'--data',str(a.data),'--manifest-sha',a.manifest_sha,'--dataset-source',str(a.dataset_source),'--dataset-converter',str(a.dataset_converter),'--dataset-test',str(a.dataset_test),'--module',str(ARCH/(source+'.py')),'--candidate-test',str(ARCH/('test_'+source+'.py'))]
 for d in deps:z+=['--dependency',str(ARCH/d)]
 return z
def read(p):return json.loads(p.read_text())
def mem_kib():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])
 raise ValueError('memory unavailable')
def verify_pair(s,w,manifest_sha):
 a=read(w/(REF+'.proposal.json'));b=read(w/(CONTROL+'.proposal.json'))
 ignore={'name','source_pins','model_config'}
 if {k:v for k,v in a.items() if k not in ignore}!={k:v for k,v in b.items() if k not in ignore}:raise ValueError('paired common config mismatch')
 for m,q in [(REF,a),(CONTROL,b)]:
  if q['name']!=m or q['seed']!=s or q['params']!=250096 or q['approved'] or q['data_hashes']['stats.json']!=manifest_sha or q['sampler']['1200']['ascii_labels']!=614400 or q['sampler']['1200']['updates']!=1200:raise ValueError('arm/budget/data mismatch')
 ap=a['source_pins'];bp=b['source_pins']
 if {k:v for k,v in ap.items() if k!='candidate'}!={k:v for k,v in bp.items() if k!='candidate'}:raise ValueError('shared source drift')
 if bp['candidate']['dependency_hashes']!={'hexode_local_global.py':ap['candidate']['module_sha256'],**ap['candidate']['dependency_hashes']}:raise ValueError('control transitive source mismatch')
 return {REF:a,CONTROL:b}
def main():
 p=argparse.ArgumentParser()
 for k in ('data','work','dataset-source','dataset-converter','dataset-test'):
  p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--manifest-sha',required=True);p.add_argument('--propose',action='store_true');p.add_argument('--gates',type=Path);p.add_argument('--wave',type=int,choices=(1,2))
 a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 if sha(a.data/'stats.json')!=a.manifest_sha:raise ValueError('manifest changed')
 if a.propose:
  for s in SEEDS:
   w=a.work/f's{s}';w.mkdir(exist_ok=True)
   for m in (REF,CONTROL):subprocess.run(args(m,s,a)+['--propose-only','--out',str(w/(m+'.proposal.json'))],check=True,env=env)
   q=verify_pair(s,w,a.manifest_sha)[REF];print(s,q['initialization_digest'],q['validation_digest'],q['sampler']['1200'],flush=True)
  return
 if a.gates is None or a.wave is None:raise ValueError('independent review gates and explicit wave required')
 if not set((2,3,4,5))<=os.sched_getaffinity(0):raise ValueError('CPU lanes missing')
 if mem_kib()<4*1024*1024:raise MemoryError('available memory <4GiB')
 lock=(a.work/'wave.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for s in SEEDS:
  for m,q in verify_pair(s,a.work/f's{s}',a.manifest_sha).items():
   q=dict(q,approved=True)
   if read(a.gates/f's{s}-{m}.json')!=q:raise ValueError('gate mismatch '+str((s,m)))
 if a.wave==2 and any(not(a.work/f's{s}'/m/'report.json').is_file() for s in SEEDS[:2] for m in (REF,CONTROL)):raise ValueError('wave 1 not terminal')
 procs=[]
 try:
  for cpu,(s,m) in zip((2,3,4,5),[(s,m) for s in SEEDS[2*(a.wave-1):2*a.wave] for m in (REF,CONTROL)]):
   w=a.work/f's{s}';r=w/m
   if (r/'report.json').exists():continue
   if mem_kib()<2*1024*1024:raise MemoryError('available memory <2GiB')
   resume=['--resume'] if (r/'checkpoint.pt').exists() else []
   f=(w/(m+'.log')).open('ab')
   cmd=['taskset','-c',str(cpu)]+args(m,s,a)+['--approval',str(a.gates/f's{s}-{m}.json'),'--out',str(w)]+resume
   procs.append((s,m,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env),f))
  errors=[]
  for s,m,p,f in procs:
   rc=p.wait();f.close()
   if rc:errors.append((s,m,rc))
  if errors:raise RuntimeError(str(errors))
 finally:
  for s,m,p,f in procs:
   if p.poll() is None:p.wait()
   if not f.closed:f.close()
 if any(not(a.work/f's{s}'/m/'report.json').is_file() for s in SEEDS[2*(a.wave-1):2*a.wave] for m in (REF,CONTROL)):raise ValueError('missing terminal reports')
 print('terminal R17 wave',a.wave)
if __name__=='__main__':main()
