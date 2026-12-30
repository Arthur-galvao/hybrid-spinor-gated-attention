"""Reduced MP2S A/B paired seed launcher, requires exact reference and review gates."""
import argparse,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[2];TRAIN=BASE/'r9/language/tinystories/train_r19_mp2s_cd.py'
NAMES=('paper_sphere_random_depth','paper_sphere_random_anchor');SEEDS=(913,914,915,916)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def args(m,s,a):
 return [sys.executable,'-B','-u',str(TRAIN),'--name',m,'--seed',str(s),'--data',str(a.data),'--dataset-source',str(a.dataset_source),'--dataset-converter',str(a.dataset_converter),'--dataset-test',str(a.dataset_test),'--manifest-sha',a.manifest_sha,'--reference-dir',str(a.reference_dir),'--b-reference-dir',str(a.b_reference_dir)]
def mem_kib():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])
 raise ValueError('memory unavailable')
def verify(s,w,manifest,reference_dir):
 q={m:read(w/(m+'.proposal.json')) for m in NAMES};a,b=[q[m] for m in NAMES]
 ignore={'name','model_config','initialization_digest','historical_control_sha256','historical_review_sha256','initial_eval_digest','selected_weights','excluded_weights','analytic_optimizer_bytes','expected_hook_counts'}
 for m,v in q.items():
  if {k:z for k,z in a.items() if k not in ignore}!={k:z for k,z in v.items() if k not in ignore}:raise ValueError('common optimizer pair config drift')
  if v['name']!=m or v['seed']!=s or v['params']!=251008 or v['approved'] or v['data_hashes']['stats.json']!=manifest or v['sampler']['1200']['ascii_labels']!=614400 or v['depth_schedule']['1200']['cycles']!=3600 or v['depth_schedule']['1200']['histogram']!={'2':400,'3':400,'4':400}:raise ValueError('identity/budget drift')
  if v['historical_control_sha256']!=sha(reference_dir/f's{s}'/(m+'.json')):raise ValueError('historical reference drift')
 return q
def main():
 p=argparse.ArgumentParser()
 for k in ('data','work','dataset-source','dataset-converter','dataset-test','reference-dir','b-reference-dir'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--manifest-sha',required=True);p.add_argument('--propose',action='store_true');p.add_argument('--gates',type=Path);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
 a.work.mkdir(parents=True,exist_ok=True);env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 if sha(a.data/'stats.json')!=a.manifest_sha:raise ValueError('manifest drift')
 if a.propose:
  for s in SEEDS:
   w=a.work/f's{s}';w.mkdir(exist_ok=True)
   for m in NAMES:subprocess.run(args(m,s,a)+['--propose-only','--out',str(w/(m+'.proposal.json'))],check=True,env=env)
   q=verify(s,w,a.manifest_sha,a.reference_dir);print(s,q[NAMES[0]]['shared_initialization_digest'],q[NAMES[0]]['validation_digest'],flush=True)
  return
 if a.gates is None or a.seed is None:raise ValueError('independent gates and explicit seed required')
 if not set((2,3))<=os.sched_getaffinity(0) or mem_kib()<4*1024*1024:raise ValueError('insufficient CPU lanes/memory')
 lock=(a.work/'wave.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for s in SEEDS:
  for m,q in verify(s,a.work/f's{s}',a.manifest_sha,a.reference_dir).items():
   if read(a.gates/f's{s}-{m}.json')!=dict(q,approved=True):raise ValueError('gate mismatch')
 if any(not(a.work/f's{s}'/m/'report.json').is_file() for s in SEEDS if s<a.seed for m in NAMES):raise ValueError('earlier seed incomplete')
 ps=[];w=a.work/f's{a.seed}'
 try:
  for cpu,m in zip((2,3),NAMES):
   r=w/m
   if (r/'report.json').exists():continue
   if mem_kib()<2*1024*1024:raise MemoryError('available memory <2GiB')
   resume=['--resume'] if (r/'checkpoint.pt').exists() else []
   f=(w/(m+'.log')).open('ab');cmd=['taskset','-c',str(cpu)]+args(m,a.seed,a)+['--approval',str(a.gates/f's{a.seed}-{m}.json'),'--out',str(w)]+resume
   ps.append((m,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env),f))
  errors=[]
  for m,p,f in ps:
   rc=p.wait();f.close()
   if rc:errors.append((m,rc))
  if errors:raise RuntimeError(str(errors))
 finally:
  for m,p,f in ps:
   if p.poll() is None:p.wait()
   if not f.closed:f.close()
 if any(not(w/m/'report.json').is_file() for m in NAMES):raise ValueError('missing terminal reports')
 print('terminal MP2S seed',a.seed)
if __name__=='__main__':main()
