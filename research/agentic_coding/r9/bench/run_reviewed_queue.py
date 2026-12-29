"""Local bounded screen orchestration. Only launch approved, unfinished arms.
Registry/config passed externally; no final or data reads here. Per-run flock
is inherited by child so a restarting orchestrator cannot duplicate training.
"""
from __future__ import annotations
import argparse,fcntl,json,os,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=Path,required=True);p.add_argument("--config",type=Path,required=True)
    p.add_argument("--cores",nargs="+",type=int,required=True);p.add_argument("--idle-seconds",type=int,default=0)
    a=p.parse_args()
    if len(set(a.cores))!=len(a.cores) or not set(a.cores)<=os.sched_getaffinity(0):raise ValueError("invalid CPU assignment")
    config=json.loads(a.config.read_text());out=Path(config["out"]);out.mkdir(parents=True,exist_ok=True)
    trainer=Path(__file__).with_name("screen_architecture.py");jobs={};failed=set();last=time.monotonic()
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    while True:
        for cpu,(proc,key,fd,log) in list(jobs.items()):
            status=proc.poll()
            if status is not None:
                os.close(fd);log.close();del jobs[cpu];last=time.monotonic()
                print(f"{key} exit={status} CPU{cpu}",flush=True)
                if status!=0:failed.add(key)
        registry=json.loads(a.registry.read_text())
        for cpu in a.cores:
            if cpu in jobs:continue
            for j in registry:
                name,task=j["name"],j["task"];key=(name,task)
                if key in failed or any(r[1]==key for r in jobs.values()):continue
                seed=701 if task=="real_packed" else 401
                run=out/f"{task}-{name}-250000-s{seed}";run.mkdir(parents=True,exist_ok=True)
                if (run/"report.json").exists():continue
                approval=Path(config["gates"])/f"{name}-{task}.json"
                if not approval.exists():continue
                try:
                    marker=json.loads(approval.read_text())
                    if marker.get("approved") is not True:continue
                except (OSError,ValueError):continue
                fd=os.open(run/".lock",os.O_CREAT|os.O_RDWR,0o600)
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:os.close(fd);continue
                if (run/"report.json").exists():os.close(fd);continue
                cmd=["taskset","-c",str(cpu),config["python"],str(trainer),"--name",name,"--task",task,"--approval",str(approval),"--out",str(out),*config["common_args"]]
                if j.get("module"):
                    cmd+=["--module",j["module"],"--candidate-test",j["test"]]
                for dep in j.get("dependencies",[]):cmd+=["--dependency",dep]
                if (run/"checkpoint.pt").exists():cmd+=["--resume"]
                log=open(out/f"{name}-{task}.log","a")
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(fd,))
                jobs[cpu]=(proc,key,fd,log);last=time.monotonic()
                print(f"start {key} CPU{cpu}",flush=True);break
        if not jobs and time.monotonic()-last>=a.idle_seconds:break
        time.sleep(2)
    print("queue exhausted (or idle); failures",sorted(failed),flush=True)
if __name__=="__main__":main()
