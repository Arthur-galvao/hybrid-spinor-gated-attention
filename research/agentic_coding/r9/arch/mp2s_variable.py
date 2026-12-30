"""Reduced Spinor Loop Transformer §8.1/8.2 optimizer; CPU FP32, no §8.3 guards."""
import math,torch
from torch import nn
BETA_C=.92;BETA_M=.95;ROOT_ITERS=12;MUON_COEFFS=(3.4445,-4.775,2.0315);EPS=1e-7

def eligible(name,module):
    return isinstance(module,nn.Linear) and (name in ('patch','unpatch') or name.startswith(('prelude.','core.','coda.')))

def inverse_root(a,iters=ROOT_ITERS,guard=True):
    a=(a.float()+a.float().T)*.5
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not torch.isfinite(a).all():raise ValueError('invalid covariance')
    d=a.shape[0];i=torch.eye(d,dtype=a.dtype,device=a.device)
    alpha=float(torch.linalg.matrix_norm(a.double()))/2
    if not math.isfinite(alpha) or alpha<=0:raise ValueError('invalid root scale')
    y=a/alpha;z=i.clone()
    for _ in range(iters):
        t=(3*i-z@y)*.5;y=y@t;z=t@z
    p=(z+z.T)/(2*math.sqrt(alpha))
    if guard:
        r=float(torch.linalg.matrix_norm(p.double()@a.double()@p.double()-i.double()))/math.sqrt(d)
        if not math.isfinite(r) or r>1e-4 or not torch.isfinite(p).all():raise ValueError('inverse root residual gate')
    return p

def normalized_cov(ema,step):
    d=ema.shape[0];nu=1/(1-BETA_C**step)
    tau=max(float(torch.trace(ema.double()))*nu/d,1e-24)
    out=(.9*nu/tau)*ema.float()+.1*torch.eye(d,device=ema.device,dtype=torch.float32)
    return (out+out.T)*.5

def muon5(x):
    a,b,c=MUON_COEFFS;z=x
    for _ in range(5):
        if z.shape[0]<=z.shape[1]:
            g=z@z.T;z=a*z+(b*g+c*(g@g))@z
        else:
            g=z.T@z;z=a*z+z@(b*g+c*(g@g))
    return z

def preconditioned_update(m,pout,pin):
    x=pout@m@pin;x=x/(torch.linalg.matrix_norm(x)+EPS)
    q=muon5(x);u=pout@q@pin
    return torch.linalg.matrix_norm(q)*u/(torch.linalg.matrix_norm(u)+EPS)

class CovCapture:
    """Per-call activation/gradient Gram sums for each unique selected weight."""
    def __init__(self,model):
        self.modules={n:m for n,m in model.named_modules() if eligible(n,m)}
        if not self.modules:raise ValueError('empty selection')
        self.enabled=False;self.records={};self.handles=[m.register_forward_hook(self._hook(n)) for n,m in self.modules.items()]
    def _hook(self,name):
        def hook(mod,args,out):
            if not self.enabled:return
            if not mod.training or not torch.is_grad_enabled() or not out.requires_grad:raise ValueError('unexpected covariance forward')
            x=args[0].detach().float().reshape(-1,mod.in_features)
            with torch.no_grad():
                q=self.records[name];q['c'].add_(x.T@x);q['forward_visits']+=1;q['forward_sites']+=len(x)
            def backward(dy):
                if not self.enabled:raise ValueError('late covariance gradient')
                y=dy.detach().float().reshape(-1,mod.out_features)
                with torch.no_grad():
                    q=self.records[name];q['l'].add_(y.T@y);q['backward_visits']+=1;q['backward_sites']+=len(y)
                return dy
            out.register_hook(backward)
        return hook
    def begin(self):
        if self.enabled:raise ValueError('capture already active')
        self.records={}
        for n,m in self.modules.items():
            self.records[n]={'c':torch.zeros((m.in_features,m.in_features),dtype=torch.float32,device=m.weight.device),'l':torch.zeros((m.out_features,m.out_features),dtype=torch.float32,device=m.weight.device),'forward_visits':0,'backward_visits':0,'forward_sites':0,'backward_sites':0}
        self.enabled=True
    def finish(self,sites,depth=3):
        if not self.enabled:raise ValueError('capture not active')
        self.enabled=False
        for n,q in self.records.items():
            visits=depth if n.startswith('core.') else 1
            if q['forward_visits']!=visits or q['backward_visits']!=visits or q['forward_sites']!=visits*sites or q['backward_sites']!=visits*sites:raise ValueError('hook site/visit mismatch '+n)
            if not torch.isfinite(q['c']).all() or not torch.isfinite(q['l']).all():raise ValueError('nonfinite covariance')
        return self.records
    def close(self):
        for h in self.handles:h.remove()
        self.handles=[]
class MP2S:
    def __init__(self,model,lr=.003,weight_decay=.01):
        self.model=model;self.capture=CovCapture(model);self.lr=lr;self.wd=weight_decay;self.step_count=0
        self.weights={n:m.weight for n,m in self.capture.modules.items()};ids={id(w) for w in self.weights.values()}
        if len(ids)!=len(self.weights):raise ValueError('weight aliases not unique modules')
        self.excluded={n:p for n,p in model.named_parameters() if id(p) not in ids}
        self.adam=torch.optim.AdamW(list(self.excluded.values()),lr=lr,betas=(.9,.95),weight_decay=weight_decay)
        self.state={}
        for n,w in self.weights.items():
            o,i=w.shape
            self.state[n]={'C':torch.zeros((i,i),device=w.device,dtype=torch.float32),'L':torch.zeros((o,o),device=w.device,dtype=torch.float32),'Pin':torch.eye(i,device=w.device,dtype=torch.float32),'Pout':torch.eye(o,device=w.device,dtype=torch.float32),'mom':torch.zeros_like(w,dtype=torch.float32)}
        self.total_counts={n:{'forward_visits':0,'backward_visits':0,'forward_sites':0,'backward_sites':0} for n in self.weights}
    def zero_grad(self,set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)
    def begin(self):self.capture.begin()
    @torch.no_grad()
    def step(self,sites,ntok,clip_scale,lr,depth=3):
        if not (0<=clip_scale<=1 and math.isfinite(clip_scale) and ntok>0 and sites>0):raise ValueError('invalid step scaling')
        if depth not in (2,3,4):raise ValueError("invalid training depth")
        rec=self.capture.finish(sites,depth=depth);step=self.step_count+1
        for n,w in self.weights.items():
            if w.grad is None or not torch.isfinite(w.grad).all():raise ValueError('invalid weight gradient '+n)
            q=rec[n];st=self.state[n]
            st['C'].mul_(BETA_C).add_(q['c']/q['forward_sites'],alpha=1-BETA_C)
            # Mean-token CE scaling corrected exactly once; clip applied to covariance by s².
            st['L'].mul_(BETA_C).add_(q['l']/q['backward_sites'],alpha=(1-BETA_C)*ntok**2*clip_scale**2)
            if (step-1)%4==0:
                st['Pin']=inverse_root(normalized_cov(st['C'],step));st['Pout']=inverse_root(normalized_cov(st['L'],step))
            grad=w.grad.detach().float();st['mom'].mul_(BETA_M).add_(grad)
            m=BETA_M*st['mom']+grad
            u=preconditioned_update(m,st['Pout'],st['Pin'])
            if not torch.isfinite(u).all():raise ValueError('nonfinite MP update '+n)
            w.mul_(1-lr*self.wd).add_(u,alpha=-lr*.45*math.sqrt(max(w.shape)))
            for k in self.total_counts[n]:self.total_counts[n][k]+=q[k]
        self.adam.param_groups[0]['lr']=lr;self.adam.step();self.step_count=step
    def state_dict(self):
        if self.capture.enabled:raise ValueError('active hooks cannot checkpoint')
        return {'state':self.state,'adam':self.adam.state_dict(),'step_count':self.step_count,'total_counts':self.total_counts,'selection':list(self.weights),'excluded':list(self.excluded),'lr':self.lr,'wd':self.wd}
    def load_state_dict(self,q):
        if list(self.weights)!=q['selection'] or list(self.excluded)!=q['excluded'] or self.lr!=q['lr'] or self.wd!=q['wd']:raise ValueError('optimizer schema drift')
        if self.capture.enabled or q['step_count']<0:raise ValueError('invalid restore')
        for n,st in self.state.items():
            old=q['state'][n]
            if st.keys()!=old.keys() or any(st[k].shape!=old[k].shape or not torch.isfinite(old[k]).all() for k in st):raise ValueError('optimizer state drift')
        self.state=q['state'];self.adam.load_state_dict(q['adam']);self.step_count=q['step_count'];self.total_counts=q['total_counts']
    def analytic_bytes(self):
        return {'cov_and_root':sum(st[k].numel()*4 for st in self.state.values() for k in ('C','L','Pin','Pout')),
                'momentum':sum(st['mom'].numel()*4 for st in self.state.values()),
                'adam_excluded_m_v':sum(p.numel()*8 for p in self.excluded.values()),
                'capture_grams':sum((w.shape[0]**2+w.shape[1]**2)*4 for w in self.weights.values())}
