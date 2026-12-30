"""R21 parameterized R19 E2-lite model; defaults to matched ~1M, legacy shape only for parity tests."""
import hashlib,math,torch
from dataclasses import dataclass
from torch import nn
from torch.nn import functional as F
NAMES=('paper_residual_fixed3','paper_sphere_fixed3','paper_sphere_random_depth','paper_sphere_random_anchor')
V=256;PATCH=4
@dataclass(frozen=True)
class Shape:
    dim:int=120
    heads:int=6
    byte_dim:int=76
    residual_ff:int=312
    sphere_ff:int=272
    def __post_init__(self):
        assert self.dim%self.heads==0 and self.dim//self.heads%2==0
        assert self.dim==3*(self.residual_ff-self.sphere_ff)
    @property
    def params(self):
        d,e=self.dim,self.byte_dim
        return 5*(4*d*d+3*d*self.residual_ff+2*d)+2*V*e+2*PATCH*e*d+6*e*e+2*d
DEFAULT=Shape()
LEGACY=Shape(60,6,32,156,136)
PARAMS=DEFAULT.params

def scaled_parts(x):
    # Never hide a nonfinite row; scale finite rows before computing Euclidean norm.
    finite=torch.isfinite(x).all(-1,keepdim=True)
    clean=torch.where(finite,x,torch.zeros_like(x))
    scale=clean.abs().amax(-1,keepdim=True).clamp_min(1e-12)
    z=clean/scale
    n=torch.linalg.vector_norm(z,dim=-1,keepdim=True)
    direction=z/n.clamp_min(1e-12)
    return finite,clean,scale,n,direction
def unit(x):
    finite,clean,scale,n,direction=scaled_parts(x)
    nearzero=(scale<=1e-12/n.clamp_min(1.))
    fallback=torch.zeros_like(x);fallback[...,0]=1
    good=torch.where(nearzero,fallback,direction)
    return torch.where(finite,good,torch.full_like(good,float('nan')))
def field_to_p(f):
    # p=.4*tanh(||F||/.8)*direction. At zero derivative=.5I.
    # Cap only saturated norm (tanh(25) rounds to 1 in FP32/64), avoiding overflow.
    finite,clean,scale,n,direction=scaled_parts(f)
    x=scale.clamp_max(20.)*n/.8
    ratio=torch.where(x<1e-4,1-x.square()/3+2*x.pow(4)/15,torch.ones_like(x))
    small=.5*clean*ratio
    large=.4*torch.tanh(x)*direction
    good=torch.where(x<1e-4,small,large)
    return torch.where(finite,good,torch.full_like(good,float('nan')))
def mobius_raw(s,p):
    dot=(s*p).sum(-1,keepdim=True);p2=p.square().sum(-1,keepdim=True)
    den=1+2*dot+p2
    # For unit s and |p|<=.4, denominator >=.36 exactly.
    return ((1-p2)*s+2*(1+dot)*p)/den
def sphere_update(s,f):
    # Mathematical sphere invariance; explicit FP32 renormalization controls drift.
    return unit(mobius_raw(s,field_to_p(f)))
def rotate_rope(x):
    HD=x.shape[-1];n=x.shape[-2];pos=torch.arange(n,device=x.device,dtype=x.dtype)
    inv=10000**(-torch.arange(0,HD,2,device=x.device,dtype=x.dtype)/HD)
    a=pos[:,None]*inv[None,:];c=a.cos();s=a.sin()
    u,v=x.reshape(*x.shape[:-1],HD//2,2).unbind(-1)
    return torch.stack((u*c-v*s,u*s+v*c),dim=-1).flatten(-2)

class Block(nn.Module):
    def __init__(self,sphere,shape):
        super().__init__();self.sphere=sphere;self.shape=shape
        D=shape.dim;w=shape.sphere_ff if sphere else shape.residual_ff
        self.gain1=nn.Parameter(torch.ones(D));self.gain2=nn.Parameter(torch.ones(D))
        self.q=nn.Linear(D,D,bias=False);self.k=nn.Linear(D,D,bias=False);self.v=nn.Linear(D,D,bias=False);self.o=nn.Linear(D,D,bias=False)
        if sphere:
            self.linear=nn.Linear(D,D,bias=False);self.left=nn.Linear(D,w,bias=False);self.right=nn.Linear(D,w,bias=False);self.down=nn.Linear(w,D,bias=False)
        else:
            self.left=nn.Linear(D,w,bias=False);self.right=nn.Linear(D,w,bias=False);self.down=nn.Linear(w,D,bias=False)
    def norm(self,h,g):
        D=self.shape.dim;return math.sqrt(D)*h*g if self.sphere else F.rms_norm(h,(D,),g,1e-6)
    def attn(self,x):
        D,H=self.shape.dim,self.shape.heads;HD=D//H;b,n,_=x.shape
        project=lambda z:z.reshape(b,n,H,HD).transpose(1,2)
        q,k,v=rotate_rope(project(self.q(x))),rotate_rope(project(self.k(x))),project(self.v(x))
        return self.o(F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.).transpose(1,2).reshape(b,n,D))
    def forward(self,h,anchor=None,coefficient=0.):
        q=self.attn(self.norm(h,self.gain1))
        if self.sphere:
            if anchor is not None:q=q+coefficient*anchor
            h=sphere_update(h,q)
            x=self.norm(h,self.gain2);f=self.linear(x)+self.down(self.left(x)*self.right(x))
            if anchor is not None:f=f+coefficient*anchor
            return sphere_update(h,f)
        h=h+q;x=self.norm(h,self.gain2)
        return h+self.down(F.silu(self.left(x))*self.right(x))

class PaperLoopLM(nn.Module):
    def __init__(self,name,shape=DEFAULT):
        super().__init__()
        if name not in NAMES:raise ValueError('unknown arm')
        self.shape=shape;D,H,E=shape.dim,shape.heads,shape.byte_dim;HD=D//H
        self.name=name;self.sphere=name!=NAMES[0];self.anchor=.1 if name==NAMES[3] else 0.
        self.byte_emb=nn.Embedding(V,E);self.patch=nn.Linear(PATCH*E,D,bias=False);self.bos=nn.Parameter(torch.empty(D))
        self.prelude=Block(self.sphere,shape);self.core=nn.ModuleList(Block(self.sphere,shape) for _ in range(3));self.coda=Block(self.sphere,shape)
        self.final_gain=nn.Parameter(torch.ones(D));self.unpatch=nn.Linear(D,PATCH*E,bias=False)
        self.scribe=nn.ModuleDict({f'{i}_{j}':nn.Linear(E,E,bias=False) for i in range(PATCH) for j in range(i)})
        self.head=nn.Linear(E,V,bias=False)
        self.config={'variant':name,'dim':D,'heads':H,'head_dim':HD,'byte_dim':E,'vocab':V,'patch':PATCH,'unique_blocks':5,'core_blocks_per_cycle':3,'ff_width':shape.sphere_ff if self.sphere else shape.residual_ff,'anchor':self.anchor,'sphere':self.sphere,'parameter_count':shape.params,'train_depth':'balanced R2/3/4' if name in NAMES[2:] else 'R3','attention':'causal RoPE QKVO, shared positions across loops','phase':'E2-lite component adaptation, not exact paper','causal_patch':'target-aligned: x[:,1:] known target prefix plus dummy; preceding patch shifted, strict within-patch scribe, x0 unused uniformly; 64 targets scored'}
    def prepare(self,x):
        if x.ndim!=2 or not 1<=x.shape[1]<=64:raise ValueError('invalid context')
        D=self.shape.dim;b,t=x.shape;n=(t+PATCH-1)//PATCH
        # Target prefix y_t=x_{t+1}; last target unknown, dummy never reaches its prediction.
        obs=F.pad(x[:,1:],(0,n*PATCH-(t-1)),value=0)
        emb=self.byte_emb(obs.reshape(b,n,PATCH));u=self.patch(emb.flatten(-2))
        h=torch.cat((self.bos.view(1,1,D).expand(b,1,D),u[:,:-1]),dim=1)
        if self.sphere:h=unit(h)
        h=self.prelude(h)
        return h,emb,t
    def depth_cycle(self,h,anchor):
        for z in self.core:h=z(h,anchor,self.anchor)
        return h
    def decode(self,h,emb,t):
        D,E=self.shape.dim,self.shape.byte_dim;q=self.coda(h)
        q=math.sqrt(D)*q*self.final_gain if self.sphere else F.rms_norm(q,(D,),self.final_gain,1e-6)
        q=self.unpatch(q).reshape(*q.shape[:-1],PATCH,E)
        pieces=[]
        for i in range(PATCH):
            z=q[:,:,i]
            for j in range(i):z=z+self.scribe[f'{i}_{j}'](emb[:,:,j])
            pieces.append(self.head(z))
        return torch.stack(pieces,dim=2).flatten(1,2)[:,:t]
    def forward(self,x,depth=3):
        if not 1<=depth<=12:raise ValueError('depth')
        h,emb,t=self.prepare(x);a=h
        for _ in range(depth):h=self.depth_cycle(h,a)
        return self.decode(h,emb,t)
    @torch.no_grad()
    def forward_depths(self,x,depths,diag=False):
        D=self.shape.dim;ds=set(depths)
        if not ds or min(ds)<1 or max(ds)>12:raise ValueError('depths')
        h,emb,t=self.prepare(x);a=h;out={};diagnostics={}
        for r in range(1,max(ds)+1):
            old=h;h=self.depth_cycle(h,a)
            if r in ds:
                out[r]=self.decode(h,emb,t)
                if diag and not torch.isfinite(h).all():
                    diagnostics[r]={'participation_rank':None,'top_eigen_fraction':None,'mean_angular_step_rad':None,'unit_norm_max_error':None,'finite_state':False}
                elif diag:
                    z=h.reshape(-1,D).double();z=z-z.mean(0);cov=z.T@z/max(1,len(z)-1);ev=torch.linalg.eigvalsh(cov).clamp_min(0)
                    total=ev.sum();rank=(total.square()/ev.square().sum().clamp_min(1e-30)) if total>0 else torch.zeros_like(total)
                    dot=(unit(old)*unit(h)).sum(-1).clamp(-1,1)
                    diagnostics[r]={'participation_rank':float(rank),'top_eigen_fraction':float(ev[-1]/total) if total>0 else 0.,'mean_angular_step_rad':float(dot.acos().mean()),'unit_norm_max_error':float((h.norm(dim=-1)-1).abs().max()) if self.sphere else None,'finite_state':True}
        return out,diagnostics

def init_named(m,seed):
    # Shape-compatible shared tensors receive exact same values across arms.
    # Separate per-name local CPU generator; global RNG not consumed.
    with torch.no_grad():
        for name,p in m.named_parameters():
            g=torch.Generator(device='cpu');digest=hashlib.sha256(f'{seed}:{name}:{tuple(p.shape)}'.encode()).digest();g.manual_seed(int.from_bytes(digest[:8],'little') & ((1<<63)-1))
            if 'gain' in name:p.fill_(1.)
            elif name=='bos':p.normal_(0,.02,generator=g)
            elif name=='byte_emb.weight':p.normal_(0,1,generator=g)
            else:
                bound=1/math.sqrt(p.shape[-1]);p.uniform_(-bound,bound,generator=g)
def build_model(name,seed,shape=DEFAULT):
    with torch.random.fork_rng(devices=[]):m=PaperLoopLM(name,shape)
    init_named(m,seed)
    if sum(p.numel() for p in m.parameters())!=shape.params:raise ValueError('parameter drift')
    return m
