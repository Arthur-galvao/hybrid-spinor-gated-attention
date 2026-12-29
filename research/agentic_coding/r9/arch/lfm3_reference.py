"""Tiny independently implemented LFM3-style primitives, not official checkpoint code."""
import torch
from torch import nn
from torch.nn import functional as F

OFFICIAL_REVISION = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
OFFICIAL_LAYER_TYPES = ("conv","conv","full_attention","conv",
    "sliding_attention","conv","full_attention","conv",
    "sliding_attention","conv","full_attention","conv",
    "sliding_attention","conv","full_attention","conv",
    "sliding_attention","conv","full_attention","conv",
    "sliding_attention","conv","full_attention","conv")

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        return (z * torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight

class GatedConv(nn.Module):
    def __init__(self, d_model, kernel_size=7):
        super().__init__()
        if kernel_size < 2:
            raise ValueError("kernel_size must be >=2")
        self.kernel_size = kernel_size
        self.input = nn.Linear(d_model,3*d_model,bias=False)
        self.conv = nn.Conv1d(d_model,d_model,kernel_size,groups=d_model,bias=False)
        self.output = nn.Linear(d_model,d_model,bias=False)
    def forward(self,x,segment_ids=None,state=None,return_state=False):
        b,c,u = self.input(x).chunk(3,-1)
        u = (b*u).transpose(1,2)
        k = self.kernel_size
        if segment_ids is not None and (state is not None or return_state):
            raise ValueError("packed segmented mode is stateless")
        history = u.new_zeros(u.shape[0],u.shape[1],k-1) if state is None else state
        if history.shape != (u.shape[0],u.shape[1],k-1):
            raise ValueError("invalid history shape")
        cat = torch.cat((history,u),dim=-1)
        if segment_ids is None:
            mixed = self.conv(cat)
        else:
            windows = cat.unfold(-1,k,1)
            # Each boundary resets, even if an earlier noncontiguous segment ID is reused.
            if segment_ids.shape != x.shape[:2]:
                raise ValueError("segment shape mismatch")
            boundaries = F.pad((segment_ids[:,1:] != segment_ids[:,:-1]).long(),(1,0))
            run = boundaries.cumsum(-1)
            wseg = F.pad(run,(k-1,0),value=-1).unfold(-1,k,1)
            mixed = torch.einsum("bdtk,dk->bdt",windows*(wseg==run[...,None])[:,None],self.conv.weight[:,0])
        y = self.output(c*mixed.transpose(1,2))
        return (y,cat[:,:,-(k-1):]) if return_state else y

class GatedGQA(nn.Module):
    def __init__(self,d_model,num_heads,num_kv_heads,kind,window=256):
        super().__init__()
        if d_model % num_heads or num_heads % num_kv_heads:
            raise ValueError("head divisibility")
        self.h,self.kv,self.head_dim=num_heads,num_kv_heads,d_model//num_heads
        self.rot_dim = self.head_dim//2 if kind=="full_attention" else self.head_dim
        if self.rot_dim % 2 or self.rot_dim < 2:
            raise ValueError("even rotary dimension required")
        self.theta = 1e6 if kind=="full_attention" else 10000.
        self.window = window if kind=="sliding_attention" else None
        self.q = nn.Linear(d_model,d_model,bias=False)
        self.k = nn.Linear(d_model,num_kv_heads*self.head_dim,bias=False)
        self.v = nn.Linear(d_model,num_kv_heads*self.head_dim,bias=False)
        self.out = nn.Linear(d_model,d_model,bias=False)
        self.gate = nn.Linear(d_model,num_heads,bias=False)
        self.q_norm,self.k_norm = RMSNorm(self.head_dim),RMSNorm(self.head_dim)
    def _rope(self,x,pos):
        n=self.rot_dim
        freq=torch.arange(0,n,2,dtype=torch.float32,device=x.device)/self.head_dim
        inv=F.pad(self.theta**(-freq),(0,(self.head_dim-n)//2))
        phi=pos.float()[...,None]*inv
        cos,sin=phi.cos()[:,None],phi.sin()[:,None]
        a,b=x.float().chunk(2,dim=-1)
        return torch.cat((a*cos-b*sin,b*cos+a*sin),dim=-1).to(x.dtype)
    def forward(self,x,segment_ids=None):
        b,t,d=x.shape
        pos=torch.arange(t,device=x.device).expand(b,-1)
        if segment_ids is not None:
            if segment_ids.shape!=(b,t):
                raise ValueError("segment shape mismatch")
            boundary=F.pad(segment_ids[:,1:]!=segment_ids[:,:-1],(1,0),value=True)
            runs=boundary.long().cumsum(-1)
            start=torch.where(boundary,pos,torch.zeros_like(pos)).cummax(-1).values
            pos=pos-start
        q=self.q_norm(self.q(x).reshape(b,t,self.h,self.head_dim)).transpose(1,2)
        k=self.k_norm(self.k(x).reshape(b,t,self.kv,self.head_dim)).transpose(1,2)
        v=self.v(x).reshape(b,t,self.kv,self.head_dim).transpose(1,2)
        q=self._rope(q,pos)
        k=self._rope(k,pos).repeat_interleave(self.h//self.kv,dim=1)
        v=v.repeat_interleave(self.h//self.kv,dim=1)
        index=torch.arange(t,device=x.device)
        lag=index[:,None]-index[None,:]
        allowed=lag>=0
        if self.window is not None:
            allowed=allowed&(lag<self.window)
        if segment_ids is not None:
            allowed=allowed[None,None]&(runs[:,None,:,None]==runs[:,None,None,:])
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed)
        y=a.transpose(1,2)*self.gate(x).sigmoid().unsqueeze(-1)
        return self.out(y.reshape(b,t,d))

class LFM3Block(nn.Module):
    """One decoder layer; kind chooses one of the three official mixers."""
    def __init__(self,d_model:int,hidden_dim:int,kind='conv',num_heads=4,num_kv_heads=1,window=256,kernel_size=7):
        super().__init__()
        if kind not in ("conv","full_attention","sliding_attention"):
            raise ValueError("unknown mixer")
        self.kind=kind
        self.operator=GatedConv(d_model,kernel_size) if kind=="conv" else GatedGQA(d_model,num_heads,num_kv_heads,kind,window)
        self.pre_op,self.post_op,self.pre_ffn,self.post_ffn=(RMSNorm(d_model) for _ in range(4))
        self.ff1=nn.Linear(d_model,hidden_dim,bias=False)
        self.ff3=nn.Linear(d_model,hidden_dim,bias=False)
        self.ff2=nn.Linear(hidden_dim,d_model,bias=False)
    def forward(self,x,segment_ids=None,state=None,return_state=False):
        z=self.pre_op(x)
        if self.kind=="conv":
            y=self.operator(z,segment_ids,state,return_state)
            if return_state:
                y,new_state=y
        else:
            if state is not None or return_state:
                raise ValueError("reference attention does not implement KV cache")
            y=self.operator(z,segment_ids)
        x=x+self.post_op(y)
        z=self.pre_ffn(x)
        x=x+self.post_ffn(self.ff2(F.silu(self.ff1(z))*self.ff3(z)))
        return (x,new_state) if return_state else x

def parameter_count(d_model,hidden_dim,kind='conv',num_heads=4,num_kv_heads=1,kernel_size=7):
    d,i=d_model,hidden_dim
    if kind=="conv":
        return 4*d*d+kernel_size*d+3*d*i+4*d
    if kind not in ("full_attention","sliding_attention"):
        raise ValueError("unknown mixer")
    return 2*d*d+2*d*(d//num_heads)*num_kv_heads+d*num_heads+2*(d//num_heads)+3*d*i+4*d
