import unittest,torch
from linear_copy import *

def oracle(q,k,tokens,mode):
    T=q.shape[1];score=q@k.transpose(-1,-2)
    valid=(tokens>=0)&(tokens<256);mask=torch.ones(T,T,dtype=torch.bool).tril()[None]&valid[:,None,:]
    weights=score*mask;den=weights.sum(-1,keepdim=True);have=den>0
    weights=weights/torch.where(have,den,torch.ones_like(den))
    ids=tokens.clamp(0,255)
    if mode=='scrambled':ids=(197*ids+101)%256
    out=torch.zeros((*q.shape[:2],256),dtype=q.dtype).scatter_add(-1,ids[:,None].expand(-1,T,-1),weights)
    return out,have
class KernelTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_dense_kernel_oracle(self):
    for mode in ('copy','scrambled'):
     for T in (1,7,65):
      torch.manual_seed(T)
      q=features(torch.randn(2,T,5,dtype=torch.float64)).requires_grad_()
      k=features(torch.randn(2,T,5,dtype=torch.float64)).requires_grad_()
      x=torch.randint(255,(2,T));x[:,0]=257
      u,A,m=kernel_copy(q,k,x,mode=mode,chunk=7)
      a,b=oracle(q,k,x,mode)
      torch.testing.assert_close(u,a,rtol=1e-12,atol=1e-12);self.assertTrue(torch.equal(m,b))
      g=torch.randn_like(u)
      ug=torch.autograd.grad((u*g).sum(),(q,k),retain_graph=True)
      ag=torch.autograd.grad((a*g).sum(),(q,k),allow_unused=True)
      for x,y in zip(ug,ag):torch.testing.assert_close(x,y,rtol=1e-12,atol=1e-12)
 def test_state_chunk(self):
    torch.manual_seed(8)
    q=features(torch.randn(2,37,8,dtype=torch.float64));k=features(torch.randn_like(q));x=torch.randint(260,(2,37))
    full,st,m=kernel_copy(q,k,x,chunk=11)
    a,s1,m1=kernel_copy(q[:,:17],k[:,:17],x[:,:17],chunk=5)
    b,s2,m2=kernel_copy(q[:,17:],k[:,17:],x[:,17:],chunk=3,state=s1)
    torch.testing.assert_close(torch.cat([a,b],1),full,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(s2,st);self.assertTrue(torch.equal(torch.cat([m1,m2],1),m))
 def test_whole_model_pair_params_and_causal(self):
    torch.manual_seed(10);a=build_pointer('transformer')
    torch.manual_seed(10);b=build_linear_pointer('transformer')
    self.assertTrue(all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()))
    x=torch.randint(260,(2,37));v=x.clone();v[:,18:]=torch.randint(260,(2,19))
    y=b(x);z=b(v);short=b(x[:,:18])
    torch.testing.assert_close(y[:,:18],z[:,:18],rtol=1e-5,atol=5e-6)
    torch.testing.assert_close(y[:,:18],short,rtol=1e-5,atol=5e-6)
    torch.testing.assert_close(y.exp().sum(-1),torch.ones(x.shape),rtol=1e-6,atol=1e-6)
    F.cross_entropy(y.flatten(0,1),torch.randint(260,(74,))).backward()
    self.assertTrue(all(torch.isfinite(p.grad).all() for p in b.pointer.parameters()))
if __name__=='__main__':unittest.main()
