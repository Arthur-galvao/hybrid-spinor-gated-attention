import copy,unittest
import torch
from sparse_experts import *
class DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_routed_forward_grad(self):
        for dtype in (torch.float32,torch.float64):
            for t in (1,13,128):
                torch.manual_seed(151+t)
                a=Experts(80,4,61).to(dtype); b=copy.deepcopy(a);restore_sparse(b)
                x=torch.randn(2,t,80,dtype=dtype,requires_grad=True);y=x.detach().clone().requires_grad_(True)
                p=a(x);q=b(y);tol=3e-6 if dtype==torch.float32 else 1e-12
                torch.testing.assert_close(p,q,rtol=tol,atol=tol)
                v=torch.randn_like(p);(p*v).sum().backward();(q*v).sum().backward()
                torch.testing.assert_close(x.grad,y.grad,rtol=tol*6,atol=tol*6)
                for (n,u),(m,w) in zip(a.named_parameters(),b.named_parameters()):
                    self.assertEqual(n,m);torch.testing.assert_close(u.grad,w.grad,rtol=tol*10,atol=tol*10)
    def test_inactive_expert_zero_gradient(self):
        torch.manual_seed(3);a=Experts(8,4,4).double()
        with torch.no_grad():
            a.router.weight.copy_(torch.arange(4).double()[:,None].expand(4,8))
        b=copy.deepcopy(a);restore_sparse(b);x=torch.ones(3,4,8,dtype=torch.float64,requires_grad=True)
        y=x.detach().clone().requires_grad_(True)
        a(x).sum().backward();b(y).sum().backward()
        for n in ('w_gate','w_up','w_down'):
            self.assertTrue(torch.all(getattr(b,n).grad[:2]==0));torch.testing.assert_close(getattr(a,n).grad,getattr(b,n).grad)
    def test_full_model_param_and_parity(self):
        for name in ('transformer','spinor','spinor_gated'):
            torch.manual_seed(71);a=build_model(name,260,target_params=250000,max_seq_len=64)
            b=copy.deepcopy(a);ptrs={n:p.data_ptr() for n,p in b.named_parameters()};n=restore_sparse(b)
            self.assertGreater(n,0);self.assertEqual(count_parameters(a),count_parameters(b))
            self.assertEqual(ptrs,{k:p.data_ptr() for k,p in b.named_parameters()})
            self.assertEqual(list(a.state_dict()),list(b.state_dict()))
            x=torch.randint(260,(2,37));u=a(x);v=b(x)
            torch.testing.assert_close(u,v,rtol=2e-5,atol=4e-6)
            w=torch.randn_like(u);(u*w).mean().backward();(v*w).mean().backward()
            for (n,p),(m,q) in zip(a.named_parameters(),b.named_parameters()):
                self.assertEqual(n,m);self.assertEqual(p.grad is None,q.grad is None)
                if p.grad is not None: torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=1e-5)
    def test_analytical(self):
        d=theoretical_expert_matmul_flops(1024,80,61)
        self.assertEqual(d['dense'],2*d['sparse'])
if __name__=='__main__':unittest.main()
