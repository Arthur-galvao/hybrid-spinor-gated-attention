import unittest,torch
from torch.nn import functional as F
from lfm_h_parallel import *

class TestLFMH(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_frames_orthogonality_inverse_and_distinction(self):
        torch.manual_seed(11);x=torch.randn(2,7,104,dtype=torch.float64)
        frames=[rotate_pairs(x,p) for p in PHASES]
        for p,z in zip(PHASES,frames):
            self.assertTrue(torch.allclose(z.norm(dim=-1),x.norm(dim=-1),atol=1e-12))
            self.assertTrue(torch.allclose(rotate_pairs(z,-p),x,atol=1e-12))
        for i in range(3):
            for j in range(i):
                self.assertTrue(torch.allclose((frames[i]*frames[j]).sum(-1),-.5*x.square().sum(-1),atol=1e-11))
                self.assertFalse(torch.equal(frames[i],frames[j]))

    def test_fusion_symmetry_zero_safe_grad_and_outlier(self):
        torch.manual_seed(17);d=torch.randn(2,5,3,12,requires_grad=True)
        perm=torch.tensor([2,0,1])
        for mode in ("consensus","mean"):
            u,w,s=agreement_fusion(d,mode)
            p,v,t=agreement_fusion(d[:,:,perm],mode)
            self.assertTrue(torch.allclose(u,p,atol=1e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(w[:,:,perm],v,atol=1e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(s[:,:,perm],t,atol=1e-6,rtol=1e-5))
            self.assertTrue(torch.allclose(w.sum(-1),torch.ones_like(w[...,0])))
            g=torch.autograd.grad(u.square().sum(),d,retain_graph=True)[0]
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum()>0)
            equal=d[:,:,:1].expand_as(d)
            y,ww,_=agreement_fusion(equal,mode)
            self.assertTrue(torch.allclose(y,d[:,:,0],atol=1e-6))
            self.assertTrue(torch.allclose(ww,torch.full_like(ww,1/3),atol=1e-6))
            zero=torch.zeros_like(d,requires_grad=True)
            y,ww,_=agreement_fusion(zero,mode)
            self.assertEqual(y.count_nonzero().item(),0)
            self.assertTrue(torch.allclose(ww,torch.full_like(ww,1/3)))
            self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(),zero)[0]).all())
            near=(torch.randn_like(d)*1e-10).requires_grad_()
            y,ww,_=agreement_fusion(near,mode)
            self.assertTrue(torch.isfinite(y).all() and torch.isfinite(ww).all())
            self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(),near)[0]).all())
        # Wrong-majority counterexample: agreement is not truth. u,u,-u.
        z=torch.tensor([[[[1.,0.],[1.,0.],[-1.,0.]]]])
        c,w,_=agreement_fusion(z,"consensus");u,_,_=agreement_fusion(z,"mean")
        self.assertAlmostEqual(float(w[0,0,2]),.0090747,places=5)
        self.assertAlmostEqual(float(c[0,0,0]),.9818506,places=5)
        self.assertAlmostEqual(float(u[0,0,0]),1/3,places=6)

    def test_exact_params_init_rng_and_stage_count(self):
        torch.manual_seed(701);serial=build_serial("spinor_lfm3_9to1",260,250000,256)
        rng=torch.get_rng_state().clone()
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name)
            self.assertEqual(base.count_parameters(m),250040)
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),250040)
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            self.assertEqual(serial.state_dict().keys(),m.state_dict().keys())
            self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in serial.state_dict().items()))
            spin_shapes=[];lfm_shapes=[]
            h1=m.unit.spin.register_forward_pre_hook(lambda mod,args:spin_shapes.append(tuple(args[0].shape)))
            h2=m.unit.lfm.register_forward_pre_hook(lambda mod,args:lfm_shapes.append(tuple(args[0].shape)))
            try:y=m(torch.randint(260,(2,21)))
            finally:h1.remove();h2.remove()
            self.assertEqual(y.shape,(2,21,260))
            self.assertEqual(spin_shapes,[(6,21,104)]*3)
            self.assertEqual(lfm_shapes,[(2,21,104)])

    def test_branch_independence_diversity_and_aggregate_mask(self):
        torch.manual_seed(701);unit=build_model("lfm_h_consensus").unit
        h=torch.randn(2,17,104)
        with torch.no_grad():
            bat=unit.branch_deltas(h)
            for j,p in enumerate(PHASES):
                x=rotate_pairs(h,p);z=x
                for _ in range(3):z=z+unit.spin_scale*unit.spin(z)
                self.assertTrue(torch.allclose(bat[:,:,j],rotate_pairs(z-x,-p),atol=3e-6,rtol=1e-5))
            other=h.clone();other[1]=torch.randn_like(other[1])
            self.assertTrue(torch.allclose(bat[0],unit.branch_deltas(other)[0],atol=3e-6,rtol=1e-5))
            for j in (1,2):self.assertGreater((bat[:,:,0]-bat[:,:,j]).norm().item(),.1)
            mask=torch.ones(2,17,dtype=torch.bool);mask[:,10:]=False
            d=unit.diagnostic(h,mask)
            self.assertEqual(d["positions"],20)
            self.assertGreater(d["mean_normalized_spread"],0)
            self.assertLessEqual(d["mean_normalized_spread"],1.000001)
            self.assertTrue(1<=d["mean_effective_lanes"]<=3.000001)
            self.assertAlmostEqual(sum(d["mean_weights"]),1.,places=6)
            self.assertAlmostEqual(sum(d["tie_adjusted_selection"]),1.,places=6)
            print("synthetic branch aggregate",d,flush=True)

    def test_pre_lfm_cyclic_equivariance(self):
        # R_j frame group closes modulo 3. Rotate input by +120, permute
        # old branches [1,-1,0], then each unrotated delta rotates by +120.
        # Fusion must be equivariant before LFM; final LFM not constrained.
        for mode in ("consensus","mean"):
            torch.manual_seed(701);unit=build_model("lfm_h_"+mode).unit
            h=torch.randn(2,13,104)
            with torch.no_grad():
                a=unit.branch_deltas(h);b=unit.branch_deltas(rotate_pairs(h,1))
                expected=rotate_pairs(a[:,:,[1,2,0]],1)
                self.assertTrue(torch.allclose(b,expected,atol=4e-6,rtol=1e-5),
                                float((b-expected).abs().max()))
                f,_,_=agreement_fusion(a,mode);g,_,_=agreement_fusion(b,mode)
                self.assertTrue(torch.allclose(g,rotate_pairs(f,1),atol=4e-6,rtol=1e-5))

    def test_full_model_causal_batch_reset_and_live_grad(self):
        torch.manual_seed(22);x=torch.randint(260,(2,194));f=x.clone()
        f[:,57:]=torch.randint(260,(2,137));p=torch.cat((x[:,:57],torch.full((2,137),256,dtype=torch.long)),1)
        alter=x.clone();alter[1]=torch.randint(260,(194,))
        outs=[]
        for name in VARIANTS:
            torch.manual_seed(701);m=build_model(name);y=m(x)
            self.assertEqual(y.shape,(2,194,260));self.assertTrue(torch.isfinite(y).all())
            for v in (f,p,x[:,:57]):
                self.assertTrue(torch.allclose(y[:,:57],m(v)[:,:57],atol=6e-6,rtol=1e-5),name)
            self.assertTrue(torch.allclose(y[0],m(alter)[0],atol=6e-6,rtol=1e-5))
            self.assertTrue(torch.equal(y,m(x)),name)
            F.cross_entropy(y.reshape(-1,260),torch.randint(260,(388,))).backward()
            bad=[k for k,v in m.named_parameters() if v.grad is None or not torch.isfinite(v.grad).all() or not v.grad.abs().sum()>0]
            self.assertEqual(bad,[],name)
            outs.append(y.detach())
        self.assertFalse(torch.allclose(outs[0],outs[1]))

    def test_reusable_cell_no_extra_params(self):
        from lfm_spinor import SpinorLFMUnit
        for d in (32,40):
            torch.manual_seed(401);serial=SpinorLFMUnit(d,9,48,kind="conv")
            torch.manual_seed(401);p=ParallelSpinorLFMUnit(d,48,"consensus",kind="conv")
            self.assertEqual(base.count_parameters(serial),base.count_parameters(p))
            self.assertTrue(all(torch.equal(v,p.state_dict()[k]) for k,v in serial.state_dict().items()))
            self.assertEqual(p(torch.randn(2,13,d)).shape,(2,13,d))

if __name__=="__main__":unittest.main(verbosity=2)
