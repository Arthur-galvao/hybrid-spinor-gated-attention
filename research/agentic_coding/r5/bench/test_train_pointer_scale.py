"""Scale dispatch/paired source/sampler checks; no model training, final or writes."""
import copy
from pathlib import Path
import unittest
import torch
import train_pointer_scale as S
P=S.P

def args_for(target=500000,name="transformer_pointer_copy"):
    return S.parser().parse_args(["--name",name,"--source","workflow_r3","--seed","401",
        "--schedule","code1_workflow1","--objective","completion_action","--target",str(target),
        "--approved-scale"])

class TestScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_protocol_exact_and_private_output(self):
        for target in S.TARGETS:
            for name in S.NAMES:S.validate_args(args_for(target,name))
        for field,bad in (("target",250000),("name","transformer"),("seed",402),("steps",601),
            ("context",256),("batch",4),("schedule","workflow_only"),("objective","record_lm"),
            ("lr",.001),("threads",2),("eval_every",200),("val_batches",13),
            ("decode_count",25),("decode_seed",0),("action_weight",0.),("approved_scale",False),
            ("stop_after",0),("out",S.ROOT/"bench")):
            a=args_for();setattr(a,field,bad)
            with self.subTest(field=field):
                with self.assertRaises(ValueError):S.validate_args(a)

    def test_exact_budget_and_initialization(self):
        for target,n in S.EXPECTED_PARAMS.items():
            with self.subTest(target=target):
                torch.manual_seed(401);a=S.build_model(S.NAMES[0],target)
                torch.manual_seed(401);b=S.build_model(S.NAMES[1],target)
                self.assertEqual(sum(p.numel() for p in a.parameters()),n)
                self.assertEqual(sum(p.numel() for p in b.parameters()),n)
                self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
                self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
                x=torch.tensor([[257,65,66,65,67,0,256]])
                with torch.no_grad():la,lb=a(x),b(x)
                self.assertEqual(la.shape,(1,7,260));self.assertEqual(lb.shape,la.shape)
                self.assertTrue(torch.isfinite(la).all() and torch.isfinite(lb).all())
                self.assertFalse(torch.equal(la,lb))
                self.assertTrue(torch.allclose(la.exp().sum(-1),torch.ones(1,7),atol=1e-6))
                self.assertTrue(torch.allclose(lb.exp().sum(-1),torch.ones(1,7),atol=1e-6))
                del a,b

    def test_frozen_source_and_data_pins(self):
        hashes=S.source_hashes()
        S.confirm_pins(P.PINNED_DATA,P.PINNED_CODE,hashes)
        for key in ("r5/train_pointer_workflow.py","r5/train_pointer_scale.py","r5/arch/pointer_copy.py","r1/arch/models.py"):
            h=dict(hashes);h[key]="0"*64
            with self.assertRaises(ValueError):S.confirm_pins(P.PINNED_DATA,P.PINNED_CODE,h)
        for d,c in ((dict(P.PINNED_DATA,**{"train_128.npy":"x"}),P.PINNED_CODE),
                    (P.PINNED_DATA,dict(P.PINNED_CODE,**{"code_train.npy":"x"}))):
            with self.assertRaises(ValueError):S.confirm_pins(d,c,hashes)

    def test_actual_vanilla_baseline_comparison(self):
        for t in S.TARGETS:
            a=args_for(t);v,sha=S.load_baseline(a.baseline_dir,t)
            # Fake report from same aggregate structure, not an experimental score.
            copy_report=copy.deepcopy(v)
            copy_report["config"]["params"]=S.EXPECTED_PARAMS[t]
            result=S.compare(copy_report,v,sha)
            self.assertTrue(all(m["delta"]==0 for m in result["metrics"].values()))
            self.assertEqual(result["pointer_params"],S.EXPECTED_PARAMS[t])
            copy_report["sample_digest"]="x"
            with self.assertRaises(ValueError):S.compare(copy_report,v,sha)
            copy_report=copy.deepcopy(v);copy_report["trace"][-1]["dev"]["decode_seed"]=0
            with self.assertRaises(ValueError):S.compare(copy_report,v,sha)

    def test_read_only_sampler_exact(self):
        a=args_for(500000)
        train,dev,dh,_=P.load_train_dev(a.data,a.context,source=P.SOURCE)
        arrays,ch=P.load_code_train_dev(a.code_data,a.context)
        S.confirm_pins(dh,ch,S.source_hashes())
        self.assertEqual(len(dev),800)
        counts=P.counts_zero();digest="00"*32
        for step in range(a.steps):
            stream=P.select_stream(a.schedule,step)
            if stream=="workflow":
                x,y,v,c,k=P.agent_batch(train,a.batch,a.context,a.seed,step)
                P.update_counts(counts,stream,x,v,c,k,a.objective,a.action_weight)
                digest=P.digest_batch(digest,step,stream,x,y,v,c,k)
            else:
                x,y=P.batch(arrays["code_train"],a.batch,a.context,a.seed,step,0)
                P.update_counts(counts,stream,x)
                digest=P.digest_batch(digest,step,stream,x,y)
        self.assertEqual(counts,S.EXPECTED_COUNTS)
        self.assertEqual(digest,P.PINNED_INPUT_DIGEST)
        self.assertEqual(S.recheck_input_hashes(a),(dh,ch))

if __name__=="__main__":unittest.main()
