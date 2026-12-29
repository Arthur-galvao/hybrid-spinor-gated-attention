"""Synthetic fixtures only; no real data, final, or model training."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import random
from unittest.mock import patch
import json
import torch
from . import paired_trainer as P, train_codec as C, measure

def toy_bpe():
    rng=random.Random(5)
    s=[bytes(rng.randrange(256) for _ in range(128)) for _ in range(100)]
    s += [b"R:a.py\n"*100,b"W:a.py:2:X\n"*100,b"P=synthetic;H=history;N="*100,b"aaaa"*100]
    return C.BPECodec(measure.fit_tokenizer({"code":[(x,) for x in s]*2,"trace":[]},512))

def fixture(split):
    return [dict(split=split,prompt=f"P=toy{i};N=",completion=t,action=t[0])
            for i,t in enumerate(("R:a.py\n","W:b.py:2:X\n","T:c.py:1\n","S:d.py:3\n"))]

class Oracle(torch.nn.Module):
    """Causal trie of synthetic reference prefixes; unrelated to actual model."""
    def __init__(self,codec,rows):
        super().__init__()
        self.register_parameter("anchor",torch.nn.Parameter(torch.zeros(())))
        self.v=codec.vocab_size; self.table={}
        for r in rows:
            rec=C.encode_agent(codec,r["prompt"],r["completion"])
            for i in range(len(rec.ids)-1):
                p=rec.ids[:i+1]
                # Before prompt is complete, ambiguous next token is irrelevant.
                self.table[p]=rec.ids[i+1]
    def forward(self,x):
        z=torch.zeros((*x.shape,self.v),device=x.device)+self.anchor*0
        for i,row in enumerate(x.tolist()):
            for j in range(len(row)):
                t=self.table.get(tuple(row[:j+1]),C.EOS)
                z[i,j,t]=10
        return z

class Uniform(torch.nn.Module):
    def __init__(self,v):
        super().__init__()
        self.anchor=torch.nn.Parameter(torch.zeros(()));self.v=v
    def forward(self,x):
        return self.anchor+torch.zeros((*x.shape,self.v),device=x.device)

class TestPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.codecs=(C.ByteCodec(),toy_bpe())
    def test_sampling_inside_documents_utf8(self):
        docs=("abcé🔒é" * 30).encode(),("XYZ🥝"*30).encode(),b"short"
        a=P.sample_code(docs,seed=101,step=0,batch_size=64,code_bytes=23)
        self.assertEqual(a,P.sample_code(docs,seed=101,step=0,batch_size=64,code_bytes=23))
        for (b,) in a:
            self.assertLessEqual(len(b),23);b.decode("utf8")
            self.assertTrue(any(b in d for d in docs))
        self.assertNotEqual(a,P.sample_code(docs,seed=101,step=0,batch_size=64,code_bytes=23,dev=True))
    def test_schedule_raw_budget_pad_and_digest(self):
        docs=(b"aaaa"*100,b"bbbb"*10,b"ccc")
        data=P.PairedData(docs,docs,tuple(fixture("train")),tuple(fixture("dev")),{})
        hash_chains=[]; counts=[]
        for codec in self.codecs:
            digest="00"*32;counters={}
            for s in range(4):
                stream,rows=P.sample_step(data,seed=101,step=s,batch_size=8,code_bytes=32)
                self.assertEqual(stream,("code","workflow")[s%2])
                digest=P.chain_raw(digest,s,stream,rows)
                b=P.dynamic_batch(codec,rows,512)
                n=P.tally(b,stream)
                self.assertEqual(n["allocated_positions"],n["actual_positions"]+n["padding_positions"])
                self.assertEqual(n["raw_payload_bytes"],sum(len(x) for row in rows for x in row))
                expected=sum(len(row[-1]) for row in rows)
                self.assertEqual(n["supervised_original_bytes"],expected)
                P._add(counters,n)
            hash_chains.append(digest);counts.append(counters)
        self.assertEqual(hash_chains[0],hash_chains[1])
        for k in ("raw_payload_bytes","supervised_original_bytes","records"):self.assertEqual(counts[0][k],counts[1][k])
        self.assertNotEqual(counts[0]["actual_positions"],counts[1]["actual_positions"])
        with self.assertRaises(ValueError):P.dynamic_batch(self.codecs[0],[(b"abc"*20,)],2)
        with self.assertRaises(ValueError):P.sample_workflow(fixture("dev"),seed=0,step=0,batch_size=1)
    def test_normalized_loss_and_dev_code(self):
        for c in self.codecs:
            model=Uniform(c.vocab_size);rows=((b"aaaaaa",),(b"bb",))
            b=P.dynamic_batch(c,rows,512);t=P.tally(b,"code")
            loss=P.train_loss(model,c,b,"code")
            self.assertAlmostEqual(float(loss),math.log(c.vocab_size)*t["supervised_positions"]/t["supervised_original_bytes"],places=5)
            a=P.evaluate_code(model,c,[b"aaaaaa",b"bb"],context=512,budget=32,batch_size=2,batches=2,seed=7)
            framed=a["loss"]["framed"]
            expected=math.log2(c.vocab_size)*framed["supervised_positions"]/framed["original_payload_bytes"]
            self.assertAlmostEqual(framed["bits_per_original_payload_byte"],expected,places=5)
            self.assertTrue(model.training)
    def test_mock_full_workflow_eval(self):
        for c in self.codecs:
            rows=fixture("dev");model=Oracle(c,rows)
            out=P.evaluate_workflow(model,c,rows,context=512,batch_size=2,decode_count=4,seed=10)
            self.assertTrue(all(v==1. for v in out["action_rates"].values()))
            self.assertEqual(out["decode_counts"]["exact_completion"],4)
            self.assertEqual(out["decode_counts"]["grammar_valid"],4)
            self.assertEqual(out["decode_counts"]["path_correct"],4)
            self.assertEqual(out["decode_counts"]["revision_applicable"],3)
            self.assertEqual(out["decode_counts"]["revision_correct"],3)
            self.assertEqual(out["decode_counts"]["value_applicable"],1)
            self.assertEqual(out["decode_counts"]["value_correct"],1)
            self.assertEqual(out["decode_stops"],{"newline":4})
            self.assertEqual(out["causal_parity"]["teacher_vs_fixed_prefix"]["mismatched_rows"],0)
            self.assertEqual(out["causal_parity"]["perturbed_future_vs_fixed_prefix"]["mismatched_rows"],0)
            self.assertTrue(model.training)
            encoded=json.dumps(out)
            self.assertNotIn("P=toy",encoded);self.assertNotIn(".py",encoded)
            with self.assertRaises(ValueError):P.evaluate_workflow(model,c,fixture("train"),context=512,batch_size=2,decode_count=1,seed=10)
    def test_parse_no_execute_and_trailing_text(self):
        good=P._grammar_score(b"W:a.py:2:X\n","W:a.py:2:X\n")
        self.assertTrue(good["exact_completion"])
        bad=P._grammar_score(b"W:a.py:2:X\nEXTRA","W:a.py:2:X\n")
        self.assertFalse(bad["grammar_valid"]);self.assertFalse(bad["exact_completion"])
        self.assertFalse(P._grammar_score(b"\xff","R:a.py\n")["grammar_valid"])
        self.assertFalse(P._grammar_score(b"R:../a.py\n","R:a.py\n")["grammar_valid"])
    def test_prefix_causality_fails_closed(self):
        class Noncausal(Uniform):
            def forward(self,x):
                z=super().forward(x)
                # Make logits depend on future length/padding, violating prefix parity.
                z[:,:,ord("R")]=x.ne(C.PAD).sum(-1).float()[:,None]
                return z
        c=self.codecs[0]
        with self.assertRaisesRegex(ValueError,"causal/padding"):
            P.evaluate_workflow(Noncausal(c.vocab_size),c,fixture("dev"),context=512,batch_size=2,decode_count=0,seed=1)
    def test_run_rejects_unpaired_budget(self):
        def fake_arm(data,codec,name,args,seed):
            n={"records":1,"raw_payload_bytes":20,"supervised_original_bytes":5}
            return {"sample_digest":"00"*32 if name.endswith("untied") else "11"*32,
                    "train_counts":{"code":n,"workflow":n},
                    "code_dev":{"counts":n},"workflow_dev":{"counts":n,"decode_counts":{}}}
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/"aggregate.json"
            args=SimpleNamespace(r1_data=Path(td),r2_data=Path(td),r3_data=Path(td),
                                 output=output,seeds=[1])
            with patch.object(P,"_args",return_value=args),patch.object(P,"load_data",return_value=None), \
                 patch.object(P,"configure_runtime"),patch.object(C,"fit_approved",return_value=self.codecs[0]), \
                 patch.object(P,"train_arm",side_effect=fake_arm):
                with self.assertRaisesRegex(ValueError,"unpaired"):
                    P.run([])
            self.assertFalse(output.exists())

    def test_target_independent_shape_and_natural_diagnostic(self):
        c=self.codecs[0]
        prefix=[C.encode_prefix(c,b"prompt")]
        _,w1=P._fixed_eval_batch(c,((b"prompt",b"R:a.py\n"),),prefix,512)
        _,w2=P._fixed_eval_batch(c,((b"prompt",b"W:a.py:2:X\n"),),prefix,512)
        self.assertEqual(w1,w2)
        self.assertEqual(w1,len(prefix[0])+24)
        # Shape-dependent but per-shape causal synthetic model: fixed gate passes,
        # natural shape disagreement is reported, not silently interpreted as leak.
        class ShapeOnly(Uniform):
            def forward(self,x):
                z=super().forward(x)
                z[:,:,ord("R")]=float(x.shape[1])*.01
                return z
        out=P.evaluate_workflow(ShapeOnly(c.vocab_size),c,fixture("dev"),context=512,batch_size=2,decode_count=0,seed=1)
        self.assertEqual(out["causal_parity"]["teacher_vs_fixed_prefix"]["mismatched_rows"],0)
        self.assertEqual(out["causal_parity"]["perturbed_future_vs_fixed_prefix"]["mismatched_rows"],0)
        self.assertEqual(out["causal_parity"]["natural_vs_fixed_prefix"]["mismatched_rows"],4)

    def test_config_and_arm_scope(self):
        self.assertEqual(len(P.ARMS),4);self.assertEqual(set(v for v,_ in P.ARMS),{260,512})
        # No need to allocate real weights; inspect meta param configs in model audit.
        self.assertEqual(P.stream_at(0),"code");self.assertEqual(P.stream_at(1),"workflow")
        hashes=P.source_hashes()
        self.assertEqual(len(hashes),12)
        for k in ("tokenizer/aggregate.json","arch/models_r2.py","arch/upstream/hybrid_attention_benchmark.py",
                  "arch/upstream/nns.py","arch/upstream/nns_v3.py"):
            self.assertEqual(len(hashes[k]),64)

if __name__=="__main__":unittest.main()
