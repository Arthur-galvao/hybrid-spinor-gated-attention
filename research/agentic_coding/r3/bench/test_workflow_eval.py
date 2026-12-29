import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from workflow_eval import (evaluate_dev,parse_completion,load_train_dev,teacher_forced,
                           greedy_completion,decode_indices,sha256,BOS,EOS,V,SOURCE,CHOICES)

def row(i,action,completion,motif=None,split="dev"):
    project=f"p{i:07x}"
    return {"id":project,"project":project,"prompt":f"P={project};G=ab/XY;H=r:a:1:Q;N=",
            "completion":completion,"choices":list(CHOICES),"action":action,"split":split,
            "motifs":[motif] if motif else []}
ROWS=[row(1,"R","R:a.py\n"),row(2,"W","W:b.py:3:Y\n","testfail"),
      row(3,"T","T:a.py:4\n","stale"),row(4,"S","S:b.py:7\n","missing")]
class Mock(torch.nn.Module):
    def __init__(self,rows,override=None,bad_future=False):
        super().__init__()
        self.table={}
        self.bad_future=bad_future
        self.action_positions=set()
        for r in rows:
            p=(BOS,*r["prompt"].encode())
            self.action_positions.add(p)
            target=[*r["completion"].encode(),EOS]
            if override and r["action"] in override:
                target=[*override[r["action"]].encode(),EOS]
            for t in target:
                self.table[p]=t;p=(*p,t)
    def forward(self,x):
        z=torch.full((*x.shape,V),-4.,device=x.device)
        for b,tokens in enumerate(x.tolist()):
            for j in range(len(tokens)):
                prefix=tuple(tokens[:j+1]);pred=self.table.get(prefix,EOS)
                z[b,j,pred]=10.
                if self.bad_future and prefix in self.action_positions and j+1<len(tokens) and tokens[j+1]<256:
                    z[b,j,0]=20.
        return z
class NonActionMock(Mock):
    def forward(self,x):
        z=super().forward(x)
        for b,tokens in enumerate(x.tolist()):
            for j in range(len(tokens)):
                if tuple(tokens[:j+1]) in self.action_positions:z[b,j,ord("Z")]=11.
        return z
class SpecialMock(Mock):
    def forward(self,x):
        z=super().forward(x)
        for b,tokens in enumerate(x.tolist()):
            for j in range(len(tokens)):
                if tuple(tokens[:j+1]) in self.action_positions:z[b,j,256]=11.
        return z

class Test(unittest.TestCase):
    def test_perfect(self):
        model=Mock(ROWS);model.train()
        result=evaluate_dev(model,ROWS,128,batch_size=3)
        o=result["overall"]
        self.assertTrue(model.training)
        for k in ("unrestricted_correct_rate","constrained_correct_rate","exact_completion_rate",
                  "grammar_valid_rate","path_correct_rate","revision_correct_rate","value_correct_rate",
                  "joint_argument_correct_rate"):
            self.assertEqual(o[k],1.0)
        self.assertEqual(o["revision_applicable"],3);self.assertEqual(o["value_applicable"],1)
        self.assertEqual(o["completion_tokens"],sum(len(r["completion"].encode())+1 for r in ROWS))
        self.assertEqual(result["groups"]["motif"]["testfail"]["n"],1)
        self.assertLess(o["action_nll"],.001)
        # Reports aggregate only, no raw prompts/completions or project IDs.
        encoded=json.dumps(result)
        for r in ROWS:self.assertNotIn(r["project"],encoded);self.assertNotIn(r["prompt"],encoded)
    def test_argument_error(self):
        model=Mock(ROWS,{"W":"W:b.py:9:X\n"})
        o=evaluate_dev(model,ROWS,128)["overall"]
        self.assertEqual(o["unrestricted_correct_rate"],1.0)
        self.assertEqual(o["exact_completion_rate"],.75)
        self.assertEqual(o["path_correct_rate"],1.)
        self.assertEqual(o["revision_correct_rate"],2/3)
        self.assertEqual(o["value_correct_rate"],0.)
        self.assertEqual(o["joint_argument_correct_rate"],.75)
    def test_full_vocab_vs_constrained(self):
        o=evaluate_dev(NonActionMock(ROWS),ROWS,128)["overall"]
        self.assertEqual(o["constrained_correct_rate"],1.)
        self.assertEqual(o["unrestricted_correct_rate"],0.)
        self.assertEqual(o["action_in_allowed_rate"],0.)
        self.assertEqual(o["exact_completion_rate"],0.)
    def test_special_stop(self):
        o=evaluate_dev(SpecialMock(ROWS),ROWS,128)["overall"]
        self.assertEqual(o["stops"],{"special_token":4})
        self.assertEqual(o["grammar_valid_rate"],0.)
    def test_future_rejected(self):
        with self.assertRaisesRegex(ValueError,"causal/padding"):
            evaluate_dev(Mock(ROWS,bad_future=True),ROWS,128)
    def test_decode_subset(self):
        self.assertEqual(decode_indices(ROWS,2,11),decode_indices(ROWS,2,11))
        o=evaluate_dev(Mock(ROWS),ROWS,128,decode_count=0)["overall"]
        self.assertEqual(o["decoded_n"],0);self.assertIsNone(o["exact_completion_rate"])
        self.assertEqual(o["constrained_correct_rate"],1.)
        o=evaluate_dev(Mock(ROWS),ROWS,128,decode_count=2)["overall"]
        self.assertEqual(o["decoded_n"],2);self.assertEqual(o["exact_completion_rate"],1.)
    def test_final_rejected(self):
        final=[dict(r,split="final") for r in ROWS]
        with self.assertRaisesRegex(ValueError,"Wrong split label"):
            evaluate_dev(Mock(final),final,128)
        with self.assertRaisesRegex(ValueError,"Explicit"):
            evaluate_dev(Mock(ROWS),ROWS,128,source="proxy")
    def test_grammar(self):
        for r in ROWS:self.assertIsNotNone(parse_completion(r["completion"]))
        for bad in ["W:a.py:1\n","R:a.py:1\n","T:a.py:1:X\n","S:a.py\n","R:a.py","R:../a.py\n"]:
            self.assertIsNone(parse_completion(bad))
    def test_loader_no_final(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            train=[row(10,"R","R:a.py\n",split="train")]
            train[0]["prompt"]=train[0]["prompt"].replace("r:a:1:Q","r:a:2:Q")
            dev=[ROWS[0]]
            stats={"contexts":{"128":{}}}
            for split,rs in (("train",train),("dev",dev)):
                stem=f"{split}_128"
                (p/f"{stem}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rs))
                a=np.asarray([t for r in rs for t in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
                np.save(p/f"{stem}.npy",a)
                k={"sha256":sha256(p/f"{stem}.npy"),"records":len(rs),"actions":{"R":1}}
                k.update({q:1. for q in ("last_event_action","last_event_exact","last_relevant_action","last_relevant_exact","oracle_exact")})
                stats["contexts"]["128"][split]=k
            (p/"workflow_stats.json").write_text(json.dumps(stats))
            # No final data or manifest exists here. Loader cannot require/read it.
            a,b,h,base=load_train_dev(p,128,SOURCE)
            self.assertEqual(len(a),1);self.assertEqual(len(b),1)
            self.assertEqual(base["majority_action"],1.)
            self.assertTrue(all("final" not in k for k in h))
            with self.assertRaises(ValueError):load_train_dev(p,128,"real")
if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
