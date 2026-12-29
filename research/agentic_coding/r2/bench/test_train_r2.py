import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from train_r2 import load_records,batch_rows,eval_record_dev,ROOT
from r2_records import agent_batch,agent_loss
class Fake(torch.nn.Module):
    def forward(self,x):
        z=torch.full((*x.shape,260),-4.)
        z[:,:,ord("R")]=5.;z[:,:,ord("x")]=8.
        return z
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.train,cls.dev,_=load_records(ROOT/"data","proxy",128)
    def test_split_mask(self):
        self.assertEqual(len(self.train),10000);self.assertEqual(len(self.dev),1000)
        b=batch_rows(self.dev[:8],128);x,y,v,c,a=b
        self.assertEqual(int(a.sum()),8)
        self.assertTrue(bool((a<=c).all() and (c<=v).all()))
        self.assertTrue(all(torch.equal(u,w) for u,w in zip(agent_batch(self.train,8,128,4,1),agent_batch(self.train,8,128,4,1))))
    def test_metric_unrestricted(self):
        r=eval_record_dev(Fake(),self.dev[:20],SimpleNamespace(batch=8,context=128,source="proxy"),False)
        self.assertEqual(r["unrestricted_accuracy"],0)
        self.assertEqual(r["choice_accuracy"],r["by_action"]["R"]["n"]/20)
        self.assertEqual(r["macro_choice_accuracy"],.25)
    def test_block_real_before_review(self):
        # gate deliberately rejects a missing review approval even for real names
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            for stem in ["train_128","dev_128"]:
                for suffix in ["jsonl","npy"]:
                    (tmp/f"{stem}.{suffix}").write_text("not valid data")
            with self.assertRaises(FileNotFoundError):load_records(tmp,"real",128)
if __name__=="__main__":unittest.main()
