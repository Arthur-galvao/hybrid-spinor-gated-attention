import unittest,os
from diagnose_actions import views,fit_tfidf,metric,LABELS,scrub
from matched_context_ablation import load_matched
from pathlib import Path
import numpy as np
class Test(unittest.TestCase):
    def test_current_call_id_not_used(self):
        row={"prompt":"U:fix thing\nA[prior-id]:cat thing\nO[prior-id]:ok\nA:",
             "repository":"owner/repo","trajectory_id":"task-0001","call_id":"prior-id","action":"R"}
        changed=dict(row,call_id="different-future-id")
        self.assertEqual(views(row),views(changed))
        self.assertNotIn("prior-id",scrub(row))
        self.assertIn("cat thing",scrub(row))
    def test_train_vocab_only(self):
        # Dev completely disjoint vocabulary is zero feature after frozen train fit.
        X,D,v=fit_tfidf(["alpha beta alpha","alpha beta gamma"],["ZZZZZZZZ"],"combined")
        self.assertEqual(X.shape[0],2);self.assertEqual(D.shape[0],1)
        self.assertEqual(D.nnz,0)
    def test_metric_balanced_macro(self):
        y=list("RRRRWT SO".replace(" ",""));p=["R"]*len(y)
        d=metric(y,p);self.assertAlmostEqual(d["macro_action_accuracy"],.2)
    def test_approved_matched_alignment(self):
        by,overlap,_=load_matched(Path(os.environ["R2_DATA"]))
        self.assertEqual(overlap["train"]["matched"],3348);self.assertEqual(overlap["dev"]["matched"],837)
        self.assertEqual(overlap["train"]["only512"],1)
        for split in ("train","dev"):
            for T in (256,512):
                self.assertTrue(all("call_id" not in r and "completion" not in r for r in by[split][T]))
if __name__=="__main__":unittest.main()
