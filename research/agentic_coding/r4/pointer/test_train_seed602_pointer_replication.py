import tempfile,unittest,json
from pathlib import Path
import torch
from train_seed602_pointer_replication import *
ROOT=Path(__file__).resolve().parents[1]
BASELINE=next((ROOT/"bench"/"results-s601-baseline").glob("*/report.json"))
COPY=next((ROOT/"pointer"/"results-s601-pointer").glob("*/report.json"))
SCRAMBLED=next((ROOT/"pointer"/"results-s601-scrambled").glob("*/report.json"))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.hashes=load_train_oracle(ROOT/"env",SOURCE)
    def test_prior_pins_and_gate(self):
        payload=approval_payload(ROOT/"env",BASELINE,COPY,SCRAMBLED)
        self.assertEqual(payload["source"],"repair_r4_seed602_pointer_replication")
        self.assertEqual(payload["train_hashes"],self.hashes)
        self.assertEqual(payload["source_hashes"]["r4/pointer/train_scrambled_pointer_repair.py"],PINNED_SCRAMBLED_TRAINER)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json";p.write_text(json.dumps(dict(payload,approved=True)))
            self.assertEqual(verify_approval(p,payload),sha256(p))
            p.write_text(json.dumps(dict(payload,approved=False)))
            with self.assertRaises(ValueError):verify_approval(p,payload)
    def test_seed602_bitwise_init(self):
        torch.manual_seed(602);a=build_model("transformer_pointer_copy",V,250000,256)
        torch.manual_seed(602);b=build_model("transformer_pointer_scrambled",V,250000,256)
        self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
        self.assertTrue(all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()))
        self.assertEqual(sum(p.numel() for p in a.parameters()),249122)
        self.assertEqual(sum(p.numel() for p in b.parameters()),249122)
        self.assertEqual(a.pointer.mode,"copy");self.assertEqual(b.pointer.mode,"scrambled")
    def test_seed602_exact_dry(self):
        counts=empty_counts();digest="00"*32;allids=[]
        for step in range(600):
            ids,t=sample_batch(self.rows,4,256,602,step);allids.extend(ids)
            update_counts(counts,ids,self.rows,t,"completion_action",1.)
            digest=record_digest(digest,step,ids,self.rows,t)
        dry,h=declared_seed602()
        self.assertEqual(digest,EXPECTED_SEED602_DIGEST);self.assertEqual(digest,dry["sample_digest"])
        self.assertEqual(counts,dry["counts"]);self.assertEqual(len(set(allids)),dry["unique_records"])
        self.assertNotEqual(digest,EXPECTED_INPUT_DIGEST)
    def test_fixed_protocol_both_modes(self):
        for name in NAMES:
            a=parser().parse_args(["--source",SOURCE,"--name",name,"--seed","602","--approval","unused",
                                   "--baseline-report",str(BASELINE),"--copy-report",str(COPY),"--scrambled-report",str(SCRAMBLED)])
            validate(a);a.seed=601
            with self.assertRaises(ValueError):validate(a)
if __name__=="__main__":torch.set_num_threads(1);unittest.main()
