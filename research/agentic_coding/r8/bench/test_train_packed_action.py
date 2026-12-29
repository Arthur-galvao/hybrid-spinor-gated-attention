import json,os,tempfile,unittest
from pathlib import Path
import torch
from train_packed_action import *
DATA=Path(os.environ.get("R8_DATA",str(R2/"data")))
CLASSICAL=Path(os.environ.get("R8_CLASSICAL_MARKER",str(ROOT/"bench"/"packing_approval.json")))

class Tests(unittest.TestCase):
    def test_dry_exact_prior_and_cap(self):
        tr,dev,indices,meta,reconstructed,classical=dry_metadata(DATA,CLASSICAL)
        self.assertEqual(len(tr),3348);self.assertEqual(len(dev),837)
        self.assertEqual(meta["native256"],r7.PIN_SAMPLER["256"])
        self.assertEqual(meta["native512"],r7.PIN_SAMPLER["512"])
        self.assertEqual(meta["packed256"]["300"]["selection_digest"],r7.PIN_SAMPLER["256"]["300"]["selection_digest"])
        self.assertEqual(meta["packed256"]["300"]["counts"]["by_action"],{c:480 for c in CLASSES})
        self.assertEqual(meta["train_coverage"]["cap_violations"],0);self.assertEqual(meta["dev_coverage"]["cap_violations"],0)
        self.assertEqual(meta["packed256"]["300"]["unique_records"],1426)
        if PIN_PACKED_DRY:self.assertEqual(meta,PIN_PACKED_DRY)
    def test_initialization(self):
        torch.manual_seed(SEED);m=build_backbone("transformer")
        self.assertEqual(initialization_digest(m),r7.PIN_INITIALIZATION)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),PARAMS)
    def test_pack_label_independence(self):
        source="U:issue example\nA[old]:ls\nO[old]:file list\nA:"
        native=60
        p=pack(source,native)
        self.assertLessEqual(len(p.encode()),native)
        self.assertTrue(p.endswith("A:"))
        # Arguments contain only visible prefix and cap; no current label passed.
        a=Record(("t","c"),0,(257,*p.encode()))
        b=Record(("t","c"),4,(257,*pack(source,native).encode()))
        self.assertEqual(a.tokens,b.tokens)
    def test_review_gate(self):
        sources=source_hashes()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"marker.json"
            a=dict(approved=True,scope="R8 packed prompt-only restricted next-action neural diagnostic only",
                   source_hashes=sources,data_hashes=r7.PIN_DATA,sampler=PIN_PACKED_DRY,
                   reconstructed_review_sha256=PIN_RECONSTRUCTED_MARKER,classical_packing_review_sha256=PIN_CLASSICAL_MARKER,allowed_models=["transformer"])
            path.write_text(json.dumps(a))
            check_neural_review(path,sources,PIN_RECONSTRUCTED_MARKER,PIN_CLASSICAL_MARKER,"transformer")
            with self.assertRaises(ValueError):check_neural_review(path,sources,PIN_RECONSTRUCTED_MARKER,PIN_CLASSICAL_MARKER,"spinor")
            with self.assertRaises(ValueError):check_neural_review(path,sources,"bad",PIN_CLASSICAL_MARKER,"transformer")
            path.write_text(json.dumps(dict(approved=False)))
            with self.assertRaises(ValueError):check_neural_review(path,sources,PIN_RECONSTRUCTED_MARKER,PIN_CLASSICAL_MARKER,"transformer")
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
