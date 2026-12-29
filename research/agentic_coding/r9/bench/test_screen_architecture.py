import os,tempfile,unittest
from types import SimpleNamespace
from screen_architecture import *
class Tests(unittest.TestCase):
    def test_gate_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"marker.json";args=SimpleNamespace(approval=p,name="x",task="real_packed")
            a=dict(approved=True,scope="R9 one-seed matched architecture screen only",name="x",task="real_packed",target=250000,sources={"a":"b"},candidate={"module_sha256":"x"},data_hashes={"x":"y"},sampler={},params=249900,initialization_digest="a"*64)
            p.write_text(json.dumps(a))
            self.assertEqual(gate(args,{"a":"b"},{"module_sha256":"x"},{"x":"y"},{})[:2],(249900,"a"*64))
            with self.assertRaises(ValueError):gate(args,{"a":"c"},{"module_sha256":"x"},{"x":"y"},{})
    def test_workflow_sampler_counts_small(self):
        train=[{"prompt":"U:visible;A:","completion":"R:a.py:1\n"}]
        code=np.arange(2000,dtype=np.uint16)%260
        e=workflow_expected(train,code,{0,1,2,3,4})
        self.assertEqual(e[4]["counts"]["steps"],4);self.assertEqual(e[4]["counts"]["total_positions"],4096)
        self.assertEqual(e[4]["counts"]["workflow_actions"],16)
        verify_workflow(e[4]["counts"],e[4]["sample_digest"],e[4])
        with self.assertRaises(ValueError):verify_workflow(e[4]["counts"],"bad",e[4])
    def test_canonical_model(self):
        args=SimpleNamespace(module=None,name="transformer",task="real_packed")
        torch.manual_seed(701);m=build_candidate(args)
        self.assertEqual(initialization_digest(m),r7.PIN_INITIALIZATION)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),249681)
    def test_sources(self):
        s=canonical_sources()
        self.assertEqual(s["r3/workflow_eval.py"],PIN_R3_EVAL)
        self.assertEqual(s["r7/train_context_action.py"],r8.PIN_BASELINE_SOURCE)
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
