"""Meta-only architecture counts at 250M; this allocates no weights and trains nothing."""
import json,sys,torch
from pathlib import Path
HERE=Path(__file__).resolve().parent;FAMILY=HERE.parent
R3=FAMILY.parent/('r3' if (FAMILY.parent/'r3').is_dir() else 'spinor-r3')
sys.path.insert(0,str(R3));from arch.models_r3 import build_model
def run():
 out={}
 for n in ('transformer','plain_transformer','spinor','spinor_gated','spinor_delta','spinor_additive','dual_history','dual_shift','no_spinor_delta','no_spinor_additive'):
  with torch.device('meta'):
   m=build_model(n,260,target_params=250000000,max_seq_len=512)
  params=sum(p.numel() for p in m.parameters())
  if not all(p.device.type=='meta' for p in m.parameters()):raise ValueError('nonmeta')
  out[n]={'params':params,'delta_pct':100*(params/250000000-1),'d_model':m.config.get('d_model'),
          'weights_fp32_gib':params*4/(2**30),'weights_grad_adam_fp32_gib':params*16/(2**30)}
 return {'note':'Meta construction only; no train, allocated model weights, GPU or quality claims. FP32 weights+grad+2 Adam moments only, excludes activations and workspace. Width-only scaling not optimum.','models':out}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(run(),indent=2)+'\n')
