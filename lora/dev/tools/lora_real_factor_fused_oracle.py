#!/usr/bin/env python3
"""CPU float64 oracle for a two-expert fused down-and-combine diagnostic."""
import argparse,json,struct
from pathlib import Path
import numpy as np
from lora_real_factor_oracle import bf32,bf_round,read_header

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=a.manifest.parent;manifest=json.loads(a.manifest.read_text())
 cfg=json.loads((a.adapter/'adapter_config.json').read_text());
 if cfg.get('r')!=1 or cfg.get('lora_alpha')!=1 or cfg.get('use_dora') or cfg.get('use_rslora'):raise ValueError('Unexpected adapter config')
 experts=[17,511]
 if manifest['expert_ids'] != experts or manifest['rank'] != 1 or manifest['scale'] != 1 or Path(manifest['adapter_path']).resolve() != a.adapter.resolve():raise ValueError('Manifest identity mismatch')
 if np.any(np.fromfile(d/'base.bf16',dtype='<u2')) or np.any(np.fromfile(d/'residual.bf16',dtype='<u2')):raise ValueError('Expected zero base and residual')
 x=bf32(np.fromfile(d/'input.bf16',dtype='<u2')).astype(np.float64).reshape(2,640);observed=bf32(np.fromfile(d/'grouped.bf16',dtype='<u2')).astype(np.float64).reshape(2,2560);combined=bf32(np.fromfile(d/'combined.bf16',dtype='<u2')).astype(np.float64).reshape(2560);route=np.fromfile(d/'routes.u32',dtype='<u4');weights=np.fromfile(d/'weights.f32',dtype='<f4').astype(np.float64)
 if route.tolist()!=[0,1] or weights.tolist()!=[.25,.625]:raise ValueError('Unexpected route or weight')
 offset,h=read_header(a.adapter/'adapter_model.safetensors');prefix='base_model.model.model.language_model.layers.0.mlp.experts.lora_'
 def factors(part,shape):
  inf=h[prefix+part+'.weight'];
  if inf['dtype']!='BF16' or inf['shape']!=list(shape):raise ValueError('Unexpected packed shape or dtype')
  return bf32(np.memmap(a.adapter/'adapter_model.safetensors',mode='r',dtype='<u2',offset=offset+inf['data_offsets'][0],shape=shape)).astype(np.float64)
 A=factors('A',(512,640));B=factors('B',(2560,512));delta=np.stack([(x[i]@A[e])*B[:,e] for i,e in enumerate(experts)]);ebits,expected=bf_round(delta);expected=expected.astype(np.float64)
 def checks(actual,expected,ebits):
  mag=ebits & np.uint16(0x7fff);nextmag=np.minimum(mag.astype(np.uint32)+1,0x7f7f).astype(np.uint16);step=np.abs(bf32(nextmag).astype(np.float64)-bf32(mag).astype(np.float64));err=np.abs(actual-expected);ok=err<=1e-6+2*step
  return {'pass':bool(ok.all()),'max_abs_error':float(err.max()),'mean_abs_error':float(err.mean()),'failed_elements':int((~ok).sum())}
 # Grouped values are rounded BF16 before native FP32 weighted combine.
 cbits,cexpected=bf_round(expected[0]*weights[0]+expected[1]*weights[1]);groups=[checks(observed[i],expected[i],ebits[i]) for i in range(2)];result=checks(combined,cexpected.astype(np.float64),cbits)
 out={'diagnostic':'original packed PEFT factors, F64 products, BF16 down output, weighted combine then BF16','experts':experts,'weights':weights.tolist(),'route_indices':route.tolist(),'base':'zero','tolerance':'1e-6 plus 2 BF16 steps at expected magnitude','grouped':groups,'combine':result,'nonzero_signal':bool(np.all(np.max(np.abs(delta),axis=1)>0)),'pass':all(g['pass'] for g in groups) and result['pass'] and bool(np.all(np.max(np.abs(delta),axis=1)>0)),'scope_limit':'standalone production fused down ax/apply and combine; excludes quantized base projection, gate/up, and full-model dispatch'}
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2));return 0 if out['pass'] else 1
if __name__=='__main__':raise SystemExit(main())
