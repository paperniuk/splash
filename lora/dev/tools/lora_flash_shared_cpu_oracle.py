#!/usr/bin/env python3
"""CPU float64 shared-expert down projection on all frozen Flash trace rows."""
import argparse,json
from pathlib import Path
import numpy as np
from lora_real_factor_oracle import bf32,bf_round,read_header

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();m=json.loads(a.manifest.read_text());config=json.loads((a.base/'config.json').read_text());q=config['quantization'];index=json.loads((a.base/'model.safetensors.index.json').read_text())['weight_map'];cfg=json.loads((a.adapter/'adapter_config.json').read_text())
 if cfg.get('r')!=1 or cfg.get('lora_alpha')!=1 or cfg.get('use_dora') or cfg.get('use_rslora'):raise ValueError('Unexpected PEFT config')
 module='language_model.model.layers.0.mlp.shared_expert.down_proj';fmt=q.get(module,q)
 if (fmt['bits'],fmt['group_size'],fmt.get('mode','affine'))!=(4,32,'affine'):raise ValueError('Unexpected quantization')
 def tensor(name):
  path=a.base/index[name];off,h=read_header(path);i=h[name];dt={'U32':'<u4','BF16':'<u2'}[i['dtype']];return np.memmap(path,dtype=dt,mode='r',offset=off+i['data_offsets'][0],shape=tuple(i['shape']))
 w=np.asarray(tensor(module+'.weight'));sc=bf32(tensor(module+'.scales')).astype(np.float64);bias=bf32(tensor(module+'.biases')).astype(np.float64);raw=((w[...,None]>>(np.arange(8,dtype=np.uint32)*4))&15).reshape(2560,640).astype(np.float64);matrix=(raw.reshape(2560,20,32)*sc[...,None]+bias[...,None]).reshape(2560,640)
 ap=a.adapter/'adapter_model.safetensors';off,h=read_header(ap)
 def factor(part):
  i=h['base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_'+part+'.weight'];
  if i['dtype']!='BF16':raise ValueError('Unexpected factor dtype')
  return bf32(np.memmap(ap,dtype='<u2',mode='r',offset=off+i['data_offsets'][0],shape=tuple(i['shape']))).astype(np.float64)
 A=factor('A');B=factor('B');
 if A.shape!=(1,640) or B.shape!=(2560,1):raise ValueError('Unexpected factor shapes')
 def read(name,dt,shape):
  d=np.fromfile(m['files'][name],dtype=dt)
  if d.size!=np.prod(shape):raise ValueError(f'Invalid shape {name}')
  return d.reshape(shape)
 rows=m['rows'];slots=m['routes_per_row'];ids=read('selected_experts','<u4',(rows,slots));routes=read('route_rows','<u4',(rows,slots));
 if not np.all(ids[:,-1]==512):raise ValueError('Missing shared expert')
 grouped=routes[:,-1];inter=np.fromfile(m['files']['intermediate'],dtype='<u2').reshape(-1,640);observed=np.fromfile(m['files']['adapted_expert_output'],dtype='<u2').reshape(-1,2560)
 if grouped.max()>=min(len(inter),len(observed)):raise ValueError('Invalid grouped route')
 x=bf32(inter[grouped]).astype(np.float64);native=bf32(observed[grouped]).astype(np.float64);base=bf_round(x@matrix.T)[1].astype(np.float64);delta=(x@A.T)@B.T;bits,expected=bf_round(base+delta);expected=expected.astype(np.float64);mag=bits&np.uint16(0x7fff);step=np.abs(bf32(np.minimum(mag.astype(np.uint32)+1,0x7f7f).astype(np.uint16)).astype(np.float64)-bf32(mag).astype(np.float64));err=np.abs(native-expected);bad=err>1e-6+2*step;rowmax=err.max(axis=1)
 out={'diagnostic_only':True,'rows':rows,'elements':native.size,'input':'captured native post-SwiGLU shared input','weight':'original checkpoint affine Q4 group32 with BF16 scale/bias','adapter':'original BF16 rank1 alpha1 shared down','tolerance':'absolute <= 1e-6 + 2 adjacent BF16 steps','failed_elements':int(bad.sum()),'failed_rows':int(np.any(bad,axis=1).sum()),'max_abs':float(err.max()),'mean_abs':float(err.mean()),'worst_row':int(rowmax.argmax()),'max_delta':float(np.max(np.abs(delta))),'pass':bool(not bad.any()),'limitations':'Does not test upstream routing/gate/up or full model; no unadapted shared native baseline; CPU float64 reduction differs from GPU FP32 reduction.'}
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
