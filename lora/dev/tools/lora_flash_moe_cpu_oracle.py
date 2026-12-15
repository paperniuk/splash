#!/usr/bin/env python3
"""CPU reference for one traced Flash layer-0 MoE token (original source weights).

Only row zero and its actual routed/shared experts are read; no GPU or MLX.
Native trace manifest provides the route-to-grouped mapping and artifact paths.
"""
import argparse,json,struct
from pathlib import Path
import numpy as np
from lora_real_factor_oracle import bf32,bf_round,read_header

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 m=json.loads(a.manifest.read_text());config=json.loads((a.base/'config.json').read_text());quant=config['quantization'];index=json.loads((a.base/'model.safetensors.index.json').read_text())['weight_map'];cfg=json.loads((a.adapter/'adapter_config.json').read_text());
 if cfg.get('r')!=1 or cfg.get('lora_alpha')!=1 or cfg.get('use_dora') or cfg.get('use_rslora'):raise ValueError('Unexpected LoRA config')
 headers={};ap=a.adapter/'adapter_model.safetensors';ao,ah=read_header(ap)
 def from_weight(key,expert=None):
  path=a.base/index[key]
  if path not in headers:headers[path]=read_header(path)
  offset,h=headers[path];info=h[key];dt={'U32':'<u4','BF16':'<u2'}[info['dtype']];arr=np.memmap(path,dtype=dt,mode='r',offset=offset+info['data_offsets'][0],shape=tuple(info['shape']));return np.array(arr if expert is None else arr[expert])
 def dense(expert,part):
  shared=expert==512;module='language_model.model.layers.0.mlp.'+('shared_expert.' if shared else 'switch_mlp.')+part; q=quant.get(module,quant);bits=q['bits'];group=q['group_size'];
  if (bits,group)!=((4,32) if shared else (2,64)) or q.get('mode','affine')!='affine':raise ValueError(f'Unexpected quantization {module}: {q}')
  select=None if shared else expert;w=from_weight(module+'.weight',select);s=bf32(from_weight(module+'.scales',select)).astype(np.float64);b=bf32(from_weight(module+'.biases',select)).astype(np.float64);per=32//bits;raw=((w[...,None]>>(np.arange(per,dtype=np.uint32)*bits))&((1<<bits)-1)).reshape(w.shape[0],-1).astype(np.float64)
  if raw.shape[1]!=s.shape[1]*group:raise ValueError(f'Invalid group shape {module}')
  return (raw.reshape(raw.shape[0],s.shape[1],group)*s[...,None]+b[...,None]).reshape(raw.shape)
 def factor(name):
  info=ah[name]
  if info['dtype']!='BF16':raise ValueError('Expected BF16 adapter')
  v=np.memmap(ap,dtype='<u2',mode='r',offset=ao+info['data_offsets'][0],shape=tuple(info['shape']));return bf32(np.asarray(v)).astype(np.float64)
 shared_a=factor('base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight');shared_b=factor('base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight');packed_a=factor('base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight');packed_b=factor('base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight')
 if shared_a.shape!=(1,640) or shared_b.shape!=(2560,1) or packed_a.shape!=(512,640) or packed_b.shape!=(2560,512):raise ValueError('Factor geometry mismatch')
 def read(name,dtype,shape):
  path=Path(m['files'][name]);path=path if path.is_absolute() or path.exists() else a.manifest.parent/path;out=np.fromfile(path,dtype=dtype)
  if out.size!=int(np.prod(shape)):raise ValueError(f'{name}: expected {shape}, got {out.size}')
  return out.reshape(shape)
 rows=m['rows'];slots=m['routes_per_row'];grouped=m['grouped_rows'];
 if m['hidden_size']!=2560 or m['intermediate_size']!=640 or slots!=11:raise ValueError('Unexpected trace geometry')
 x=bf32(read('input','<u2',(rows,2560))[0]).astype(np.float64);res=bf32(read('residual','<u2',(rows,2560))[0]).astype(np.float64);ids=read('selected_experts','<u4',(rows,slots))[0];weights=read('routing_weights','<f4',(rows,slots))[0].astype(np.float64);route_rows=read('route_rows','<u4',(rows,slots))[0]
 if set(ids.tolist())-set(range(513)) or len(set(ids.tolist()))!=slots or ids[-1]!=512:raise ValueError('Unexpected native selected IDs')
 def traced(name,width):
  path=Path(m['files'][name]); data=np.fromfile(path,dtype='<u2')
  if data.size % width or data.size // width <= int(np.max(route_rows)):raise ValueError(f'Invalid {name} buffer length')
  return bf32(data.reshape(-1,width)).astype(np.float64)
 intr=traced('intermediate',640);down0=traced('base_expert_output',2560);down1=traced('adapted_expert_output',2560);native0=bf32(read('base_combined','<u2',(rows,2560))[0]).astype(np.float64);native1=bf32(read('adapted_combined','<u2',(rows,2560))[0]).astype(np.float64)
 def compare(actual,expect):
  eb,ef=bf_round(expect);ef=ef.astype(np.float64);mag=eb&np.uint16(0x7fff);step=np.abs(bf32(np.minimum(mag.astype(np.uint32)+1,0x7f7f).astype(np.uint16)).astype(np.float64)-bf32(mag).astype(np.float64));err=np.abs(actual-ef);failed=err>(1e-6+2*step);return {'max_abs':float(err.max()),'mean_abs':float(err.mean()),'failed_elements':int(failed.sum()),'pass':bool(not failed.any())}
 accum0=res.copy();accum1=res.copy();routes=[]
 for j,e0 in enumerate(ids):
  e=int(e0);g=int(route_rows[j]);
  if not 0<=g<grouped:raise ValueError('Invalid grouped row')
  gate=bf_round(dense(e,'gate_proj')@x)[1].astype(np.float64);up=bf_round(dense(e,'up_proj')@x)[1].astype(np.float64);inter=bf_round(up*(gate/(1+np.exp(-gate))))[1].astype(np.float64);down_mat=dense(e,'down_proj');base=bf_round(down_mat@inter)[1].astype(np.float64);forced_base=bf_round(down_mat@intr[g])[1].astype(np.float64)
  if e==512:delta=(shared_b@(shared_a@inter)).reshape(-1)
  else:delta=packed_b[:,e]*(packed_a[e]@inter)
  forced_delta=(shared_b@(shared_a@intr[g])).reshape(-1) if e==512 else packed_b[:,e]*(packed_a[e]@intr[g]);forced_adapted=bf_round(forced_base+forced_delta)[1].astype(np.float64)
  adapted=bf_round(base+delta)[1].astype(np.float64);shadow=adapted if e==512 else base;accum0+=weights[j]*shadow;accum1+=weights[j]*adapted
  routes.append({'slot':j,'expert':e,'grouped_row':g,'weight':float(weights[j]),'post_swiglu':compare(intr[g],inter),'shadow_down':compare(down0[g],shadow),'adapted_down':compare(down1[g],adapted),'shadow_down_on_native_intermediate':compare(down0[g],forced_adapted if e==512 else forced_base),'adapted_down_on_native_intermediate':compare(down1[g],forced_adapted),'max_delta':float(np.max(np.abs(delta)))})
 result={'diagnostic_only':True,'token_row':0,'tolerance':'absolute <= 1e-6 + 2 adjacent BF16 steps','routes':routes,'shadow_combined':compare(native0,accum0),'adapted_combined':compare(native1,accum1),'shadow_note':'Shadow reruns loaded routed tiles only; shared resident expert was already adapted. Unadapted shared baseline unavailable.', 'scope':'one frozen token, actual 10 routed experts and shared, source Q2/g64 and Q4/g32 weights and BF16 LoRA; FP64 dot approximates GPU FP32 reduction, no full-model correctness claim'}
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
