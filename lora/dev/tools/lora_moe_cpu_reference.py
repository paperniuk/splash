#!/usr/bin/env python3
"""CPU-only two-row layer-0 MoE oracle on captured native inputs.

Diagnostics, not an acceptance test. No GPU or MLX imports. Affine dequantized
weights are evaluated two ways because the native MMA weight rounding depends
on the selected kernel: full affine precision and BF16-rounded weights.
"""
import argparse,json,struct
from pathlib import Path
import numpy as np


def header(path):
 with path.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n))
 return n+8,h

def bf_round(x):
 f=np.asarray(x,dtype=np.float32);u=f.view(np.uint32);rounded=(u+np.uint32(0x7fff)+((u>>16)&1)) & np.uint32(0xffff0000)
 return rounded.view(np.float32)

def bf_decode(x):return (np.asarray(x,dtype=np.uint32)<<16).view(np.float32)

def ordered(bits):
 x=bits.astype(np.uint32);return np.where((x&0x8000)!=0,0xffff-x,0x8000+x).astype(np.int64)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--trace-dir',type=Path,required=True);p.add_argument('--trace-comparison',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 cfg=json.loads((a.adapter/'adapter_config.json').read_text())
 if cfg.get('peft_type')!='LORA' or cfg.get('r')!=16 or cfg.get('lora_alpha')!=32 or cfg.get('use_dora') or cfg.get('use_rslora') or cfg.get('rank_pattern') or cfg.get('alpha_pattern'):
  raise ValueError('Unexpected adapter config')
 versions=json.loads(a.trace_comparison.read_text())['versions'];N=98;H=2048
 def trace(label,suffix,dtype,shape):
  q=np.fromfile(a.trace_dir/(versions[label]+'.'+suffix),dtype=dtype)
  if q.size!=np.prod(shape):raise ValueError('trace geometry mismatch')
  return q.reshape(shape)
 xbits=trace('full-swe','input.bf16','<u2',(N,H));resbits=trace('full-swe','residual.bf16','<u2',(N,H));ids=trace('full-swe','experts.u32','<u4',(N,9));weights=trace('full-swe','weights.f32','<f4',(N,9));out0=trace('non-experts','output.bf16','<u2',(N,H));out1=trace('full-swe','output.bf16','<u2',(N,H))
 for suffix,dt,arr in [('input.bf16','<u2',xbits),('residual.bf16','<u2',resbits),('experts.u32','<u4',ids),('weights.f32','<f4',weights)]:
  if not np.array_equal(trace('non-experts',suffix,dt,arr.shape),arr):raise ValueError(f'Inputs differ: {suffix}')
 dif=np.abs(bf_decode(out1).astype(np.float64)-bf_decode(out0).astype(np.float64));proxy=int(np.argmax(np.max(dif,axis=1)));rows=list(dict.fromkeys([0,proxy]));
 files={}
 for f in sorted(a.base.glob('*.safetensors')):
  offset,h=header(f)
  for k,v in h.items():
   if k!='__metadata__':files[k]=(f,offset,v)
 adoffset,adh=header(a.adapter/'adapter_model.safetensors');apath=a.adapter/'adapter_model.safetensors'
 def get(name,index=None):
  path,offset,info=files[name];dtype={'U32':'<u4','BF16':'<u2','F32':'<f4'}[info['dtype']];shape=info['shape'];arr=np.memmap(path,dtype=dtype,mode='r',offset=offset+info['data_offsets'][0],shape=tuple(shape));arr=arr if index is None else arr[index];return np.array(arr)
 def factors(module):
  vals=[]
  for kind in ('A','B'):
   name='base_model.model.model.language_model.layers.0.'+module+'.lora_'+kind+'.weight';inf=adh[name]
   if inf['dtype']!='BF16':raise ValueError(f'Unexpected factor type {name}')
   v=np.memmap(apath,dtype='<u2',mode='r',offset=adoffset+inf['data_offsets'][0],shape=tuple(inf['shape']));vals.append(bf_decode(np.array(v)).astype(np.float64))
  return vals
 def affine(module,index,round_weights):
  prefix='language_model.model.layers.0.mlp.'+module
  q=get(prefix+'.weight',index);s=bf_decode(get(prefix+'.scales',index)).astype(np.float64);b=bf_decode(get(prefix+'.biases',index)).astype(np.float64)
  assert q.dtype==np.uint32
  vals=((q[...,None]>>(np.arange(8,dtype=np.uint32)*4))&15).reshape(q.shape[0],-1).astype(np.float64)
  dense=(vals.reshape(vals.shape[0],s.shape[1],64)*s[...,None]+b[...,None]).reshape(vals.shape)
  return bf_round(dense).astype(np.float64) if round_weights else dense
 def project(inp,part,expert,adapt,round_weights):
  module=('shared_expert.' if expert==256 else 'switch_mlp.')+part
  mat=affine(module,None if expert==256 else expert,round_weights)
  base=bf_round(mat@inp).astype(np.float64)
  if adapt:
   source=('mlp.shared_expert.' if expert==256 else f'mlp.experts.{expert}.')+part
   A,B=factors(source);return bf_round(base+2*(B@(A@inp))).astype(np.float64)
  return base
 def calc(row,full,round_weights):
  x=bf_decode(xbits[row]).astype(np.float64);res=bf_decode(resbits[row]).astype(np.float64);s=res.copy();stage=[]
  for j,e in enumerate(ids[row].tolist()):
   adapt=full or e==256
   gate=project(x,'gate_proj',e,adapt,round_weights);up=project(x,'up_proj',e,adapt,round_weights)
   inter=bf_round(up*(gate/(1+np.exp(-gate)))).astype(np.float64)
   down=project(inter,'down_proj',e,adapt,round_weights)
   s+=float(weights[row,j])*down
   stage.append({'expert':e,'gate_max':float(np.max(np.abs(gate))),'up_max':float(np.max(np.abs(up))),'activation_max':float(np.max(np.abs(inter))),'down_max':float(np.max(np.abs(down)))})
  return bf_round(s),stage
 out={'diagnostic_only':True,'rows':rows,'row_selection':'row 0 and max native full-minus-nonexpert output difference; per-row cross-engine errors were not captured','variants':{},'limitations':'No native per-projection or intermediate tensors available; internal stage maxima only; CPU float64 math models declared BF16 boundaries but not GPU reduction order.'}
 for row in rows:
  nat0=bf_decode(out0[row]);nat1=bf_decode(out1[row]);entry={}
  for variant in ('affine_float64','affine_bf16_weights'):
   v0,stage0=calc(row,False,variant.endswith('bf16_weights'));v1,stage1=calc(row,True,variant.endswith('bf16_weights'))
   def metrics(v,n,nbits):
    d=v.astype(np.float64)-n.astype(np.float64);vb=(v.view(np.uint32)>>16).astype(np.uint16);ulp=np.abs(ordered(vb)-ordered(nbits));return {'max_abs':float(np.max(np.abs(d))),'mean_abs':float(np.mean(np.abs(d))),'max_bf16_ulp':int(ulp.max()),'mean_bf16_ulp':float(ulp.mean())}
   nd=nat1.astype(np.float64)-nat0.astype(np.float64);cd=v1.astype(np.float64)-v0.astype(np.float64);dd=cd-nd
   entry[variant]={'nonexpert_vs_native':metrics(v0,nat0,out0[row]),'full_vs_native':metrics(v1,nat1,out1[row]),'expert_delta_native_max':float(np.max(np.abs(nd))),'expert_delta_cpu_max':float(np.max(np.abs(cd))),'expert_delta_error_max':float(np.max(np.abs(dd))),'expert_delta_error_mean':float(np.mean(np.abs(dd))),'nonexpert_stages':stage0,'full_stages':stage1}
  out['variants'][str(row)]=entry
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'rows':rows,'summary':{row:{v:{k:d[k] for k in ('nonexpert_vs_native','full_vs_native','expert_delta_native_max','expert_delta_cpu_max','expert_delta_error_max','expert_delta_error_mean')} for v,d in data.items()} for row,data in out['variants'].items()}},indent=2))
if __name__=='__main__':main()
