#!/usr/bin/env python3
"""Layer-zero router precision diagnostic on captured native BF16 inputs."""
import argparse,json,os
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--base',type=Path,required=True);p.add_argument('--input-bf16',type=Path,required=True)
 p.add_argument('--ids-u32',type=Path,required=True);p.add_argument('--weights-f32',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--tokens',type=int,default=98)
 a=p.parse_args()
 import numpy as np
 import mlx.core as mx
 import mlx.nn as nn
 from mlx_lm.utils import load_model
 def read(path,dtype,shape):
  x=np.fromfile(path,dtype=dtype)
  if x.size!=np.prod(shape):raise ValueError(f'Wrong shape {path}')
  return x.reshape(shape)
 bits=read(a.input_bf16,'<u2',(a.tokens,2048));ids=read(a.ids_u32,'<u4',(a.tokens,9));nw=read(a.weights_f32,'<f4',(a.tokens,9))
 if not np.all(ids[:,8]==256):raise ValueError('shared route ID missing')
 x=mx.array(bits).view(mx.bfloat16);x64=np.asarray(x.astype(mx.float32)).astype(np.float64)
 model,_=load_model(a.base.resolve(),lazy=True);mlp=model.language_model.model.layers[0].mlp;del model
 def dequant(module):
  if isinstance(module,nn.QuantizedLinear):
   if module.mode!='affine' or module.bits not in (4,8):raise ValueError('Unsupported router quantization')
   w=np.asarray(module.weight).astype(np.uint32);sc=np.asarray(module.scales.astype(mx.float32)).astype(np.float64);bi=np.asarray(module.biases.astype(mx.float32)).astype(np.float64)
   per=32//module.bits; shifts=np.arange(per,dtype=np.uint32)*module.bits
   q=((w[...,None] >> shifts) & ((1<<module.bits)-1)).reshape(w.shape[0],-1).astype(np.float64)
   if q.shape[1]!=sc.shape[1]*module.group_size:raise ValueError('group mismatch')
   d=q.reshape(q.shape[0],sc.shape[1],module.group_size)*sc[...,None]+bi[...,None]
   return d.reshape(q.shape), {'kind':'quantized','bits':module.bits,'group_size':module.group_size,'mode':module.mode,'packed_dtype':str(module.weight.dtype),'scale_dtype':str(module.scales.dtype),'bias_dtype':str(module.biases.dtype)}
  if isinstance(module,nn.Linear):
   return np.asarray(module.weight.astype(mx.float32)).astype(np.float64),{'kind':'linear','weight_dtype':str(module.weight.dtype)}
  raise ValueError(f'Unexpected router module {type(module)}')
 gate,gate_meta=dequant(mlp.gate);shared,shared_meta=dequant(mlp.shared_expert_gate)
 cpu_logits=x64@gate.T
 z=cpu_logits-cpu_logits.max(axis=1,keepdims=True);prob=np.exp(z);prob/=prob.sum(axis=1,keepdims=True)
 cpu_ids=np.argpartition(prob,-8,axis=1)[:,-8:];cpu_w=np.take_along_axis(prob,cpu_ids,axis=1);cpu_w/=cpu_w.sum(axis=1,keepdims=True)
 cpu_shared=1/(1+np.exp(-(x64@shared.T)))
 def calc(dtype):
  inp=x.astype(dtype);raw=mlp.gate(inp);probs=mx.softmax(raw,axis=-1,precise=True);sel=mx.argpartition(probs,kth=-8,axis=-1)[...,-8:];w=mx.take_along_axis(probs,sel,axis=-1);w=w/mx.sum(w,axis=-1,keepdims=True);s=mx.sigmoid(mlp.shared_expert_gate(inp));mx.eval(raw,sel,w,s)
  return np.asarray(raw.astype(mx.float32)).astype(np.float64),np.asarray(sel),np.asarray(w.astype(mx.float32)).astype(np.float64),np.asarray(s.astype(mx.float32)).astype(np.float64),str(raw.dtype)
 def compare(sel,weight,shared_values):
  sets=np.all(np.sort(sel,axis=1)==np.sort(ids[:,:8],axis=1),axis=1); errors=[]
  for row in range(a.tokens):
   n=dict(zip(ids[row,:8].tolist(),nw[row,:8].tolist()))
   errors.extend(abs(value-n[eid]) for eid,value in zip(sel[row].tolist(),weight[row].tolist()) if eid in n)
  return {'matched_id_sets':int(sets.sum()),'mismatched_rows':np.where(~sets)[0].tolist(),'matched_weight_max_abs':float(max(errors,default=0)),'matched_weight_mean_abs':float(np.mean(errors)),'shared_weight_max_abs':float(np.max(np.abs(shared_values.reshape(-1)-nw[:,8])))}
 results={}
 for label,dtype in [('stock_bf16',mx.bfloat16),('fp32',mx.float32)]:
  raw,sel,w,sh,outdtype=calc(dtype);results[label]=compare(sel,w,sh);results[label].update({'input_dtype':str(dtype),'output_dtype':outdtype,'float64_logit_max_abs':float(np.max(np.abs(raw-cpu_logits))),'float64_logit_mean_abs':float(np.mean(np.abs(raw-cpu_logits)))})
 results['cpu_float64']=compare(cpu_ids,cpu_w,cpu_shared)
 out={'diagnostic_only':True,'native_input_dtype':'BF16','router':gate_meta,'shared_gate':shared_meta,'tokens':a.tokens,'results':results,'oracle':'unpacked affine uint codes * original scale + bias, numpy float64 matmul and softmax; no requantization'}
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
