#!/usr/bin/env python3
"""Partial diagnostic: evaluate only Qwen3.6 35B layer-0 MoE on native inputs.

Native trace supplies BF16 bit-pattern arrays and routing metadata. This is not
an end-to-end reference; only layer-0 MLP adapter pairs are consumed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import struct

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from lora_mlx_reference import validate, header, EXPERT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--input-bf16', type=Path, required=True)
    p.add_argument('--residual-bf16', type=Path, required=True)
    p.add_argument('--output-bf16', type=Path, required=True)
    p.add_argument('--ids-u32', type=Path, required=True)
    p.add_argument('--weights-f32', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=98)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report, pairs = validate(args.base, args.adapter)
    if report['model_type'] != 'qwen3_5_moe':
        raise ValueError('Expected Qwen3.5 MoE')
    selected = {k: v for k, v in pairs.items() if k.startswith('layers.0.mlp.')}
    groups = {}
    for module, parts in selected.items():
        if m := EXPERT.fullmatch(module):
            _, index, projection = m.groups()
            groups.setdefault(projection, {})[int(index)] = parts
    if groups and (set(groups) != {'gate_proj', 'up_proj', 'down_proj'} or any(set(x) != set(range(256)) for x in groups.values())):
        raise ValueError('Incomplete layer-zero expert groups')

    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.utils import load_model
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

    def binary(path, dtype, shape):
        data = np.fromfile(path, dtype=dtype)
        if data.size != np.prod(shape):
            raise ValueError(f'Unexpected size in {path}: {data.size}, expected {shape}')
        return data.reshape(shape)
    shape = (args.tokens, 2048)
    xbits = binary(args.input_bf16, '<u2', shape)
    rbits = binary(args.residual_bf16, '<u2', shape)
    obits = binary(args.output_bf16, '<u2', shape)
    native_ids = binary(args.ids_u32, '<u4', (args.tokens, 9))
    native_w = binary(args.weights_f32, '<f4', (args.tokens, 9))
    if not (np.all(native_ids[:, 8] == 256) and np.all(native_ids[:, :8] < 256)):
        raise ValueError('Unexpected native expert ids')
    def bf16(bits):
        return mx.array(bits).view(mx.bfloat16)
    x, residual, observed = bf16(xbits), bf16(rbits), bf16(obits)
    # Lazy load leaves every unrelated model tensor unevaluated; no whole model call.
    model, _ = load_model(args.base.resolve(), lazy=True)
    mlp = model.language_model.model.layers[0].mlp
    del model
    weights_path = args.adapter / 'adapter_model.safetensors'
    tensors = header(weights_path)
    with weights_path.open('rb') as f:
        offset = 8 + struct.unpack('<Q', f.read(8))[0]
    def tensor(name):
        info = tensors[name]
        if info['dtype'] != 'BF16':
            raise ValueError(f'Expected BF16: {name}')
        start, end = info['data_offsets']
        with weights_path.open('rb') as f:
            f.seek(offset + start)
            data = f.read(end - start)
        a = np.frombuffer(data, dtype='<u2').copy().reshape(info['shape'])
        return mx.array(a).view(mx.bfloat16)
    scale = report['adapter']['scale']
    rank = report['adapter']['config']['r']
    consumed = set()
    for module, parts in selected.items():
        if EXPERT.fullmatch(module):
            continue
        local = module.removeprefix('layers.0.mlp.')
        nodes = local.split('.')
        parent = mlp
        for node in nodes[:-1]:
            parent = getattr(parent, node)
        original = getattr(parent, nodes[-1])
        if not isinstance(original, (nn.Linear, nn.QuantizedLinear)):
            raise ValueError(f'Unsupported module {local}')
        layer = LoRALinear.from_base(original, r=rank, dropout=0, scale=scale)
        a,b = (tensor(parts[k][0]) for k in ('A','B'))
        if a.T.shape != layer.lora_a.shape or b.T.shape != layer.lora_b.shape:
            raise ValueError(f'Layer shape mismatch: {local}')
        layer.lora_a, layer.lora_b = a.T,b.T
        setattr(parent, nodes[-1], layer)
        consumed.update(parts[k][0] for k in ('A','B'))
    for projection, experts in groups.items():
        original = getattr(mlp.switch_mlp, projection)
        layer = LoRASwitchLinear.from_base(original, r=rank, dropout=0, scale=scale)
        a = mx.stack([tensor(experts[i]['A'][0]) for i in range(256)])
        b = mx.stack([tensor(experts[i]['B'][0]) for i in range(256)])
        if a.shape != layer.lora_a.shape or b.shape != layer.lora_b.shape:
            raise ValueError(f'Expert shape mismatch {projection}')
        layer.lora_a, layer.lora_b = a, b
        setattr(mlp.switch_mlp, projection, layer)
        consumed.update(experts[i][k][0] for i in range(256) for k in ('A','B'))
    expected = {parts[k][0] for parts in selected.values() for k in ('A','B')}
    if consumed != expected:
        raise ValueError('Layer-zero factors not fully consumed')
    mlp.eval()
    logits = mlp.gate(x)
    probs = mx.softmax(logits, axis=-1, precise=True)
    ids = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
    scores = mx.take_along_axis(probs, ids, axis=-1)
    scores = scores / mx.sum(scores, axis=-1, keepdims=True)
    shared_w = mx.sigmoid(mlp.shared_expert_gate(x))
    normal_y = mlp(x)
    normal_final = (residual + normal_y).astype(mx.bfloat16)
    # Diagnostic forced native routes isolates router differences from MoE math.
    forced_ids = mx.array(native_ids[:, :8])
    forced_w = mx.array(native_w[:, :8]).astype(mx.float32)
    routed_y = mlp.switch_mlp(x, forced_ids)
    shared_y = mlp.shared_expert(x)
    forced_y = mx.sum(routed_y.astype(mx.float32) * forced_w[..., None], axis=-2)
    forced_y = forced_y + shared_y.astype(mx.float32) * mx.array(native_w[:, 8:9])
    forced_final = (residual.astype(mx.float32) + forced_y).astype(mx.bfloat16)
    mx.eval(ids, scores, shared_w, normal_y, normal_final, forced_final, observed)
    actual_ids = np.asarray(ids)
    actual_weights = np.asarray(scores.astype(mx.float32))
    selected_set_matches = np.all(np.sort(actual_ids, axis=1) == np.sort(native_ids[:, :8], axis=1), axis=1)
    weight_diffs = []
    for row in range(args.tokens):
        native = dict(zip(native_ids[row, :8].tolist(), native_w[row, :8].tolist()))
        for eid, value in zip(actual_ids[row].tolist(), actual_weights[row].tolist()):
            if eid in native:
                weight_diffs.append(abs(value - native[eid]))
    def errors(a,b):
        delta = np.asarray(a.astype(mx.float32)).astype(np.float64) - np.asarray(b.astype(mx.float32)).astype(np.float64)
        return {'max_abs': float(np.max(np.abs(delta))), 'mean_abs': float(np.mean(np.abs(delta))),
                'rmse': float(np.sqrt(np.mean(delta ** 2))), 'exact_fraction': float(np.mean(delta == 0))}
    result = {'diagnostic_only': True, 'adapter': str(args.adapter.resolve()),
              'layer0_consumed_tensors': len(consumed), 'ignored_non_layer0_mlp_tensors': len(pairs)*2-len(consumed),
              'router_exact_id_set_rows': int(selected_set_matches.sum()), 'tokens': args.tokens,
              'router_order_equal_rows': int(np.all(actual_ids == native_ids[:, :8], axis=1).sum()),
              'matched_weight_max_abs': max(weight_diffs, default=None),
              'shared_weight_max_abs': float(np.max(np.abs(np.asarray(shared_w.astype(mx.float32)).reshape(-1)-native_w[:,8]))),
              'native_output_vs_mlx_standard_final': errors(normal_final, observed),
              'native_output_vs_native_forced_fp32_merge': errors(forced_final, observed)}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
