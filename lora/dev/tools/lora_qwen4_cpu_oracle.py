#!/usr/bin/env python3
"""CPU reinjection of Qwen LoRA from original PEFT files.

Run with --adapter DIR and exchange JSON lines on stdin/stdout. Each request
names layer, projection, rows, input_size,
output_size, output_stride, output_offset, input_file and output_file. The
files contain tightly packed little-endian BF16 input rows and BF16 base output
rows, respectively. Shared expert requests may instead use F32 output rows
and provide a uint32 logical row ID per compacted row. The output file is
updated in place before the reply.
Only live activations and base projection results from the *reference* forward
pass may be supplied: replaying activations from the implementation under test
is not an end-to-end reference. This process does not run a model or produce
scores by itself.
"""
import argparse
import json
import re
import os
import struct
import sys
from pathlib import Path

import numpy as np


NAME = re.compile(r'^base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.(?:self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate_proj|up_proj|down_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))\.lora_([AB])\.weight$')

TARGETS_27B = {
    'q_proj': (5120, 12288), 'k_proj': (5120, 1024),
    'v_proj': (5120, 1024), 'o_proj': (6144, 5120),
    'in_proj_qkv': (5120, 10240), 'in_proj_z': (5120, 6144),
    'in_proj_a': (5120, 48), 'in_proj_b': (5120, 48),
    'out_proj': (6144, 5120),
    'gate_proj': (5120, 17408), 'up_proj': (5120, 17408),
    'down_proj': (17408, 5120),
}

PROJECTIONS = set(TARGETS_27B) | {
    'shared_expert.gate_proj', 'shared_expert.up_proj', 'shared_expert.down_proj',
}


def bf16_to_float(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def float_to_bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype('<u2')


def codex_fused_fp32(x, a, b, base, scale, contracted=False):
    """Fused rank-sized worker groups; FP64 intermediate approximates FP32 FMA."""
    rows, width = x.shape
    workers = 256 // a.shape[0]
    partial = np.zeros((rows, a.shape[0], workers), dtype=np.float32)
    if contracted:
        x_wide, a_wide = x.astype(np.float64), a.astype(np.float64)
    for start in range(0, width, workers):
        count = min(workers, width - start)
        if contracted:
            partial[:, :, :count] = (partial[:, :, :count].astype(np.float64) +
                x_wide[:, None, start:start + count] * a_wide[None, :, start:start + count])
        else:
            np.add(partial[:, :, :count],
                   x[:, None, start:start + count] * a[None, :, start:start + count],
                   out=partial[:, :, :count])
    rank_values = np.zeros((rows, a.shape[0]), dtype=np.float32)
    for worker in range(workers):
        np.add(rank_values, partial[:, :, worker], out=rank_values)
    delta = np.zeros(base.shape, dtype=np.float32)
    if contracted:
        rank_wide, b_wide = rank_values.astype(np.float64), b.astype(np.float64)
    for rank in range(a.shape[0]):
        if contracted:
            delta[:] = delta.astype(np.float64) + rank_wide[:, rank, None] * b_wide[None, :, rank]
        else:
            np.add(delta, rank_values[:, rank, None] * b[None, :, rank], out=delta)
    if contracted:
        return (base.astype(np.float64) + np.float64(np.float32(scale)) * delta.astype(np.float64)).astype(np.float32)
    return base + np.float32(scale) * delta

def native_unfused_fp32(x, a, b, base, scale):
    """Emulate the sequential FP32 FMA order of lora_down and lora_up."""
    x64 = x.astype(np.float64)
    a64 = np.asarray(a, dtype=np.float64)
    rank_values = np.zeros((x.shape[0], a.shape[0]), dtype=np.float32)
    for k in range(x.shape[1]):
        rank_values[:] = rank_values.astype(np.float64) + x64[:, k, None] * a64[None, :, k]
    rank64 = rank_values.astype(np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    delta = np.zeros(base.shape, dtype=np.float32)
    for r in range(a.shape[0]):
        delta[:] = delta.astype(np.float64) + rank64[:, r, None] * b64[None, :, r]
    return (base.astype(np.float64) + np.float64(np.float32(scale)) * delta.astype(np.float64)).astype(np.float32)


class Oracle:
    def __init__(self, adapter, arithmetic):
        config = json.loads((adapter / 'adapter_config.json').read_text())
        if (config.get('peft_type') != 'LORA' or config.get('bias', 'none') != 'none'
                or any(config.get(k) for k in ('use_dora', 'use_rslora', 'fan_in_fan_out',
                                                'rank_pattern', 'alpha_pattern', 'modules_to_save',
                                                'lora_bias', 'use_qalora', 'alora_invocation_tokens'))):
            raise ValueError('Unsupported PEFT configuration')
        self.rank = int(config['r'])
        if self.rank <= 0:
            raise ValueError('Invalid PEFT rank')
        self.scale = float(config['lora_alpha']) / self.rank
        if not np.isfinite(self.scale):
            raise ValueError('Invalid PEFT scale')
        self.arithmetic = arithmetic
        if arithmetic in ('codex-fused-fp32', 'codex-contracted-fp32') and self.rank != 32:
            raise ValueError('The Codex fused reference requires rank 32')
        self.path = adapter / 'adapter_model.safetensors'
        with self.path.open('rb') as f:
            size = f.read(8)
            if len(size) != 8:
                raise ValueError('Truncated safetensors header length')
            length = struct.unpack('<Q', size)[0]
            raw = f.read(length)
            if len(raw) != length:
                raise ValueError('Truncated safetensors header')
        header = json.loads(raw)
        self.offset = 8 + length
        self.targets = {}
        for name, info in header.items():
            if name == '__metadata__':
                continue
            match = NAME.fullmatch(name)
            if not match:
                raise ValueError(f'Unsupported tensor {name}')
            layer, attention, gdn, mlp, shared, part = match.groups()
            projection = attention or gdn or mlp or f'shared_expert.{shared}'
            key = (int(layer), projection)
            pair = self.targets.setdefault(key, {})
            if part in pair or info['dtype'] not in ('F32', 'BF16') or len(info['shape']) != 2:
                raise ValueError(f'Duplicate or unsupported factor {name}')
            start, end = info['data_offsets']
            shape = tuple(info['shape'])
            itemsize = 4 if info['dtype'] == 'F32' else 2
            if start < 0 or end - start != itemsize * shape[0] * shape[1] or self.offset + end > self.path.stat().st_size:
                raise ValueError(f'Invalid factor extent {name}')
            pair[part] = np.memmap(self.path, dtype='<f4' if itemsize == 4 else '<u2',
                                   mode='r', offset=self.offset + start, shape=shape)
        if not self.targets:
            raise ValueError('No projection factors')
        for key, pair in self.targets.items():
            if set(pair) != {'A', 'B'} or pair['A'].shape[0] != self.rank or pair['B'].shape[1] != self.rank:
                raise ValueError(f'Incomplete or malformed factor pair {key}')
        self.calls = {key: 0 for key in self.targets}
        self.fixed_calls = {key: 0 for key in self.targets}
        self.call_records = []

    def apply(self, request):
        if request.get('command') == 'inventory':
            return {'targets': [{'layer': layer, 'projection': projection}
                                for layer, projection in sorted(self.targets)]}
        if request.get('command') == 'coverage':
            return {'arithmetic': self.arithmetic, 'scale': self.scale, 'rank': self.rank,
                    'calls': self.call_records,
                    'targets': [{'layer': layer, 'projection': projection, 'calls': count,
                                 'fixed_rows_calls': self.fixed_calls[(layer, projection)]}
                                for (layer, projection), count in sorted(self.calls.items())]}
        layer = int(request['layer'])
        projection = request['projection']
        if projection not in PROJECTIONS or layer < 0:
            raise ValueError('Invalid projection target')
        rows, width, output, stride, offset = (int(request[k]) for k in
            ('rows', 'input_size', 'output_size', 'output_stride', 'output_offset'))
        if min(rows, width, output) <= 0 or offset < 0 or stride < offset + output:
            raise ValueError('Invalid projection dimensions')
        record = {'layer': layer, 'projection': projection, 'rows': rows,
                  'input_size': width, 'output_size': output, 'output_stride': stride,
                  'output_offset': offset, 'applied': False}
        self.call_records.append(record)
        pair = self.targets.get((layer, projection))
        if pair is None:
            return {'applied': False}
        if pair['A'].shape != (self.rank, width) or pair['B'].shape != (output, self.rank):
            raise ValueError('Reference target and live projection shapes differ')
        input_path, output_path = Path(request['input_file']), Path(request['output_file'])
        output_dtype = request.get('output_dtype', 'BF16')
        if output_dtype not in ('BF16', 'F32'):
            raise ValueError('Unsupported output dtype')
        output_itemsize = 2 if output_dtype == 'BF16' else 4
        if input_path.stat().st_size != rows * width * 2 or output_path.stat().st_size != rows * stride * output_itemsize:
            raise ValueError('Activation file size differs from declared shape')
        if 'row_ids_file' in request:
            row_ids_path = Path(request['row_ids_file'])
            if row_ids_path.stat().st_size != rows * 4:
                raise ValueError('Logical row ID file size differs from declared shape')
            record['row_ids'] = np.fromfile(row_ids_path, dtype='<u4').tolist()
        if output_dtype != 'BF16':
            record['output_dtype'] = output_dtype
        x = bf16_to_float(np.fromfile(input_path, dtype='<u2').reshape(rows, width))
        base_bits = np.fromfile(output_path, dtype='<u2' if output_dtype == 'BF16' else '<f4').reshape(rows, stride)
        base_slice = base_bits[:, offset:offset + output]
        base = bf16_to_float(base_slice) if output_dtype == 'BF16' else base_slice
        shared = projection.startswith('shared_expert.')
        if shared and output_dtype == 'F32':
            base = bf16_to_float(float_to_bf16(base))
        a, b = (bf16_to_float(factor) if factor.dtype.kind == 'u' else factor
                for factor in (pair['A'], pair['B']))
        if self.arithmetic == 'native-unfused-fp32':
            if (not shared and self.rank <= 32 and max(width, output) <= 8192
                    and (rows >= 16 or max(width, output) <= 512)):
                result = codex_fused_fp32(x, a, b, base, self.scale, contracted=True)
            else:
                result = native_unfused_fp32(x, a, b, base, self.scale)
        elif self.arithmetic in ('codex-fused-fp32', 'codex-contracted-fp32'):
            shapes = {'q_proj': (2048, 8192), 'k_proj': (2048, 512),
                      'v_proj': (2048, 512), 'o_proj': (4096, 2048)}
            if (width, output) != shapes[projection]:
                raise ValueError('Projection is outside the prescribed Codex fused route')
            if rows == 109:
                result = codex_fused_fp32(x, a, b, base, self.scale,
                                          contracted=self.arithmetic == 'codex-contracted-fp32')
            else:
                wide_x = x.astype(np.float64)
                delta = (wide_x @ a.astype(np.float64).T) @ b.astype(np.float64).T
                result = base.astype(np.float64) + self.scale * delta
        else:
            # Higher precision mathematical reference, not kernel-equivalent.
            x = x.astype(np.float64)
            delta = (x @ a.astype(np.float64).T) @ b.astype(np.float64).T
            result = base.astype(np.float64) + self.scale * delta
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite reference projection')
        if output_dtype == 'BF16':
            base_slice[:] = float_to_bf16(result)
        elif shared:
            base_slice[:] = bf16_to_float(float_to_bf16(result))
        else:
            base_slice[:] = result
        base_bits.tofile(output_path)
        record['applied'] = True
        self.calls[(layer, projection)] += 1
        if self.arithmetic in ('codex-fused-fp32', 'codex-contracted-fp32') and rows == 109:
            self.fixed_calls[(layer, projection)] += 1
        return {'applied': True, 'layer': layer, 'projection': projection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--arithmetic', choices=('float64', 'codex-fused-fp32', 'codex-contracted-fp32',
                                                 'native-unfused-fp32'),
                        default=os.environ.get('SPLASH_TEST_CPU_ORACLE_ARITHMETIC', 'float64'))
    args = parser.parse_args()
    oracle = Oracle(args.adapter, args.arithmetic)
    for line in sys.stdin:
        try:
            reply = oracle.apply(json.loads(line))
        except Exception as error:
            print(json.dumps({'error': str(error)}), flush=True)
            return 1
        print(json.dumps(reply), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
