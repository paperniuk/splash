#!/usr/bin/env python3
"""Compare native LoRA projection fixtures with original PEFT factors in float64.

No MLX, model weights, Metal, network, or implementation-side factor copies.
The predeclared BF16 tolerance is 1e-6 plus two BF16 steps at each expected
output value. This bounds the final BF16 rounding and FP32 reduction error.
"""
import argparse
import json
import struct
from pathlib import Path
import numpy as np


def read_header(path):
    with path.open('rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError('Short safetensors header')
        length = struct.unpack('<Q', raw)[0]
        if length > 100_000_000:
            raise ValueError('Unreasonable header size')
        return 8 + length, json.loads(f.read(length))


def bf32(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def bf_round(values):
    f = np.asarray(values, dtype=np.float32)
    u = f.view(np.uint32)
    bits = ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return bits, bf32(bits)


def file_path(value, manifest):
    path = Path(value)
    if path.is_absolute() or path.is_file():
        return path
    return manifest.parent / path


def read_bf16(path, size):
    bits = np.fromfile(path, dtype='<u2')
    if len(bits) != size:
        raise ValueError(f'Invalid length {path}: {len(bits)} != {size}')
    result = bf32(bits).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f'Non-finite BF16 values: {path}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--negative-controls', action='store_true',
                   help='require the observed row to reject zero and sign-flipped updates')
    args = p.parse_args()
    data = json.loads(args.manifest.read_text())
    cases = data['cases']
    if not cases:
        raise ValueError('No native cases')
    results = []
    files = {}
    for c in cases:
        path = file_path(c['adapter_path'], args.manifest)
        config = json.loads((path / 'adapter_config.json').read_text())
        if config.get('peft_type') != 'LORA' or config.get('use_rslora') or config.get('use_dora') or config.get('fan_in_fan_out') or config.get('rank_pattern') or config.get('alpha_pattern'):
            raise ValueError(f"Unsupported PEFT configuration in {c['id']}")
        rank = config['r']
        scale = config['lora_alpha'] / rank
        if rank != c['rank'] or abs(scale - c['scale']) > 1e-12:
            raise ValueError(f"Native rank/scale do not match source: {c['id']}")
        if any(c[k].lower() != 'bf16' for k in ('input_dtype', 'base_dtype', 'output_dtype')):
            raise ValueError(f"Unexpected dtype: {c['id']}")
        weights_path = path / 'adapter_model.safetensors'
        if weights_path not in files:
            files[weights_path] = read_header(weights_path)
        offset, header = files[weights_path]
        stem = c['module']
        def find(part):
            suffix = stem + '.lora_' + part + '.weight'
            candidates = [name for name in header if name == suffix or name.endswith('.' + suffix)]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one {suffix}: {candidates}")
            name = candidates[0]
            info = header[name]
            dtype = {'BF16': '<u2', 'F32': '<f4'}.get(info['dtype'])
            if dtype is None:
                raise ValueError(f'Unsupported factor dtype {info["dtype"]}')
            a = np.memmap(weights_path, dtype=dtype, mode='r', offset=offset + info['data_offsets'][0], shape=tuple(info['shape']))
            return name, bf32(a).astype(np.float64) if info['dtype'] == 'BF16' else np.asarray(a, dtype=np.float64)
        aname, A = find('A')
        bname, B = find('B')
        expert = c.get('expert_id')
        if expert is not None:
            if A.shape[0] % rank or B.shape[1] != A.shape[0]:
                raise ValueError('Invalid FlatPeft expert layout')
            count = A.shape[0] // rank
            if not isinstance(expert, int) or not 0 <= expert < count:
                raise ValueError('Expert index out of range')
            A = A[expert * rank:(expert + 1) * rank, :]
            B = B[:, expert * rank:(expert + 1) * rank]
        if A.shape != (rank, c['input_size']) or B.shape != (c['output_size'], rank):
            raise ValueError(f"Factor shape mismatch for {c['id']}: {A.shape}, {B.shape}")
        x = read_bf16(file_path(c['input_file'], args.manifest), c['input_size'])
        stride = c.get('output_stride', c['output_size'])
        output_offset = c.get('output_offset', 0)
        if output_offset < 0 or stride < output_offset + c['output_size']:
            raise ValueError(f"Invalid output slice: {c['id']}")
        base = read_bf16(file_path(c['base_file'], args.manifest), stride)
        observed = read_bf16(file_path(c['output_file'], args.manifest), stride)
        actual = observed[output_offset:output_offset + c['output_size']]
        guard = np.concatenate((np.arange(output_offset), np.arange(output_offset + c['output_size'], stride))).astype(np.int64)
        guard_ok = bool(np.array_equal(base[guard], observed[guard]))
        delta = scale * (B @ (A @ x))
        expected_bits, expected = bf_round(base[output_offset:output_offset + c['output_size']] + delta)
        expected = expected.astype(np.float64)
        if not np.isfinite(delta).all() or not np.any(delta):
            raise ValueError(f"Non-finite or zero reference update in {c['id']}")
        # Adjacent representable BF16 spacing near the expected magnitude.
        magnitude = expected_bits & np.uint16(0x7fff)
        next_mag = np.minimum(magnitude.astype(np.uint32) + 1, 0x7f7f).astype(np.uint16)
        step = np.abs(bf32(next_mag).astype(np.float64) - bf32(magnitude).astype(np.float64))
        error = np.abs(actual - expected)
        bound = 1e-6 + 2 * step
        good = np.isfinite(actual) & np.isfinite(expected) & (error <= bound)
        controls = None
        if args.negative_controls:
            controls = {}
            for name, wrong_delta in (('zero', np.zeros_like(delta)), ('sign_flipped', -delta)):
                wrong_bits, wrong = bf_round(base[output_offset:output_offset + c['output_size']] + wrong_delta)
                wrong_mag = wrong_bits & np.uint16(0x7fff)
                wrong_next = np.minimum(wrong_mag.astype(np.uint32) + 1, 0x7f7f).astype(np.uint16)
                wrong_step = np.abs(bf32(wrong_next).astype(np.float64) - bf32(wrong_mag).astype(np.float64))
                failures = int((np.abs(actual - wrong.astype(np.float64)) > 1e-6 + 2 * wrong_step).sum())
                controls[name] = {'rejected_elements': failures, 'pass': failures > 0}
        results.append({'id': c['id'], 'module': stem, 'expert_id': expert,
                        'source_A': aname, 'source_B': bname, 'rank': rank, 'scale': scale,
                        'factor_dtype': header[aname]['dtype'],
                        'output_elements': len(actual), 'guard_elements_in_capture': len(guard), 'guard_pass': guard_ok if len(guard) else None, 'failed_elements': int((~good).sum()),
                        'max_abs_error': float(error.max()), 'mean_abs_error': float(error.mean()),
                        'max_expected_delta': float(np.max(np.abs(delta))),
                        'max_abs_tolerance': float(bound.max()), 'negative_controls': controls,
                        'pass': bool(good.all() and guard_ok and
                                     (controls is None or all(x['pass'] for x in controls.values())))})
    out = {'method': 'original PEFT factors, float64 A*x and B*(A*x), source scale, captured BF16 base plus delta rounded once to BF16',
           'tolerance': 'absolute error <= 1e-6 + 2 adjacent BF16 steps at expected magnitude',
           'limitations': 'one deterministic input row per projection; no end-to-end model, generation, or cache correctness claim',
           'results': results, 'pass': all(x['pass'] for x in results)}
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))
    return 0 if out['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
