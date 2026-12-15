#!/usr/bin/env python3
"""Check selected production MoE rows against original PEFT factors.

All coordinates are selected before comparing. BF16 comparisons use the frozen
1e-6 + two adjacent BF16 steps rule. Dot products use float64, with BF16
rounding at the captured production boundaries. No native factor copies are used.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lora_real_factor_oracle import bf32, bf_round, file_path, read_header


def compare(actual, expected):
    bits, rounded = bf_round(expected)
    rounded = rounded.astype(np.float64)
    magnitude = bits & np.uint16(0x7fff)
    next_mag = np.minimum(magnitude.astype(np.uint32) + 1, 0x7f7f).astype(np.uint16)
    step = np.abs(bf32(next_mag).astype(np.float64) - bf32(magnitude).astype(np.float64))
    error = np.abs(actual - rounded)
    failures = ~np.isfinite(actual) | ~np.isfinite(rounded) | (error > 1e-6 + 2 * step)
    return {'pass': not bool(failures.any()), 'failed_elements': int(failures.sum()),
            'max_abs_error': float(error.max())}


def packed_expert_factor(raw, part, rank, expert):
    if part == 'A':
        return raw[expert * rank:(expert + 1) * rank, :]
    count = raw.shape[1] // rank
    return raw.reshape(raw.shape[0], rank, count)[:, :, expert]



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    m = json.loads(args.manifest.read_text())
    fixture = m['fixture']
    if fixture not in ('swe', 'heretic', 'swift'):
        raise ValueError('Unknown fixture')
    historical = m.get('historical_dry_run', False)
    if not m['request_id'] or not m['adapter_version']:
        raise ValueError('Missing scored-request identity')
    if not historical and (not m['capture_fired'] or m['capture_request_id'] != m['request_id'] or
                           m['public_result_capture_on'] != m['public_result_capture_off']):
        raise ValueError('Capture request or public result differs')
    layer, token = int(m['layer']), int(m['token_row'])
    if layer < 0 or token < 0:
        raise ValueError('Invalid selected layer or token')
    h, n, routes = (int(m[k]) for k in ('hidden_size', 'intermediate_size', 'routes'))
    files = m['files']

    def array(name, dtype, shape):
        values = np.fromfile(file_path(files[name], args.manifest), dtype=dtype)
        if values.size != int(np.prod(shape)):
            raise ValueError(f'{name}: expected {shape}, got {values.size} elements')
        return values.reshape(shape)

    def bf(name, shape):
        return bf32(array(name, '<u2', shape)).astype(np.float64)

    ids = array('selected_experts', '<u4', (routes,))
    weights = array('routing_weights', '<f4', (routes,)).astype(np.float64)
    residual = bf('residual', (h,))
    combined = bf('combined', (h,))
    contributions = bf('expert_outputs', (routes, h))
    slots = [int(v) for v in m['selected_slots']]
    if len(slots) != (1 if fixture == 'swift' else 2) or len(set(slots)) != len(slots):
        raise ValueError('Expected distinct selected slots')
    if any(s < 0 or s >= routes for s in slots) or len(set(map(int, ids))) != routes:
        raise ValueError('Invalid route identity')
    routed_count = int(m['routed_expert_count'])
    if routed_count <= 0 or (fixture == 'swift' and int(ids[slots[0]]) != routed_count):
        raise ValueError('Selected Swift route is not the shared expert')
    if fixture != 'swift' and any(int(ids[s]) >= routed_count for s in slots):
        raise ValueError('Selected route is not a routed expert')
    if fixture == 'swift' and (not 0 <= int(m['wrong_slot']) < routes or int(m['wrong_slot']) == slots[0]):
        raise ValueError('Wrong shared control is not a distinct route')
    if not np.isfinite(weights).all():
        raise ValueError('Non-finite routing weight')

    adapter = file_path(m['adapter_path'], args.manifest)
    config = json.loads((adapter / 'adapter_config.json').read_text())
    if config.get('peft_type') != 'LORA' or any(config.get(k) for k in ('use_rslora', 'use_dora', 'fan_in_fan_out', 'rank_pattern', 'alpha_pattern')):
        raise ValueError('Unsupported source adapter configuration')
    rank = int(config['r'])
    scale = float(config['lora_alpha']) / rank
    path = adapter / 'adapter_model.safetensors'
    offset, header = read_header(path)
    source_names = set()

    def factor(part, expert, projection):
        if fixture == 'swe':
            stem = f'layers.{layer}.mlp.experts.{expert}.{projection}'
        elif fixture == 'heretic':
            stem = f'layers.{layer}.mlp.experts'
        else:
            stem = f'layers.{layer}.mlp.shared_expert.{projection}'
        suffix = stem + f'.lora_{part}.weight'
        names = [name for name in header if name == suffix or name.endswith('.' + suffix)]
        if len(names) != 1:
            raise ValueError(f'Expected one source factor {suffix}, found {names}')
        name = names[0]
        info = header[name]
        dtype = {'BF16': '<u2', 'F32': '<f4'}.get(info['dtype'])
        if dtype is None:
            raise ValueError(f'Unsupported source factor dtype: {info["dtype"]}')
        raw = np.memmap(path, dtype=dtype, mode='r', offset=offset + info['data_offsets'][0], shape=tuple(info['shape']))
        if fixture == 'heretic':
            if raw.ndim != 2 or (raw.shape[0] if part == 'A' else raw.shape[1]) % rank:
                raise ValueError('Invalid packed factor geometry')
            count = (raw.shape[0] if part == 'A' else raw.shape[1]) // rank
            if count != routed_count:
                raise ValueError(f'Packed {part} expert count {count} differs from installed count {routed_count}')
            if not 0 <= expert < count:
                raise ValueError('Expert outside packed factor')
            raw = packed_expert_factor(raw, part, rank, expert)
        source_names.add(name)
        return (bf32(raw) if info['dtype'] == 'BF16' else raw).astype(np.float64)

    def update(expert, projection, x, output_size):
        a, b = factor('A', expert, projection), factor('B', expert, projection)
        if a.shape != (rank, x.size) or b.shape != (output_size, rank):
            raise ValueError(f'Invalid {projection} factor geometry: {a.shape}, {b.shape}')
        delta = scale * (b @ (a @ x))
        if not np.isfinite(delta).all() or not np.any(delta):
            raise ValueError('Non-finite or zero source update')
        return delta

    x = bf('input', (h,)) if fixture in ('swe', 'swift') else None
    checks, expected_rows, omitted_rows, wrong_rows, actual_rows = [], {}, {}, {}, {}
    intermediates = bf('intermediate', (routes, n))
    down = array('down', '<f4', (2, routes, h)).astype(np.float64)
    gate_up = array('gate_up', '<f4', (4, routes, n)).astype(np.float64) if fixture in ('swe', 'swift') else None
    required = [residual, combined, contributions, intermediates[slots], down[:, slots]]
    if x is not None:
        required.extend((x, gate_up[:, slots]))
    if fixture == 'swift':
        required.append(intermediates[int(m['wrong_slot'])])
    if any(not np.isfinite(values).all() for values in required):
        raise ValueError('Unwritten or non-finite required capture cells')
    for index, slot in enumerate(slots):
        expert = int(ids[slot])
        other = int(ids[slots[1 - index]]) if fixture != 'swift' else expert
        intermediate = intermediates[slot]
        if fixture in ('swe', 'swift'):
            projections = {}
            for projection in ('gate', 'up'):
                plane = 0 if projection == 'gate' else 2
                base, actual = gate_up[plane, slot], gate_up[plane + 1, slot]
                delta = update(expert, projection + '_proj', x, n)
                predicted = bf_round(base + delta)[1].astype(np.float64)
                checks.append({'name': f'{slot}/{projection}', **compare(actual, predicted)})
                projections[projection] = predicted
            gate, up = projections['gate'], projections['up']
            activation = bf_round(up * (gate / (1 + np.exp(-gate))))[1].astype(np.float64)
            checks.append({'name': f'{slot}/activation', **compare(intermediate, activation)})
        base, actual = down[0, slot], down[1, slot]
        actual_rows[slot] = actual
        delta = update(expert, 'down_proj', intermediate, h)
        expected = bf_round(base + delta)[1].astype(np.float64)
        checks.append({'name': f'{slot}/down', **compare(actual, expected)})
        checks.append({'name': f'{slot}/consumer_row', **compare(contributions[slot], expected)})
        expected_rows[slot] = expected
        omitted_rows[slot] = base
        wrong_input = intermediates[int(m['wrong_slot'])] if fixture == 'swift' else intermediate
        wrong_rows[slot] = bf_round(base + update(other, 'down_proj', wrong_input, h))[1].astype(np.float64)

    def combine(replacements):
        # Production accumulation is ordered by the original token-order route list.
        total = residual.astype(np.float32)
        for slot in range(routes):
            row = replacements.get(slot, contributions[slot]).astype(np.float32)
            total = total + np.float32(weights[slot]) * row
        return bf_round(total)[1].astype(np.float64)

    correct = compare(combined, combine(expected_rows))
    controls = {}
    for name, rows in (('omitted', omitted_rows), ('wrong_mapping', wrong_rows)):
        boundary = {str(slot): compare(actual_rows[slot], row) for slot, row in rows.items()}
        consumer = compare(combined, combine(rows))
        controls[name] = {'boundary': boundary, 'combined': consumer,
                          'rejected': not consumer['pass'] and all(not c['pass'] for c in boundary.values())}
    passed = all(c['pass'] for c in checks) and correct['pass'] and all(c['rejected'] for c in controls.values())
    result = {'fixture': fixture, 'historical_dry_run': historical, 'adapter_version': m['adapter_version'], 'request_id': m['request_id'],
              'current_candidate_evidence': not historical,
              'token_row': token, 'layer': layer, 'selected_slots': slots,
              'logical_ids': [int(ids[s]) for s in slots], 'routing_weights': weights.tolist(),
              'source_factors': sorted(source_names), 'rank': rank, 'scale': scale,
              'coordinates': 'all coordinates at every boundary and consumer, fixed before comparison',
              'tolerance': 'absolute error <= 1e-6 + 2 adjacent BF16 steps at expected magnitude',
              'checks': checks, 'combined': correct, 'negative_controls': controls, 'pass': passed}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
