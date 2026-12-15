#!/usr/bin/env python3
"""Exercise the selected oracle on a retained Heretic trace, never current evidence."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from lora_real_factor_oracle import bf32


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    trace = a.trace.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((trace / 'manifest.json').read_text())
    events = [json.loads(line) for line in (trace / 'wire.jsonl').read_text().splitlines()]
    requests = [e for e in events if e['event'] == 'request']
    if len(requests) != 1 or len(requests[0]['prompt_tokens']) != m['rows']:
        raise ValueError('Expected one retained request matching trace rows')
    request = requests[0]
    adapter, version = request['adapter_path'].rsplit('\x1f', 1)
    if Path(adapter).resolve() != Path(m['adapter_source']).resolve() or not version:
        raise ValueError('Retained adapter identity mismatch')
    rows, routes = m['rows'], m['routes_per_row']
    h, n = m['hidden_size'], m['intermediate_size']
    tensor = trace / 'tensors'

    def read(name, dtype, shape):
        data = np.fromfile(tensor / name, dtype=dtype)
        if data.size != int(np.prod(shape)):
            raise ValueError(f'Invalid retained tensor {name}')
        return data.reshape(shape)

    ids = read('selected.u32', '<u4', (rows, routes))[0]
    weights = read('weights.f32', '<f4', (rows, routes))[0]
    maps = {kind: read(f'{kind}.route_rows.u32', '<u4', (rows, routes))[0]
            for kind in ('base', 'adapted')}
    grouped = m['grouped_rows']
    if any(np.any(v >= grouped) for v in maps.values()):
        raise ValueError('Invalid retained route mapping')
    def grouped_rows(name, width, mapping):
        data = np.fromfile(tensor / name, dtype='<u2')
        if data.size % width or data.size // width <= int(np.max(mapping)):
            raise ValueError(f'Invalid retained grouped tensor {name}')
        return data.reshape(-1, width)[mapping]

    intermediate = grouped_rows('adapted.intermediate.bf16', n, maps['adapted'])
    base = grouped_rows('base.expert_output.bf16', h, maps['base'])
    adapted = grouped_rows('adapted.expert_output.bf16', h, maps['adapted'])
    slots = [i for i, expert in enumerate(ids) if expert < 512][:2]
    if len(slots) != 2 or len(set(ids.tolist())) != routes:
        raise ValueError('Expected two distinct routed experts')
    arrays = {
        'selected_experts': ids, 'routing_weights': weights,
        'residual': read('adapted.residual.bf16', '<u2', (rows, h))[0],
        'combined': read('adapted.combined.bf16', '<u2', (rows, h))[0],
        'expert_outputs': adapted, 'intermediate': intermediate,
        'down': np.stack((bf32(base), bf32(adapted))).astype('<f4'),
    }
    files = {}
    for name, data in arrays.items():
        path = out / (name + '.bin')
        data.tofile(path)
        files[name] = str(path)
    manifest = {'fixture': 'heretic', 'historical_dry_run': True,
                'request_id': request['request_id'], 'adapter_version': version,
                'adapter_path': adapter, 'layer': 0, 'token_row': 0,
                'hidden_size': h, 'intermediate_size': n, 'routes': routes,
                'routed_expert_count': 512, 'selected_slots': slots, 'files': files,
                'provenance': 'Historical trace only; not evidence for the current candidate',
                'historical_logits': next(e['option_logits'] for e in events if e['event'] == 'done')}
    manifest_path = out / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return subprocess.call([sys.executable, str(Path(__file__).with_name('lora_selected_expert_oracle.py')),
                            '--manifest', str(manifest_path), '--output', str(out / 'result.json')])


if __name__ == '__main__':
    raise SystemExit(main())
