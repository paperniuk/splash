#!/usr/bin/env python3
"""Compare single-row native expert-stream and resident decode captures."""
import argparse
import json
import math
from pathlib import Path
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('streamed', type=Path)
    parser.add_argument('resident', type=Path)
    args = parser.parse_args()
    streamed = json.loads((args.streamed / 'row.json').read_text())
    resident = json.loads((args.resident / 'row.json').read_text())
    witness = json.loads((args.streamed / 'expert-read.json').read_text())
    require(streamed['streamed'] is True and resident['streamed'] is False, 'wrong execution modes')
    for key in ('adapter_version', 'anchor', 'prompt_tokens', 'output_tokens', 'vocabulary'):
        require(streamed[key] == resident[key], f'decode binding differs: {key}')
    require(streamed['adapter_version'] and streamed['prompt_tokens'] and streamed['output_tokens'],
            'missing adapter, prompt or decoded token')
    require(witness['stage'] == 'decode' and witness['lane_rows'] == 1 and
            witness['resident_tiles'] <= witness['tile'] < witness['tiles'] and
            witness['read_bytes'] > 0, 'not a single-row loaded expert read')
    left = (args.streamed / 'logits.f32').read_bytes()
    right = (args.resident / 'logits.f32').read_bytes()
    require(len(left) == len(right) == 4 * streamed['vocabulary'], 'incomplete logits row')
    require(all(math.isfinite(x[0]) for x in struct.iter_unpack('<f', left)), 'nonfinite logits')
    require(left == right, 'streamed and resident logits rows differ')
    print(json.dumps({'result': 'pass', 'expert_read': witness,
                      'anchor': streamed['anchor'], 'output_tokens': streamed['output_tokens'],
                      'adapter_version': streamed['adapter_version'],
                      'vocabulary': streamed['vocabulary'], 'logits_bitwise_equal': True}))


if __name__ == '__main__':
    main()
