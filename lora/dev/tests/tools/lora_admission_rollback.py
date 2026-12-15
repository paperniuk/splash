#!/usr/bin/env python3
"""Exercise invalid replacements against one running local server and sparse model."""
import argparse
import json
import struct
import tempfile
from pathlib import Path

from dev.tools.lora_functional import Run


def factors(directory, binding, config, module, a_shape, b_shape, graph=None):
    directory.mkdir()
    (directory / 'splash_base_binding.json').write_text(json.dumps({'target_model_sha256': binding}))
    (directory / 'adapter_config.json').write_text(json.dumps(config))
    if graph is not None:
        (directory / 'config.json').write_text(json.dumps(graph))
    a_count = a_shape[0] * a_shape[1]
    b_count = b_shape[0] * b_shape[1]
    a_bytes, b_bytes = a_count * 4, b_count * 4
    header = json.dumps({
        module + '.lora_A.weight': {'dtype': 'F32', 'shape': a_shape, 'data_offsets': [0, a_bytes]},
        module + '.lora_B.weight': {'dtype': 'F32', 'shape': b_shape, 'data_offsets': [a_bytes, a_bytes + b_bytes]},
    }, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 8)
    data = bytearray(a_bytes + b_bytes)
    struct.pack_into('<f', data, 0, 0.5)
    struct.pack_into('<f', data, a_bytes, 0.5)
    (directory / 'adapter_model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--adapter', required=True, help='valid live alias package path')
    p.add_argument('--lora-root', required=True, type=Path)
    p.add_argument('--binding', required=True, help='target model SHA-256')
    p.add_argument('--hidden', required=True, type=int)
    p.add_argument('--expert-intermediate', required=True, type=int)
    p.add_argument('--experts', required=True, type=int)
    p.add_argument('--vocabulary', required=True, type=int)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--timeout', type=int, default=120)
    args = p.parse_args()
    args.case = 'admission-rollback'
    args.capture = None
    run = Run(args)
    with tempfile.TemporaryDirectory(prefix='splash-admission-rollback-', dir=args.lora_root) as temporary:
        root = Path(temporary)
        packed = root / 'mislabeled'
        factors(packed, args.binding,
                {'peft_type': 'LORA', 'target_parameters': ['mlp.experts.down_proj'], 'r': 1, 'lora_alpha': 1},
                'base_model.model.model.language_model.layers.0.mlp.experts.gate_proj',
                [args.experts, args.expert_intermediate], [args.hidden, args.experts])
        head_config = {'peft_type': 'LORA', 'target_modules': 'all-linear', 'r': 1, 'lora_alpha': 1}
        head = root / 'all-linear-head'
        factors(head, args.binding, head_config, 'base_model.model.lm_head',
                [1, args.hidden], [args.vocabulary, 1])
        graph = root / 'graph-mismatch'
        factors(graph, args.binding,
                {'peft_type': 'LORA', 'target_modules': ['lm_head'], 'r': 1, 'lora_alpha': 1},
                'base_model.model.lm_head', [1, args.hidden], [args.vocabulary, 1],
                {'hidden_size': args.hidden + 1})
        alias = 'admission-rollback'
        run.admin(alias, args.adapter)
        try:
            old = next(item for item in run.adapters()['data'] if item['name'] == alias)
            before = run.score(alias)
            run.check('two raw scores available', len(before['option_logits']) == 2, before)
            for label, path, diagnostic in [('packed', packed, 'gate_proj'),
                                            ('head', head, 'lm_head'),
                                            ('graph', graph, 'hidden_size')]:
                status, result = run.http('POST', '/v1/adapters',
                                          {'name': alias, 'path': str(path.relative_to(args.lora_root))}, expected=None)
                message = result.get('error', {}).get('message', '') if isinstance(result, dict) else ''
                run.check(label + ' replacement rejected', 400 <= status < 500 and diagnostic in message,
                          {'status': status, 'response': result})
                current = next(item for item in run.adapters()['data'] if item['name'] == alias)
                run.check(label + ' version retained', current['version_id'] == old['version_id'],
                          {'before': old, 'after': current})
                run.compare_score(label + ' old alias raw scores', before, run.score(alias))
        finally:
            run.unload(alias)
            run.log.close()


if __name__ == '__main__':
    main()
