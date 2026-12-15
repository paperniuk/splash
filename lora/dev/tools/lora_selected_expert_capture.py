#!/usr/bin/env python3
"""Collect bound, cold selected-row captures and normal production scores.

The JSON config declares view, production_binary, probe_binary, and families. Each
family supplies model_dir, model_id, adapter_root and fixtures; each fixture has
name (swe, heretic or swift), adapter, plan and plan_sha256. Families must be
ordered Swe then Flash. Plans use the raw-score collector's fixed judgment format.
"""
import argparse
import json
from pathlib import Path
import struct
import uuid

from lora_raw_score_collector import require, request, score, sha256, start_server, stop_server, write_json


def wire_since(path, offset):
    with path.open('rb') as stream:
        stream.seek(offset)
        return [json.loads(line) for line in stream if line.strip()]


def capture_score(port, plan, name, output, timeout, adapter, wire):
    offset = wire.stat().st_size if wire.exists() else 0
    result = score(port, plan, name, output, timeout, adapter)
    events = wire_since(wire, offset)
    requests = [e for e in events if e['event'] == 'request']
    require(len(requests) == 1, f'{name}: expected exactly one wire request')
    wire_request = requests[0]
    rid = wire_request['request_id']
    require(rid and all(e['request_id'] == rid for e in events), f'{name}: mixed wire requests')
    starts = [e for e in events if e['event'] == 'start']
    dones = [e for e in events if e['event'] == 'done']
    require(len(starts) == len(dones) == 1, f'{name}: missing wire start or completion')
    start, done = starts[0], dones[0]
    require(start['lane'] == 0 and start['matched_prompt_tokens'] == 0 and
            start['prefix_tokens'] == 0 and start['reuse_end_tokens'] == 0,
            f'{name}: not a cold single-lane prefill')
    require(len(wire_request['prompt_tokens']) == 98 and done['prompt_tokens'] == 98 and
            result['input_tokens'] == 98, f'{name}: not the frozen 98-token fixture')
    require(wire_request['score_tokens'] == plan['expected_answer_ids'] and
            done['option_logits'] == result['option_logits'], f'{name}: wire/public score differs')
    path, separator, version = wire_request['adapter_path'].rpartition('\x1f')
    require(separator and path and version, f'{name}: missing pinned wire adapter version')
    return result, wire_request, start, version, path


def public_score(response):
    return {key: response[key] for key in ('prompt_sha256', 'input_tokens', 'answer_token_ids', 'option_logits')}


def read_u32(path):
    data = path.read_bytes()
    require(len(data) % 4 == 0, f'{path}: invalid u32 file')
    return list(struct.unpack(f'<{len(data) // 4}I', data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()
    require(args.timeout > 0, 'timeout must be positive')
    config = json.loads(args.config.read_text())
    view = Path(config['view']).resolve(strict=True)
    python = view / '.venv/bin/python'
    production = Path(config['production_binary']).resolve(strict=True)
    probe = Path(config['probe_binary']).resolve(strict=True)
    families = config['families']
    require([[f['name'] for f in family['fixtures']] for family in families] in
            ([['swe'], ['heretic', 'swift']], [['swift']]),
            'expected Swe then Heretic/Swift, or a Swift-only retry')
    output = args.output.absolute()
    output.mkdir(parents=False, exist_ok=False)
    capture_dir = output / 'armed-capture'
    capture_dir.mkdir()
    run_id = uuid.uuid4().hex
    write_json(output / 'provenance.json', {'config_sha256': sha256(args.config),
               'view': str(view), 'production_binary': str(production),
               'production_binary_sha256': sha256(production), 'probe_binary': str(probe),
               'probe_binary_sha256': sha256(probe), 'run_id': run_id})
    for family_index, family in enumerate(families):
        model_dir = Path(family['model_dir']).resolve(strict=True)
        adapter_root = Path(family['adapter_root']).resolve(strict=True)
        model_id = family['model_id']
        entries = []
        for fixture in family['fixtures']:
            plan_path = Path(fixture['plan']).resolve(strict=True)
            require(sha256(plan_path) == fixture['plan_sha256'], 'plan hash mismatch')
            plan = json.loads(plan_path.read_text())
            require(plan['body'].get('model') == model_id and
                    'cache_salt' not in plan['body'] and 'lora_adapter' not in plan['body'],
                    'plan is not the declared fixture profile')
            adapter = (adapter_root / fixture['adapter']).resolve(strict=True)
            require(adapter.is_relative_to(adapter_root), 'adapter outside fixture root')
            entries.append((fixture, plan, adapter))
        env = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
               'PYTHONDONTWRITEBYTECODE': '1', 'MTL_SHADER_VALIDATION': '1',
               'TMPDIR': str(output)}
        baseline_wire = output / f'family-{family_index}-production-wire.jsonl'
        baseline = start_server(view, python, production, model_dir, model_id, output,
                                f'family-{family_index}-production',
                                {**env, 'LORA_WIRE_CAPTURE': str(baseline_wire)}, args.timeout,
                                adapter_root, wire_capture=True)
        baseline_results = {}
        try:
            for fixture, plan, adapter in entries:
                alias = fixture['adapter']
                registration = request(baseline[2], '/v1/adapters', {'name': alias, 'path': alias}, args.timeout)
                write_json(output / f'{fixture["name"]}-production-registration.json', registration)
                baseline_results[fixture['name']] = capture_score(
                    baseline[2], plan, f'{run_id}-{fixture["name"]}-production', output,
                    args.timeout, alias, baseline_wire)
        finally:
            stop_server(baseline[0], baseline[1])
        wire = output / f'family-{family_index}-probe-wire.jsonl'
        server = start_server(view, python, probe, model_dir, model_id, output,
                              f'family-{family_index}-probe',
                              {**env, 'LORA_WIRE_CAPTURE': str(wire),
                               'SPLASH_TEST_MOE_SELECTED_DIR': str(capture_dir)},
                              args.timeout, adapter_root, wire_capture=True)
        try:
            production_identity = json.loads((output / f'family-{family_index}-production-status.json').read_text())['identity']
            probe_identity = json.loads((output / f'family-{family_index}-probe-status.json').read_text())['identity']
            require(production_identity['kv'] == probe_identity['kv'], 'production model or KV identity differs')
            for field in ('loaded_model_layout_sha256', 'dtype', 'block_tokens',
                          'cached_states', 'activations', 'rope_scaling'):
                require(production_identity['cache'][field] == probe_identity['cache'][field],
                        f'production profile differs: {field}')
            for fixture, plan, adapter in entries:
                name, alias = fixture['name'], fixture['adapter']
                registration = request(server[2], '/v1/adapters', {'name': alias, 'path': alias}, args.timeout)
                write_json(output / f'{name}-probe-registration.json', registration)
                off = capture_score(server[2], plan, f'{run_id}-{name}-off', output, args.timeout, alias, wire)
                (capture_dir / 'armed').touch(exist_ok=False)
                on = capture_score(server[2], plan, f'{run_id}-{name}-on', output, args.timeout, alias, wire)
                require(not (capture_dir / 'armed').exists(), f'{name}: probe did not consume arm')
                metadata = json.loads((capture_dir / 'capture.json').read_text())
                normal = baseline_results[name]
                require(public_score(normal[0]) == public_score(off[0]) == public_score(on[0]),
                        f'{name}: production, capture-off and capture-on public scores differ')
                require(normal[1]['prompt_tokens'] == off[1]['prompt_tokens'] == on[1]['prompt_tokens'] ==
                        read_u32(capture_dir / 'request_tokens.u32'), f'{name}: native prompt binding differs')
                require(normal[3] == off[3] == on[3] == metadata['adapter_version'],
                        f'{name}: pinned adapter versions differ')
                require(all(Path(x[4]).resolve() == adapter for x in (normal, off, on)),
                        f'{name}: wire adapter path differs')
                require(metadata['capture_fired'] and metadata['layer'] == 0 and metadata['token_row'] == 0,
                        f'{name}: wrong selected capture row')
                ids = read_u32(capture_dir / 'selected_experts.u32')
                require(len(ids) == metadata['routes'] and len(set(ids)) == len(ids), 'invalid routes')
                routed = [i for i, expert in enumerate(ids) if expert < metadata['routed_expert_count']]
                require(len(routed) >= 2, 'fewer than two distinct routed experts')
                if name == 'swift':
                    shared = [i for i, expert in enumerate(ids) if expert == metadata['routed_expert_count']]
                    require(len(shared) == 1, 'shared route not observed')
                    slots, wrong = shared, routed[0]
                else:
                    slots, wrong = routed[:2], None
                dest = output / name
                capture_dir.rename(dest)
                capture_dir.mkdir()
                files = {key: str(dest / filename) for key, filename in {
                    'selected_experts': 'selected_experts.u32', 'routing_weights': 'routing_weights.f32',
                    'input': 'input.bf16', 'residual': 'residual.bf16', 'combined': 'combined.bf16',
                    'expert_outputs': 'expert_outputs.bf16', 'intermediate': 'intermediate.bf16',
                    'gate_up': 'gate_up.f32', 'down': 'down.f32'}.items()}
                identity = {'wire_request_id': on[1]['request_id'], 'lane': on[2]['lane'],
                            'token_row': metadata['token_row'], 'prompt_sha256': on[0]['prompt_sha256'],
                            'capture_off_score_id': off[0]['id'], 'capture_on_score_id': on[0]['id'],
                            'production_score_id': normal[0]['id'], 'plan_sha256': fixture['plan_sha256'],
                            'adapter_config_sha256': sha256(adapter / 'adapter_config.json'),
                            'adapter_weights_sha256': sha256(adapter / 'adapter_model.safetensors'),
                            'model_config_sha256': sha256(model_dir / 'config.json')}
                manifest = {**metadata, 'fixture': name, 'adapter_path': str(adapter), 'files': files,
                            'selected_slots': slots, 'request_id': on[1]['request_id'],
                            'capture_request_id': on[1]['request_id'],
                            'public_result_capture_on': public_score(on[0]),
                            'public_result_capture_off': public_score(off[0]), 'binding': identity}
                if wrong is not None:
                    manifest['wrong_slot'] = wrong
                write_json(dest / 'manifest.json', manifest)
        finally:
            stop_server(server[0], server[1])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
