#!/usr/bin/env python3
"""Collect fixed GPU base/adapter/control and CPU-bridge raw judgment scores.

The plan is a precommitted JSON object with body, expected_answer_ids and
positive tolerance. --plan-sha256 must be recorded before collecting scores.
No build is performed. The caller must stop source/native edits and explicitly
authorize inference before running; view and binaries must be from the current
immutable generation. This collector produces evidence, not an acceptance
verdict: independent oracle validity and tolerance must be reviewed separately.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def request(port, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def port_number():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def await_ready(proc, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        require(proc.poll() is None, 'server exited before readiness')
        try:
            return request(port, '/status', timeout=1)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(.2)
    raise TimeoutError('server readiness deadline expired')


def start_server(view, python, binary, model_dir, model_id, output, label,
                 env, timeout, lora_root=None, wire_capture=False):
    port = port_number()
    launcher = ['-m', 'dev.tools.lora_functional', '--capture-server'] if wire_capture else ['-m', 'server.server']
    command = [str(python), *launcher, str(model_dir), '--model', model_id,
               '--binary', str(binary), '--port', str(port), '--max-context', '1024',
               '--disable-ane', '--weights', 'original', '--activations', 'bf16',
               '--kv-format', 'bf16', '--state-format', 'fp32', '--cached-states',
               'exact', '--prefill-mode', 'full', '--verify-rows', 'all']
    if lora_root is not None:
        command += ['--lora-root', str(lora_root)]
    if wire_capture:
        command += ['--max-concurrent-requests', '1']
    write_json(output / f'{label}-command.json', {'argv': command, 'cwd': str(view),
               'explicit_env': env, 'binary_sha256': sha256(binary)})
    log = (output / f'{label}-server.log').open('wb')
    clean_env = {key: value for key, value in os.environ.items()
                 if not key.startswith('SPLASH_TEST_CPU_ORACLE_')}
    proc = subprocess.Popen(command, cwd=view, env={**clean_env, **env},
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        status = await_ready(proc, port, timeout)
        write_json(output / f'{label}-status.json', status)
        return proc, log, port
    except BaseException:
        stop_server(proc, log)
        raise


def stop_server(proc, log):
    try:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
    finally:
        log.close()


def score(port, plan, name, output, timeout, adapter=None):
    body = dict(plan['body'])
    body['cache_salt'] = f"{output.name}-{name}"
    if adapter:
        body['lora_adapter'] = adapter
    write_json(output / f'{name}-request.json', body)
    response = request(port, '/v1/judgments', body, timeout)
    values = response['option_logits']
    require(response['answer_token_ids'] == plan['expected_answer_ids'] and
            len(values) == len(plan['expected_answer_ids']) and
            all(type(x) in (int, float) and math.isfinite(x) for x in values),
            f'{name}: invalid score vector or answer tokens')
    write_json(output / f'{name}-response.json', response)
    return response


def coverage(path):
    value = json.loads(path.read_text())
    targets = {}
    for item in value['targets']:
        key = (item['layer'], item['projection'])
        require(key not in targets and type(item['calls']) is int and item['calls'] >= 0,
                'invalid coverage target')
        targets[key] = item['calls']
    require(bool(targets), 'empty coverage')
    return value, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--family', required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--view', type=Path, required=True)
    parser.add_argument('--fixture-summary', type=Path, required=True)
    parser.add_argument('--cpu-binary', type=Path, required=True)
    parser.add_argument('--cpu-script', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arithmetic', default='native-unfused-fp32')
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()
    require(args.timeout > 0, 'timeout must be positive')
    require(sha256(args.plan) == args.plan_sha256, 'predeclared plan hash mismatch')
    plan = json.loads(args.plan.read_text())
    require(isinstance(plan['body'], dict) and 'lora_adapter' not in plan['body'] and
            'cache_salt' not in plan['body'], 'plan body must not select an adapter or cache salt')
    tokens, tolerance = plan['expected_answer_ids'], plan['tolerance']
    require(isinstance(tokens, list) and len(tokens) >= 2 and
            all(type(x) is int and x >= 0 for x in tokens) and len(set(tokens)) == len(tokens),
            'invalid declared answer ids')
    require(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance > 0,
            'invalid predeclared tolerance')
    families = {entry['family']: entry for entry in json.loads(args.fixture_summary.read_text())}
    fixture = families[args.family]
    command, lifecycle = fixture['server_command'], fixture['lifecycle_command']
    model_id = command[command.index('--model') + 1]
    require(plan['body'].get('model') == model_id, 'plan model differs from fixture')
    aliases = [lifecycle[lifecycle.index(option) + 1] for option in ('--adapter-a', '--adapter-b')]
    require(args.adapter in aliases and len(set(aliases)) == 2, 'adapter is not a fixture alias')
    wrong = next(name for name in aliases if name != args.adapter)
    model_dir = Path(shlex.split(fixture['native_command'])[2])
    adapter_root = Path(command[command.index('--lora-root') + 1])
    view = args.view.resolve(strict=True)
    current_view = view.parent.parent / 'source'
    require(current_view.is_symlink() and current_view.resolve(strict=True) == view,
            'view is not the currently published generation')
    gpu_binary = view / 'build/engine-tests/splash-logits'
    cpu_binary = args.cpu_binary.resolve(strict=True)
    require(cpu_binary.is_relative_to(view) and gpu_binary.is_file(), 'binaries must belong to view')
    python = view / '.venv/bin/python'
    cpu_script = args.cpu_script.resolve(strict=True)
    output = args.output.absolute()
    output.mkdir(parents=False, exist_ok=False)
    common_env = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                  'PYTHONDONTWRITEBYTECODE': '1', 'MTL_SHADER_VALIDATION': '1',
                  'TMPDIR': str(output)}
    identities = {str(path): sha256(path) for path in [gpu_binary, cpu_binary, cpu_script,
                  model_dir / 'model.json', model_dir / 'config.json',
                  *[adapter_root / alias / name for alias in aliases
                    for name in ('adapter_config.json', 'adapter_model.safetensors',
                                 'splash_base_binding.json')]]}
    write_json(output / 'provenance.json', {'plan_sha256': args.plan_sha256,
               'fixture_summary_sha256': sha256(args.fixture_summary), 'family': args.family,
               'model_path': str(model_dir), 'adapter': args.adapter, 'wrong_adapter': wrong,
               'view': str(view), 'identities': identities})
    (output / 'plan.json').write_bytes(args.plan.read_bytes())
    gpu = start_server(view, python, gpu_binary, model_dir, model_id, output, 'gpu',
                       common_env, args.timeout, adapter_root)
    try:
        proc, log, port = gpu
        for alias in aliases:
            result = request(port, '/v1/adapters', {'name': alias, 'path': alias}, args.timeout)
            write_json(output / f'register-{alias}.json', result)
        responses = {name: score(port, plan, name, output, args.timeout, selected)
                     for name, selected in [('gpu-base', None), ('gpu-adapted', args.adapter),
                                            ('gpu-wrong', wrong)]}
    finally:
        stop_server(gpu[0], gpu[1])
    marker, coverage_path = output / 'enable-reference', output / 'coverage-live.json'
    cpu_env = {**common_env, 'SPLASH_TEST_CPU_ORACLE_ADAPTER': str(adapter_root / args.adapter),
               'SPLASH_TEST_CPU_ORACLE_PYTHON': str(python),
               'SPLASH_TEST_CPU_ORACLE_SCRIPT': str(cpu_script),
               'SPLASH_TEST_CPU_ORACLE_COVERAGE': str(coverage_path),
               'SPLASH_TEST_CPU_ORACLE_MARKER': str(marker),
               'SPLASH_TEST_CPU_ORACLE_ARITHMETIC': args.arithmetic}
    require(current_view.resolve(strict=True) == view, 'published view changed during collection')
    cpu = start_server(view, python, cpu_binary, model_dir, model_id, output, 'cpu',
                       cpu_env, args.timeout)
    try:
        proc, log, port = cpu
        gpu_identity = json.loads((output / 'gpu-status.json').read_text())['identity']
        cpu_identity = json.loads((output / 'cpu-status.json').read_text())['identity']
        require(gpu_identity['kv'] == cpu_identity['kv'], 'public model or KV identity differs')
        require(gpu_identity['kv']['format'] == 'bf16', 'unexpected KV format')
        for field in ('loaded_model_layout_sha256', 'dtype', 'block_tokens',
                      'cached_states', 'activations', 'rope_scaling'):
            require(gpu_identity['cache'][field] == cpu_identity['cache'][field],
                    f'public profile differs: {field}')
        require(gpu_identity['cache']['cached_states'] == 'exact' and
                gpu_identity['cache']['activations'] == 'bf16', 'unexpected public profile')
        require(not coverage_path.exists(), 'coverage exists before marker activation')
        marker.touch(exist_ok=False)
        before_counts = {}
        write_json(output / 'coverage-before.json', {'targets': [], 'reason': 'marker disabled until ready'})
        responses['cpu-adapted'] = score(port, plan, 'cpu-adapted', output, args.timeout)
        after, after_counts = coverage(coverage_path)
        write_json(output / 'coverage-after.json', after)
        deltas = {f'{layer}/{projection}': count - before_counts.get((layer, projection), 0)
                  for (layer, projection), count in after_counts.items()}
        require(all(value >= 0 for value in deltas.values()) and any(deltas.values()),
                'reference coverage did not advance')
    finally:
        stop_server(cpu[0], cpu[1])
    require(current_view.resolve(strict=True) == view, 'published view changed during collection')
    for path, old_hash in identities.items():
        require(sha256(Path(path)) == old_hash, f'input changed during collection: {path}')
    identities_used = {(item['prompt_sha256'], item['input_tokens'],
                        tuple(item['answer_token_ids'])) for item in responses.values()}
    require(len(identities_used) == 1, 'scored prompts or answer identities differ')
    write_json(output / 'collection.json', {'plan_sha256': args.plan_sha256,
               'prompt_identity': list(identities_used)[0], 'coverage_deltas': deltas,
               'scores': {name: item['option_logits'] for name, item in responses.items()},
               'note': 'Raw collection only; oracle independence, full target coverage and tolerance require review.'})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
