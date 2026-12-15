#!/usr/bin/env python3
"""Run bounded native lifecycle evidence against the four prepared local fixtures.

Freeze the fixture manifest with lora_score_acceptance.py before this run. This
runner collects lifecycle, score, generation, ownership and elapsed HTTP data;
it does not create independent numerical scores or assert a performance result.
The server remains configured for its ordinary acceleration policy. No downloads,
builds, external reference engines or previous numerical outputs are used.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from lora_score_acceptance import FAMILIES, file_digest, fixture_paths, prepare_manifest, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-root', type=Path, required=True)
    parser.add_argument('--fixture-manifest', type=Path, required=True)
    parser.add_argument('--fixture-manifest-sha256', required=True)
    parser.add_argument('--view', type=Path, required=True, help='assembled native server view')
    parser.add_argument('--binary', type=Path, required=True, help='instrumented native binary (build/engine-tests/splash-logits)')
    parser.add_argument('--output', type=Path, required=True, help='new evidence directory inside the assembled view')
    parser.add_argument('--startup-timeout', type=int, default=600)
    parser.add_argument('--family-timeout', type=int, default=7200)
    args = parser.parse_args()
    require(args.startup_timeout > 0 and args.family_timeout > 0, 'timeouts must be positive')
    require(file_digest(args.fixture_manifest) == args.fixture_manifest_sha256,
            'predeclared fixture manifest SHA-256 mismatch')
    manifest = json.loads(args.fixture_manifest.read_text())
    require(prepare_manifest(args.fixture_root) == manifest, 'prepared fixture content changed')
    view = args.view.resolve(strict=True)
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    require(output != view and output.is_relative_to(view), 'trace output must be inside the assembled view')
    output.mkdir(parents=False, exist_ok=False)
    evidence = {'fixture_manifest_sha256': args.fixture_manifest_sha256,
                'binary': str(binary), 'binary_sha256': file_digest(binary),
                'runner_sha256': file_digest(Path(__file__)),
                'lifecycle_sha256': file_digest(view / 'dev/tools/lora_functional.py'),
                'families': {}}
    (output / 'provenance.json').write_text(json.dumps(evidence, indent=2) + '\n')
    for family, names in FAMILIES.items():
        print(f'{family}: starting native lifecycle', flush=True)
        fixture_path, fixture, model, _, _ = fixture_paths(args.fixture_root, family)
        directory = output / family
        directory.mkdir()
        wire, trace = directory / 'wire.jsonl', directory / 'dispatch.jsonl'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        model_id = (fixture['target'] if family == 'flash' else fixture['base'])['repo']
        root = (args.fixture_root / family / 'adapters').resolve(strict=True)
        env = {key: value for key, value in os.environ.items()
               if not key.startswith('SPLASH_TEST_')}
        env.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                    'PYTHONDONTWRITEBYTECODE': '1', 'LORA_WIRE_CAPTURE': str(wire),
                    'SPLASH_TEST_ADAPTER_TRACE': str(trace)})
        command = [sys.executable, '-m', 'dev.tools.lora_functional', '--capture-server',
                   str(model), '--model', model_id, '--binary', str(binary), '--port', str(port),
                   '--lora-root', str(root), '--max-concurrent-requests', '2']
        lifecycle = [sys.executable, '-m', 'dev.tools.lora_functional',
                     '--url', f'http://127.0.0.1:{port}', '--model', model_id,
                     '--adapter-a', names[0], '--adapter-b', names[1], '--case', 'all',
                     '--capture', str(wire), '--adapter-dispatch-trace', str(trace),
                     '--inflight-oracle', 'version-ownership', '--output', str(directory / 'lifecycle.jsonl')]
        record = {'fixture_path': str(fixture_path), 'fixture_sha256': file_digest(fixture_path),
                  'fixture': fixture, 'server_command': command, 'lifecycle_command': lifecycle,
                  'explicit_environment': {k: env[k] for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
                                            'PYTHONDONTWRITEBYTECODE', 'LORA_WIRE_CAPTURE',
                                            'SPLASH_TEST_ADAPTER_TRACE')}}
        (directory / 'run.json').write_text(json.dumps(record, indent=2) + '\n')
        with (directory / 'server.log').open('wb') as server_log:
            proc = subprocess.Popen(command, cwd=view, env=env, stdout=server_log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + args.startup_timeout
                while True:
                    require(proc.poll() is None, f'{family}: server exited before readiness')
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/status', timeout=1) as response:
                            status = json.load(response)
                        break
                    except (urllib.error.URLError, TimeoutError, ConnectionError):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'{family}: server readiness deadline expired')
                        time.sleep(.2)
                (directory / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
                with (directory / 'lifecycle.log').open('wb') as log:
                    result = subprocess.run(lifecycle, cwd=view, env=env, stdout=log,
                                            stderr=subprocess.STDOUT, timeout=args.family_timeout)
                require(result.returncode == 0, f'{family}: lifecycle failed; inspect lifecycle.log and JSONL')
                outcome = {'completed': True}
            except (ValueError, TimeoutError, subprocess.TimeoutExpired) as error:
                outcome = {'completed': False, 'error': str(error)}
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        evidence['families'][family] = {**outcome, 'independent_scores': 'unverified',
                                        'performance': 'unverified'}
        (output / 'provenance.json').write_text(json.dumps(evidence, indent=2) + '\n')
        print(f'{family}: ' + ('lifecycle completed' if outcome['completed'] else outcome['error']), flush=True)
    return 0 if all(result['completed'] for result in evidence['families'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
