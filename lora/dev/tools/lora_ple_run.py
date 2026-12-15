#!/usr/bin/env python3
"""Run one cold Swift continuation against an instrumented Flash server."""
import argparse
import json
from argparse import Namespace
from pathlib import Path
import subprocess
import sys

from lora_functional import Run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path, help='empty directory configured as SPLASH_TEST_PLE_CAPTURE_DIR')
    p.add_argument('wire', type=Path, help='server native wire capture JSONL')
    p.add_argument('model_root', type=Path)
    p.add_argument('--url', default='http://127.0.0.1:18080')
    p.add_argument('--model', default='NovaeonStudio/Qwen3.8-Flash-Next-GSQ-RCO-Q2-mlx')
    p.add_argument('--recorded', action='store_true', help='verify existing evidence without another request')
    args = p.parse_args()
    args.capture = args.capture.resolve()
    args.wire = args.wire.resolve()
    if args.recorded:
        http = [json.loads(line) for line in (args.capture / 'http.jsonl').read_text().splitlines()]
        entries = [x for e in http if e.get('method') == 'GET' and e.get('path') == '/v1/adapters'
                   and e['status'] == 200 for x in e['response']['data'] if x['name'] == 'ple-witness']
        captures = [e for e in http if e['kind'] == 'wire_capture']
        require(len(entries) == len(captures) == 1, 'expected one recorded adapter and request')
        entry, capture = entries[0], captures[0]
        offset = 0
    else:
        require(args.capture.is_dir() and not any(args.capture.iterdir()), 'capture directory must be empty')
        r = Run(Namespace(url=args.url, model=args.model, case='flash-ple-decode',
                          output=args.capture / 'http.jsonl', timeout=1200, capture=args.wire))
        status = r.status()
        require(status['streamed_table'] and not status['active_requests'], 'server not idle with streamed PLE')
        r.admin('ple-witness', 'swift')
        entry = next(x for x in r.adapters()['data'] if x['name'] == 'ple-witness')
        offset = args.wire.stat().st_size if args.wire.exists() else 0
        (args.capture / 'armed').touch()
        capture = r.chat('ple-witness', tokens=8)['_wire_capture']
    require(entry['status'] == 'loaded' and entry['version_id'], 'adapter version not loaded')
    with args.wire.open() as f:
        f.seek(offset)
        events = [json.loads(line) for line in f]
    requests = [e for e in events if e['event'] == 'request']
    require(len(requests) == 1, 'capture interval did not contain exactly one request')
    request = requests[0]
    request_id = capture['request_id']
    require(request['request_id'] == request_id and
            request['adapter_path'] == entry['path'] + '\x1f' + entry['version_id'],
            'wire request is not the selected adapter')
    starts = [e for e in events if e['event'] == 'start' and e['request_id'] == request_id]
    done = [e for e in events if e['event'] == 'done' and e['request_id'] == request_id]
    require(len(starts) == len(done) == 1 and starts[0]['matched_prompt_tokens'] == 0 and
            starts[0]['prefix_tokens'] == 0 and starts[0]['reuse_end_tokens'] == 0,
            'request did not execute as one cold continuation')
    binding = {'adapter_version': entry['version_id'], 'adapter_path': entry['path'],
               'request_id': request_id, 'cold': True, 'prompt_tokens': request['prompt_tokens'],
               'output_tokens': capture['token_ids'], 'start': starts[0], 'done': done[0]}
    binding_path = args.capture / 'binding.json'
    binding_path.write_text(json.dumps(binding, indent=2) + '\n')
    subprocess.run([sys.executable, str(Path(__file__).with_name('lora_ple_witness.py')),
                    str(args.capture), str(args.model_root), str(binding_path)], check=True)


if __name__ == '__main__':
    main()
