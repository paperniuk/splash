import itertools
import json
import tempfile
import threading
import concurrent.futures
from pathlib import Path
from unittest.mock import patch

import unittest
from types import SimpleNamespace

from dev.tools.lora_functional import Failure, Run
from server.request_fields import cache_salt


class FakeRun(Run):
    def __init__(self, fault=None):
        self.args = SimpleNamespace(adapter_a='a', adapter_b='b', capture=True, adapter_dispatch_trace=True)
        self.aliases = {'lifecycle-a': 'a', 'lifecycle-b': 'b'}
        self.cached = set()
        self.reused = 0
        self.serial = 0
        self.fault = fault
        self.replaced = False
        self.events = []

    def salt(self):
        self.serial += 1
        return str(self.serial)

    def status(self):
        return {'cache': {'reused_tokens': self.reused}}
    def adapters(self):
        return {'data': [{'name': name, 'version_id': version}
                         for name, version in self.aliases.items()]}

    def cache_score(self, alias, salt, version):
        owner = self.aliases.get(alias, 'base')
        warm = (owner, salt) in self.cached
        result = self.score(alias, salt)
        result['_cache_evidence'] = (version, ('prompt',), (1,),
                                     (96, 96, 1, 0) if warm else (0, 0, 0, 0),
                                     ('warm' if warm else 'cold',))
        return result


    def score(self, alias=None, salt=None):
        owner = self.aliases.get(alias, 'base')
        key = (owner, salt)
        if key in self.cached or (self.fault == 'stale_hit' and self.replaced and alias == 'lifecycle-a'):
            self.reused += 1
        self.cached.add(key)
        self.events.append(('score', alias, owner, salt))
        value = {'base': 0.0, 'a': 1.0, 'b': 2.0}[owner]
        if self.fault == 'wrong_score' and self.replaced and alias == 'lifecycle-a':
            value = 1.0
        return {'option_logits': [value], 'answer_token_ids': [1], 'prompt_sha256': 'prompt'}

    def admin(self, alias, path):
        self.events.append(('admin', alias, path))
        self.aliases[alias] = path
        self.replaced = alias == 'lifecycle-a' and path == 'b'

    def unload(self, alias):
        del self.aliases[alias]

    def write(self, entry):
        pass

    def reference_checks(self, phase, baseline):
        pass


class CacheReplacementTests(unittest.TestCase):
    def test_immediate_replacement_uses_same_salt(self):
        run = FakeRun()
        run.cache()
        replacement = run.events.index(('admin', 'lifecycle-a', 'b'))
        before = run.events[replacement - 2:replacement]
        after = run.events[replacement + 1]
        self.assertEqual(before[0][:3], ('score', 'lifecycle-a', 'a'))
        self.assertEqual(before[1][:3], before[0][:3])
        self.assertEqual(after[:3], ('score', 'lifecycle-a', 'b'))
        self.assertEqual(before[0][3], before[1][3])
        self.assertEqual(before[0][3], after[3])

    def test_stale_replacement_is_rejected(self):
        for fault, check in (
            ('stale_hit', 'replacement B immediate cache miss'),
            ('wrong_score', 'replacement B immediate cold'),
        ):
            with self.subTest(fault=fault), self.assertRaisesRegex(Failure, check):
                FakeRun(fault).cache()

    def test_layout_and_producer_must_match_before_scores(self):
        run = FakeRun()
        run.cache_fresh_owners = {'a'}
        cold = run.cache_score('lifecycle-a', 'control', 'a')
        warm = run.cache_score('lifecycle-a', 'control', 'a')
        controls = [(cold, None), (warm, cold)]
        altered_cold = dict(cold, _cache_evidence=(*cold['_cache_evidence'][:-1], ('different',)))
        altered_warm = dict(warm, _cache_evidence=(*warm['_cache_evidence'][:-1], ('different',)))
        with self.assertRaisesRegex(Failure, 'matching independent layout and producer'):
            run.cache_match('different cold layout', altered_cold, None, controls, 'lifecycle-a', 'a')
        with self.assertRaisesRegex(Failure, 'matching independent layout and producer'):
            run.cache_match('different warm layout', altered_warm, cold, controls, 'lifecycle-a', 'a')
        with self.assertRaisesRegex(Failure, 'matching independent layout and producer'):
            run.cache_match('different producer layout', warm, altered_cold, controls, 'lifecycle-a', 'a')
        bad = dict(warm, option_logits=[999.0])
        with self.assertRaisesRegex(Failure, 'bad score'):
            run.cache_match('bad score', bad, cold, controls, 'lifecycle-a', 'a')


class ConcurrentRun(FakeRun):
    def __init__(self, trace, fault=None):
        super().__init__(fault)
        self.args = SimpleNamespace(capture=trace, adapter_dispatch_trace=trace)
        self.baselines = {}
        self.started = threading.Barrier(3)
        self.finish = threading.Event()
        self.calls = 0
        self.calls_lock = threading.Lock()

    def adapters(self):
        return {'data': [{'name': name, 'version_id': version}
                         for name, version in self.aliases.items()]}

    def chat(self, alias=None, salt=None, tokens=8):
        with self.calls_lock:
            self.calls += 1
            call = self.calls
        if call > 2:
            self.started.wait(timeout=5)
            if not self.finish.wait(5):
                raise AssertionError('concurrent status not observed')
        return {'_wire_capture': {'request_id': alias, 'token_ids': [1]}}

    def status(self):
        if not self.finish.is_set():
            self.started.wait(timeout=5)
            self.finish.set()
        ids = ['lifecycle-a', 'other' if self.fault == 'wrong_owner' else 'lifecycle-b']
        return {'active_requests': [{'id': request_id} for request_id in ids]}

    def batch_chat(self, label, expected, actual):
        pass


class ConcurrentOwnershipTests(unittest.TestCase):
    def test_observed_owners_and_dispatch_versions_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'dispatch.jsonl'
            def write_trace(wrong=False):
                trace.write_text(''.join(json.dumps({
                    'request_id': 'lifecycle-'+key, 'stage': stage,
                    'selected_version': key,
                    'effective_version': 'a' if wrong and key == 'b' else key,
                }) + '\n' for key in ('a', 'b') for stage in ('prefill', 'decode')))
            write_trace()
            ConcurrentRun(trace).concurrent()
            with self.assertRaisesRegex(Failure, 'concurrent active owners observed'):
                ConcurrentRun(trace, 'wrong_owner').concurrent()
            write_trace(wrong=True)
            with self.assertRaisesRegex(Failure, 'concurrent b effective dispatch versions'):
                ConcurrentRun(trace).concurrent()


class InflightRun(FakeRun):
    def __init__(self, trace, fault=None):
        super().__init__(fault)
        self.args = SimpleNamespace(adapter_a='a', adapter_b='b', timeout=600,
                                    inflight_oracle='version-ownership',
                                    adapter_dispatch_trace=trace)
        self.baselines = {'b': ({}, {})}
        self.started = threading.Event()
        self.finish = threading.Event()
        self.completed = threading.Event()
        self.replaced = False
        self.checks = []
        self.cold_replacement = False

    def adapters(self):
        return {'data': [{'name': name, 'version_id': version}
                         for name, version in self.aliases.items()]}

    def admin(self, alias, path):
        if alias == 'lifecycle-swap' and path == 'b' and self.fault == 'finish_before_publish':
            self.completed.set()
        if alias == 'lifecycle-swap' and path == 'b':
            self.cold_replacement = (self.aliases == {'lifecycle-swap': 'a'}
                                     and self.started.is_set() and not self.completed.is_set())
            self.replaced = True
        self.aliases[alias] = path

    def status(self):
        if self.aliases == {'lifecycle-swap': 'a'}:
            self.started.wait(2)
        active = self.started.is_set() and not self.completed.is_set()
        versions = set(self.aliases.values())
        if active or (self.fault == 'leak' and self.replaced):
            versions.add('a')
        generation = 'base-1'
        if self.fault == 'missing_generation':
            generation = None
        elif self.fault == 'reload_during' and self.replaced:
            generation = 'base-2'
        elif self.fault == 'reload_after' and self.completed.is_set():
            generation = 'base-2'
        return {'active_requests': [1] if active else [],
                'base_load_generation': generation,
                'adapters': {'versions': [{'version_id': v, 'in_use': active and v == 'a'}
                                          for v in versions]}}

    def chat(self, alias=None, salt=None, tokens=8):
        if alias == 'lifecycle-swap' and tokens == 128:
            self.started.set()
            if not self.finish.wait(2):
                raise RuntimeError('new B request did not run')
            self.completed.set()
            return {'_wire_capture': {'request_id': 'old', 'token_ids': [1]}}
        if alias == 'lifecycle-swap':
            self.finish.set()
            return {'_wire_capture': {'request_id': 'new', 'token_ids': [2]}}
        return {'_wire_capture': {'request_id': 'solo', 'token_ids': [1]}}

    def score(self, alias=None, salt=None):
        return {}

    def batch_score(self, label, expected, actual):
        pass

    def batch_chat(self, label, expected, actual):
        pass

    def check(self, name, ok, details=None, unverified=False):
        self.checks.append((name, ok))
        super().check(name, ok, details, unverified)


class InflightOwnershipTests(unittest.TestCase):
    def test_cold_replacement_reclaims_old_version(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'dispatch.jsonl'
            trace.write_text(''.join(json.dumps({'request_id': request, 'stage': stage,
                'selected_version': version, 'effective_version': version}) + '\n'
                for request, version in [('old', 'a'), ('new', 'b')]
                for stage in ('prefill', 'decode')))
            run = InflightRun(trace)
            run.inflight()
            self.assertTrue(run.cold_replacement)
            self.assertIn(('old A version retained in use', True), run.checks)
            self.assertIn(('old A version reclaimed after completion', True), run.checks)
            self.assertEqual(run.aliases, {'lifecycle-a': 'a', 'lifecycle-b': 'b'})

            leaked = InflightRun(trace, 'leak')
            with patch('dev.tools.lora_functional.time.monotonic', side_effect=itertools.count()), \
                 patch('dev.tools.lora_functional.time.sleep'), \
                 self.assertRaisesRegex(Failure, 'old A version reclaimed after completion'):
                leaked.inflight()
            trace.write_text(''.join(json.dumps({'request_id': request, 'stage': stage,
                'selected_version': version,
                'effective_version': 'b' if request == 'old' else version}) + '\n'
                for request, version in [('old', 'a'), ('new', 'b')]
                for stage in ('prefill', 'decode')))
            with self.assertRaisesRegex(Failure, 'A effective dispatch versions'):
                InflightRun(trace).inflight()

    def test_base_reload_is_rejected_at_each_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'dispatch.jsonl'
            trace.write_text(''.join(json.dumps({'request_id': request, 'stage': stage,
                'selected_version': version, 'effective_version': version}) + '\n'
                for request, version in [('old', 'a'), ('new', 'b')]
                for stage in ('prefill', 'decode')))
            for fault, check in [
                ('missing_generation', 'base load generation available'),
                ('reload_during', 'base load generation unchanged during replacement'),
                ('reload_after', 'base load generation unchanged after replacement'),
            ]:
                with self.subTest(fault=fault), self.assertRaisesRegex(Failure, check):
                    InflightRun(trace, fault).inflight()

    def test_completion_before_publication_never_counts_as_overlap(self):
        class Future:
            def __init__(self, run, finish_at):
                self.run, self.finish_at, self.calls = run, finish_at, 0

            def done(self):
                self.calls += 1
                if self.run.completed.is_set() or self.calls >= self.finish_at:
                    self.run.completed.set()
                    return True
                return False

            def result(self):
                return {'_wire_capture': {'request_id': 'old', 'token_ids': [1]}}

        class Executor:
            def __init__(self, run, finish_at):
                self.future = Future(run, finish_at)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, *args):
                self.future.run.started.set()
                return self.future

        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'dispatch.jsonl'
            trace.touch()
            for fault, finish_at in [('finish_before_guard', 2),
                                     ('finish_before_publish', 100),
                                     ('finish_after_publish', 3)]:
                with self.subTest(fault=fault):
                    run = InflightRun(trace, fault)
                    with patch('dev.tools.lora_functional.concurrent.futures.ThreadPoolExecutor',
                               return_value=Executor(run, finish_at)), \
                         self.assertRaisesRegex(Failure, 'in-flight overlap confirmed'):
                        run.inflight()


class ChatCaptureTests(unittest.TestCase):
    def test_overlapping_chats_capture_matching_request_in_reverse_completion_order(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / 'capture.jsonl'
            capture.touch()
            run = Run(SimpleNamespace(output=Path(directory) / 'run.jsonl', case='test',
                                      capture=capture, model='model'))
            both_started = threading.Barrier(2)
            b_finished = threading.Event()
            capture_ready = threading.Event()
            lock = threading.Lock()

            def http(method, path, body):
                salt = body['cache_salt']
                both_started.wait(timeout=5)
                with lock, capture.open('a') as f:
                    if salt == 'a':
                        for name, token in [('a', 11), ('b', 22)]:
                            f.write(json.dumps({'event': 'request', 'request_id': name,
                                'score_tokens': [], 'prompt_tokens': [token],
                                'cache_salt': cache_salt({'cache_salt': name})}) + '\n')
                        for name, token in [('b', 202), ('a', 101)]:
                            f.write(json.dumps({'event': 'tokens', 'request_id': name,
                                                'offset': 0, 'tokens': [token]}) + '\n')
                if salt == 'a':
                    capture_ready.set()
                if not capture_ready.wait(timeout=5):
                    raise AssertionError('capture was not written')
                if salt == 'a':
                    if not b_finished.wait(timeout=5):
                        raise AssertionError('second chat did not finish')
                return 200, {'id': salt}

            run.http = http
            def chat_b():
                result = run.chat(salt='b')
                b_finished.set()
                return result

            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    a = pool.submit(run.chat, salt='a')
                    b = pool.submit(chat_b)
                    self.assertEqual(b.result()['_wire_capture']['token_ids'], [202])
                    self.assertEqual(a.result()['_wire_capture']['token_ids'], [101])
            finally:
                run.log.close()
