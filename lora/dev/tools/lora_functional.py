#!/usr/bin/env python3
"""Real HTTP LoRA lifecycle checks. Start the server separately; no model downloads.

Run one case at a time; every run appends complete requests, responses and checks to
JSONL. Cold salts are unique. Independent numerical correctness is out of scope.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import threading
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

TOLERANCE = 1e-4
A = 'qwen3.8-27b-swe-lora'
B = 'qwen3.8-27b-cutehuman-lora'
SCORE = {'id': 'lifecycle', 'state': {'evidence': 'the sky is blue'},
         'question': 'Is the claim supported?',
         'options': [{'id': 'yes', 'description': 'supported'},
                     {'id': 'no', 'description': 'not supported'}]}
CHAT = {'messages': [{'role': 'user', 'content': 'Say hello in one short sentence.'}],
        'temperature': 0, 'max_tokens': 8, 'reasoning_effort': 'none'}

class Failure(Exception): pass

def validate_dispatch_versions(events, request_id, expected_version):
    """Require all actual prefill/decode dispatches to use one pinned version."""
    matched = [e for e in events if e.get('request_id') == request_id]
    stages = {e.get('stage') for e in matched}
    bad = [e for e in matched if not expected_version or
           e.get('selected_version') != expected_version or
           e.get('effective_version') != expected_version]
    return bool(expected_version) and {'prefill', 'decode'} <= stages and not bad, {
        'request_id': request_id, 'expected_version': expected_version,
        'stages': sorted(x for x in stages if x), 'dispatches': len(matched), 'bad': bad}

class Run:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.run_id = uuid.uuid4().hex
        self.baselines = {}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        self.log = args.output.open('a', buffering=1)
        self.write({'kind': 'start', 'case': args.case, 'run_id': self.run_id,
                    'tolerance': TOLERANCE, 'generation_token_ids': 'native wire capture' if args.capture else 'unavailable via public generation API',
                    'reference_correctness': 'unverified; separate independent reference required',
                    'inflight_oracle': getattr(args, 'inflight_oracle', 'strict-token')})

    def write(self, entry):
        entry['time'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self.lock:
            self.log.write(json.dumps(entry, sort_keys=True) + '\n')

    def http(self, method, path, body=None, expected=200):
        req = urllib.request.Request(self.args.url.rstrip('/') + path,
                  data=None if body is None else json.dumps(body).encode(), method=method,
                  headers={'Content-Type': 'application/json'})
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.args.timeout) as response:
                status, raw = response.status, response.read().decode()
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read().decode()
        try: payload = json.loads(raw)
        except ValueError: payload = raw
        self.write({'kind': 'http', 'method': method, 'path': path, 'request': body,
                    'status': status, 'response': payload, 'elapsed_seconds': time.time()-t})
        if expected is not None and status != expected:
            raise Failure(f'{method} {path}: expected {expected}, got {status}: {payload}')
        return status, payload

    def check(self, name, ok, details=None, unverified=False):
        self.write({'kind': 'check', 'name': name, 'verdict': 'unverified' if unverified else ('pass' if ok else 'fail'), 'details': details})
        if not ok and not unverified: raise Failure(name)

    def salt(self): return self.run_id + '-' + uuid.uuid4().hex
    def admin(self, name, path): return self.http('POST', '/v1/adapters', {'name': name, 'path': path})
    def status(self): return self.http('GET', '/status')[1]
    def adapters(self): return self.http('GET', '/v1/adapters')[1]
    def unload(self, name): return self.http('POST', '/v1/adapters/unload', {'name': name})
    def score(self, alias=None, salt=None):
        body = dict(SCORE, model=self.args.model, cache_salt=salt or self.salt())
        if alias: body['lora_adapter'] = alias
        return self.http('POST', '/v1/judgments', body)[1]
    def cache_score(self, alias, salt, version):
        paths = (self.args.capture, self.args.adapter_dispatch_trace)
        offsets = [p.stat().st_size if p.exists() else 0 for p in paths]
        result = self.score(alias, salt)
        def records(path, offset):
            with path.open() as f:
                f.seek(offset)
                return [json.loads(line) for line in f]
        wire, trace = [records(p, o) for p, o in zip(paths, offsets)]
        digest = hashlib.blake2b(salt.encode('utf-8', 'surrogatepass'),
                                 digest_size=16, person=b'splash-salt').digest()
        hashed = int.from_bytes(digest, 'little')
        requests = [e for e in wire if e.get('event') == 'request'
                    and e.get('cache_salt') == hashed and e.get('score_tokens')]
        if len(requests) != 1:
            raise Failure(f'cache evidence: expected one scoring request, got {len(requests)}')
        request = requests[0]
        rid = request['request_id']
        starts = [e for e in wire if e.get('event') == 'start' and e.get('request_id') == rid]
        dones = [e for e in wire if e.get('event') == 'done' and e.get('request_id') == rid]
        if len(starts) != 1 or len(dones) != 1:
            raise Failure('cache evidence: missing or duplicate start/done')
        start, done = starts[0], dones[0]
        prompt, scores = request['prompt_tokens'], request['score_tokens']
        if (len(prompt) != 98 or scores != result['answer_token_ids'] or
            done['reason'] != 0 or done['prompt_tokens'] != len(prompt) or
            done['option_logits'] != result['option_logits']):
            raise Failure('cache evidence: prompt, ordered score IDs or completion mismatch')
        events = [e for e in trace if e.get('request_id') == rid]
        if not events or any(e.get('selected_version') != version or
                             e.get('effective_version') != version for e in events):
            raise Failure('cache evidence: missing dispatch or wrong pinned version')
        events = [e for e in events if e.get('stage') == 'prefill']
        required = ('command', 'chunk', 'chunks', 'lanes', 'sequences', 'lane', 'row_begin',
                    'chunk_rows', 'layer_first', 'layer_end', 'layer_total', 'route', 'captures',
                    'position', 'rows')
        if not events or any(any(k not in e for k in required) for e in events):
            raise Failure('cache evidence: missing prefill layout')
        resume = start['matched_prompt_tokens']
        if (not isinstance(resume, int) or not 0 <= resume < len(prompt) or
            not isinstance(start.get('prefix_tokens'), int) or
            not resume <= start['prefix_tokens'] <= len(prompt) or
            'state_source' not in start or 'deduplicated_tokens' not in done):
            raise Failure('cache evidence: invalid or missing cache state provenance')
        total = events[0]['layer_total']
        coverage = [[] for _ in range(total)]
        commands = []
        for e in events:
            if (e['lanes'] != 1 or e['sequences'] != 1 or e['lane'] != 0 or
                e['route'] != 'gpu' or e['row_begin'] != 0 or
                e['chunk_rows'] != e['rows'] or e['rows'] <= 0 or
                e['layer_total'] != total or not 0 <= e['layer_first'] < e['layer_end'] <= total):
                raise Failure('cache evidence: unsupported peers, route or invalid layout')
            if any(len(c) != 3 or not 0 < c[0] <= e['rows'] or
                   c[1] != e['position'] + c[0] or not isinstance(c[2], bool)
                   for c in e['captures']):
                raise Failure('cache evidence: invalid state capture position')
            if not commands or commands[-1][0] != e['command']:
                if any(c[0] == e['command'] for c in commands):
                    raise Failure('cache evidence: interleaved command')
                commands.append((e['command'], []))
            commands[-1][1].append(e)
            for layer in range(e['layer_first'], e['layer_end']):
                coverage[layer].append((e['position'], e['position'] + e['rows']))
        for _, parts in commands:
            if (len(parts) != parts[0]['chunks'] or
                [e['chunk'] for e in parts] != list(range(len(parts))) or
                any((e['chunks'], e['layer_first'], e['layer_end']) !=
                    (parts[0]['chunks'], parts[0]['layer_first'], parts[0]['layer_end']) for e in parts)):
                raise Failure('cache evidence: missing, duplicate or inconsistent chunks')
        for intervals in coverage:
            cursor = resume
            for begin, end in sorted(intervals):
                if begin != cursor or end > len(prompt):
                    raise Failure('cache evidence: retry, overlap or gap in prefill coverage')
                cursor = end
            if cursor != len(prompt):
                raise Failure('cache evidence: incomplete prefill coverage')
        layout = tuple(tuple((e[k] if k != 'captures' else tuple(tuple(c) for c in e[k]))
                             for k in required if k != 'command') for e in events)
        evidence = (version, tuple(prompt), tuple(scores),
                    (resume, start['prefix_tokens'], start['state_source'], done['deduplicated_tokens']),
                    layout)
        result['_cache_evidence'] = evidence
        self.write({'kind':'cache_evidence', 'request_id':rid, 'evidence':evidence})
        return result

    def cache_match(self, label, actual, producer, controls, alias, version):
        def key(row, cold):
            return (row['_cache_evidence'], None if cold is None else cold['_cache_evidence'])
        state = actual['_cache_evidence'][3]
        self.check(label+' cache state evidence',
                   (state[0] > 0 or state[1] > 0 or state[3] > 0) if producer is not None
                   else (state[0] == 0 and state[1] == 0 and state[3] == 0),
                   {'state':state})
        wanted = key(actual, producer)
        match = next((row for row, cold in controls if key(row, cold) == wanted), None)
        if match is None and version not in self.cache_fresh_owners:
            self.cache_fresh_owners.add(version)
            salt = self.salt()
            before = self.status()['cache']['reused_tokens']
            cold = self.cache_score(alias, salt, version)
            middle = self.status()['cache']['reused_tokens']
            warm = self.cache_score(alias, salt, version)
            after = self.status()['cache']['reused_tokens']
            self.check(label+' fresh control cold miss', middle == before)
            self.check(label+' fresh control warm hit', after > middle)
            controls.extend([(cold, None), (warm, cold)])
            match = next ( (row for row, source in controls if key(row, source) == wanted), None)
        self.check(label+' matching independent layout and producer', match is not None,
                   {'actual':wanted})
        self.compare_score(label, match, actual)
    def chat(self, alias=None, salt=None, tokens=8):
        offset = self.args.capture.stat().st_size if self.args.capture and self.args.capture.exists() else 0
        body = dict(CHAT, model=self.args.model, cache_salt=salt or self.salt(), max_tokens=tokens)
        if tokens > 8:
            body['messages'] = [{'role':'user','content':'Count from 1 to 100, listing every number in order separated by commas.'}]
        if alias: body['lora_adapter'] = alias
        result = self.http('POST', '/v1/chat/completions', body)[1]
        if self.args.capture:
            with self.args.capture.open() as f:
                f.seek(offset); events = [json.loads(line) for line in f]
            digest = hashlib.blake2b(body['cache_salt'].encode('utf-8', 'surrogatepass'),
                                     digest_size=16, person=b'splash-salt').digest()
            cache_salt = int.from_bytes(digest, 'little')
            requests = [e for e in events if e['event']=='request' and not e['score_tokens']
                        and e['cache_salt']==cache_salt]
            if len(requests) != 1:
                raise Failure(f'expected one captured chat request for cache salt, got {len(requests)}')
            request = requests[0]
            chunks = [e for e in events if e['event']=='tokens' and e['request_id']==request['request_id']]
            chunks.sort(key=lambda e:e['offset'])
            result['_wire_capture'] = {'prompt_tokens':request['prompt_tokens'], 'token_ids':[t for c in chunks for t in c['tokens']], 'request_id':request['request_id']}
            self.write({'kind':'wire_capture', 'response_id':result['id'], **result['_wire_capture']})
        return result
    def compare_score(self, label, expected, actual):
        x, y = expected['option_logits'], actual['option_logits']
        diff = [abs(a-b) for a,b in zip(x,y)]
        good = (len(x)==len(y) and bool(x) and all(math.isfinite(v) for v in x+y)
                and expected['answer_token_ids']==actual['answer_token_ids']
                and expected['prompt_sha256']==actual['prompt_sha256'] and max(diff)<=TOLERANCE)
        self.check(label, good, {'expected': x, 'actual': y, 'max_abs': max(diff, default=None),
                                 'mean_abs': sum(diff)/len(diff) if diff else None,
                                 'expected_answer_ids': expected['answer_token_ids'], 'actual_answer_ids': actual['answer_token_ids']})
    def compare_chat(self, label, x, y):
        a, b = x['choices'][0], y['choices'][0]
        if self.args.capture:
            self.check(label+' raw token ids', bool(x.get('_wire_capture', {}).get('token_ids')) and bool(y.get('_wire_capture', {}).get('token_ids')) and x['_wire_capture']['token_ids']==y['_wire_capture']['token_ids'], {'expected':x.get('_wire_capture'), 'actual':y.get('_wire_capture')})
        self.check(label, (a['message'], a['finish_reason']) == (b['message'], b['finish_reason']),
                   {'expected': a, 'actual': b, 'generated_token_ids': 'native wire capture' if self.args.capture else 'unavailable'})
    def baseline(self):
        self.admin('lifecycle-a', self.args.adapter_a)
        self.admin('lifecycle-b', self.args.adapter_b)
        entries=self.adapters()['data']; self.status()
        a=next(x for x in entries if x['name']=='lifecycle-a');b=next(x for x in entries if x['name']=='lifecycle-b')
        self.check('two distinct adapter versions', bool(a['version_id']) and bool(b['version_id']) and a['version_id']!=b['version_id'], {'a':a,'b':b})
        for key, alias in [('base', None), ('a', 'lifecycle-a'), ('b', 'lifecycle-b')]:
            self.baselines[key] = (self.score(alias), self.chat(alias))
        if not self.args.capture: self.check('generated token IDs', False, 'API returns visible text, not emitted IDs', unverified=True)
    def compare(self, label, key, alias):
        s,c = self.baselines[key]
        self.compare_score(label+' score', s, self.score(alias))
        self.compare_chat(label+' chat', c, self.chat(alias))
    def repeat(self):
        for i,key in enumerate(['base','a','b','a','b','a','b','base']):
            self.compare(f'repeat {i} {key}', key, None if key=='base' else 'lifecycle-'+key)
    def replacement(self):
        for i,key in enumerate(['a','b','a','b','a']):
            self.admin('lifecycle-swap', getattr(self.args, 'adapter_'+key))
            entries = self.adapters()['data']
            entry = next(x for x in entries if x['name']=='lifecycle-swap')
            peer = next(x for x in entries if x['name']=='lifecycle-'+key)
            self.check(f'swap {i} version', bool(entry['version_id']) and entry['version_id']==peer['version_id'], {'entry': entry, 'peer': peer})
            self.compare(f'swap {i} {key}', key, 'lifecycle-swap')
        old = next(x for x in self.adapters()['data'] if x['name']=='lifecycle-swap')
        status, result = self.http('POST','/v1/adapters', {'name':'lifecycle-swap','path':self.args.invalid}, expected=None)
        self.check('invalid replacement rejected', 400<=status<500, {'status':status,'response':result})
        new = next(x for x in self.adapters()['data'] if x['name']=='lifecycle-swap')
        self.check('invalid replacement retained version', old['version_id']==new['version_id'], {'before':old,'after':new})
        self.compare('invalid replacement old alias', 'a', 'lifecycle-swap')
        self.unload('lifecycle-swap')
        for key in ['a','b']:
            self.unload('lifecycle-'+key)
            body = dict(SCORE, model=self.args.model, lora_adapter='lifecycle-'+key, cache_salt=self.salt())
            status, payload = self.http('POST','/v1/judgments', body, expected=None)
            self.check('unloaded '+key+' rejected', status==404, {'status':status,'response':payload})
            self.admin('lifecycle-'+key, getattr(self.args,'adapter_'+key))
            self.compare('reloaded '+key, key, 'lifecycle-'+key)
        self.status()
    def reference_checks(self, phase, baseline):
        if not self.args.reference_dir:
            self.check(phase+' independent reference', False, 'No --reference-dir supplied', unverified=True)
            return
        refs={}
        for key,name in [('base',self.args.reference_base),('a',self.args.reference_a),('b',self.args.reference_b)]:
            ref=json.loads((self.args.reference_dir / ('reference-'+name+'.json')).read_text())
            row=baseline[key]
            self.check(phase+' '+key+' reference prompt',
                       ref['rendered_prompt_sha256']==row['cold']['prompt_sha256'] and
                       [ref['answers'][x]['tokens'][0] for x in ['yes','no']]==row['cold']['answer_token_ids'],
                       {'reference_hash':ref['rendered_prompt_sha256'],'splash_hash':row['cold']['prompt_sha256']})
            refs[key]=[ref['answers'][x]['token_logits'][0] for x in ['yes','no']]
        for mode in ['cold','warm']:
            for key in ['base','a','b']:
                scores=baseline[key][mode]['option_logits']; ref=refs[key]
                errors=[abs(x-y) for x,y in zip(scores,ref)]
                margin=abs((scores[0]-scores[1])-(ref[0]-ref[1]))
                self.check(f'{phase} {key} {mode} reference raw and margin',max(errors)<=0.5 and margin<=0.25,
                           {'actual':scores,'reference':ref,'max_abs':max(errors),'margin_error':margin,'raw_tolerance':0.5,'margin_tolerance':0.25})
                if key!='base':
                    b=baseline['base'][mode]['option_logits']; br=refs['base']
                    delta=[(scores[i]-b[i])-(ref[i]-br[i]) for i in range(2)]
                    self.check(f'{phase} {key} {mode} reference adapter delta',max(map(abs,delta))<=0.25,
                               {'errors':delta,'tolerance':0.25})
    def cache_replacement(self, controls, versions):
        alias='lifecycle-a'
        salt=self.salt()
        before=self.status()['cache']['reused_tokens']
        producer=self.cache_score(alias,salt,versions['a'])
        middle=self.status()['cache']['reused_tokens']
        warm=self.cache_score(alias,salt,versions['a'])
        hit=self.status()['cache']['reused_tokens']-middle
        self.check('replacement A cold miss',middle==before)
        self.check('replacement A warm hit',hit>0,{'reused_delta':hit})
        self.admin(alias,self.args.adapter_b)
        before=self.status()['cache']['reused_tokens']
        result=self.cache_score(alias,salt,versions['b'])
        miss=self.status()['cache']['reused_tokens']-before
        self.check('replacement B immediate cache miss',miss==0,{'reused_delta':miss})
        entries=self.adapters()['data']
        self.check('replacement B alias membership',
                   any(x['name']==alias and x['version_id']==versions['b'] for x in entries), entries)
        self.admin(alias,self.args.adapter_a)
        self.cache_match('replacement A warm',warm,producer,controls['a'],alias,versions['a'])
        self.cache_match('replacement B immediate cold',result,None,controls['b'],
                         'lifecycle-b',versions['b'])

    def cache(self):
        self.check('cache instrumentation available',
                   bool(self.args.capture and self.args.adapter_dispatch_trace),
                   'cache requires --capture and --adapter-dispatch-trace')
        for phase in ['initial','after-replacement','after-reload']:
            if phase=='after-replacement':
                self.admin('lifecycle-a', self.args.adapter_b)
                self.admin('lifecycle-a', self.args.adapter_a)
            if phase=='after-reload':
                for key in ['a','b']:
                    self.unload('lifecycle-'+key)
                    self.admin('lifecycle-'+key, getattr(self.args,'adapter_'+key))
            entries=self.adapters()['data']
            versions={'base':''}
            for key in ['a','b']:
                matches=[x['version_id'] for x in entries if x['name']=='lifecycle-'+key]
                self.check(f'{phase} {key} alias membership',len(matches)==1 and bool(matches[0]),entries)
                versions[key]=matches[0]
            self.check(f'{phase} distinct versions',versions['a']!=versions['b'],versions)
            self.cache_fresh_owners=set()
            baseline={}
            controls={}
            for key in ['base','a','b']:
                alias=None if key=='base' else 'lifecycle-'+key
                salt=self.salt()
                before=self.status()['cache']
                cold=self.cache_score(alias,salt,versions[key])
                middle=self.status()['cache']
                warm=self.cache_score(alias,salt,versions[key])
                after=self.status()['cache']
                miss=middle['reused_tokens']-before['reused_tokens']
                hit=after['reused_tokens']-middle['reused_tokens']
                self.check(f'{phase} {key} isolated cold miss',miss==0,{'reused_delta':miss})
                self.check(f'{phase} {key} isolated warm hit',hit>0,{'reused_delta':hit})
                baseline[key]={'cold':cold,'warm':warm,'warm_hit':True}
                controls[key]=[(cold,None),(warm,cold)]
            self.reference_checks(phase,baseline)
            if phase=='initial':
                self.cache_replacement(controls,versions)
            salt=self.salt(); producers={}; comparisons=[]
            for index,key in enumerate(['base','a','b','a','b','base']):
                alias=None if key=='base' else 'lifecycle-'+key
                before=self.status()['cache']
                result=self.cache_score(alias,salt,versions[key])
                after=self.status()['cache']
                delta=after['reused_tokens']-before['reused_tokens']
                producer=producers.get(key)
                if producer is None:
                    self.check(f'{phase} {index} {key} first owner cache miss',delta==0,{'reused_delta':delta})
                    producers[key]=result
                else:
                    self.check(f'{phase} {index} {key} repeated owner cache hit',delta>0,{'reused_delta':delta})
                comparisons.append((f'{phase} {index} {key} shared '+('warm' if producer else 'cold'),
                                    result,producer,key,alias))
            for label,result,producer,key,alias in comparisons:
                self.cache_match(label,result,producer,controls[key],alias,versions[key])
    def invalid_release(self):
        self.admin('lifecycle-swap', self.args.adapter_a)
        before=self.adapters()
        cold=self.score('lifecycle-swap')
        status,result=self.http('POST','/v1/adapters',{'name':'lifecycle-swap','path':self.args.invalid},expected=None)
        self.check('native malformed tensor rejected',400<=status<500 and 'missing A or B tensor' in result.get('error',{}).get('message',''),{'status':status,'response':result})
        old=next(x for x in before['data'] if x['name']=='lifecycle-swap')
        new=next(x for x in self.adapters()['data'] if x['name']=='lifecycle-swap')
        self.check('malformed replacement retained version',old['version_id']==new['version_id'],{'before':old,'after':new})
        self.compare_score('malformed replacement old alias',cold,self.score('lifecycle-swap'))
        for alias in ['lifecycle-swap','lifecycle-a','lifecycle-b']: self.unload(alias)
        deadline=time.monotonic()+30
        while True:
            status=self.status()
            native=status['adapters']
            if native['resident_bytes']==0 and not native['versions']: break
            if time.monotonic()>=deadline: break
            time.sleep(.25)
        self.check('unowned adapter versions reclaimed',native['resident_bytes']==0 and not native['versions'],native)
    def release(self):
        for alias in ['lifecycle-swap','lifecycle-a','lifecycle-b']:
            if any(x['name']==alias for x in self.adapters()['data']): self.unload(alias)
        deadline=time.monotonic()+30
        while True:
            native=self.status()['adapters']
            if native['resident_bytes']==0 and not native['versions']: break
            if time.monotonic()>=deadline: break
            time.sleep(.25)
        self.check('unowned adapter versions reclaimed',native['resident_bytes']==0 and not native['versions'],native)
    def all(self):
        for case in ['repeat','replacement','concurrent','inflight','cache','release']:
            self.write({'kind':'case_start','case':case})
            getattr(self,case)()
            self.write({'kind':'case_end','case':case})
    def batch_score(self, label, expected, actual):
        if not self.args.batch_reference_evaluation:
            return self.compare_score(label, expected, actual)
        self.write({'kind':'batch_reference_pending','name':label,'expected':expected,'actual':actual,
                    'cold_minus_batch':[actual['option_logits'][i]-expected['option_logits'][i] for i in range(len(expected['option_logits']))]})
        self.check(label+' independent reference',False,'Batch-layout reference gates deferred until independent scores are available',unverified=True)
    def batch_chat(self, label, expected, actual):
        if not self.args.batch_reference_evaluation:
            return self.compare_chat(label,expected,actual)
        self.write({'kind':'batch_generation_comparison','name':label,'expected':expected,'actual':actual})
        a=expected.get('_wire_capture',{}).get('token_ids'); b=actual.get('_wire_capture',{}).get('token_ids')
        if a and b and a==b: self.check(label+' raw token ids',True,{'expected':a,'actual':b})
        else: self.check(label+' batch generation identity',False,{'expected':a,'actual':b,'reason':'batch-layout differences require independent comparison'},unverified=True)
    def concurrent(self):
        self.check('concurrent ownership instrumentation available',
                   bool(self.args.capture and self.args.adapter_dispatch_trace
                        and self.args.adapter_dispatch_trace.is_file()))
        entries = self.adapters()['data']
        versions = {key: next(x['version_id'] for x in entries if x['name']=='lifecycle-'+key)
                    for key in ('a', 'b')}
        self.check('concurrent distinct versions', bool(versions['a']) and bool(versions['b'])
                   and versions['a'] != versions['b'], versions)
        baseline = {key: self.chat('lifecycle-'+key, tokens=128) for key in ('a', 'b')}
        barrier = threading.Barrier(3)
        def work(key):
            barrier.wait()
            return self.chat('lifecycle-'+key, tokens=128)
        snapshots = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs = [pool.submit(work, k) for k in ('a','b')]
            barrier.wait()
            while not all(f.done() for f in fs):
                active = self.status().get('active_requests', [])
                if len(active) >= 2:
                    snapshots.append([request['id'] for request in active])
                time.sleep(.05)
            results = [f.result() for f in fs]
        captures = [result.get('_wire_capture', {}) for result in results]
        ids = [capture.get('request_id') for capture in captures]
        self.check('concurrent active owners observed',
                   all(ids) and len(set(ids)) == 2 and any(set(ids) <= set(s) for s in snapshots),
                   {'request_ids': ids, 'active_snapshots': snapshots})
        with self.args.adapter_dispatch_trace.open() as f:
            events = [json.loads(line) for line in f]
        for key, result, capture in zip(('a','b'), results, captures):
            ok, detail = validate_dispatch_versions(events, capture['request_id'], versions[key])
            self.check('concurrent '+key+' effective dispatch versions', ok, detail)
            self.batch_chat('concurrent '+key, baseline[key], result)
    def inflight(self):
        base_before = self.status().get('base_load_generation')
        self.check('base load generation available', isinstance(base_before, str) and bool(base_before),
                   {'before': base_before})
        baseline = self.chat('lifecycle-a', tokens=128)
        entries=self.adapters()['data']
        va=next(x['version_id'] for x in entries if x['name']=='lifecycle-a')
        vb=next(x['version_id'] for x in entries if x['name']=='lifecycle-b')
        for alias in ('lifecycle-a', 'lifecycle-b'):
            self.unload(alias)
        deadline=time.monotonic()+30
        while True:
            native=self.status()['adapters']
            if not any(x['version_id'] in (va, vb) for x in native['versions']): break
            if time.monotonic()>=deadline: break
            time.sleep(.25)
        self.check('baseline versions reclaimed before in-flight test',
                   not any(x['version_id'] in (va, vb) for x in native['versions']), native)
        self.admin('lifecycle-swap', self.args.adapter_a)
        entries=self.adapters()['data']
        self.check('sole A alias before replacement',
                   [x['name'] for x in entries if x['version_id']==va]==['lifecycle-swap']
                   and not any(x['version_id']==vb for x in entries), entries)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(self.chat, 'lifecycle-swap', None, 128)
            active=False
            overlap=False
            deadline=time.monotonic()+self.args.timeout
            while not future.done() and time.monotonic()<deadline:
                s=self.status()
                if s.get('active_requests'): active=True; break
                time.sleep(.05)
            if active and not future.done():
                self.admin('lifecycle-swap', self.args.adapter_b)
                entries=self.adapters()['data']
                self.check('sole B alias after replacement',
                           [x['name'] for x in entries if x['version_id']==vb]==['lifecycle-swap']
                           and not any(x['version_id']==va for x in entries), entries)
                status=self.status()
                base_during = status.get('base_load_generation')
                self.check('base load generation unchanged during replacement',
                           base_during == base_before,
                           {'before': base_before, 'during': base_during})
                active = not future.done() and bool(status.get('active_requests'))
                if active:
                    overlap = True
                    if self.args.inflight_oracle=='version-ownership':
                        old=next((x for x in status['adapters']['versions'] if x['version_id']==va),None)
                        self.check('old A version retained in use',bool(old and old['in_use']),old)
                    self.batch_score('in-flight new B score', self.baselines['b'][0], self.score('lifecycle-swap'))
                    bchat=self.chat('lifecycle-swap')
                    self.batch_chat('in-flight new B chat', self.baselines['b'][1], bchat)
            result=future.result()
        self.check('in-flight overlap confirmed', overlap)
        base_after = self.status().get('base_load_generation')
        self.check('base load generation unchanged after replacement',
                   base_after == base_before,
                   {'before': base_before, 'after': base_after})
        if overlap and self.args.inflight_oracle=='version-ownership':
            a=result.get('_wire_capture',{}); b=bchat.get('_wire_capture',{})
            self.check('in-flight captured A and B tokens',bool(a.get('token_ids')) and bool(b.get('token_ids')) and a.get('request_id')!=b.get('request_id'),{'a':a,'b':b})
            self.write({'kind':'inflight_token_diagnostic','solo_a':baseline.get('_wire_capture'), 'overlap_a':a, 'equal':baseline.get('_wire_capture',{}).get('token_ids')==a.get('token_ids')})
            with self.args.adapter_dispatch_trace.open() as f: events=[json.loads(line) for line in f]
            for label,captured,version in [('A',a,va),('B',b,vb)]:
                ok,detail=validate_dispatch_versions(events,captured['request_id'],version)
                self.check(label+' effective dispatch versions',ok,detail)
        elif overlap: self.batch_chat('in-flight old A result', baseline, result)
        deadline=time.monotonic()+30
        while True:
            native=self.status()['adapters']
            if not any(x['version_id']==va for x in native['versions']): break
            if time.monotonic()>=deadline: break
            time.sleep(.25)
        self.check('old A version reclaimed after completion',
                   not any(x['version_id']==va for x in native['versions']), native)
        self.unload('lifecycle-swap')
        self.admin('lifecycle-a', self.args.adapter_a)
        self.admin('lifecycle-b', self.args.adapter_b)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8080')
    p.add_argument('--model',required=True)
    p.add_argument('--adapter-a',default=A); p.add_argument('--adapter-b',default=B)
    p.add_argument('--invalid',default='lifecycle-nonexistent-package')
    p.add_argument('--output',type=Path,default=Path('build/lora-functional/27b/lifecycle.jsonl'))
    p.add_argument('--case',choices=['all','repeat','replacement','cache','concurrent','inflight','invalid_release'],required=True)
    p.add_argument('--timeout',type=float,default=600)
    p.add_argument('--capture',type=Path,help='JSONL written by --capture-server launcher')
    p.add_argument('--reference-dir',type=Path,help='directory holding independent reference JSON files')
    p.add_argument('--inflight-oracle',choices=['strict-token','version-ownership'],default='strict-token')
    p.add_argument('--adapter-dispatch-trace',type=Path)
    p.add_argument('--batch-reference-evaluation',action='store_true',help='defer concurrent-layout score gates to independent references')
    p.add_argument('--reference-base',default='base',help='suffix of reference-<suffix>.json')
    p.add_argument('--reference-a',default='swe',help='suffix of reference-<suffix>.json')
    p.add_argument('--reference-b',default='cute',help='suffix of reference-<suffix>.json')
    args=p.parse_args()
    if args.inflight_oracle=='version-ownership' and not args.capture:
        p.error('--inflight-oracle version-ownership requires --capture')
    if args.inflight_oracle=='version-ownership' and not args.adapter_dispatch_trace:
        p.error('--inflight-oracle version-ownership requires --adapter-dispatch-trace')
    if args.case in ('cache', 'all') and not (args.capture and args.adapter_dispatch_trace):
        p.error('--case cache/all requires --capture and --adapter-dispatch-trace')
    run=Run(args)
    try:
        run.status(); run.baseline(); getattr(run,args.case)()
    except (Failure, Exception) as e:
        run.write({'kind':'end','verdict':'fail','error':repr(e)})
        print('FAIL:',e); return 1
    run.write({'kind':'end','verdict':'completed; inspect individual checks for unverified'})
    print('Completed; inspect',args.output,'for individual verdicts and limitations.')
    return 0
def capture_server():
    """Test-only launcher: record native wire prompt and emitted token IDs."""
    import os
    import dataclasses
    import server.runtime as runtime
    import server.server as server
    path = Path(os.environ['LORA_WIRE_CAPTURE'])
    lock = threading.Lock()
    def log(record):
        with lock, path.open('a') as f:
            f.write(json.dumps(record)+'\n')
    original_init = runtime.RuntimeCall.__init__
    def init(self, client, request_id, generation, request, on_event, on_complete):
        original_init(self,client,request_id,generation,request,on_event,on_complete)
        frame=request.frame
        log({'event':'request','request_id':request_id,'prompt_tokens':list(frame.prompt_tokens),
             'score_tokens':list(frame.score_tokens),'adapter_path':frame.adapter_path,
             'cache_salt':frame.cache_salt, 'flags':int(frame.flags)})
    original_tokens = runtime.RuntimeCall._record_tokens
    def tokens(self,event):
        # Record before the callback can complete an HTTP response; otherwise
        # the final chunk can race the harness reading this file. Invalid wire
        # events still fail the request through the original validation.
        log({'event':'tokens','request_id':event.request_id,'offset':event.sequence_offset,'tokens':list(event.tokens)})
        return original_tokens(self,event)
    original_start = runtime.RuntimeCall._record_start
    def start(self,event):
        accepted=original_start(self,event)
        if accepted: log({'event':'start',**dataclasses.asdict(event)})
        return accepted
    original_progress=runtime.RuntimeCall._record_progress
    def progress(self,event):
        issue=original_progress(self,event)
        if issue is None: log({'event':'progress',**dataclasses.asdict(event)})
        return issue
    original_done=runtime.RuntimeCall._check_done
    def done(self,event):
        result=original_done(self,event)
        log({'event':'done',**dataclasses.asdict(result)})
        return result
    runtime.RuntimeCall.__init__=init
    runtime.RuntimeCall._record_tokens=tokens
    runtime.RuntimeCall._record_start=start
    runtime.RuntimeCall._record_progress=progress
    runtime.RuntimeCall._check_done=done
    sys.argv.pop(1)
    server.main()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--capture-server': capture_server()
    else: raise SystemExit(main())
