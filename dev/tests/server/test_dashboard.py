import shutil
import subprocess
import unittest
from pathlib import Path

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase

NODE = shutil.which("node")
DASHBOARD = Path(__file__).resolve().parents[3] / "server" / "dashboard.html"

# Runs the page's script with a minimal DOM and controlled I/O.
HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(([, script]) => script);
assert.equal(scripts.length, 1);

class Element {
  constructor(tag = 'div') {
    this.tagName = tag.toUpperCase();
    this.handlers = {};
    this.style = {};
    this.dataset = {};
    this.value = '';
    this.hidden = false;
    this.children = [];
    this.textContent = '';
    this.innerHTML = '';
    this.offsetWidth = 300;
    const classes = new Set();
    this.classList = {
      add: name => classes.add(name),
      remove: name => classes.delete(name),
      contains: name => classes.has(name),
      toggle(name, force = !classes.has(name)) {
        if (force) classes.add(name); else classes.delete(name);
        return force;
      },
    };
  }
  addEventListener(name, callback) { this.handlers[name] = callback; }
  getContext() {
    return {
      clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
      fill() {}, fillText() {}, closePath() {},
      strokeStyle: '', lineWidth: 1, fillStyle: '', font: '',
    };
  }
  get firstElementChild() {
    if (!this.children.length) this.children.push(new Element());
    return this.children[0];
  }
}

function createDashboard(pathname, respond) {
  const elements = {};
  const element = id => (elements[id] ||= new Element());
  for (const [, id] of html.matchAll(/<\w+ id="([^"]+)"[^>]* hidden[ >]/g)) element(id).hidden = true;
  const navButtons = [...html.matchAll(/<button data-tab="([^"]+)"/g)].map(([, tab]) => {
    const button = new Element('button');
    button.dataset.tab = tab;
    return button;
  });
  const tabs = [...html.matchAll(/<div class="tab(?: on)?" id="([^"]+)"/g)]
    .map(([, id]) => element(id));
  const requests = [];
  const context = vm.createContext({
    document: {
      getElementById: element,
      querySelectorAll(selector) {
        if (selector === 'nav button') return navButtons;
        if (selector === '.tab') return tabs;
        return [];
      },
      documentElement: {dataset: {theme: 'dark'}},
    },
    location: {pathname},
    fetch(url, options = {}) {
      requests.push({url, options});
      return respond(url, options);
    },
    setInterval() { return 1; },
    clearInterval() {},
    console, Date, Number, Math, Object, Array, JSON, Promise, Error, String,
  });
  vm.runInContext(scripts[0], context);
  return {elements, element, requests, navButtons, tabs};
}

const flush = () => new Promise(resolve => setTimeout(resolve, 0));

function statusDoc(model = 'test-model') {
  return {
    instance: {id: 'inst', model, host: '127.0.0.1', port: 8090, started_at: Date.now() / 1000},
    maximum_context_tokens: 229376,
    memory_pressure: 'normal',
    thermal_state: 'nominal',
    ready: true,
    metrics: {
      decode_tokens_per_second: 100, prefill_tokens_per_second: 500,
      decode_output_tokens: 100, decode_wall_ms: 1000,
      prefill_input_tokens: 1000, prefill_wall_ms: 2000,
      drafted_tokens: 10, accepted_draft_tokens: 8, draft_acceptance_rate: 0.8,
      ttft_ms: {p50: 100, p95: 200, samples: 3},
      itl_ms: {p50: 10, p95: 20},
      ttft_parts_ms: {},
    },
    cache: {token_hit_rate: 0.5, kv_hit_tokens: 5, prompt_tokens: 10},
    memory_actual: {current_bytes: 1, allocated_bytes: 1, peak_bytes: 1},
    kv: {active_bytes: 1, pages_active: 1, pages_allocated: 1, pages_cache: 1},
    scheduler: {},
    requests: {completed: 1},
    memory_plan: {device: {recommended_max_working_set_bytes: 100, max_buffer_length_bytes: 100}},
    active_requests: [],
    identity: {cache: {dtype: 'f16'}, kv: {format: 'nvfp4'}},
  };
}

const okStatus = status => ({ok: true, status: 200, json: async () => status, text: async () => ''});
const okMetrics = text => ({ok: true, status: 200, json: async () => ({}), text: async () => text});
const unauthorized = {ok: false, status: 401, json: async () => ({error: {}}), text: async () => ''};
"""


@unittest.skipUnless(NODE, "Node.js is required to execute the dashboard UI tests")
class DashboardTest(unittest.TestCase):
    def run_dashboard(self, program):
        result = subprocess.run(
            [NODE, "-e", HARNESS + program, str(DASHBOARD)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_api_key_is_sent_only_as_a_header_and_not_persisted(self):
        self.run_dashboard(r"""
(async () => {
  let authorized = false;
  const dash = createDashboard('/dashboard', (url, options) => {
    if (authorized && options.headers.Authorization === 'Bearer test-server-key') {
      return Promise.resolve(url === 'status'
        ? okStatus(statusDoc())
        : okMetrics('splash_memory_account_bytes{account="weights",measure="current"} 1' + String.fromCharCode(10)));
    }
    return Promise.resolve(unauthorized);
  });
  await flush();
  assert.equal(dash.elements.credentials.hidden, false, '401 did not show the key field');
  assert.deepEqual(dash.requests.map(request => request.url), ['status', 'metrics']);
  for (const request of dash.requests) {
    assert.equal(request.options.headers.Authorization, undefined);
  }
  dash.elements['api-key'].value = 'test-server-key';
  authorized = true;
  dash.elements['api-key'].handlers.change();
  await flush();
  const secured = dash.requests.slice(-2);
  assert.deepEqual(secured.map(request => request.url), ['status', 'metrics']);
  for (const request of secured) {
    assert.equal(request.options.headers.Authorization, 'Bearer test-server-key');
  }
  assert.ok(!String(dash.requests[0].url).includes('test-server-key'));
  assert.ok(!String(dash.elements.err.textContent).includes('test-server-key'));
  const fresh = createDashboard('/dashboard', () => Promise.resolve(unauthorized));
  await flush();
  assert.equal(fresh.elements['api-key'].value, '');
  assert.equal(fresh.elements.credentials.hidden, false, 'a reload lost the public 401 prompt');
})().catch(error => { console.error(error); process.exitCode = 1; });
""")

    def test_requests_are_relative_for_direct_and_proxied_pages(self):
        self.run_dashboard(r"""
(async () => {
  for (const [pathname, expected] of [
    ['/dashboard', ['status', 'metrics']],
    ['/splash/dashboard', ['status', 'metrics']],
    ['/dashboard/', ['../status', '../metrics']],
    ['/splash/dashboard/', ['../status', '../metrics']],
  ]) {
    const dash = createDashboard(pathname, url => Promise.resolve(
      url.endsWith('status') ? okStatus(statusDoc()) : okMetrics('')));
    await flush();
    assert.deepEqual(dash.requests.map(request => request.url), expected, pathname);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
""")

    def test_server_values_are_escaped_before_rendering(self):
        self.run_dashboard(r"""
(async () => {
  const status = statusDoc('<img src=x onerror=alert(1)>');
  status.identity = {
    cache: {dtype: '<i>f16</i>'},
    kv: {format: '<svg onload=1>', quantization: '<em>q</em>',
         scale_type: 's', key_layout: 'k', value_layout: 'v'},
  };
  status.memory_plan.device = {
    recommended_max_working_set_bytes: 100, max_buffer_length_bytes: 100,
    device_name: '<img src=y>', apple_gpu_family: '9', gpu_core_count: 38,
    macos_version: '<b>26</b>', physical_memory_bytes: 34359738368,
  };
  status.active_requests = [{
    id: '<img src=req>', phase: '<b>decode</b>', prompt_tokens: 1,
    generated_tokens: 2, max_new_tokens: 3,
    kv_mode: '<script>alert(1)</script>', age_ms: 1000,
  }];
  status.draft_context = {malicious: '<b>draft</b>'};
  const metrics = [
    'splash_memory_account_bytes{account="<b>acct</b>",measure="current"} 1',
    'splash_memory_account_bytes{account="<b>acct</b>",measure="cap"} 2',
    'splash_memory_account_bytes{account="<b>acct</b>",measure="floor"} 1',
  ].join(String.fromCharCode(10)) + String.fromCharCode(10);
  const dash = createDashboard('/dashboard', url => Promise.resolve(
    url === 'status' ? okStatus(status) : okMetrics(metrics)));
  await flush();
  assert.ok(dash.elements.identityStats.innerHTML.includes('&lt;img src=x onerror=alert(1)&gt;'));
  assert.ok(dash.elements.identityStats.innerHTML.includes('&lt;svg onload=1&gt;'));
  assert.ok(dash.elements.reqBody.innerHTML.includes('&lt;img src=req&gt;'));
  assert.ok(dash.elements.reqBody.innerHTML.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
  assert.ok(dash.elements.accounts.innerHTML.includes('&lt;b&gt;acct&lt;/b&gt;'));
  assert.ok(dash.elements.draftStats.innerHTML.includes('&lt;b&gt;draft&lt;/b&gt;'));
  for (const [id, element] of Object.entries(dash.elements)) {
    const rendered = String(element.innerHTML);
    for (const tag of ['<img', '<svg', '<script', '<i>f16', '<em>q', '<b>26',
                       '<b>decode', '<b>acct', '<b>draft']) {
      assert.ok(!rendered.includes(tag), id + ' rendered ' + tag + ' raw');
    }
  }
  assert.equal(dash.elements.pModel.textContent, '<img src=x onerror=alert(1)>');
})().catch(error => { console.error(error); process.exitCode = 1; });
""")


class DashboardPageTest(HarnessTestCase):
    def test_dashboard_is_public_like_the_chat_page(self):
        harness = self.harness(FakeRuntime(), api_key="test-server-key")
        key = {"Authorization": "Bearer test-server-key"}
        for method, path in (
            ("GET", "/dashboard"),
            ("HEAD", "/dashboard"),
            ("GET", "/dashboard/"),
            ("HEAD", "/dashboard/"),
            ("GET", "/./dashboard"),
            ("GET", "/index.html/../dashboard"),
        ):
            with self.subTest(method=method, path=path):
                status, content_type, payload = harness.request(method, path)
                self.assertEqual(status, 200, payload)
                self.assertEqual(content_type, "text/html; charset=utf-8")
                if method == "GET":
                    self.assertIn(b"<title>Splash Metrics</title>", payload)
                    self.assertIn(
                        b'<label id="credentials" hidden>This server needs an API key',
                        payload,
                    )
                    self.assertIn(
                        b'<link rel="icon" href="favicon.ico" type="image/svg+xml">',
                        payload,
                    )
                    self.assertNotIn(b"test-server-key", payload)
                    self.assertNotIn(b"localStorage", payload)
                    self.assertNotIn(b"sessionStorage", payload)
                    self.assertNotIn(b"document.cookie", payload)
                    for stale in (b"Qwen4", b"llama.cpp", b"splash-up", b"qwen4-up"):
                        self.assertNotIn(stale, payload)
        self.assertEqual(harness.request("GET", "/dashboard/../status")[0], 401)
        self.assertEqual(
            harness.request("GET", "/dashboard/../status", headers=key)[0], 200
        )
        self.assertEqual(harness.request("GET", "/dashboard/../metrics")[0], 401)
        self.assertEqual(
            harness.request("GET", "/dashboard/../metrics", headers=key)[0], 200
        )
