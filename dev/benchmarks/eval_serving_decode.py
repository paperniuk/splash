#!/usr/bin/env python3
"""
Durable real-world serving performance & output-quality evaluation script for Splash.
Runs strictly separated decode and uncached prefill benchmarks plus a 3-task
deterministic output quality suite against a live OpenAI-compatible Splash server.
"""

import argparse
import datetime
import difflib
import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request

DECODE_PROMPT = (
    "Explain the architecture and memory hierarchy of a modern GPU running "
    "quantized Mixture-of-Experts language model inference. Cover SIMD group "
    "execution, threadgroup memory occupancy, weight coalescing, KV cache paging, "
    "and speculative decoding verification in clear technical detail."
)

PREFILL_BASE_PARAGRAPH = (
    "Modern transformer inference engines executing Mixture-of-Experts architectures "
    "on unified-memory Apple Silicon GPUs must balance memory bandwidth utilization, "
    "threadgroup occupancy, and kernel launch overhead across both prompt ingestion "
    "and autoregressive token generation. During prompt prefill, hundreds of tokens "
    "are processed concurrently, exposing large matrix-matrix multiplication tiles "
    "that saturate SIMD-group matrix multiply-accumulate units. In contrast, single-"
    "request autoregressive decoding operates on narrow one-to-eight row verification "
    "batches where weight reads dominate runtime and register-resident column-tile "
    "matrix-vector kernels are required to avoid row padding and threadgroup barrier "
    "stalls. Accurate separation of prefill latency from sustained decode throughput "
    "is therefore essential when evaluating low-level Metal kernel optimizations. "
)


def run_cmd(cmd, cwd=None):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=15)
        return r.stdout.strip()
    except Exception as e:
        return f"ERROR: {e}"


def get_power_info():
    raw = run_cmd(["pmset", "-g", "batt"])
    source = "Unknown"
    if "AC Power" in raw:
        source = "AC Power"
    elif "Battery Power" in raw:
        source = "Battery Power"
    m = re.search(r"(\d+)%", raw)
    pct = int(m.group(1)) if m else None
    return {"raw": raw, "power_source": source, "battery_pct": pct}


def get_engine_rss_mb():
    raw = run_cmd(["pgrep", "-f", "splash serve-native"])
    pids = [p.strip() for p in raw.splitlines() if p.strip().isdigit()]
    if not pids:
        return None
    total_kb = 0
    for pid in pids:
        out = run_cmd(["ps", "-o", "rss=", "-p", pid])
        if out.strip().isdigit():
            total_kb += int(out.strip())
    return round(total_kb / 1024.0, 2) if total_kb > 0 else None


def get_status(port):
    url = f"http://127.0.0.1:{port}/status"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"error": str(e)}


def extract_spec_cycles(status_obj):
    """Recursively search /status JSON for cumulative speculation cycle counters."""
    found = {}

    def walk(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, (int, float)) and any(
                    tok in k.lower()
                    for tok in ("cycle", "draft", "accept", "decode_ms")
                ):
                    found[key] = v
                elif isinstance(v, (dict, list)):
                    walk(v, key)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                walk(item, f"{prefix}[{i}]")

    walk(status_obj)
    return found


def stream_chat(port, prompt, max_tokens, temperature=0.0, seed=42, timeout=300):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t_start = time.perf_counter()
    t_first = None
    first_chunk_text = None
    chunks = []
    usage = None
    timings = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "usage" in evt and evt["usage"]:
                usage = evt["usage"]
            if "timings" in evt and evt["timings"]:
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                        first_chunk_text = content
                    chunks.append(content)

    t_end = time.perf_counter()
    full_text = "".join(chunks)
    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else total_ms
    decode_ms = ((t_end - t_first) * 1000.0) if t_first is not None else 0.0
    return {
        "text": full_text,
        "usage": usage or {},
        "timings": timings or {},
        "total_ms": total_ms,
        "ttft_ms": ttft_ms,
        "client_decode_ms": decode_ms,
        "first_chunk_text": first_chunk_text or "",
    }


def summarize(values):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return {
            "n": 0,
            "median": None,
            "min": None,
            "max": None,
            "stdev": None,
            "iqr": None,
        }
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    sd = statistics.stdev(s) if n >= 2 else 0.0
    if n >= 4:
        qs = statistics.quantiles(s, n=4, method="inclusive")
        iqr = qs[2] - qs[0]
    else:
        iqr = s[-1] - s[0]
    return {
        "n": n,
        "median": round(med, 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "stdev": round(sd, 3),
        "iqr": round(iqr, 3),
    }


def check_math_quality(text):
    m = re.search(r"ANSWER\s*:\s*(-?\d+)", text)
    if not m:
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        got = int(nums[-1]) if nums else None
    else:
        got = int(m.group(1))
    passed = got == 9425
    return {"passed": passed, "expected": 9425, "got": got}


def check_code_quality(text):
    m = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else text
    ns = {}
    try:
        exec(code, ns)
        fn = ns.get("merge_intervals")
        if not callable(fn):
            return {"passed": False, "error": "merge_intervals not defined"}
        cases = [
            ([], []),
            ([[1, 3]], [[1, 3]]),
            ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
            ([[1, 4], [4, 5]], [[1, 5]]),
            ([[5, 7], [1, 3], [2, 6]], [[1, 7]]),
            ([[1, 10], [2, 3], [4, 8]], [[1, 10]]),
        ]
        for inp, exp in cases:
            got = fn([list(x) for x in inp])
            if got != exp:
                return {
                    "passed": False,
                    "error": f"input={inp} expected={exp} got={got}",
                }
        return {"passed": True, "cases_passed": len(cases)}
    except Exception as e:
        return {"passed": False, "error": str(e)}


def check_explanation_quality(text):
    length = len(text.strip())
    low = text.lower()
    has_bandwidth = "bandwidth" in low
    has_unified = ("unified" in low) or ("shared" in low)
    has_kv = ("kv" in low) or ("key-value" in low) or ("key/value" in low)
    has_garbage = ("\ufffd" in text) or ("nan" in re.findall(r"\bnan\b", low))
    words = re.findall(r"\w+", low)
    rep_ratio = 0.0
    if len(words) >= 32:
        ngrams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
        unique = len(set(ngrams))
        rep_ratio = round(1.0 - (unique / max(1, len(ngrams))), 4)
    passed = (
        length >= 300
        and has_bandwidth
        and has_unified
        and has_kv
        and not has_garbage
        and rep_ratio < 0.25
    )
    return {
        "passed": passed,
        "length": length,
        "has_bandwidth": has_bandwidth,
        "has_unified": has_unified,
        "has_kv": has_kv,
        "has_garbage": has_garbage,
        "ngram8_rep_ratio": rep_ratio,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument("--decode-trials", type=int, default=5)
    ap.add_argument("--prefill-trials", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--repo",
        default=str(pathlib.Path(__file__).resolve().parents[2]),
        help="repository checkout whose build/splash and git revision are recorded",
    )
    ap.add_argument("--out-dir", default="/tmp/splash_eval_results")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    binary_path = pathlib.Path(args.repo) / "build" / "splash"
    binary_sha = None
    if binary_path.exists():
        h = hashlib.sha256()
        with open(binary_path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        binary_sha = h.hexdigest()

    env = {
        "label": args.label,
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "power": get_power_info(),
        "git_branch": run_cmd(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=args.repo
        ),
        "git_commit": run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=args.repo),
        "git_dirty": bool(run_cmd(["git", "status", "--porcelain"], cwd=args.repo)),
        "binary_sha256": binary_sha,
        "macos_version": run_cmd(["sw_vers", "-productVersion"]),
    }

    print(f"=== Splash Real-World Eval: {args.label} ===")
    print(f"Git: {env['git_branch']} @ {env['git_commit']} (dirty={env['git_dirty']})")
    print(f"Power: {env['power']['power_source']} ({env['power']['battery_pct']}%)")

    # 1. Warmup
    print("Running warmup request...")
    _ = stream_chat(
        args.port, "Reply with the word READY.", max_tokens=16, temperature=0.0, seed=42
    )

    # 2. Decode benchmark (strictly separated from prefill)
    decode_trials = []
    print(
        f"Running {args.decode_trials} decode trials ({args.max_tokens} tokens each)..."
    )
    for i in range(args.decode_trials):
        st_before = extract_spec_cycles(get_status(args.port))
        res = stream_chat(
            args.port,
            DECODE_PROMPT,
            max_tokens=args.max_tokens,
            temperature=0.0,
            seed=42,
        )
        st_after = extract_spec_cycles(get_status(args.port))
        rss_mb = get_engine_rss_mb()

        t = res["timings"]
        u = res["usage"]
        pred_n = t.get("predicted_n") or u.get("completion_tokens") or 0
        pred_ms = t.get("predicted_ms") or res["client_decode_ms"]
        pred_tps = t.get("predicted_per_second")
        client_decode_tps = (
            ((pred_n - 1) * 1000.0 / res["client_decode_ms"])
            if res["client_decode_ms"] > 0 and pred_n > 1
            else None
        )
        draft_n = t.get("draft_n")
        draft_acc = t.get("draft_n_accepted")
        acc_pct = (
            (100.0 * draft_acc / draft_n)
            if (draft_n and draft_acc is not None)
            else None
        )

        # Derive cycles from /status delta if present, else from draft_n / 7 or accepted tokens
        # In DFlash2, each verify cycle produces (1 + accepted_in_cycle) tokens, so
        # total_generated_tokens ~= cycles + draft_n_accepted => cycles ~= pred_n - draft_n_accepted
        delta_cycles = None
        for k, v_after in st_after.items():
            if k.endswith("draft_cycles") or k.endswith(".cycles"):
                v_before = st_before.get(k)
                if isinstance(v_before, (int, float)) and v_after > v_before:
                    delta_cycles = int(v_after - v_before)
                    break
        est_cycles = delta_cycles
        if est_cycles is None and draft_acc is not None and pred_n > draft_acc:
            # Exact identity for speculative decoding: every cycle emits 1 target token + accepted draft tokens
            # Subtract 1 for the initial prefill-emitted token
            est_cycles = max(1, (pred_n - 1) - draft_acc)
        ms_per_cycle = (pred_ms / est_cycles) if (est_cycles and pred_ms) else None

        out_sha = hashlib.sha256(res["text"].encode("utf-8")).hexdigest()[:16]
        row = {
            "trial": i + 1,
            "pred_tps": round(pred_tps, 3) if pred_tps else None,
            "client_decode_tps": round(client_decode_tps, 3)
            if client_decode_tps
            else None,
            "ms_per_cycle": round(ms_per_cycle, 3) if ms_per_cycle else None,
            "cycles": est_cycles,
            "acceptance_pct": round(acc_pct, 2) if acc_pct is not None else None,
            "draft_n": draft_n,
            "draft_n_accepted": draft_acc,
            "pred_n": pred_n,
            "predicted_ms": round(pred_ms, 2) if pred_ms else None,
            "total_ms": round(res["total_ms"], 2),
            "ttft_ms": round(res["ttft_ms"], 2),
            "cache_n": t.get("cache_n", 0),
            "engine_rss_mb": rss_mb,
            "output_sha256": out_sha,
        }
        decode_trials.append(row)
        print(
            f"  Decode {i + 1}: pred_tps={row['pred_tps']} tok/s | "
            f"ms/cycle={row['ms_per_cycle']} | acc={row['acceptance_pct']}% | "
            f"n={row['pred_n']} | rss={rss_mb} MB | sha={out_sha}"
        )

    # 3. Uncached prefill benchmark (strictly separated from decode)
    prefill_trials = []
    print(
        f"Running {args.prefill_trials} uncached prefill trials (~635 tokens each)..."
    )
    for i in range(args.prefill_trials):
        nonce = f"[UNCACHED-PREFILL-RUN-{args.label}-{i}-{int(time.time() * 1000)}] "
        prompt = (
            nonce
            + (PREFILL_BASE_PARAGRAPH * 6)
            + "Summarize the main tradeoff in one word."
        )
        res = stream_chat(args.port, prompt, max_tokens=1, temperature=0.0, seed=42)
        t = res["timings"]
        u = res["usage"]
        row = {
            "trial": i + 1,
            "prompt_n": t.get("prompt_n") or u.get("prompt_tokens"),
            "cache_n": t.get("cache_n", 0),
            "prompt_ms": round(t.get("prompt_ms", res["ttft_ms"]), 2),
            "prompt_tps": round(t.get("prompt_per_second", 0.0), 3),
            "ttft_ms": round(res["ttft_ms"], 2),
        }
        prefill_trials.append(row)
        print(
            f"  Prefill {i + 1}: prompt_n={row['prompt_n']} (cache={row['cache_n']}) | "
            f"prompt_tps={row['prompt_tps']} tok/s | ttft={row['ttft_ms']} ms"
        )

    # 4. Real-world output quality suite
    print("Running 3-task output quality evaluation suite...")
    q_math_prompt = (
        "Compute the exact value of (347 * 28) + (1920 / 15) - 419. "
        "Show brief steps and put the final integer on the last line as ANSWER: <integer>."
    )
    q_code_prompt = (
        "Write a self-contained Python function merge_intervals(intervals: list[list[int]]) -> list[list[int]] "
        "that merges all overlapping or adjacent integer intervals (e.g. [1,3] and [3,5] merge to [1,5]) "
        "and returns them sorted by start time. Return only a single ```python code block with no extra text."
    )
    q_expl_prompt = (
        "Explain in 3 concise paragraphs how Apple Silicon unified memory architecture differs from "
        "discrete GPU memory for LLM inference, specifically mentioning memory bandwidth, zero-copy "
        "transfers, and KV cache capacity."
    )

    r_math = stream_chat(
        args.port, q_math_prompt, max_tokens=256, temperature=0.0, seed=42
    )
    r_code = stream_chat(
        args.port, q_code_prompt, max_tokens=384, temperature=0.0, seed=42
    )
    r_expl = stream_chat(
        args.port, q_expl_prompt, max_tokens=700, temperature=0.0, seed=42
    )

    quality = {
        "math": {**check_math_quality(r_math["text"]), "text": r_math["text"]},
        "code": {**check_code_quality(r_code["text"]), "text": r_code["text"]},
        "explanation": {
            **check_explanation_quality(r_expl["text"]),
            "text": r_expl["text"],
        },
    }
    quality_pass = all(v["passed"] for v in quality.values())
    quality["overall_pass"] = quality_pass

    decode_summary = {
        "pred_tps": summarize([r["pred_tps"] for r in decode_trials]),
        "client_decode_tps": summarize([r["client_decode_tps"] for r in decode_trials]),
        "ms_per_cycle": summarize([r["ms_per_cycle"] for r in decode_trials]),
        "acceptance_pct": summarize([r["acceptance_pct"] for r in decode_trials]),
        "engine_rss_mb": summarize([r["engine_rss_mb"] for r in decode_trials]),
    }
    prefill_summary = {
        "prompt_tps": summarize([r["prompt_tps"] for r in prefill_trials]),
        "ttft_ms": summarize([r["ttft_ms"] for r in prefill_trials]),
    }

    comparison = None
    if args.baseline_json and os.path.exists(args.baseline_json):
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            base = json.load(f)
        b_dec = base["decode_summary"]["pred_tps"]["median"]
        b_cyc = base["decode_summary"]["ms_per_cycle"]["median"]
        b_pre = base["prefill_summary"]["prompt_tps"]["median"]
        c_dec = decode_summary["pred_tps"]["median"]
        c_cyc = decode_summary["ms_per_cycle"]["median"]
        c_pre = prefill_summary["prompt_tps"]["median"]

        parity = {}
        for k in ("math", "code", "explanation"):
            b_txt = base.get("quality", {}).get(k, {}).get("text", "")
            c_txt = quality[k]["text"]
            sim = difflib.SequenceMatcher(None, b_txt, c_txt).ratio()
            parity[k] = {"exact_match": (b_txt == c_txt), "similarity": round(sim, 4)}

        comparison = {
            "baseline_label": base["env"]["label"],
            "baseline_power": base["env"]["power"]["power_source"],
            "decode_tps_delta_pct": round((c_dec - b_dec) * 100.0 / b_dec, 2)
            if (b_dec and c_dec)
            else None,
            "ms_per_cycle_delta_pct": round((c_cyc - b_cyc) * 100.0 / b_cyc, 2)
            if (b_cyc and c_cyc)
            else None,
            "prefill_tps_delta_pct": round((c_pre - b_pre) * 100.0 / b_pre, 2)
            if (b_pre and c_pre)
            else None,
            "output_parity": parity,
        }

    result = {
        "env": env,
        "decode_trials": decode_trials,
        "decode_summary": decode_summary,
        "prefill_trials": prefill_trials,
        "prefill_summary": prefill_summary,
        "quality": quality,
        "comparison": comparison,
    }

    out_path = out_dir / f"{args.label}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n=== SUMMARY ===")
    print(
        f"Decode median:  {decode_summary['pred_tps']['median']} tok/s "
        f"(min={decode_summary['pred_tps']['min']}, max={decode_summary['pred_tps']['max']}, "
        f"sd={decode_summary['pred_tps']['stdev']}, iqr={decode_summary['pred_tps']['iqr']})"
    )
    print(
        f"ms/cycle med:   {decode_summary['ms_per_cycle']['median']} ms "
        f"(acc med={decode_summary['acceptance_pct']['median']}%)"
    )
    print(
        f"Prefill median: {prefill_summary['prompt_tps']['median']} tok/s "
        f"(TTFT med={prefill_summary['ttft_ms']['median']} ms)"
    )
    print(f"Engine RSS med: {decode_summary['engine_rss_mb']['median']} MB")
    print(
        f"Quality checks: math={quality['math']['passed']} code={quality['code']['passed']} "
        f"expl={quality['explanation']['passed']}"
    )
    print(f"QUALITY: {'PASS' if quality_pass else 'FAIL'}")
    if comparison:
        print(
            f"vs {comparison['baseline_label']} ({comparison['baseline_power']}): "
            f"decode={comparison['decode_tps_delta_pct']:+.2f}% | "
            f"ms/cycle={comparison['ms_per_cycle_delta_pct']:+.2f}% | "
            f"prefill={comparison['prefill_tps_delta_pct']:+.2f}%"
        )
        for k, p in comparison["output_parity"].items():
            print(f"  parity[{k}]: exact={p['exact_match']} sim={p['similarity']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
