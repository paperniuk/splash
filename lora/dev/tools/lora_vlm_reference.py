#!/usr/bin/env python3
"""Offline fixed-token mlx-vlm reference; one base and adapter per process.

Accepts the same --input/--output and greedy options as lora_mlx_reference.py.
--inspect-only reads local metadata without importing MLX or loading a model.
All inference uses full-prefix, no-cache calls and requires every adapter wrapper
 to execute on every call. No processor, tokenizer, download, or fusion is used.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import struct
import signal
import subprocess
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

PREFIXES = ('base_model.model.model.language_model.', 'base_model.model.model.')
EXPERT_KEY = re.compile(r'^layers\.(\d+)\.mlp\.experts\.lora_([AB])\.weight$')
KEY = re.compile(r'^layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))\.lora_([AB])\.weight$')


def header(path):
    with path.open('rb') as f:
        size_raw = f.read(8)
        if len(size_raw) != 8:
            raise ValueError(f'Invalid safetensors header: {path}')
        size = struct.unpack('<Q', size_raw)[0]
        if size > 100_000_000:
            raise ValueError(f'Unreasonable safetensors header: {path}')
        data = f.read(size)
        if len(data) != size:
            raise ValueError(f'Truncated safetensors header: {path}')
    return json.loads(data)


def validate(base, adapter):
    config_path = base / 'config.json'
    config = json.loads(config_path.read_text())
    index = base / 'model.safetensors.index.json'
    if index.is_file():
        weight_map = json.loads(index.read_text())['weight_map']
        shards = sorted({base / name for name in weight_map.values()})
    else:
        shards = sorted(base.glob('*.safetensors'))
    if not shards or any(not p.is_file() for p in shards):
        raise ValueError('Missing local model shards')
    report = {'base_path': str(base.resolve()), 'model_type': config.get('model_type'),
              'quantization': config.get('quantization'),
              'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
              'shards': [{'path': str(p.resolve()), 'size': p.stat().st_size} for p in shards]}
    pairs = {}
    if adapter is None:
        return report, pairs
    cfg = json.loads((adapter / 'adapter_config.json').read_text())
    for key in ('use_dora', 'use_rslora', 'use_qalora', 'fan_in_fan_out', 'lora_bias', 'layer_replication', 'modules_to_save', 'rank_pattern', 'alpha_pattern', 'use_bdlora', 'trainable_token_indices', 'alora_invocation_tokens', 'arrow_config', 'velora_config'):
        if cfg.get(key):
            raise ValueError(f'Unsupported PEFT config {key}: {cfg[key]}')
    rank = cfg.get('r')
    if (cfg.get('peft_type') != 'LORA' or cfg.get('bias') not in (None, 'none')
            or type(rank) is not int or rank <= 0 or not isinstance(cfg.get('lora_alpha'), (int, float))):
        raise ValueError('Unsupported PEFT type, bias, rank, or alpha')
    tensors = header(adapter / 'adapter_model.safetensors')
    for name, info in tensors.items():
        if name == '__metadata__':
            continue
        prefix = next((p for p in PREFIXES if name.startswith(p)), None)
        match = KEY.fullmatch(name[len(prefix):]) if prefix else None
        expert_match = EXPERT_KEY.fullmatch(name[len(prefix):]) if prefix else None
        if expert_match:
            layer, part = expert_match.groups()
            projection = 'mlp.experts'
        elif match:
            layer, projection, part = match.groups()
        else:
            raise ValueError(f'Unmapped adapter tensor: {name}')
        module = f'layers.{layer}.{projection}'
        if info['dtype'] not in ('F32', 'BF16') or part in pairs.setdefault(module, {}):
            raise ValueError(f'Unsupported or duplicate tensor: {name}')
        pairs[module][part] = (name, info['shape'])
    if not pairs:
        raise ValueError('Empty adapter')
    for module, parts in pairs.items():
        if set(parts) != {'A', 'B'}:
            raise ValueError(f'Unpaired adapter tensor: {module}')
        a, b = parts['A'][1], parts['B'][1]
        if module.endswith('.mlp.experts'):
            if rank != 1 or a != [512, 640] or b != [2560, 512]:
                raise ValueError(f'Unsupported packed expert factors: {module}: {a}, {b}')
        elif len(a) != 2 or len(b) != 2 or a[0] != rank or b[1] != rank:
            raise ValueError(f'Invalid factor dimensions: {module}: {a}, {b}')
    experts = {k for k in pairs if k.endswith('.mlp.experts')}
    targets = cfg.get('target_parameters') or []
    if experts:
        expected_targets = {f'model.language_model.layers.{i}.mlp.experts.down_proj' for i in range(48)}
        if set(targets) != expected_targets or experts != {f'layers.{i}.mlp.experts' for i in range(48)}:
            raise ValueError('Incomplete or unsupported packed expert targets')
    elif targets:
        raise ValueError('Unsupported target_parameters without matching packed experts')
    report['adapter'] = {'path': str(adapter.resolve()), 'config': cfg,
                         'tensor_count': sum(len(x) for x in pairs.values()),
                         'module_count': len(pairs), 'scale': cfg['lora_alpha'] / rank,
                         'weights_size': (adapter / 'adapter_model.safetensors').stat().st_size}
    return report, pairs


def run(args, report, pairs):
    import mlx.core as mx
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch, configure_qwen4_exp_runtime
    from mlx_vlm.utils import load_model
    from omlx.lora_adapters import apply_adapter, LoRALinear
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    # MLX memory limit is a guideline, not a hard RSS cap. Run under an
    # external process-memory watcher when a firm abort threshold is needed.
    mx.set_memory_limit(48 * 1024**3)
    mx.set_cache_limit(0)
    report['mlx_memory_guideline_bytes'] = 48 * 1024**3
    report['precision_profile'] = args.precision_profile
    report['qk_normalization'] = args.qk_normalization
    report['quantized_projection_input'] = args.quantized_projection_input
    report['quantized_projection_scope'] = args.quantized_projection_scope

    class FP32Linear(nn.Module):
        def __init__(self, base, a, b, scale):
            super().__init__()
            self.base, self.a, self.b = base, a, b
            self.scale = scale
        def __call__(self, x):
            counts[id(self)] += 1
            y = self.base(x)
            delta = ((x.astype(mx.float32) @ self.a.astype(mx.float32).T) @ self.b.astype(mx.float32).T) * self.scale
            return (y.astype(mx.float32) + delta).astype(y.dtype)

    router_counts = {}
    router_names = {}

    class FP32Routing(nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block
        def __call__(self, x):
            router_counts[id(self)] += 1
            b = self.block
            gates = mx.softmax(b.gate(x.astype(mx.float32)), axis=-1, precise=True)
            inds = mx.stop_gradient(mx.argpartition(gates, kth=-b.top_k, axis=-1)[..., -b.top_k:])
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if b.norm_topk_prob:
                scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            routed = mx.sum(b.switch_mlp(x, inds) * scores[..., None], axis=-2)
            shared = b.shared_expert(x) * b._shared_expert_scale(x.astype(mx.float32))
            return (routed + shared).astype(x.dtype)

    data = json.loads(args.input.read_text())
    if 'prompt_token_ids' in data:
        prompt, response, ids = data['prompt_token_ids'], data['response'], data['answer_token_ids']
        labels = response['option_ids']
        if (ids != response['answer_token_ids'] or len(labels) != len(ids)
                or len(set(labels)) != len(labels)
                or hashlib.sha256(data['rendered_prompt'].encode()).hexdigest() != response['prompt_sha256']):
            raise ValueError('Scoring artifact has inconsistent answer IDs or prompt hash')
        answers = {label: [token] for label, token in zip(labels, ids)}
        report['rendered_prompt_sha256'] = response['prompt_sha256']
    else:
        prompt, answers = data['prompt_tokens'], data['answers']
    config = json.loads((args.base / 'config.json').read_text())
    vocab = config.get('text_config', config)['vocab_size']
    def check(tokens):
        if not isinstance(tokens, list) or not tokens or any(type(x) is not int or x < 0 or x >= vocab for x in tokens):
            raise ValueError('Expected nonempty lists of valid integer token IDs')
    check(prompt)
    if not isinstance(answers, dict) or not answers:
        raise ValueError('answers must be a nonempty object')
    for answer in answers.values():
        check(answer)
    greedy_prompt = prompt
    if args.greedy_input:
        greedy_prompt = json.loads(args.greedy_input.read_text())['prompt_tokens']
        check(greedy_prompt)
    apply_mlx_vlm_qwen4_exp_compat_patch()
    mode = configure_qwen4_exp_runtime(args.base.resolve(), mode='resident', mtp_enabled=False)
    from mlx_vlm.models.qwen4_exp import language as qwen4_language
    source = Path(qwen4_language.__file__).resolve()
    expected_vendor = Path('/Applications/oMLX.app/Contents/Resources/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor').resolve()
    if not source.is_relative_to(expected_vendor) or mode != 'resident':
        raise ValueError(f'Unexpected Qwen4 runtime source or PLE mode: {source}, {mode}')
    report['qwen4_runtime_source'] = str(source)
    report['ple_runtime_mode'] = mode
    model = load_model(args.base.resolve(), lazy=True, strict=True)
    model.eval()
    dtype_calls = {'attention': 0, 'recurrent': 0}
    if args.require_attention_kv_dtype or args.require_recurrent_state_dtype:
        from mlx_vlm.models.qwen3_5 import language as q35_language
        if args.require_attention_kv_dtype:
            original_attention = q35_language.scaled_dot_product_attention
            def checked_attention(q, k, v, *pos, **kw):
                if k.dtype != mx.bfloat16 or v.dtype != mx.bfloat16:
                    raise ValueError(f'Attention KV dtype mismatch: {k.dtype}, {v.dtype}')
                dtype_calls['attention'] += 1
                return original_attention(q, k, v, *pos, **kw)
            q35_language.scaled_dot_product_attention = checked_attention
        if args.require_recurrent_state_dtype:
            original_gdn = q35_language.gated_delta_update
            def checked_gdn(*pos, **kw):
                if kw.get('cache') is not None or kw.get('state') is not None:
                    raise ValueError('dtype assertion supports only no-cache recurrence')
                result = original_gdn(*pos, **kw)
                if result[1].dtype != mx.float32:
                    raise ValueError(f'GDN returned state dtype mismatch: {result[1].dtype}')
                dtype_calls['recurrent'] += 1
                return result
            q35_language.gated_delta_update = checked_gdn
        expected_attention = sum(not layer.is_linear for layer in model.language_model.model.layers)
        expected_recurrent = sum(layer.is_linear for layer in model.language_model.model.layers)
        report['dtype_requirements'] = {'attention_kv': args.require_attention_kv_dtype,
                'recurrent_state': args.require_recurrent_state_dtype, 'cache': 'none; full prefixes recomputed',
                'attention_expected_per_forward': expected_attention,
                'recurrent_expected_per_forward': expected_recurrent}
    qk_counts = {}
    qk_names = {}
    if args.qk_normalization == 'fp32-final-bf16':
        layer_type = qwen4_language.Qwen4ExpGatedDeltaNet
        modules = {name: module for name, module in model.named_modules() if isinstance(module, layer_type)}
        expected_gdn = sum(hasattr(layer, 'linear_attn') for layer in model.language_model.model.layers)
        if not expected_gdn or len(modules) != expected_gdn:
            raise ValueError(f'GDN normalization coverage mismatch: {len(modules)} vs {expected_gdn}')
        qk_counts = {id(module): 0 for module in modules.values()}
        qk_names = {id(module): name for name, module in modules.items()}
        def fp32_qk(self, q, k):
            qk_counts[id(self)] += 1
            qdtype, kdtype = q.dtype, k.dtype
            qf, kf = q.astype(mx.float32), k.astype(mx.float32)
            qn = qf * mx.rsqrt(mx.sum(mx.square(qf), axis=-1, keepdims=True) + 1e-6)
            kn = kf * mx.rsqrt(mx.sum(mx.square(kf), axis=-1, keepdims=True) + 1e-6)
            return (qn * (q.shape[-1] ** -0.5)).astype(qdtype), kn.astype(kdtype)
        layer_type._normalize_qk = fp32_qk
        report['qk_normalization_provenance'] = 'F32 L2 q/k and q scaling, then cast to original dtype before recurrence; diagnostic against Transformers fallback arithmetic, not equivalent to its FP32 recurrence'
        report['qk_normalization_expected_layers'] = expected_gdn
    offload_counts = {}
    offload_names = {}
    if args.expert_offload:
        from omlx.patches.moe_offload_compat import moe_offload_compatibility
        from omlx.patches.moe_expert_offload import (apply_moe_expert_offload,
                materialize_offload_state, OffloadSwitchGLU, _iter_switch_glus)
        compatible, reason = moe_offload_compatibility(args.base.resolve())
        if not compatible:
            raise ValueError(f'Expert offload checkpoint incompatible: {reason}')
        expected_layers = config['text_config']['num_hidden_layers']
        if args.precision_profile != 'fp32-aligned':
            raise ValueError('Expert offload is enabled only for the explicit aligned profile')
        # The blanket oMLX UI guard covers bypassed expert projections. This
        # experimental path accepts ordinary decoder projections only (KEY)
        # and validates every offload and adapter call in each full forward.
        num_experts = config['text_config']['num_experts']
        top_k = config['text_config']['num_experts_per_tok']
        wrapped = apply_moe_expert_offload(model, args.base.resolve(), top_k / num_experts)
        if wrapped != expected_layers or list(_iter_switch_glus(model)):
            raise ValueError(f'Incomplete expert offload: {wrapped} of {expected_layers}')
        modules = {name: module for name, module in model.named_modules()
                   if isinstance(module, OffloadSwitchGLU)}
        if len(modules) != expected_layers:
            raise ValueError(f'Expert wrapper coverage mismatch: {len(modules)} of {expected_layers}')
        materialized = materialize_offload_state(model)
        if materialized != expected_layers:
            raise ValueError(f'Offload state coverage mismatch: {materialized} of {expected_layers}')
        offload_counts = {id(module): 0 for module in modules.values()}
        offload_names = {id(module): name for name, module in modules.items()}
        original_offload = OffloadSwitchGLU.__call__
        def counted_offload(self, *a, **kw):
            offload_counts[id(self)] += 1
            return original_offload(self, *a, **kw)
        OffloadSwitchGLU.__call__ = counted_offload
        report['expert_offload'] = {'layers': wrapped, 'resident_fraction': top_k / num_experts,
                                    'router_top_k': top_k, 'expert_count': num_experts,
                                    'experimental_with_lora': bool(pairs)}
    projection_counts = None
    if args.quantized_projection_input == 'fp32':
        from lora_quantized_reference import install_projection_input_fp32, select_shared_expert_linears
        from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
        caches = [module.cache for module in modules.values()] if args.expert_offload else []
        targets, moe_layers = (select_shared_expert_linears(model, nn.QuantizedLinear)
                               if args.quantized_projection_scope == 'moe' else (None, None))
        projection_counts = install_projection_input_fp32(mx, nn.QuantizedLinear,
                                                           (QuantizedSwitchLinear,), caches, targets)
        if targets is not None:
            report['quantized_projection_selection'] = {'moe_layers': moe_layers,
                'expected_shared_projections': 3 * moe_layers, 'selected_names': list(targets)}
        report['quantized_projection_provenance'] = (
            'original quantized weights; projection input widened to F32; base result rounded to input dtype before adapter merge')
    counts = {}
    names = {}
    expert_counts = {}
    expert_shapes = {}
    if pairs and args.precision_profile == 'standard':
        wrapped = apply_adapter(model, args.adapter.resolve())
        if wrapped != len(pairs):
            raise ValueError(f'Adapter coverage mismatch: {wrapped} wrappers for {len(pairs)} pairs')
        wrappers = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
        if len(wrappers) != len(pairs):
            raise ValueError(f'Runtime wrapper count mismatch: {len(wrappers)} vs {len(pairs)}')
        counts = {id(module): 0 for module in wrappers.values()}
        names = {id(module): name for name, module in wrappers.items()}
        original = LoRALinear.__call__
        def counted(self, *a, **kw):
            counts[id(self)] += 1
            return original(self, *a, **kw)
        LoRALinear.__call__ = counted
    elif pairs:
        raw = mx.load(str(args.adapter / 'adapter_model.safetensors'))
        expected = {entry[0] for parts in pairs.values() for entry in parts.values()}
        if set(raw) != expected:
            raise ValueError('Loaded tensors do not match validated adapter header')
        leaves = dict(model.named_modules())
        replacements = []
        for name, parts in pairs.items():
            if name.endswith('.mlp.experts'):
                continue
            path = 'language_model.model.' + name
            base = leaves.get(path)
            if not isinstance(base, (nn.Linear, nn.QuantizedLinear)):
                raise ValueError(f'Missing or unsupported projection: {path}')
            a, b = raw[parts['A'][0]], raw[parts['B'][0]]
            if a.dtype not in (mx.float32, mx.bfloat16) or b.dtype not in (mx.float32, mx.bfloat16):
                raise ValueError(f'Unsupported original factor dtype: {path}')
            # Check actual runtime base dimensions without touching base weights.
            if isinstance(base, nn.QuantizedLinear):
                shape = (base.weight.shape[-1] * 32 // base.bits, base.weight.shape[0])
            else:
                shape = (base.weight.shape[1], base.weight.shape[0])
            if shape != (a.shape[1], b.shape[0]):
                raise ValueError(f'Factor/base dimension mismatch: {path}, {shape}')
            wrapper = FP32Linear(base, a, b, report['adapter']['scale'])
            if not bool((mx.array_equal(wrapper.a, a) & mx.array_equal(wrapper.b, b)).item()):
                raise ValueError(f'Factor values changed: {path}')
            counts[id(wrapper)] = 0
            names[id(wrapper)] = path
            replacements.append((path, wrapper))
        model.update_modules(tree_unflatten(replacements), strict=True)
        ordinary_count = sum(not name.endswith('.mlp.experts') for name in pairs)
        if sum(isinstance(m, FP32Linear) for _, m in model.named_modules()) != ordinary_count:
            raise ValueError('F32 wrapper coverage mismatch')
        report['adapter']['factor_precision'] = 'original F32 or BF16 factors; widened to F32 for arithmetic, no scale folding'
        expert_pairs = {name: part for name, part in pairs.items() if name.endswith('.mlp.experts')}
        if expert_pairs:
            if not args.expert_offload or len(expert_pairs) != 48 or ordinary_count != 96:
                raise ValueError('Packed experts require complete 48 offloaded layers and 96 ordinary targets')
            from lora_offloaded_expert import down_delta
            for name, parts in expert_pairs.items():
                i = int(name.split('.')[1])
                switch = model.language_model.model.layers[i].mlp.switch_mlp
                if not isinstance(switch, OffloadSwitchGLU):
                    raise ValueError(f'Missing expert offload wrapper: {name}')
                a, b = raw[parts['A'][0]], raw[parts['B'][0]]
                if a.dtype != mx.bfloat16 or b.dtype != mx.bfloat16:
                    raise ValueError(f'Unexpected packed expert dtype: {name}')
                aa, bb = a[:, None, :], b.T[:, :, None]
                cache = switch.cache
                original_qmm = cache.qmm
                expert_counts[name] = 0
                def checked_qmm(proj, x, slots, sorted_indices=False, *, _original=original_qmm, _cache=cache, _a=aa, _b=bb, _name=name):
                    base = _original(proj, x, slots, sorted_indices)
                    if proj != 'down_proj':
                        return base
                    if x.ndim < 3 or tuple(x.shape[:-2]) != tuple(slots.shape) or x.shape[-1] != _a.shape[-1]:
                        raise ValueError(f'Expert QMM input/slot shape mismatch: {_name}, {x.shape}, {slots.shape}')
                    delta = down_delta(x, slots, _cache.slot_expert, _a, _b, report['adapter']['scale'])
                    if delta.shape != base.shape:
                        raise ValueError(f'Expert delta/output shape mismatch: {_name}, {delta.shape}, {base.shape}')
                    expert_counts[_name] += 1
                    if not expert_shapes:
                        import numpy as np
                        slot_values = np.asarray(slots).reshape(-1)
                        snapshot = np.array(_cache.slot_expert, copy=True)
                        expert_shapes.update({'layer': _name, 'x': list(x.shape), 'slots': list(slots.shape), 'output': list(base.shape), 'sample_slot_ids': slot_values[:8].tolist(), 'sample_expert_ids': snapshot[slot_values[:8]].tolist(), 'base_sorted': bool(sorted_indices)})
                    return (base.astype(mx.float32) + delta).astype(base.dtype)
                cache.qmm = checked_qmm
            report['adapter']['expert_factor_layers'] = len(expert_pairs)
            report['adapter']['ordinary_factor_layers'] = ordinary_count
    if args.precision_profile == 'fp32-aligned':
        layers = model.language_model.model.layers
        expected = config['text_config']['num_hidden_layers']
        if len(layers) != expected:
            raise ValueError('MoE decoder layer count mismatch')
        replacements = []
        for i, layer in enumerate(layers):
            block = layer.mlp
            if not all(hasattr(block, k) for k in ('gate', 'switch_mlp', 'shared_expert', '_shared_expert_scale', 'top_k')):
                raise ValueError(f'Layer {i} is not a compatible MoE block')
            path = f'language_model.model.layers.{i}.mlp'
            router = FP32Routing(block)
            router_counts[id(router)] = 0
            router_names[id(router)] = path
            replacements.append((path, router))
        model.update_modules(tree_unflatten(replacements), strict=True)
        report['moe_routing_layers'] = expected
        if pairs and sum(isinstance(m, FP32Linear) for _, m in model.named_modules()) != sum(not name.endswith('.mlp.experts') for name in pairs):
            raise ValueError('Adapter wrappers were lost during router replacement')
    model.eval()
    distributions = {}
    def distribution(tokens):
        key = tuple(tokens)
        if key in distributions:
            return distributions[key]
        before = counts.copy()
        router_before = router_counts.copy()
        offload_before = offload_counts.copy()
        qk_before = qk_counts.copy()
        dtype_before = dtype_calls.copy()
        expert_before = expert_counts.copy()
        logits = model.language_model(mx.array([tokens]), cache=None).logits[0, -1, :].astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits)
        mx.eval(logits, logprobs)
        missed = [names[k] for k in counts if counts[k] == before[k]]
        if missed:
            raise RuntimeError(f'Adapter wrappers bypassed on full-prefix forward: {missed}')
        missed_routers = [router_names[k] for k in router_counts if router_counts[k] == router_before[k]]
        if missed_routers:
            raise RuntimeError(f'Routers bypassed on full-prefix forward: {missed_routers}')
        missed_offload = [offload_names[k] for k in offload_counts if offload_counts[k] == offload_before[k]]
        if missed_offload:
            raise RuntimeError(f'Expert offload layers bypassed on full-prefix forward: {missed_offload}')
        missed_qk = [qk_names[k] for k in qk_counts if qk_counts[k] == qk_before[k]]
        if missed_qk:
            raise RuntimeError(f'QK normalization layers bypassed: {missed_qk}')
        if args.require_attention_kv_dtype and dtype_calls['attention'] - dtype_before['attention'] != expected_attention:
            raise RuntimeError('Attention dtype assertion did not cover every attention layer')
        if args.require_recurrent_state_dtype and dtype_calls['recurrent'] - dtype_before['recurrent'] != expected_recurrent:
            raise RuntimeError('Recurrent state dtype assertion did not cover every GDN layer')
        missed_experts = [k for k in expert_counts if expert_counts[k] == expert_before[k]]
        if missed_experts:
            raise RuntimeError(f'Packed expert down wrappers bypassed: {missed_experts}')
        distributions[key] = (logits, logprobs)
        return logits, logprobs
    if args.save_distributions:
        import numpy as np
        directory = args.save_distributions
        metadata = directory / 'metadata.json'
        if metadata.exists():
            raise ValueError(f'Refusing to overwrite existing distribution: {metadata}')
        logits, logprobs = distribution(prompt)
        raw_values = np.asarray(logits, dtype=np.float32)
        norm_values = np.asarray(logprobs, dtype=np.float32)
        if raw_values.shape != (vocab,) or not np.isfinite(raw_values).all() or not np.isfinite(norm_values).all():
            raise ValueError('Invalid full-vocabulary reference distribution')
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / 'logits.npy', raw_values, allow_pickle=False)
        np.save(directory / 'logprobs.npy', norm_values, allow_pickle=False)
        manifest = {'vocab_size': vocab, 'dtype': 'float32', 'precision_profile': args.precision_profile, 'qk_normalization': args.qk_normalization,
                    'quantized_projection_input': args.quantized_projection_input,
                    'quantized_projection_scope': args.quantized_projection_scope,
                    'prompt_tokens': prompt, 'prompt_sha256': hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest(),
                    'rendered_prompt_sha256': report.get('rendered_prompt_sha256'),
                    'answer_token_ids': answers, 'logits': 'logits.npy', 'logprobs': 'logprobs.npy'}
        metadata.write_text(json.dumps(manifest, indent=2) + '\n')
        report['distribution_dir'] = str(directory.resolve())
    scores = {}
    for label, tokens in answers.items():
        sequence, values, raw_logits = list(prompt), [], []
        for token in tokens:
            logits, logprobs = distribution(sequence)
            values.append(float(logprobs[token].item()))
            raw_logits.append(float(logits[token].item()))
            sequence.append(token)
        scores[label] = {'tokens': tokens, 'token_logits': raw_logits,
                         'token_logprobs': values, 'total_logprob': sum(values)}
    eos = config.get('eos_token_id', config.get('text_config', {}).get('eos_token_id', []))
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    greedy, sequence = [], list(greedy_prompt)
    for _ in range(args.greedy_tokens):
        logits, _ = distribution(sequence)
        token = int(mx.argmax(logits).item())
        greedy.append(token)
        sequence.append(token)
        if token in eos:
            break
    report['greedy_prompt_tokens'] = greedy_prompt
    report.update({'prompt_tokens': prompt, 'prompt_sha256': hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest(),
                   'answers': scores, 'greedy_tokens': greedy,
                   'mlx_version': importlib.metadata.version('mlx'),
                   'mlx_vlm_version': importlib.metadata.version('mlx-vlm')})
    if expert_counts:
        report['adapter']['expert_calls'] = expert_counts
        report['adapter']['expert_first_call'] = expert_shapes
    if args.require_attention_kv_dtype or args.require_recurrent_state_dtype:
        report['dtype_requirements']['observed_calls'] = dtype_calls
    if qk_counts:
        report['qk_normalization_calls'] = {qk_names[k]: v for k, v in qk_counts.items()}
    if offload_counts:
        report['expert_offload']['calls'] = {offload_names[k]: v for k, v in offload_counts.items()}
    if router_counts:
        report['router_calls'] = {router_names[k]: v for k, v in router_counts.items()}
    if counts:
        report['adapter']['wrapper_calls'] = {names[k]: v for k, v in counts.items()}
    if projection_counts is not None:
        if args.quantized_projection_scope == 'moe' and any(
                count == 0 for count in projection_counts['selected_linear_calls'].values()):
            raise RuntimeError('Selected shared expert projection did not execute')
        report['quantized_projection_hook_calls'] = projection_counts
    args.output.write_text(json.dumps(report, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--inspect-only', action='store_true')
    p.add_argument('--input', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--greedy-tokens', type=int, default=4)
    p.add_argument('--greedy-input', type=Path)
    p.add_argument('--precision-profile', choices=['standard', 'fp32-aligned'], default='standard')
    p.add_argument('--save-distributions', type=Path)
    p.add_argument('--require-attention-kv-dtype', choices=['bf16'])
    p.add_argument('--require-recurrent-state-dtype', choices=['fp32'])
    p.add_argument('--qk-normalization', choices=['vendor', 'fp32-final-bf16'], default='vendor')
    p.add_argument('--quantized-projection-scope', choices=['all', 'moe'], default='all',
                   help='Select all quantized projections or only MoE shared and routed projections')
    p.add_argument('--quantized-projection-input', choices=['vendor', 'fp32'], default='vendor',
                   help='Opt in to F32 quantized projection inputs with base results rounded back before LoRA')
    p.add_argument('--expert-offload', action='store_true', help='Experimental routed-expert offload with strict full execution checks')
    p.add_argument('--guarded', action='store_true', help='Run in child, terminate if sampled RSS reaches 46 GiB')
    args = p.parse_args()
    if args.quantized_projection_input == 'fp32' and args.adapter and args.precision_profile != 'fp32-aligned':
        p.error('--quantized-projection-input fp32 with an adapter requires --precision-profile fp32-aligned')
    if args.greedy_tokens < 0 or (not args.inspect_only and (args.input is None or args.output is None)):
        p.error('Inference requires --input and --output; --greedy-tokens must be nonnegative')
    if args.guarded:
        # Parent is independent of the MLX/GPU process and checks its RSS even
        # while the child is busy. RSS omits some GPU/system/file-cache memory;
        # polling can overshoot, so this is not a hard process-memory cap.
        import psutil
        cmd = [sys.executable, sys.argv[0], *[arg for arg in sys.argv[1:] if arg != '--guarded']]
        child = subprocess.Popen(cmd, start_new_session=True)
        process = psutil.Process(child.pid)
        peak = 0
        try:
            while child.poll() is None:
                try:
                    rss = process.memory_info().rss
                except psutil.NoSuchProcess:
                    break
                peak = max(peak, rss)
                if rss >= 46 * 1024**3:
                    print(f'RSS guard: aborting child at {rss} bytes', file=sys.stderr, flush=True)
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    sys.exit(137)
                time.sleep(0.25)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
        print(f'RSS guard: peak sampled child RSS {peak} bytes', file=sys.stderr, flush=True)
        sys.exit(child.wait())
    report, pairs = validate(args.base, args.adapter)
    if args.inspect_only:
        print(json.dumps(report, indent=2))
    else:
        run(args, report, pairs)


if __name__ == '__main__':
    main()
