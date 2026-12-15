#!/usr/bin/env python3
"""Offline MLX reference for Qwen3.8-27B and Qwen3.6-35B PEFT adapters.

Inspect without importing MLX: --base MODEL --adapter ADAPTER --inspect-only
Run one model per process: --base MODEL [--adapter ADAPTER] --input input.json
    --output output.json [--greedy-tokens 4]
Input: {"prompt_tokens": [integer, ...], "answers": {"A": [integer, ...],
"B": [integer, ...]}}. Answer IDs are continuations of the exact prompt.
No chat rendering, tokenization, network, sampling, or adapter fusion occurs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

PREFIX = 'base_model.model.model.language_model.'
PATTERN = re.compile(r'^layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(?:(?:shared_expert\.)?(?:gate_proj|up_proj|down_proj)|shared_expert_gate|experts\.\d+\.(?:gate_proj|up_proj|down_proj)))\.lora_([AB])\.weight$')
EXPERT = re.compile(r'^layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$')


def header(path):
    with path.open('rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f'Invalid safetensors header: {path}')
        size = struct.unpack('<Q', raw)[0]
        if size > 100_000_000:
            raise ValueError(f'Unreasonable safetensors header: {path}')
        data = f.read(size)
        if len(data) != size:
            raise ValueError(f'Truncated safetensors header: {path}')
    return json.loads(data)


def validate(base, adapter):
    config = json.loads((base / 'config.json').read_text())
    quant = config['quantization']
    if config.get('model_type') not in ('qwen3_5', 'qwen3_5_moe') or any(quant.get(k) != v for k, v in {'group_size': 64, 'bits': 4, 'mode': 'affine'}.items()):
        raise ValueError(f'Unexpected model type or quantization: {quant}')
    base_weights = {}
    shards = sorted(base.glob('*.safetensors'))
    if not shards:
        raise ValueError('No local model shards')
    for shard in shards:
        for name, info in header(shard).items():
            if name != '__metadata__':
                if name in base_weights:
                    raise ValueError(f'Duplicate base tensor {name}')
                base_weights[name] = info
    report = {'base_path': str(base.resolve()), 'quantization': quant,
              'model_type': config['model_type'], 'config_sha256': hashlib.sha256((base / 'config.json').read_bytes()).hexdigest(),
              'shards': [{'path': str(p.resolve()), 'size': p.stat().st_size} for p in shards]}
    if adapter is None:
        return report, {}
    cfg = json.loads((adapter / 'adapter_config.json').read_text())
    for key in ('use_dora', 'use_rslora', 'use_qalora', 'fan_in_fan_out', 'lora_bias', 'layer_replication', 'modules_to_save', 'target_parameters', 'rank_pattern', 'alpha_pattern', 'use_bdlora', 'trainable_token_indices', 'alora_invocation_tokens', 'arrow_config', 'velora_config'):
        if cfg.get(key):
            raise ValueError(f'Unsupported PEFT config {key}: {cfg[key]}')
    if cfg.get('peft_type') != 'LORA' or cfg.get('bias') != 'none' or not 0 <= cfg.get('lora_dropout', 0) < 1:
        raise ValueError('Unsupported PEFT type, bias, or dropout')
    rank = cfg['r']
    scale = cfg['lora_alpha'] / rank
    tensors = header(adapter / 'adapter_model.safetensors')
    pairs = {}
    for name, info in tensors.items():
        if name == '__metadata__':
            continue
        if not name.startswith(PREFIX) or not (m := PATTERN.fullmatch(name[len(PREFIX):])):
            raise ValueError(f'Unmapped adapter tensor: {name}')
        layer, projection, part = m.groups()
        module = f'layers.{layer}.{projection}'
        if info['dtype'] not in ('F32', 'BF16') or part in pairs.setdefault(module, {}):
            raise ValueError(f'Unsupported or duplicate tensor: {name}')
        pairs[module][part] = (name, info['shape'])
    if not pairs:
        raise ValueError('Empty adapter')
    expert_groups = {}
    for module, parts in pairs.items():
        if set(parts) != {'A', 'B'}:
            raise ValueError(f'Unpaired adapter tensor: {module}')
        a, b = parts['A'][1], parts['B'][1]
        expert = EXPERT.fullmatch(module)
        if expert:
            if config['model_type'] != 'qwen3_5_moe':
                raise ValueError(f'Expert in non-MoE model: {module}')
            layer, index, projection = expert.groups()
            mapped = f'layers.{layer}.mlp.switch_mlp.{projection}'
            expert_groups.setdefault(mapped, set()).add(int(index))
        else:
            mapped = module
        base_module = 'language_model.model.' + mapped
        base_name = base_module + '.weight'
        if base_name not in base_weights:
            raise ValueError(f'Missing base tensor {base_name}')
        shape = base_weights[base_name]['shape']
        bits = quant.get(base_module, quant).get('bits')
        expected = [b[0], a[1] * bits // 32] if len(a) == 2 and len(b) == 2 else []
        if expert:
            expected.insert(0, config['text_config']['num_experts'])
        if len(a) != 2 or len(b) != 2 or bits not in (4, 8) or a[0] != rank or b[1] != rank or (a[1] * bits) % 32 or shape != expected:
            raise ValueError(f'Shape mismatch {module}: A={a}, B={b}, base={shape}, bits={bits}')
    for module, indices in expert_groups.items():
        if indices != set(range(config['text_config']['num_experts'])):
            raise ValueError(f'Incomplete expert coverage {module}: {len(indices)}')
    report['adapter'] = {'path': str(adapter.resolve()), 'config': cfg, 'tensor_count': sum(len(x) for x in pairs.values()),
                         'module_count': len(pairs), 'expert_group_count': len(expert_groups), 'scale': scale,
                         'weights_size': (adapter / 'adapter_model.safetensors').stat().st_size}
    return report, pairs


def run(args, report, pairs):
    # Deliberately deferred so --inspect-only does not initialize a Metal device.
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    from mlx_lm import load
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear
    from mlx_lm.models.switch_layers import SwitchLinear, QuantizedSwitchLinear
    import importlib.metadata

    class FP32Linear(LoRALinear):
        def delta(self, x):
            return ((x.astype(mx.float32) @ self.lora_a.astype(mx.float32)) @ self.lora_b.astype(mx.float32)) * self.scale
        def __call__(self, x):
            y = self.linear(x)
            return (y.astype(mx.float32) + self.delta(x)).astype(y.dtype)

    class FP32Switch(LoRASwitchLinear):
        def delta(self, x, indices, sorted_indices=False):
            z = mx.gather_mm(x.astype(mx.float32), self.lora_a.astype(mx.float32).swapaxes(-1, -2), rhs_indices=indices, sorted_indices=sorted_indices)
            z = mx.gather_mm(z, self.lora_b.astype(mx.float32).swapaxes(-1, -2), rhs_indices=indices, sorted_indices=sorted_indices)
            return z * self.scale
        def __call__(self, x, indices, sorted_indices=False):
            y = self.linear(x, indices, sorted_indices=sorted_indices)
            return (y.astype(mx.float32) + self.delta(x, indices, sorted_indices)).astype(y.dtype)

    def diagnostic(layer, expert=False):
        # Use actual stored factors, BF16 inputs, and a float64 CPU oracle.
        import numpy as np
        a = layer.lora_a[0] if expert else layer.lora_a.T
        b = layer.lora_b[0] if expert else layer.lora_b.T
        av = np.asarray(a.astype(mx.float32)).astype(np.float64)
        bv = np.asarray(b.astype(mx.float32)).astype(np.float64)
        x = mx.array(np.sin(np.arange(av.shape[1], dtype=np.float32) * np.float32(.013)) * np.float32(.125)).astype(mx.bfloat16)
        xv = np.asarray(x.astype(mx.float32)).astype(np.float64)
        expected = ((xv @ av.T) @ bv.T) * layer.scale
        if expert:
            observed = layer.delta(x.reshape(1, 1, 1, -1), mx.array([[0]], dtype=mx.uint32))
        else:
            observed = layer.delta(x)
        actual = np.asarray(observed.astype(mx.float32)).reshape(-1).astype(np.float64)
        error = float(np.max(np.abs(actual - expected)))
        bound = 5e-5 * max(1.0, float(np.max(np.abs(expected))))
        if not np.isfinite(error) or error > bound:
            raise ValueError(f'FP32 projection vs float64 oracle failed: {error} > {bound}')
        return {'kind': 'expert' if expert else 'ordinary', 'max_abs_error': error,
                'bound': bound, 'input_dtype': 'BF16', 'factor_dtype': str(a.dtype),
                'oracle': 'NumPy float64 on losslessly widened BF16 values'}

    class FP32Routing(nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block
        def __call__(self, x):
            block = self.block
            if block.sharding_group is not None:
                raise ValueError('Sharded router not supported by this diagnostic')
            gates = mx.softmax(block.gate(x.astype(mx.float32)), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-block.top_k, axis=-1)[..., -block.top_k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if block.norm_topk_prob:
                scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            routed = mx.sum(block.switch_mlp(x, inds) * scores[..., None], axis=-2)
            shared = block.shared_expert(x) * mx.sigmoid(block.shared_expert_gate(x.astype(mx.float32)))
            return (routed + shared).astype(x.dtype)

    report['lora_compute'] = args.lora_compute
    report['moe_routing'] = args.moe_routing
    report['quantized_projection_input'] = args.quantized_projection_input
    report['quantized_projection_scope'] = args.quantized_projection_scope
    data = json.loads(args.input.read_text())
    if 'prompt_token_ids' in data:
        prompt = data['prompt_token_ids']
        response = data['response']
        ids = data['answer_token_ids']
        labels = response['option_ids']
        if (ids != response['answer_token_ids'] or len(labels) != len(ids)
                or len(set(labels)) != len(labels)
                or hashlib.sha256(data['rendered_prompt'].encode()).hexdigest() != response['prompt_sha256']):
            raise ValueError('Scoring artifact has inconsistent answer IDs or prompt hash')
        answers = {label: [token] for label, token in zip(labels, ids)}
        report['rendered_prompt_sha256'] = response['prompt_sha256']
    else:
        prompt, answers = data['prompt_tokens'], data['answers']
    vocab = json.loads((args.base / 'config.json').read_text())['text_config']['vocab_size']
    def check(tokens):
        if not isinstance(tokens, list) or not tokens or any(type(x) is not int or x < 0 or x >= vocab for x in tokens):
            raise ValueError('Expected nonempty lists of valid integer token IDs')
    check(prompt)
    if not isinstance(answers, dict) or not answers:
        raise ValueError('answers must be a nonempty object')
    for answer in answers.values():
        check(answer)
    model, _ = load(str(args.base.resolve()), lazy=False)
    model.eval()
    projection_counts = None
    if args.quantized_projection_input == 'fp32':
        from lora_quantized_reference import install_projection_input_fp32, select_shared_expert_linears
        targets, moe_layers = (select_shared_expert_linears(model, nn.QuantizedLinear)
                               if args.quantized_projection_scope == 'moe' else (None, None))
        projection_counts = install_projection_input_fp32(mx, nn.QuantizedLinear,
                                                           (QuantizedSwitchLinear,), linear_targets=targets)
        if targets is not None:
            report['quantized_projection_selection'] = {'moe_layers': moe_layers,
                'expected_shared_projections': 3 * moe_layers, 'selected_names': list(targets)}
        report['quantized_projection_provenance'] = (
            'original quantized weights; projection input widened to F32; base result rounded to input dtype before adapter merge')
    if pairs:
        leaves = dict(model.named_modules())
        raw = mx.load(str(args.adapter / 'adapter_model.safetensors'))
        expected = {item[0] for parts in pairs.values() for item in parts.values()}
        if set(raw) != expected:
            raise ValueError('Loaded tensors do not match validated adapter header')
        replacements = []
        groups = {}
        diagnostic_layers = {}
        for module, parts in pairs.items():
            expert = EXPERT.fullmatch(module)
            if expert:
                layer_id, index, projection = expert.groups()
                mapped = f'layers.{layer_id}.mlp.switch_mlp.{projection}'
                groups.setdefault(mapped, {})[int(index)] = parts
                continue
            name = 'language_model.model.' + module
            if name not in leaves or not isinstance(leaves[name], (nn.Linear, nn.QuantizedLinear)):
                raise ValueError(f'Missing or unsupported MLX module {name}')
            layer = LoRALinear.from_base(leaves[name], r=report['adapter']['config']['r'], dropout=0, scale=report['adapter']['scale'])
            a, b = raw[parts['A'][0]], raw[parts['B'][0]]
            if tuple(layer.lora_a.shape) != tuple(reversed(a.shape)) or tuple(layer.lora_b.shape) != tuple(reversed(b.shape)):
                raise ValueError(f'MLX dimensions mismatch for {name}')
            layer.lora_a, layer.lora_b = a.T, b.T
            if args.lora_compute == 'fp32-merge':
                original = layer
                layer = FP32Linear(a.shape[1], b.shape[0], a.shape[0], dropout=0, scale=report['adapter']['scale'])
                layer.linear, layer.lora_a, layer.lora_b = original.linear, original.lora_a, original.lora_b
                diagnostic_layers.setdefault('ordinary', layer)
            if not bool((mx.array_equal(layer.lora_a.T, a) & mx.array_equal(layer.lora_b.T, b)).item()):
                raise ValueError(f'Transposed factor mapping mismatch {name}')
            replacements.append((name, layer))
        for module, experts in groups.items():
            name = 'language_model.model.' + module
            if name not in leaves or not isinstance(leaves[name], (SwitchLinear, QuantizedSwitchLinear)):
                raise ValueError(f'Missing or unsupported MLX expert module {name}')
            layer = LoRASwitchLinear.from_base(leaves[name], r=report['adapter']['config']['r'], dropout=0, scale=report['adapter']['scale'])
            if set(experts) != set(range(layer.num_experts)):
                raise ValueError(f'Incomplete runtime expert coverage {name}')
            aa = [raw[experts[i]['A'][0]] for i in range(layer.num_experts)]
            bb = [raw[experts[i]['B'][0]] for i in range(layer.num_experts)]
            a, b = mx.stack(aa), mx.stack(bb)
            if a.shape != layer.lora_a.shape or b.shape != layer.lora_b.shape:
                raise ValueError(f'MLX expert dimensions mismatch for {name}')
            layer.lora_a, layer.lora_b = a, b
            if args.lora_compute == 'fp32-merge':
                original = layer
                layer = FP32Switch(a.shape[2], b.shape[1], a.shape[0], a.shape[1], dropout=0, scale=report['adapter']['scale'])
                layer.linear, layer.lora_a, layer.lora_b = original.linear, original.lora_a, original.lora_b
                diagnostic_layers.setdefault('expert', layer)
            # Verify every stacked slice against the source tensors, preserving BF16 bits.
            checks = [mx.array_equal(layer.lora_a[i], aa[i]) & mx.array_equal(layer.lora_b[i], bb[i]) for i in range(layer.num_experts)]
            if not bool(mx.all(mx.stack(checks)).item()):
                raise ValueError(f'Expert factor mapping mismatch {name}')
            replacements.append((name, layer))
        if args.lora_compute == 'fp32-merge':
            report['fp32_projection_checks'] = [diagnostic(layer, expert=(kind == 'expert')) for kind, layer in diagnostic_layers.items()]
        model.update_modules(tree_unflatten(replacements), strict=True)
        model.eval()
    if args.moe_routing == 'fp32':
        config = json.loads((args.base / 'config.json').read_text())
        if config['model_type'] != 'qwen3_5_moe':
            raise ValueError('FP32 routing profile only supports qwen3_5_moe')
        count_before = sum(isinstance(layer, (LoRALinear, LoRASwitchLinear)) for _, layer in model.named_modules())
        replacements = []
        for i, layer in enumerate(model.language_model.model.layers):
            block = layer.mlp
            if not all(hasattr(block, k) for k in ('gate', 'switch_mlp', 'shared_expert', 'shared_expert_gate', 'top_k')):
                raise ValueError(f'Layer {i} is not a compatible MoE block')
            replacements.append((f'language_model.model.layers.{i}.mlp', FP32Routing(block)))
        expected = config['text_config']['num_hidden_layers']
        if len(replacements) != expected:
            raise ValueError('MoE layer count mismatch')
        model.update_modules(tree_unflatten(replacements), strict=True)
        count_after = sum(isinstance(layer, (LoRALinear, LoRASwitchLinear)) for _, layer in model.named_modules())
        if count_before != count_after:
            raise ValueError('Adapter wrappers were lost while replacing MoE routing')
        report['moe_routing_layers'] = expected
        report['lora_modules_before_after_routing'] = [count_before, count_after]
        model.eval()
    distributions = {}
    def distribution(tokens):
        key = tuple(tokens)
        if key in distributions:
            return distributions[key]
        logits = model(mx.array([tokens]))[0, -1, :].astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits)
        mx.eval(logits, logprobs)
        distributions[key] = (logits, logprobs)
        return logits, logprobs
    if args.save_distributions:
        metadata_path = args.save_distributions / 'metadata.json'
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text())
            if previous.get('lora_compute') != args.lora_compute or previous.get('moe_routing', 'standard') != args.moe_routing or previous.get('quantized_projection_input', 'vendor') != args.quantized_projection_input or previous.get('quantized_projection_scope', 'all') != args.quantized_projection_scope:
                raise ValueError('Refusing to overwrite a distribution from a different arithmetic profile')
        import numpy as np
        logits, logprobs = distribution(prompt)
        raw = np.asarray(logits, dtype=np.float32)
        normalized = np.asarray(logprobs, dtype=np.float32)
        if raw.shape != (vocab,) or normalized.shape != (vocab,) or not np.isfinite(raw).all() or not np.isfinite(normalized).all():
            raise ValueError('Invalid full-vocabulary reference distribution')
        args.save_distributions.mkdir(parents=True, exist_ok=True)
        np.save(args.save_distributions / 'logits.npy', raw, allow_pickle=False)
        np.save(args.save_distributions / 'logprobs.npy', normalized, allow_pickle=False)
        manifest = {'vocab_size': vocab, 'dtype': 'float32', 'lora_compute': args.lora_compute,
                    'moe_routing': args.moe_routing, 'quantized_projection_input': args.quantized_projection_input,
                    'quantized_projection_scope': args.quantized_projection_scope, 'prompt_tokens': prompt,
                    'prompt_sha256': hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest(),
                    'rendered_prompt_sha256': report.get('rendered_prompt_sha256'),
                    'answer_token_ids': {k: v for k, v in answers.items()},
                    'logits': 'logits.npy', 'logprobs': 'logprobs.npy'}
        (args.save_distributions / 'metadata.json').write_text(json.dumps(manifest, indent=2) + '\n')
        report['distribution_dir'] = str(args.save_distributions.resolve())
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
    greedy_prompt = prompt
    if args.greedy_input:
        greedy_prompt = json.loads(args.greedy_input.read_text())['prompt_tokens']
        check(greedy_prompt)
    eos = json.loads((args.base / 'config.json').read_text()).get('eos_token_id', [])
    eos = {eos} if isinstance(eos, int) else set(eos)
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
                   'mlx_version': importlib.metadata.version('mlx'), 'mlx_lm_version': importlib.metadata.version('mlx-lm')})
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
    p.add_argument('--lora-compute', choices=['standard', 'fp32-merge'], default='standard')
    p.add_argument('--moe-routing', choices=['standard', 'fp32'], default='standard')
    p.add_argument('--quantized-projection-scope', choices=['all', 'moe'], default='all',
                   help='Select all quantized projections or only MoE shared and routed projections')
    p.add_argument('--quantized-projection-input', choices=['vendor', 'fp32'], default='vendor',
                   help='Opt in to F32 quantized projection inputs with base results rounded back before LoRA')
    p.add_argument('--save-distributions', type=Path, help='Directory for full-vocabulary .npy logits and logprobs, tagged with arithmetic mode')
    p.add_argument('--greedy-tokens', type=int, default=4)
    p.add_argument('--greedy-input', type=Path, help='JSON with prompt_tokens for greedy generation')
    args = p.parse_args()
    if args.quantized_projection_input == 'fp32' and args.adapter and args.lora_compute != 'fp32-merge':
        p.error('--quantized-projection-input fp32 with an adapter requires --lora-compute fp32-merge')
    if args.greedy_tokens < 0 or (not args.inspect_only and (args.input is None or args.output is None)):
        p.error('Inference requires --input and --output; --greedy-tokens must be nonnegative')
    report, pairs = validate(args.base, args.adapter)
    if args.inspect_only:
        print(json.dumps(report, indent=2))
    else:
        run(args, report, pairs)


if __name__ == '__main__':
    main()
