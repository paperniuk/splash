"""Opt-in projection precision hooks for offline MLX reference processes.

No weights, package files, route indices, or cache mappings are modified.
Install only after model/offload construction and before adapter wrapping.
"""


def select_shared_expert_linears(model, linear_type):
    """Select each MoE layer's three original quantized shared projections."""
    named = dict(model.named_modules())
    selected = {}
    layers = model.language_model.model.layers
    moe_layers = 0
    for index, layer in enumerate(layers):
        mlp = getattr(layer, 'mlp', None)
        shared = getattr(mlp, 'shared_expert', None)
        if shared is None:
            continue
        moe_layers += 1
        for part in ('gate_proj', 'up_proj', 'down_proj'):
            name = f'language_model.model.layers.{index}.mlp.shared_expert.{part}'
            module = named.get(name)
            if not isinstance(module, linear_type) or module is not getattr(shared, part, None):
                raise ValueError(f'Missing quantized shared expert projection: {name}')
            selected[name] = module
    if not moe_layers or len(selected) != 3 * moe_layers:
        raise ValueError(f'Shared expert coverage mismatch: {len(selected)} for {moe_layers} MoE layers')
    return selected, moe_layers


def install_projection_input_fp32(mx, linear_type, switch_types=(), expert_caches=(), linear_targets=None):
    """Widen projection input, run the original operation, round to input dtype.

Returns a live call-count dictionary. Class hooks are process-local; cache
hooks wrap the original bound methods so offload slot lifetime is unchanged.
"""
    counts = {'quantized_linear': 0, 'quantized_switch': 0,
              'offload_gate_proj': 0, 'offload_up_proj': 0, 'offload_down_proj': 0,
              'offload_other': 0}
    selected_ids = None if linear_targets is None else {id(module): name for name, module in linear_targets.items()}
    if selected_ids is not None:
        if len(selected_ids) != len(linear_targets):
            raise ValueError('Shared expert projection aliases must be distinct')
        counts['selected_linear_calls'] = {name: 0 for name in linear_targets}
    patched = set()

    def patch_class(cls, bucket):
        if cls in patched:
            return
        patched.add(cls)
        original = cls.__call__
        def call(self, x, *args, **kwargs):
            if bucket == 'quantized_linear' and selected_ids is not None:
                name = selected_ids.get(id(self))
                if name is None:
                    return original(self, x, *args, **kwargs)
                counts['selected_linear_calls'][name] += 1
            counts[bucket] += 1
            original_dtype = x.dtype
            return original(self, x.astype(mx.float32), *args, **kwargs).astype(original_dtype)
        cls.__call__ = call

    patch_class(linear_type, 'quantized_linear')
    for cls in switch_types:
        patch_class(cls, 'quantized_switch')
    for cache in expert_caches:
        original = cache.qmm
        def call(name, x, *args, _original=original, **kwargs):
            bucket = 'offload_' + name if name in ('gate_proj', 'up_proj', 'down_proj') else 'offload_other'
            counts[bucket] += 1
            original_dtype = x.dtype
            return _original(name, x.astype(mx.float32), *args, **kwargs).astype(original_dtype)
        cache.qmm = call
    return counts
