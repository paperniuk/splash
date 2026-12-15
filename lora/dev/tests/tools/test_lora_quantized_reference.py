"""CPU checks for process-local reference projection hooks."""
import unittest
import numpy as np
from dev.tools.lora_quantized_reference import install_projection_input_fp32, select_shared_expert_linears
from types import SimpleNamespace


class FakeMx:
    float32 = np.float32


class Linear:
    def __call__(self, x):
        if x.dtype != np.float32:
            raise AssertionError('linear activation was not widened')
        return x + np.float32(0.1)


class Switch:
    def __call__(self, x, indices, sorted_indices=False):
        if x.dtype != np.float32:
            raise AssertionError('switch activation was not widened')
        self.observed = (indices, sorted_indices)
        return x + np.float32(0.1)


class Cache:
    def __init__(self):
        self.slot_expert = [17, 2]
    def qmm(self, name, x, slots, sorted_indices=False):
        if x.dtype != np.float32:
            raise AssertionError('cache activation was not widened')
        self.observed = (name, slots, sorted_indices)
        return x + np.float32(0.1)


class ProjectionHookTests(unittest.TestCase):
    def test_hooks_preserve_arguments_output_dtype_and_slot_mapping(self):
        original_linear, original_switch = Linear.__call__, Switch.__call__
        cache = Cache()
        try:
            counts = install_projection_input_fp32(FakeMx, Linear, (Switch,), (cache,))
            x = np.array([1, 2], dtype=np.float16)
            slots = np.array([1, 0], dtype=np.uint32)
            linear = Linear()(x)
            switch = Switch()
            routed = switch(x, slots, sorted_indices=True)
            cached = cache.qmm('down_proj', x, slots, sorted_indices=True)
            for result in (linear, routed, cached):
                self.assertEqual(result.dtype, x.dtype)
                np.testing.assert_array_equal(result, (x.astype(np.float32) + np.float32(0.1)).astype(x.dtype))
            self.assertIs(switch.observed[0], slots)
            self.assertTrue(switch.observed[1])
            self.assertIs(cache.observed[1], slots)
            self.assertTrue(cache.observed[2])
            self.assertEqual(cache.slot_expert, [17, 2])
            self.assertEqual(counts['quantized_linear'], 1)
            self.assertEqual(counts['quantized_switch'], 1)
            self.assertEqual(counts['offload_down_proj'], 1)
        finally:
            Linear.__call__, Switch.__call__ = original_linear, original_switch

    def test_moe_scope_only_widens_selected_shared_linears(self):
        class Tracked:
            def __call__(self, x):
                self.input_dtype = x.dtype
                return x + 1
        original = Tracked.__call__
        try:
            shared = SimpleNamespace(gate_proj=Tracked(), up_proj=Tracked(), down_proj=Tracked())
            unselected = Tracked()
            layer = SimpleNamespace(mlp=SimpleNamespace(shared_expert=shared))
            names = {f'language_model.model.layers.0.mlp.shared_expert.{part}': getattr(shared, part)
                     for part in ('gate_proj', 'up_proj', 'down_proj')}
            model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer])),
                                    named_modules=lambda: names.items())
            targets, layers = select_shared_expert_linears(model, Tracked)
            counts = install_projection_input_fp32(FakeMx, Tracked, linear_targets=targets)
            x = np.array([1], dtype=np.float16)
            unselected(x)
            for value in targets.values():
                value(x)
            self.assertEqual(unselected.input_dtype, np.dtype(np.float16))
            self.assertTrue(all(value.input_dtype == np.dtype(np.float32) for value in targets.values()))
            self.assertEqual(layers, 1)
            self.assertEqual(counts['quantized_linear'], 3)
            self.assertTrue(all(count == 1 for count in counts['selected_linear_calls'].values()))
        finally:
            Tracked.__call__ = original


if __name__ == '__main__':
    unittest.main()
