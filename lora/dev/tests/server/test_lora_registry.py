"""Functional checks for local adapter aliases and path confinement."""

import json
import os
import socket
import stat
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from server import frontend, lora_registry
from server import server as server_api
from server.chat_format import QWEN
from server.errors import APIError
from server.lora_registry import AdapterRegistry
from server.server import FrontendHandler
from server.frontend import AdapterTextContext
from server.tokenization import PromptTokenizer
from dev.tests import native_peer

from dev.tests.server_fixtures import (
    CharTokenizer,
    FakeTokenizer,
    FakeRuntime,
    Harness,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    judgment_body,
    responses_body,
    byte_alphabet,
    byte_backend,
    engine_ready,
)


class AdapterRegistryTests(unittest.TestCase):
    def test_root_must_be_an_existing_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                AdapterRegistry(root / "missing", "base")
            regular_file = root / "file"
            regular_file.write_text("not a directory")
            with self.assertRaisesRegex(NotADirectoryError, "--lora-root"):
                AdapterRegistry(regular_file, "base")

    def test_fifo_config_is_rejected_without_blocking_administration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            fifo = folder / "adapter_config.json"
            os.mkfifo(fifo)
            registry = AdapterRegistry(root, "base")
            errors = []

            def register():
                try:
                    registry.register("custom", "adapter")
                except Exception as error:
                    errors.append(error)

            worker = threading.Thread(target=register, daemon=True)
            worker.start()
            worker.join(timeout=1)
            blocked = worker.is_alive()
            if blocked:
                # Unblock a regression's FIFO open/read before failing the test.
                fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
                os.close(fd)
                worker.join(timeout=1)
            self.assertFalse(blocked, "registration blocked on a FIFO configuration")
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], APIError)
            self.assertIn("regular file", str(errors[0]))
            with registry.admin_lock:
                pass

    def test_oversized_config_rejected_before_parse_or_prepare(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            with (folder / "adapter_config.json").open("wb") as config:
                config.truncate((1 << 20) + 1)
            registry = AdapterRegistry(root, "base")
            with patch.object(lora_registry.json, "loads") as parse:
                prepared = []
                with self.assertRaisesRegex(APIError, "too large"):
                    registry.register("custom", "adapter", prepare=prepared.append)
                parse.assert_not_called()
                self.assertEqual(prepared, [])

    def test_config_growth_after_size_check_is_rejected_before_parse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_bytes(b" " * 17)
            registry = AdapterRegistry(root, "base")
            with (patch.object(lora_registry, "_MAX_ADAPTER_CONFIG_BYTES", 16),
                  patch.object(lora_registry.os, "fstat", return_value=SimpleNamespace(st_size=16, st_mode=stat.S_IFREG)),
                  patch.object(lora_registry.json, "loads") as parse):
                prepared = []
                with self.assertRaisesRegex(APIError, "too large"):
                    registry.register("custom", "adapter", prepare=prepared.append)
                parse.assert_not_called()
                self.assertEqual(prepared, [])

    def test_oversized_tokenizer_rejected_before_hash_or_native(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (root / "tokenizer.json").open("wb") as asset:
                asset.truncate((128 << 20) + 1)
            backend = SimpleNamespace(prepare_adapter=lambda _: self.fail("native called"))
            with patch.object(frontend.hashlib, "sha256") as digest:
                with self.assertRaisesRegex(APIError, "too large"):
                    frontend.Frontend.prepare_adapter(SimpleNamespace(backend=backend), str(root))
                digest.assert_not_called()

    def test_tokenizer_growth_after_size_check_is_rejected_before_native(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tokenizer.json").write_bytes(b"x" * 17)
            backend = SimpleNamespace(prepare_adapter=lambda _: self.fail("native called"))
            with (patch.object(frontend, "_MAX_TOKENIZER_ASSET_BYTES", 16),
                  patch.object(frontend.os, "fstat", return_value=SimpleNamespace(st_size=16))):
                with self.assertRaisesRegex(APIError, "too large"):
                    frontend.Frontend.prepare_adapter(SimpleNamespace(backend=backend), str(root))

    def test_mlx_fine_tune_types_reach_native_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            prepared = []

            def prepare(path):
                prepared.append(path)
                return {"prepared_version_id": "v1"}

            for fine_tune_type in ("lora", "dora"):
                with self.subTest(fine_tune_type=fine_tune_type):
                    (folder / "adapter_config.json").write_text(
                        json.dumps({"fine_tune_type": fine_tune_type})
                    )
                    result = registry.register("custom", "adapter", prepare=prepare)
                    self.assertEqual(result["status"], "loaded")
                    self.assertEqual(prepared[-1], str(folder.resolve()))
                    self.assertEqual(registry.select_pinned({"model": "custom"}),
                                     str(folder.resolve()) + "\x1fv1")
            self.assertEqual(len(prepared), 2)

            for fine_tune_type in ("full", "DORA", None, [], {}):
                with self.subTest(fine_tune_type=fine_tune_type):
                    (folder / "adapter_config.json").write_text(
                        json.dumps({"fine_tune_type": fine_tune_type})
                    )
                    with self.assertRaisesRegex(APIError, "PEFT or MLX-LM LoRA"):
                        registry.register("custom", "adapter", prepare=prepare)
                    self.assertEqual(len(prepared), 2)
                    self.assertEqual(registry.select_pinned({"model": "custom"}),
                                     str(folder.resolve()) + "\x1fv1")

    def test_register_select_replace_and_unload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(
                    json.dumps({"peft_type": "LORA"})
                )
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base", ("served-base",))
            self.assertEqual(registry.select({"model": "served-base"}), "")
            for reserved in ("base", "served-base"):
                with self.subTest(reserved=reserved), self.assertRaisesRegex(APIError, "reserved"):
                    registry.register(reserved, "first")
            self.assertEqual(registry.register("custom", "first")["status"], "registered")
            self.assertEqual(registry.select({"model": "custom"}), str((root / "first").resolve()))
            released = []
            registry.register("custom", "second", released.append)
            self.assertEqual(released, [str((root / "first").resolve())])
            self.assertEqual(
                registry.select({"model": "base", "lora_adapter": "custom"}),
                str((root / "second").resolve()),
            )
            listed = registry.list({"versions": [{
                "path": str((root / "second").resolve()),
                "version_id": "v2", "resident_bytes": 4096,
                "selected": True, "in_use": False,
            }]})
            self.assertEqual(listed[0]["status"], "loaded")
            self.assertEqual(listed[0]["version_id"], "v2")
            self.assertEqual(listed[0]["resident_bytes"], 4096)
            registry.unload("custom")
            with self.assertRaises(APIError):
                registry.select({"model": "base", "lora_adapter": "custom"})
            with self.assertRaises(APIError) as removed:
                registry.select({"model": "custom"})
            self.assertEqual(removed.exception.code, "model_not_found")
            registry.register("other", "first")
            with self.assertRaises(APIError) as removed_with_explicit_adapter:
                registry.select({"model": "custom", "lora_adapter": "other"})
            self.assertEqual(removed_with_explicit_adapter.exception.code, "model_not_found")

    def test_request_lease_defers_unload_and_keeps_model_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("custom", "adapter", prepare=lambda _: {"prepared_version_id": "v1"})
            released = []
            retired = threading.Event()
            def release(selection):
                released.append(selection)
                retired.set()
            with registry.lease({"model": "custom"}) as selection:
                registry.unload("custom", release)
                self.assertEqual(released, [])
                self.assertEqual(selection, str(folder.resolve()) + "\x1fv1")
            self.assertTrue(retired.wait(5))
            self.assertEqual(released, [selection])

    def test_lease_exit_does_not_wait_for_slow_admin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("custom", "adapter")
            retired = threading.Event()
            lease = registry.lease({"model": "custom"})
            lease.__enter__()
            registry.unload("custom", lambda _: retired.set())
            finished = threading.Event()
            with registry.admin_lock:
                worker = threading.Thread(target=lambda: (lease.__exit__(None, None, None), finished.set()))
                worker.start()
                self.assertTrue(finished.wait(5))
                self.assertFalse(retired.is_set())
            worker.join(5)
            self.assertTrue(retired.wait(5))

    def test_retirement_worker_start_failure_preserves_request_and_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("custom", "adapter")
            released = []
            with self.assertLogs(level="ERROR"):
                with patch("server.lora_registry.threading.Thread.start", side_effect=RuntimeError("no thread")):
                    with self.assertRaisesRegex(ValueError, "request failure"):
                        with registry.lease({"model": "custom"}):
                            registry.unload("custom", released.append)
                            raise ValueError("request failure")
            self.assertFalse(registry._cleanup_worker)
            self.assertIn(str(folder.resolve()), registry._pending)
            self.assertEqual(released, [])
            registry.register("new", "adapter")
            self.assertEqual(released, [str(folder.resolve())])
            self.assertEqual(registry._pending, {})

    def test_path_must_remain_under_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "root"
            root.mkdir()
            outside = parent / "outside"
            outside.mkdir()
            (root / "escape").symlink_to(outside, target_is_directory=True)
            registry = AdapterRegistry(root, "base")
            for path in ("../outside", "escape", str(root), "bad\x00path", "https://example.com/adapter"):
                with self.subTest(path=path), self.assertRaises(APIError):
                    registry.register("custom", path)

    def test_native_release_runs_only_for_last_alias_and_failure_keeps_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("first", "adapter")
            registry.register("second", "adapter")
            released = []
            registry.unload("first", released.append)
            self.assertEqual(released, [])
            self.assertEqual(registry.list()[0]["name"], "second")
            def fail(_path):
                raise RuntimeError("native busy")
            with self.assertRaisesRegex(RuntimeError, "native busy"):
                registry.unload("second", fail)
            self.assertEqual(registry.list(), [])
            self.assertIn(str(folder.resolve()), registry._pending)

    def test_failed_retirement_does_not_block_other_alias_administration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("first", "first")
            registry.register("second", "second")
            first = str((root / "first").resolve())
            second = str((root / "second").resolve())
            attempts = []

            def release_first(selection):
                attempts.append(selection)
                if len(attempts) < 4:
                    raise RuntimeError("first release failed")

            with self.assertRaisesRegex(RuntimeError, "first release failed"):
                registry.unload("first", release_first)
            released = []
            with self.assertLogs(level="ERROR") as logs:
                registry.unload("second", released.append)
                registry.register("second", "second")
            self.assertEqual(released, [second])
            self.assertEqual(registry.select({"model": "second"}), second)
            self.assertEqual(attempts, [first, first, first])
            self.assertEqual(registry._pending, {first: release_first})
            self.assertEqual(len(logs.records), 2)
            self.assertTrue(all(first in record.getMessage() for record in logs.records))
            registry.unload("second", released.append)
            self.assertEqual(attempts, [first, first, first, first])
            self.assertEqual(released, [second, second])
            self.assertEqual(registry._pending, {})

    def test_failed_retry_does_not_hide_current_operation_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("first", "first")
            registry.register("second", "second")

            def fail_first(_selection):
                raise RuntimeError("first release failed")

            def fail_second(_selection):
                raise RuntimeError("second release failed")

            with self.assertRaisesRegex(RuntimeError, "first release failed"):
                registry.unload("first", fail_first)
            with self.assertLogs(level="ERROR"), self.assertRaisesRegex(RuntimeError, "second release failed"):
                registry.unload("second", fail_second)
            self.assertEqual(registry._pending, {
                str((root / "first").resolve()): fail_first,
                str((root / "second").resolve()): fail_second,
            })

    def test_failed_native_release_keeps_published_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("custom", "first")
            def fail(_path):
                raise RuntimeError("native busy")
            with self.assertRaisesRegex(APIError, "alias was published.*cleanup failed"):
                registry.register("custom", "second", fail)
            self.assertEqual(registry.select({"model": "custom"}), str((root / "second").resolve()))

    def test_failed_native_prepare_keeps_replaced_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("custom", "first")
            def fail(_path):
                raise APIError(400, "adapter fingerprint differs", "invalid_adapter")
            with self.assertRaisesRegex(APIError, "fingerprint differs"):
                registry.register("custom", "second", prepare=fail)
            self.assertEqual(registry.select({"model": "custom"}), str((root / "first").resolve()))

    def test_replacing_content_at_same_path_pins_and_retires_exact_versions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            versions = iter(("v1", "v2"))
            def prepare(path):
                version = next(versions)
                return {"prepared_version_id": version, "versions": [
                    {"path": path, "version_id": "v1", "selected": True},
                    {"path": path, "version_id": version, "selected": True},
                ]}
            released = []
            registry.register("custom", "adapter", released.append, prepare)
            old = registry.select_pinned({"model": "custom"})
            both = {"versions": [
                {"path": str(folder.resolve()), "version_id": version, "selected": True,
                 "resident_bytes": 4096, "in_use": False}
                for version in ("v1", "v2")
            ]}
            self.assertEqual(registry.list(both)[0]["version_id"], "v1")
            registry.register("custom", "adapter", released.append, prepare)
            self.assertEqual(old, str(folder.resolve()) + "\x1fv1")
            self.assertEqual(registry.select_pinned({"model": "custom"}), str(folder.resolve()) + "\x1fv2")
            self.assertEqual(registry.list(both)[0]["version_id"], "v2")
            both["versions"][1]["selected"] = False
            self.assertEqual(registry.list(both)[0]["status"], "loaded")
            self.assertEqual(released, [old])

    def test_inflight_selection_stays_pinned_during_alias_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            registry.register("custom", "adapter", prepare=lambda path: {"prepared_version_id": "v1"})
            in_flight = registry.select_pinned({"model": "custom"})
            prepared = threading.Event()
            publish = threading.Event()
            errors = []
            released = []

            def prepare(path):
                prepared.set()
                if not publish.wait(5):
                    raise RuntimeError("publication was not released")
                return {"prepared_version_id": "v2"}

            def replace():
                try:
                    registry.register("custom", "adapter", released.append, prepare)
                except Exception as error:
                    errors.append(error)

            thread = threading.Thread(target=replace)
            thread.start()
            try:
                self.assertTrue(prepared.wait(5))
                self.assertEqual(registry.select_pinned({"model": "custom"}), in_flight)
            finally:
                publish.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(in_flight, str(folder.resolve()) + "\x1fv1")
            self.assertEqual(registry.select_pinned({"model": "custom"}),
                             str(folder.resolve()) + "\x1fv2")
            self.assertEqual(released, [in_flight])

    def test_failed_release_retains_published_version_and_pending_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            def prepare(path):
                return {"prepared_version_id": Path(path).name, "versions": []}
            registry.register("custom", "first", prepare=prepare)
            calls = []
            def release(selection):
                calls.append(selection)
                if selection.endswith("\x1ffirst"):
                    raise RuntimeError("native release failed")
            with self.assertRaisesRegex(APIError, "alias was published.*cleanup failed"):
                registry.register("custom", "second", release, prepare)
            self.assertEqual(registry.select_pinned({"model": "custom"}),
                             str((root / "second").resolve()) + "\x1fsecond")
            self.assertEqual(calls, [str((root / "first").resolve()) + "\x1ffirst"])

    def test_failed_release_keeps_new_version_used_by_another_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "base")
            def prepare(path):
                return {"prepared_version_id": Path(path).name}
            registry.register("old", "first", prepare=prepare)
            registry.register("shared", "second", prepare=prepare)
            calls = []
            def release(selection):
                calls.append(selection)
                raise RuntimeError("native release failed")
            with self.assertRaisesRegex(APIError, "alias was published.*cleanup failed"):
                registry.register("old", "second", release, prepare)
            self.assertEqual(registry.select_pinned({"model": "old"}),
                             str((root / "second").resolve()) + "\x1fsecond")
            self.assertEqual(registry.select_pinned({"model": "shared"}),
                             str((root / "second").resolve()) + "\x1fsecond")
            self.assertEqual(calls, [str((root / "first").resolve()) + "\x1ffirst"])

    def test_unpublished_cleanup_failure_preserves_error_and_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "test-model")
            harness = Harness(FakeRuntime(), lora_registry=registry)
            self.addCleanup(harness.close)
            selection = str(folder.resolve()) + "\x1ffixture"
            calls = []
            def release(selected):
                calls.append(selected)
                if len(calls) == 1:
                    raise RuntimeError("release failed")
            harness.backend.unload_adapter = release
            def fail_text(*_):
                raise ValueError("text preparation failed")
            harness.app._adapter_text_loader = fail_text
            with self.assertRaisesRegex(ValueError, "text preparation failed"):
                registry.register("custom", "adapter", release, harness.app.prepare_adapter)
            self.assertFalse(registry.has_alias("custom"))
            self.assertIn(selection, registry._pending)
            registry.register("custom", "adapter")
            self.assertEqual(calls, [selection, selection])
            self.assertEqual(registry._pending, {})

    def test_failed_text_for_aliased_version_does_not_create_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "test-model")
            harness = Harness(FakeRuntime(), lora_registry=registry)
            self.addCleanup(harness.close)
            registry.register("existing", "adapter", prepare=harness.app.prepare_adapter)
            def fail_text(*_):
                raise ValueError("text preparation failed")
            harness.app._adapter_text_loader = fail_text
            with patch.object(harness.backend, "unload_adapter") as release:
                with self.assertRaisesRegex(ValueError, "text preparation failed"):
                    registry.register("new", "adapter", release, harness.app.prepare_adapter)
                release.assert_not_called()
            self.assertTrue(registry.has_alias("existing"))
            self.assertFalse(registry.has_alias("new"))
            self.assertEqual(registry._pending, {})


class AdapterTextLoadingTests(unittest.TestCase):
    def setUp(self):
        self.template = (Path(__file__).resolve().parents[1] /
                         "fixtures/chat_templates/qwen38.jinja").read_text()
        self.base = PreTrainedTokenizerFast(tokenizer_object=byte_backend({0: "hello"}))
        self.base.chat_template = self.template
        size = max(self.base.get_vocab().values()) + 1
        self.served = replace(engine_ready(), vocabulary_size=size)
        self.tokenizer_type = SimpleNamespace(from_pretrained=lambda *args, **kwargs: self.selected)

    def load(self, path, size, custom=None):
        return server_api._load_adapter_text(
            path, size, tokenizer=self.base, tokenizer_type=self.tokenizer_type,
            served=self.served, chat_format=QWEN, custom=custom, thinking_end_text=None,
        )

    def test_notes_only_expansion_requires_matching_tokenizer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tokenizer_notes.txt").write_text("not a tokenizer")
            self.assertIsNone(self.load(root, 0))
            with self.assertRaisesRegex(APIError, "expanded vocabulary requires"):
                self.load(root, self.served.vocabulary_size + 1)
            with self.assertRaisesRegex(APIError, "vocabulary is invalid"):
                self.load(root, None)

    def test_complete_expanded_tokenizer_is_usable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tokenizer_config.json").write_text("{}")
            def tokenizer():
                vocab = {char: token for token, char in byte_alphabet().items()}
                backend = Tokenizer(models.BPE(vocab, []))
                backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
                backend.decoder = decoders.ByteLevel()
                return PreTrainedTokenizerFast(tokenizer_object=backend)
            self.base = tokenizer()
            self.base.chat_template = self.template
            self.served = replace(self.served, vocabulary_size=len(self.base.get_vocab()))
            self.selected = tokenizer()
            self.selected.chat_template = self.template
            self.selected.add_tokens(["adapter-new-token"])
            size = self.served.vocabulary_size + 1
            with (patch.object(server_api, "validate_tokenizer"),
                  patch.object(server_api, "check_capabilities"),
                  patch.object(server_api, "ConstraintFactory"),
                  patch.object(server_api, "thinking_end_tokens", return_value=None)):
                context = self.load(root, size)
            self.assertEqual(context.tokenizer.convert_tokens_to_ids("adapter-new-token"),
                             size - 1)

    def test_named_templates_root_default_and_server_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tokenizer_config.json").write_text("{}")
            (root / "chat_template.jinja").write_text("ROOT" + self.template)
            tool = "TOOL" + self.template
            override = "OVERRIDE" + self.template
            def selected():
                result = PreTrainedTokenizerFast(tokenizer_object=byte_backend({0: "hello"}))
                result.chat_template = {"default": "OLD" + self.template, "tool_use": tool}
                return result
            def render(context, tools):
                source = context.chat_templates.select(tools).source
                return context.tokenizer.apply_chat_template(
                    [{"role": "user", "content": "hello"}], chat_template=source,
                    tokenize=False, add_generation_prompt=True,
                )
            with (patch.object(server_api, "validate_tokenizer"),
                  patch.object(server_api, "check_capabilities"),
                  patch.object(server_api, "ConstraintFactory"),
                  patch.object(server_api, "thinking_end_tokens", return_value=None)):
                self.selected = selected()
                context = self.load(root, 0)
                self.assertTrue(render(context, None).startswith("ROOT"))
                self.assertTrue(render(context, [{}]).startswith("TOOL"))
                self.selected = selected()
                context = self.load(root, 0, override)
                self.assertTrue(render(context, None).startswith("OVERRIDE"))
                self.assertTrue(render(context, [{}]).startswith("OVERRIDE"))


class AdapterHTTPSelectionTests(HarnessTestCase):
    def test_adapter_thinking_end_does_not_inherit_base_template_close(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            runtime = FakeRuntime()
            harness = self.harness(runtime, lora_registry=AdapterRegistry(root, "test-model"))
            harness.backend.thinking_end = (123, QWEN.think_end_id)
            harness.app._adapter_text_loader = lambda *_: AdapterTextContext(
                harness.app.tokenizer, harness.app.chat_templates, harness.app.prompt_tokenizer,
                harness.app.constraint_factory, None)
            status, _, payload = harness.request(
                "POST", "/v1/adapters", {"name": "custom", "path": "adapter"})
            self.assertEqual(status, 200, payload)
            for model in ("test-model", "custom", "test-model"):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions",
                    chat_body(model=model, max_tokens=32, thinking_token_budget=0))
                self.assertEqual(status, 200, payload)
            self.assertEqual(
                [request.frame.thinking_budget.end for request in runtime.requests],
                [(123, QWEN.think_end_id), (QWEN.think_end_id,), (123, QWEN.think_end_id)])

    def test_adapter_tokenizer_is_pinned_through_prompt_and_stream(self):
        class AlternateTokenizer(FakeTokenizer):
            def __init__(self):
                super().__init__()
                self.fragments[4] = "adapter answer\n"
                self.backend_tokenizer = byte_backend(self.fragments)

            def __call__(self, text, **kwargs):
                return {"input_ids": [201, 202]}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            alternate = AlternateTokenizer()
            runtime = FakeRuntime()
            runtime.prepare_adapter = lambda path, timeout=180.0: native_peer.status_event(
                prepared_adapter_vocabulary=256,
                adapters={"resident_bytes": 4096, "versions": [{
                    "path": path, "version_id": "fixture", "resident_bytes": 4096,
                    "selected": True, "in_use": False,
                }]},
            )
            harness = None
            observed_vocabulary = []

            def load_text(_path, _vocabulary=None):
                observed_vocabulary.append(_vocabulary)
                return AdapterTextContext(
                    alternate,
                    harness.app.chat_templates,
                    PromptTokenizer(alternate, harness.app.chat_format.message_boundary, 128),
                    harness.app.constraint_factory,
                    None,
                )

            harness = self.harness(
                runtime, lora_registry=AdapterRegistry(root, "test-model"),
                adapter_text_loader=load_text,
            )
            status, _, payload = harness.request(
                "POST", "/v1/adapters", {"name": "custom", "path": "adapter"}
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(observed_vocabulary, [256])
            request = {"model": "test-model", "prompt": "x", "max_tokens": 1}
            status, _, payload = harness.request(
                "POST", "/v1/completions", {**request, "lora_adapter": "custom"}
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(runtime.requests[-1].frame.prompt_tokens, (201, 202))
            self.assertIn(b"adapter answer", payload)
            status, _, payload = harness.request("POST", "/v1/completions", request)
            self.assertEqual(status, 200, payload)
            self.assertEqual(runtime.requests[-1].frame.prompt_tokens, (101, 102))
            self.assertIn(b"plain answer", payload)

    def test_unload_after_selection_preserves_text_and_model_until_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            selected, resume = threading.Event(), threading.Event()
            harness = self.harness(FakeRuntime(), lora_registry=AdapterRegistry(root, "test-model"))
            released = []
            retired = threading.Event()
            def release(selection):
                released.append(selection)
                retired.set()
            harness.backend.unload_adapter = release
            alternate = FakeTokenizer()
            harness.app._adapter_text_loader = lambda *_: AdapterTextContext(
                alternate, harness.app.chat_templates, harness.app.prompt_tokenizer,
                harness.app.constraint_factory, None)
            status, _, payload = harness.request("POST", "/v1/adapters", {"name": "custom", "path": "adapter"})
            self.assertEqual(status, 200, payload)
            original_check = harness.app.check_model
            def paused_check(body):
                selected.set()
                if not resume.wait(5):
                    raise RuntimeError("selection barrier timed out")
                self.assertIs(harness.app.tokenizer, alternate)
                return original_check(body)
            harness.app.check_model = paused_check
            answer = []
            worker = threading.Thread(target=lambda: answer.append(
                harness.request("POST", "/v1/chat/completions", chat_body(model="custom"))))
            worker.start()
            try:
                self.assertTrue(selected.wait(5))
                status, _, payload = harness.request("POST", "/v1/adapters/unload", {"name": "custom"})
                self.assertEqual(status, 200, payload)
                self.assertEqual(released, [])
                self.assertEqual(harness.app._adapter_text_contexts, {})
            finally:
                resume.set()
                worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(answer[0][0], 200, answer[0][2])
            self.assertTrue(retired.wait(5))
            self.assertEqual(released, [str(folder.resolve()) + "\x1ffixture"])

    def test_admin_accepts_only_loopback_addresses(self):
        with tempfile.TemporaryDirectory() as temporary:
            registry = AdapterRegistry(Path(temporary), "test-model")
            handler = SimpleNamespace(
                client_address="", request=SimpleNamespace(family=socket.AF_UNIX),
                app=SimpleNamespace(lora_registry=registry),
            )
            FrontendHandler._local_adapter_admin(handler)
            for address in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                with self.subTest(address=address):
                    handler = SimpleNamespace(
                        client_address=(address, 0), request=SimpleNamespace(family=socket.AF_INET),
                        app=SimpleNamespace(lora_registry=registry)
                    )
                    FrontendHandler._local_adapter_admin(handler)
            for address in ("192.0.2.1", "2001:db8::1"):
                with self.subTest(address=address):
                    handler = SimpleNamespace(
                        client_address=(address, 0), request=SimpleNamespace(family=socket.AF_INET),
                        app=SimpleNamespace(lora_registry=registry)
                    )
                    with self.assertRaises(APIError) as rejected:
                        FrontendHandler._local_adapter_admin(handler)
                    self.assertEqual(rejected.exception.status, 403)

    def test_unload_rejects_non_string_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            harness = self.harness(
                FakeRuntime(), lora_registry=AdapterRegistry(Path(temporary), "test-model")
            )
            for name in ([], {}):
                with self.subTest(name=name):
                    status, _, payload = harness.request(
                        "POST", "/v1/adapters/unload", {"name": name}
                    )
                    self.assertEqual(status, 400, payload)

    def test_explicit_adapter_requires_lora_root(self):
        for registry in (None, AdapterRegistry(None, "test-model")):
            with self.subTest(registry=registry):
                harness = self.harness(FakeRuntime(), lora_registry=registry)
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", chat_body(lora_adapter="custom")
                )
                self.assertEqual(status, 400, payload)
                self.assertIn(b"--lora-root", payload)

    def test_every_generation_api_passes_selected_adapter_to_native(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            runtime = FakeRuntime()
            harness = self.harness(runtime, lora_registry=AdapterRegistry(root, "test-model"))
            status, _, payload = harness.request(
                "POST", "/v1/adapters", {"name": "custom", "path": "adapter"}
            )
            self.assertEqual(status, 200, payload)
            for path, body in (
                ("/v1/chat/completions", chat_body(lora_adapter="custom")),
                ("/v1/completions", {
                    "model": "test-model", "prompt": "hello", "max_tokens": 1,
                    "lora_adapter": "custom",
                }),
                ("/v1/responses", responses_body(lora_adapter="custom")),
                ("/v1/messages", anthropic_body(lora_adapter="custom")),
            ):
                with self.subTest(path=path):
                    before = len(runtime.requests)
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(len(runtime.requests), before + 1)
                    self.assertEqual(runtime.requests[-1].frame.adapter_path, str(folder.resolve()) + "\x1ffixture")

    def test_scoring_apis_pass_selected_adapter_to_native(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            registry = AdapterRegistry(root, "test-model")
            registry.register("custom", "adapter")
            runtime = FakeRuntime(Plan(logits=(1.0, 0.0)), Plan(logits=(1.0, 0.0)))
            harness = self.harness(
                runtime, tokenizer=CharTokenizer(), max_context=8192, lora_registry=registry
            )
            requests = (
                ("/v1/judgments", judgment_body(model="test-model", lora_adapter="custom")),
                ("/v1/systemone", {
                    "model": "test-model", "lora_adapter": "custom", "state": "Evidence",
                    "questions": {"first": {"type": "noul", "criteria": {}}},
                }),
            )
            for path, body in requests:
                with self.subTest(path=path):
                    before = len(runtime.requests)
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(len(runtime.requests), before + 1)
                    self.assertEqual(runtime.requests[-1].frame.adapter_path, str(folder.resolve()))

    def test_replacing_same_path_pins_inflight_request_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
            (folder / "adapter_model.safetensors").write_bytes(b"first")
            plan = Plan([[4]], block=True)
            runtime = FakeRuntime(plan)
            versions = iter(("first", "second"))

            def prepare(path, timeout=180.0):
                version = next(versions)
                return native_peer.status_event(adapters={"resident_bytes": 4096, "versions": [{
                    "path": path, "version_id": version, "resident_bytes": 4096,
                    "selected": True, "in_use": False,
                }]})

            runtime.prepare_adapter = prepare
            harness = self.harness(runtime, lora_registry=AdapterRegistry(root, "test-model"))
            released = []
            retired = threading.Event()
            def release(selection):
                released.append(selection)
                retired.set()
            harness.backend.unload_adapter = release
            status, _, payload = harness.request(
                "POST", "/v1/adapters", {"name": "custom", "path": "adapter"}
            )
            self.assertEqual(status, 200, payload)
            answer = []
            worker = threading.Thread(target=lambda: answer.append(
                harness.request("POST", "/v1/chat/completions", chat_body(model="custom"))
            ))
            worker.start()
            try:
                self.assertTrue(plan.started.wait(1), "the first request did not start")
                (folder / "adapter_model.safetensors").write_bytes(b"second")
                status, _, payload = harness.request(
                    "POST", "/v1/adapters", {"name": "custom", "path": "adapter"}
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(released, [])
            finally:
                plan.release.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(answer[0][0], 200, answer[0][2])
            prefix = str(folder.resolve()) + "\x1f"
            self.assertEqual(runtime.requests[0].frame.adapter_path, prefix + "first")
            self.assertTrue(retired.wait(5))
            self.assertEqual(released, [prefix + "first"])
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(model="custom")
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(runtime.requests[1].frame.adapter_path, prefix + "second")

    def test_replacing_alias_keeps_active_request_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("first", "second"):
                folder = root / name
                folder.mkdir()
                (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
                (folder / "adapter_model.safetensors").write_bytes(b"fixture")
            plan = Plan([[4]], block=True)
            runtime = FakeRuntime(plan)
            harness = self.harness(runtime, lora_registry=AdapterRegistry(root, "test-model"))
            released = []
            retired = threading.Event()
            def release(selection):
                released.append(selection)
                retired.set()
            harness.backend.unload_adapter = release
            status, _, payload = harness.request(
                "POST", "/v1/adapters", {"name": "custom", "path": "first"}
            )
            self.assertEqual(status, 200, payload)
            answer = []
            worker = threading.Thread(target=lambda: answer.append(
                harness.request("POST", "/v1/chat/completions", chat_body(model="custom"))
            ))
            worker.start()
            try:
                self.assertTrue(plan.started.wait(1), "the first request did not start")
                status, _, payload = harness.request(
                    "POST", "/v1/adapters", {"name": "custom", "path": "second"}
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(released, [])
            finally:
                plan.release.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(answer[0][0], 200, answer[0][2])
            self.assertTrue(retired.wait(5))
            self.assertEqual(released, [str((root / "first").resolve()) + "\x1ffixture"])
            self.assertEqual(runtime.requests[0].frame.adapter_path, str((root / "first").resolve()) + "\x1ffixture")
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(model="custom")
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(runtime.requests[1].frame.adapter_path, str((root / "second").resolve()) + "\x1ffixture")


if __name__ == "__main__":
    unittest.main()
