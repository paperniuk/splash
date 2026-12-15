"""Local, server-owned aliases for immutable native adapter request selection."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path

from .errors import APIError

_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
_VERSION_SEPARATOR = "\x1f"
_MAX_ADAPTER_CONFIG_BYTES = 1 << 20


class AdapterRegistry:
    def __init__(self, root: Path | None, model: str, base_aliases: Iterable[str] = ()):
        self.root = root.resolve(strict=True) if root is not None else None
        if self.root is not None and not self.root.is_dir():
            raise NotADirectoryError("--lora-root must name a directory")
        self._base_names = frozenset((model, *base_aliases))
        self._lock = threading.RLock()
        self.admin_lock = threading.RLock()
        self._leases: dict[str, int] = {}
        self._pending: dict[str, Callable[[str], object]] = {}
        self._cleanup_worker = False
        self._aliases: dict[str, str] = {}
        self._versions: dict[str, str] = {}

    def register(self, alias, relative_path, release=None, prepare=None):
        with self.admin_lock:
            self._retry_retirements()
            return self._register(alias, relative_path, release, prepare)

    def _register(
        self, alias: str, relative_path: str,
        release: Callable[[str], object] | None = None,
        prepare: Callable[[str], object] | None = None,
    ) -> dict:
        if self.root is None:
            raise APIError(400, "start Splash with --lora-root to register adapters")
        if not isinstance(alias, str) or not _ALIAS.fullmatch(alias):
            raise APIError(400, "adapter name must be 1–96 letters, digits, dots, dashes or underscores")
        if alias in self._base_names:
            raise APIError(400, "adapter name is reserved for the base model")
        if (not isinstance(relative_path, str) or not relative_path or
                "://" in relative_path or "\x00" in relative_path):
            raise APIError(400, "adapter path must be a local package under --lora-root")
        if Path(relative_path).is_absolute():
            raise APIError(400, "adapter path must be relative to --lora-root")
        try:
            path = (self.root / relative_path).resolve(strict=True)
        except OSError as error:
            raise APIError(400, f"adapter directory is unavailable: {error}") from error
        if not path.is_relative_to(self.root) or not (path.is_dir() or path.is_file()):
            raise APIError(400, "adapter path must stay inside --lora-root")
        if _VERSION_SEPARATOR in str(path):
            raise APIError(400, "adapter path contains a reserved control character")
        if path.is_file():
            if path.suffix != ".gguf":
                raise APIError(400, "adapter file must be a LoRA GGUF package")
            with path.open("rb") as package:
                if package.read(4) != b"GGUF":
                    raise APIError(400, "adapter file must be a LoRA GGUF package")
        else:
            try:
                fd = os.open(path / "adapter_config.json", os.O_RDONLY | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise APIError(400, "adapter_config.json must be a regular file")
                    if info.st_size > _MAX_ADAPTER_CONFIG_BYTES:
                        raise APIError(400, "adapter_config.json is too large")
                    data = source.read(_MAX_ADAPTER_CONFIG_BYTES + 1)
                if len(data) > _MAX_ADAPTER_CONFIG_BYTES:
                    raise APIError(400, "adapter_config.json is too large")
                config = json.loads(data)
            except (OSError, ValueError) as error:
                raise APIError(400, f"cannot read adapter_config.json: {error}") from error
            if not isinstance(config, dict) or not (
                config.get("peft_type") == "LORA" or config.get("fine_tune_type") in ("lora", "dora")
            ):
                raise APIError(400, "adapter must be a PEFT or MLX-LM LoRA directory")
            arrow_router = (
                isinstance(config.get("arrow_config"), dict)
                and (path / "splash_arrow_sources.json").is_file()
            )
            if not any(path.glob("*.safetensors")) and not arrow_router:
                if (path / "adapter_model.bin").is_file():
                    raise APIError(400, "legacy adapter_model.bin requires dev/tools/convert_peft_bin.py in a PyTorch environment")
                raise APIError(400, "adapter has no safetensors weight shard")
        # Prepare the complete native snapshot before publishing the alias.
        # A failed import or memory admission leaves the previous mapping live.
        version = ""
        if prepare is not None:
            prepared = prepare(str(path))
            if isinstance(prepared, dict):
                version = prepared.get("prepared_version_id", "")
                if not isinstance(version, str) or not version or _VERSION_SEPARATOR in version:
                    raise APIError(500, "native preparation did not identify one adapter version")
        with self._lock:
            previous = self._aliases.get(alias)
            previous_version = self._versions.get(alias, "")
            previous_selection = (previous + _VERSION_SEPARATOR + previous_version
                                  if previous and previous_version else previous)
            new_selection = str(path) + _VERSION_SEPARATOR + version if version else str(path)
            self._aliases[alias] = str(path)
            self._versions[alias] = version
            self._pending.pop(new_selection, None)
            retire = previous_selection and previous_selection != new_selection
        if retire and release is not None:
            try:
                self._retire(previous_selection, release)
            except Exception as error:
                raise APIError(
                    500, "adapter alias was published, but previous adapter cleanup failed; cleanup will be retried",
                    "adapter_cleanup_failed",
                ) from error
        return {"name": alias, "path": str(path),
                "status": "loaded" if prepare is not None else "registered"}

    def unload(self, alias: str, release: Callable[[str], object] | None = None) -> None:
        with self.admin_lock:
            self._retry_retirements()
            if not isinstance(alias, str):
                raise APIError(400, "adapter name must be a string")
            with self._lock:
                path = self._aliases.pop(alias, None)
                if path is None:
                    raise APIError(404, "adapter not found", "adapter_not_found")
                version = self._versions.pop(alias, "")
                selection = path + _VERSION_SEPARATOR + version if version else path
            if release is not None:
                self._retire(selection, release)

    def _is_aliased_locked(self, selection):
        return any((path + _VERSION_SEPARATOR + self._versions[name]
                    if self._versions.get(name) else path) == selection
                   for name, path in self._aliases.items())

    def _retire(self, selection, release):
        # Caller holds admin_lock; no native call runs under the selection lock.
        with self._lock:
            if self._is_aliased_locked(selection):
                return
            self._pending[selection] = release
            if self._leases.get(selection):
                return
        release(selection)
        with self._lock:
            self._pending.pop(selection, None)

    def _retry_retirements(self):
        with self._lock:
            pending = tuple(self._pending.items())
        for selection, release in pending:
            try:
                self._retire(selection, release)
            except Exception:
                logging.exception("adapter retirement retry failed for %s; will retry", selection)

    @contextmanager
    def lease(self, body):
        with self._lock:
            selection = self.select_pinned(body)
            if selection:
                self._leases[selection] = self._leases.get(selection, 0) + 1
        try:
            yield selection
        finally:
            if selection:
                with self._lock:
                    count = self._leases[selection] - 1
                    if count:
                        self._leases[selection] = count
                    else:
                        del self._leases[selection]
                    if not count and selection in self._pending and not self._cleanup_worker:
                        self._cleanup_worker = True
                        try:
                            threading.Thread(target=self._cleanup_retirements,
                                             name="adapter-retirement", daemon=True).start()
                        except (RuntimeError, OSError):
                            self._cleanup_worker = False
                            logging.exception("adapter retirement worker could not start; cleanup will be retried")

    def _cleanup_retirements(self):
        # At most one worker waits behind slow administration. Never delay an
        # HTTP response on an unrelated preparation or native retirement.
        attempted = set()
        with self.admin_lock:
            while True:
                with self._lock:
                    ready = [(selection, release) for selection, release in self._pending.items()
                             if selection not in attempted and not self._leases.get(selection)]
                    if not ready:
                        self._cleanup_worker = False
                        return
                for selection, release in ready:
                    attempted.add(selection)
                    try:
                        self._retire(selection, release)
                    except Exception:
                        logging.exception("deferred adapter retirement failed; will retry")

    def list(self, native: dict | None = None) -> list[dict]:
        versions = {
            (entry["path"], entry.get("version_id")): entry
            for entry in (native or {}).get("versions", [])
        }
        with self._lock:
            result = []
            for name, path in sorted(self._aliases.items()):
                version = self._versions.get(name)
                if version:
                    entry = versions.get((path, version))
                else:
                    entry = next((saved for (candidate, _), saved in versions.items()
                                  if candidate == path and saved.get("selected")), None)
                result.append({
                    "name": name,
                    "path": path,
                    "status": "loaded" if entry else "registered",
                    "version_id": entry["version_id"] if entry else None,
                    "resident_bytes": entry["resident_bytes"] if entry else 0,
                    "in_use": entry["in_use"] if entry else False,
                })
            return result

    def has_alias(self, alias: object) -> bool:
        with self._lock:
            return isinstance(alias, str) and alias in self._aliases

    def pinned_paths(self) -> set[str]:
        with self._lock:
            return {
                path + _VERSION_SEPARATOR + self._versions[name]
                for name, path in self._aliases.items() if self._versions.get(name)
            }

    def retained_paths(self) -> set[str]:
        with self._lock:
            return self.pinned_paths() | set(self._leases)

    def select(self, body: dict) -> str:
        selected = body.get("lora_adapter")
        model = body.get("model")
        with self._lock:
            model_is_adapter = isinstance(model, str) and model in self._aliases
            base_model = model in (None, "") or (isinstance(model, str) and model in self._base_names)
            if not base_model and not model_is_adapter:
                raise APIError(404, f"model {model} not found", "model_not_found")
            if selected is None:
                if model_is_adapter:
                    selected = model
                else:
                    return ""
            if not isinstance(selected, str):
                raise APIError(400, "lora_adapter must be a registered adapter name")
            path = self._aliases.get(selected)
            if path is None:
                raise APIError(404, f"adapter {selected} not found", "adapter_not_found")
            if model_is_adapter and model != selected:
                raise APIError(400, "model alias and lora_adapter name must select the same adapter")
            return path

    def select_pinned(self, body: dict) -> str:
        """Encode the selected immutable version into the existing wire path field."""
        with self._lock:
            path = self.select(body)
            if not path:
                return ""
            selected = body.get("lora_adapter") or body.get("model")
            version = self._versions.get(selected, "")
            return path + _VERSION_SEPARATOR + version if version else path
