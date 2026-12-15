#!/usr/bin/env python3
"""Convert a legacy PEFT LoRA state dict into a Splash safetensors package.

Run this in a separate Python environment with PyTorch and safetensors. The
source stays untouched; a failed conversion leaves no destination package.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path


_PASSIVE_FILES = {"README.md", ".gitattributes", "LICENSE", "LICENSE.txt"}
_PACKAGE_FILES = {"adapter_config.json", "adapter_model.bin", "splash_base_binding.json"}
_TOKENIZER_FILES = {
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
    "chat_template.jinja",
}


def _tokenizer_asset(name: str) -> bool:
    return name.startswith("tokenizer") or name in _TOKENIZER_FILES or name.endswith(".model")


def _source_files(source: Path) -> list[Path]:
    if not source.is_dir():
        raise ValueError("source must be a PEFT adapter directory")
    names = {entry.name for entry in source.iterdir()}
    if not {"adapter_config.json", "adapter_model.bin"} <= names:
        raise ValueError("source needs adapter_config.json and adapter_model.bin")
    asset_names = {name for name in names if _tokenizer_asset(name)}
    if asset_names and "config.json" in names:
        asset_names.add("config.json")
    unknown = sorted(names - _PASSIVE_FILES - _PACKAGE_FILES - asset_names)
    if unknown:
        raise ValueError("package has additional assets requiring their own mapping: " + ", ".join(unknown))
    for name in names:
        if (source / name).is_symlink():
            raise ValueError("package contains a symlink: " + name)
    assets: list[Path] = []
    for name in sorted(asset_names):
        path = source / name
        if name == "tokenizer" and path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_symlink():
                    raise ValueError("package contains a symlink: " + str(child.relative_to(source)))
                if child.is_file():
                    assets.append(child.relative_to(source))
                elif not child.is_dir():
                    raise ValueError("unsupported tokenizer asset: " + str(child.relative_to(source)))
        elif path.is_file():
            assets.append(path.relative_to(source))
        else:
            raise ValueError("unsupported tokenizer asset: " + name)
    for asset in assets:
        if (source / asset).stat().st_size > 128 << 20:
            raise ValueError("tokenizer asset is too large: " + str(asset))
    config = json.loads((source / "adapter_config.json").read_text())
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        raise ValueError("adapter_config.json must describe a PEFT LoRA package")
    return assets


def convert(source: Path, destination: Path) -> None:
    source = source.resolve(strict=True)
    destination = destination.parent.resolve(strict=True) / destination.name
    assets = _source_files(source)
    if destination.exists() or destination.is_symlink():
        raise ValueError("destination already exists")
    if not destination.parent.is_dir():
        raise ValueError("destination parent directory does not exist")

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as error:
        raise RuntimeError("conversion needs PyTorch and safetensors in this Python environment") from error

    # weights_only restricts pickle globals; mmap avoids eagerly duplicating
    # the source storage. Never retry with unsafe pickle loading.
    source_weights = source / "adapter_model.bin"
    with source_weights.open("rb") as package:
        mapped = package.read(4) == b"PK\x03\x04"
    state = torch.load(source_weights, map_location="cpu", weights_only=True, mmap=mapped)
    if not isinstance(state, Mapping) or not state:
        raise ValueError("adapter_model.bin must contain a nonempty tensor state dict")
    tensors = {}
    for name, value in state.items():
        if not isinstance(name, str) or not name or not isinstance(value, torch.Tensor):
            raise ValueError("adapter_model.bin contains a non-tensor or unnamed state entry")
        if value.layout != torch.strided or value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("unsupported saved tensor layout or dtype: " + name)
        tensors[name] = value.detach().cpu().contiguous()

    staging = Path(tempfile.mkdtemp(prefix=".splash-peft-conversion-", dir=destination.parent))
    try:
        shutil.copy2(source / "adapter_config.json", staging / "adapter_config.json")
        binding = source / "splash_base_binding.json"
        if binding.is_file():
            shutil.copy2(binding, staging / binding.name)
        for asset in assets:
            target = staging / asset
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / asset, target)
        save_file(tensors, str(staging / "adapter_model.safetensors"), metadata={"format": "pt"})
        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing adapter_model.bin")
    parser.add_argument("destination", type=Path, help="new directory for adapter_model.safetensors")
    arguments = parser.parse_args()
    try:
        convert(arguments.source, arguments.destination)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"conversion failed: {error}\n")
    print(arguments.destination)


if __name__ == "__main__":
    main()
