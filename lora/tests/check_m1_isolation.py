#!/usr/bin/env python3
"""Verify the working tree against M1, allowing only the exact fork hooks.

Run from any directory: python3 lora/tests/check_m1_isolation.py
The pinned Git object must be present. Files under lora/ are the separate fork.
"""

import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
M1 = "7d3d88a91aab6ea1a203a38cf088bfa48a4cf27d"

# Each entry is an exact substitution in the pinned bytes, not an exemption
# for the rest of the file. Anchors must occur exactly once in M1.
HOOKS = {
    "Makefile": (
        (b"all: $(TARGET)\n", b"all: $(TARGET)\n\n.PHONY: lora\nlora:\n\t+@$(BUILD_ID_PYTHON) lora/view.py --build \"$(MAKE)\"\n\npackage app dmg release-app: lora\n"),
    ),
    "install/launcher.py": (
        (b"from server import diagnostics, serve_options, serve_record, unix_socket\n", b"_lora_builds = ()\nif __name__ == \"__main__\" and sys.argv[1:2] == [\"serve\"] and any(\n    arg == \"--lora-root\" or arg.startswith(\"--lora-root=\")\n    for arg in sys.argv[2:sys.argv.index(\"--\") if \"--\" in sys.argv else None]\n):\n    from lora.startup import launcher_builds, select_launcher\n\n    select_launcher(Path(__file__).resolve().parents[1])\n    _lora_builds = launcher_builds()\n\nfrom server import diagnostics, serve_options, serve_record, unix_socket\n"),
        (b"    return command, environment\n", b"    if getattr(args, \"lora_root\", None) is not None:\n        from lora.startup import select_launcher_server\n\n        select_launcher_server(command, environment, ROOT)\n    return command, environment\n"),
        (b'                ["make", "-j4", "all"],\n', b'                ["make", "-j4", "all"],\n                *_lora_builds,\n'),
    ),
    "server/server.py": (
        (b"from install import assembly\n", b"if __name__ == \"__main__\" and any(\n    arg.startswith(\"--lor\") and \"--lora-root\".startswith(arg.split(\"=\", 1)[0])\n    for arg in sys.argv[1:sys.argv.index(\"--\") if \"--\" in sys.argv else None]\n):\n    from lora.startup import select_direct_server\n\n    select_direct_server(sys.argv[1:], Path(__file__).resolve().parents[1])\n\nfrom install import assembly\n"),
    ),
    "dev/tools/package.py": (
        (b"def stage_runtime(destination, version):\n", b'''def _stage_lora_runtime(destination):
    startup = ROOT / "lora/startup.py"
    if not startup.is_file():
        return
    target = destination / "lora"
    target.mkdir()
    shutil.copy2(startup, target / "startup.py")
    view = (ROOT / "build/lora-engine/package-source").resolve(strict=True)
    for folder, names in (
        ("server", (*SERVER_FILES, "lora_registry.py")),
        ("server/dialects", DIALECT_FILES),
        ("server/chat-assets", CHAT_ASSET_FILES),
        ("engine", ENGINE_FILES),
    ):
        (target / folder).mkdir()
        source = view / ("build" if folder == "engine" else folder)
        for name in names:
            shutil.copy2(source / name, target / folder / name)
    for name in OPTIONAL_ENGINE_FILES:
        if (view / "build" / name).is_file():
            shutil.copy2(view / "build" / name, target / "engine" / name)


def stage_runtime(destination, version):
'''),
        (b"    for name in LICENSE_FILES:\n", b"    _stage_lora_runtime(destination)\n    for name in LICENSE_FILES:\n"),
    ),
    "dev/tools/package_app.py": (
        (b"# Signing identifiers of the runtime's two programs, by their paths in the\n", b"# Signing identifiers of the runtime's programs, by their paths in the\n"),
        (b'    "engine/splash": f"{BUNDLE_ID}.engine",\n', b'    "engine/splash": f"{BUNDLE_ID}.engine",\n    "lora/engine/splash": f"{BUNDLE_ID}.lora-engine",\n'),
    ),
}


def git(*args):
    return subprocess.check_output(("git", "-C", str(ROOT), *args))


def expected_hook(path):
    data = git("show", f"{M1}:{path}")
    for before, after in HOOKS[path]:
        if data.count(before) != 1:
            raise ValueError(f"{path}: hook anchor is not unique in pinned M1")
        data = data.replace(before, after, 1)
    return data


def blob_hash(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def main():
    errors = []
    entries = git("ls-tree", "-rz", "--full-tree", M1).split(b"\0")
    baseline = set()
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode("ascii").split()
        path = os.fsdecode(raw_path)
        baseline.add(path)
        if kind != "blob":
            errors.append(f"unsupported M1 entry: {path} ({kind})")
            continue
        file = ROOT / path
        try:
            info = file.lstat()
            if mode == "120000" and stat.S_ISLNK(info.st_mode):
                data = os.fsencode(os.readlink(file))
            elif mode in ("100644", "100755") and stat.S_ISREG(info.st_mode):
                data = file.read_bytes()
                if bool(info.st_mode & 0o111) != (mode == "100755"):
                    errors.append(f"executable bit changed: {path}")
            else:
                errors.append(f"file type changed: {path}")
                continue
        except FileNotFoundError:
            errors.append(f"missing M1 file: {path}")
            continue
        if path in HOOKS:
            if data != expected_hook(path):
                errors.append(f"unauthorized change to M1 hook file: {path}")
        elif blob_hash(data) != oid:
            errors.append(f"M1 bytes changed: {path}")

    # Check both newly staged and untracked files; ignored build artifacts are
    # intentionally excluded, while no extra source outside lora/ is allowed.
    additions = set()
    for args in (("ls-files", "-z"), ("ls-files", "--others", "--exclude-standard", "-z")):
        additions.update(os.fsdecode(p) for p in git(*args).split(b"\0") if p)
    for path in sorted(additions - baseline):
        if not path.startswith("lora/"):
            errors.append(f"new file outside fork: {path}")
    missing_hooks = set(HOOKS) - baseline
    if missing_hooks:
        errors.append(f"hook paths absent from M1: {sorted(missing_hooks)}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"M1 isolation verified against {M1}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
