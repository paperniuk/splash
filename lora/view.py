"""Prepare an isolated, atomically published source tree for the LoRA engine."""

from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid


# Only these fork paths replace their counterparts in the source tree. Other
# files in lora/ (including this module) are not part of the generated tree.
_OVERLAY_DIRS = {"runtime", "server", "dev", "install"}


def _inputs(root: Path) -> dict[Path, Path]:
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
    ).split(b"\0")
    files: dict[Path, Path] = {}
    overlays: dict[Path, Path] = {}
    for name in names:
        if not name:
            continue
        relative = Path(os.fsdecode(name))
        source = root / relative
        if not source.is_file():
            continue
        if relative.parts[0] == "lora":
            if len(relative.parts) == 2 and relative.name == "Makefile":
                overlays[Path("Makefile")] = source
            elif len(relative.parts) > 2 and relative.parts[1] in _OVERLAY_DIRS:
                overlays[Path(*relative.parts[1:])] = source
        else:
            files[relative] = source
    files.update(overlays)
    if Path("Makefile") not in overlays:
        raise FileNotFoundError(root / "lora/Makefile")
    return files


def _link(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


def _publish(link: Path, generation: Path, generations: Path) -> None:
    if link.is_symlink():
        if link.resolve().parent != generations:
            raise FileExistsError(f"refusing to replace non-view link: {link}")
    elif link.exists():
        raise FileExistsError(f"refusing to replace non-view path: {link}")
    temporary = link.parent / (".source-" + uuid.uuid4().hex)
    try:
        temporary.symlink_to(generation, target_is_directory=True)
        os.replace(temporary, link)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_view(root: Path) -> Path:
    """Publish a complete source snapshot and return its immutable generation.

    Source generations and their build outputs remain available to processes
    already using them. A lock serializes publishers; an atomic symlink swap
    makes a new generation visible only after it is complete.
    """
    root = root.resolve()
    private = root / "build/lora-engine"
    private.mkdir(parents=True, exist_ok=True)
    generations = private / "generations"
    generations.mkdir(exist_ok=True)
    view = private / "source"
    with (private / "view.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        staging = Path(tempfile.mkdtemp(prefix=".view-", dir=generations))
        try:
            digest = hashlib.sha256()
            for relative, source in sorted(_inputs(root).items()):
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                mode = stat.S_IMODE(source.stat().st_mode)
                name = os.fsencode(str(relative))
                digest.update(len(name).to_bytes(8, "big"))
                digest.update(name)
                digest.update(mode.to_bytes(4, "big"))
                size = source.stat().st_size
                digest.update(size.to_bytes(8, "big"))
                with source.open("rb") as src, destination.open("wb") as dst:
                    while chunk := src.read(1024 * 1024):
                        digest.update(chunk)
                        dst.write(chunk)
                destination.chmod(mode)

            # These paths contain user data or shared installation state, never
            # source. All other generated files are local to their generation.
            _link(staging / ".venv", root / ".venv")
            _link(staging / ".venv.install.lock", root / ".venv.install.lock")
            for name in ("models", "agents", "profiles", "download-token"):
                _link(staging / "install" / name, root / "install" / name)
            (staging / "build").mkdir(exist_ok=True)
            _link(staging / "build/runtime", private / "runtime")
            _link(staging / "build/lora-functional", root / "build/lora-functional")
            (private / "runtime").mkdir(exist_ok=True)

            generation = generations / digest.hexdigest()
            if generation.exists():
                shutil.rmtree(staging)
            else:
                staging.rename(generation)
            _publish(view, generation, generations)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return generation


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generation = prepare_view(root)
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        subprocess.run(
            [sys.argv[2], "--no-print-directory", "-C", str(generation), "all"],
            check=True,
            close_fds=False,
        )
        private = root / "build/lora-engine"
        with (private / "view.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _publish(private / "package-source", generation, private / "generations")
    elif len(sys.argv) == 1:
        print(generation)
    else:
        raise SystemExit("usage: view.py [--build MAKE]")
