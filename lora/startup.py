"""Select the matching LoRA Python package and native engine at startup."""

import os
import sys
from importlib import import_module
from pathlib import Path


_selected = None


def _runtime(root: Path):
    if (root / "release.json").is_file():
        return root / "lora", root / "lora" / "engine" / "splash"
    from lora.view import prepare_view

    view = prepare_view(root)
    return view, view / "build" / "splash"


def select_launcher(root: Path):
    global _selected
    # Only the server package changes. Both launchers keep the checkout's
    # installer, model paths, port locks and serve records.
    import_module("install.paths")
    _selected = _runtime(root)
    sys.path.insert(0, str(_selected[0]))


def launcher_builds():
    if _selected is None:
        return ()
    return (["make", "-j4", "-C", str(_selected[0]), "all"],)


def select_launcher_server(command, environment, root: Path):
    view, binary = _selected if _selected is not None else _runtime(root)
    command[command.index("--binary") + 1] = str(binary)
    environment["PYTHONPATH"] = os.pathsep.join((str(view), str(root)))


def select_direct_server(argv, root: Path):
    view, binary = _runtime(root)
    base = root / ("engine/splash" if (root / "release.json").is_file() else "build/splash")
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(view), str(root))),
        SPLASH_LORA_BINARY=str(binary),
        SPLASH_LORA_BASE_BINARY=str(base),
    )
    original = sys.orig_argv
    flags = original[1:original.index("-m")] if "-m" in original else []
    script = (
        "import runpy,sys; sys.path[:0] = sys.argv[1:3]; del sys.argv[1:3]; "
        "runpy.run_module('server.server', run_name='__main__', alter_sys=True)"
    )
    os.execve(sys.executable, [sys.executable, *flags, "-c", script, str(view), str(root), *argv], environment)
