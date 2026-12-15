import os
import subprocess
import sys
import unittest
from pathlib import Path


class SourceLauncherTests(unittest.TestCase):
    def test_lora_uses_original_installation_locks_and_records(self):
        root = Path(__file__).resolve().parents[2]
        code = (
            "import runpy,sys; sys.argv[0] = 'install/launcher.py'; "
            "\ntry: runpy.run_path(sys.argv[0], run_name='__main__')"
            "\nexcept SystemExit as exc:\n if exc.code != 0: raise"
            "\nfrom install.paths import RUNTIME\nprint(RUNTIME)"
        )
        env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        for options in ([], ["--lora-root=adapters"]):
            with self.subTest(options=options):
                output = subprocess.check_output(
                    [sys.executable, "-P", "-c", code, "serve", *options, "--help"],
                    cwd=root, env=env, text=True, timeout=15,
                )
                self.assertEqual(output.splitlines()[-1], str(root / "build/runtime"))
                self.assertEqual("--lora-root" in output, bool(options))
