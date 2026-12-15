import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lora import startup


class StartupSelectionTests(unittest.TestCase):
    def test_packaged_selection_keeps_release_root_on_pythonpath(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "release.json").touch()
            command = ["python", "-m", "server.server", "--binary", "old"]
            environment = {}
            with patch.object(startup, "_selected", None):
                startup.select_launcher_server(command, environment, root)
            self.assertEqual(command[-1], str(root / "lora/engine/splash"))
            self.assertEqual(environment["PYTHONPATH"], os.pathsep.join((str(root / "lora"), str(root))))

    def test_direct_selection_preserves_custom_binary_and_arguments(self):
        root = Path("/checkout")
        view = root / "build/lora-engine/source"
        argv = ["model", "--model", "owner/model", "--loop-adapter", "loop", "--lora-root=adapters", "--binary", "/tmp/instrumented"]
        with patch.object(startup, "_runtime", return_value=(view, view / "build/splash")), patch.object(startup.os, "execve") as execute:
            startup.select_direct_server(argv, root)
        command = execute.call_args.args[1]
        self.assertEqual(command[-len(argv):], argv)
        self.assertEqual(execute.call_args.args[2]["PYTHONPATH"], os.pathsep.join((str(view), str(root))))

    def test_direct_selection_supplies_matching_default_binary(self):
        root = Path("/checkout")
        view = root / "build/lora-engine/source"
        binary = view / "build/splash"
        with patch.object(startup, "_runtime", return_value=(view, binary)), patch.object(startup.os, "execve") as execute:
            startup.select_direct_server(["model", "--lora-root", "adapters"], root)
        self.assertEqual(execute.call_args.args[2]["SPLASH_LORA_BINARY"], str(binary))
        self.assertEqual(execute.call_args.args[2]["SPLASH_LORA_BASE_BINARY"], str(root / "build/splash"))

    def test_direct_server_from_checkout_can_parse_lora_options(self):
        root = Path(__file__).resolve().parents[3]
        result = subprocess.run(
            [sys.executable, "-m", "server.server", "--lor=adapters", "--help"],
            cwd=root, text=True, capture_output=True, check=True, timeout=15,
        )
        self.assertIn("--lora-root", result.stdout)

    def test_view_exposes_adapter_routes_and_matching_protocol(self):
        from lora.view import prepare_view

        root = Path(__file__).resolve().parents[3]
        view = prepare_view(root)
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(view), str(root))))
        script = (
            "from server.protocol import PROTOCOL_VERSION; "
            "from server.server import find_route; "
            "assert PROTOCOL_VERSION == 19; "
            "assert find_route('/v1/adapters', 'GET')[0] is not None; "
            "assert find_route('/v1/adapters/unload', 'POST')[0] is not None"
        )
        subprocess.run([sys.executable, "-P", "-c", script], env=environment, check=True)


if __name__ == "__main__":
    unittest.main()
