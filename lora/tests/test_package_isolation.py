"""Exercise release staging with distinct base and fork artifacts, without a build."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("splash_package", ROOT / "dev/tools/package.py")
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class PackageIsolationTest(unittest.TestCase):
    def test_stage_keeps_engines_and_server_protocols_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            stage = Path(temporary) / "stage"
            stage.mkdir()

            def put(path, contents):
                path = root / path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents)

            for folder, names in (*package.SOURCE_FOLDERS, ("build", package.ENGINE_FILES)):
                for name in names:
                    put(f"{folder}/{name}", f"base:{folder}/{name}")
            for name in package.LICENSE_FILES:
                put(name, name)
            put("lora/startup.py", "fork selector")
            for folder, names in (
                ("server", (*package.SERVER_FILES, "lora_registry.py")),
                ("server/dialects", package.DIALECT_FILES),
                ("server/chat-assets", package.CHAT_ASSET_FILES),
                ("build", (*package.ENGINE_FILES, *package.OPTIONAL_ENGINE_FILES)),
            ):
                for name in names:
                    put(f"build/lora-engine/package-source/{folder}/{name}", f"fork:{folder}/{name}")
            put("build/lora-engine/package-source/server/unshipped-secret", "must not ship")

            with mock.patch.object(package, "ROOT", root):
                package.stage_runtime(stage, "test")

            self.assertEqual((stage / "engine/splash").read_text(), "base:build/splash")
            self.assertEqual((stage / "lora/engine/splash").read_text(), "fork:build/splash")
            self.assertEqual((stage / "engine/splash.metallib").read_text(), "base:build/splash.metallib")
            self.assertEqual((stage / "lora/engine/splash.metallib").read_text(), "fork:build/splash.metallib")
            self.assertEqual((stage / "server/protocol.py").read_text(), "base:server/protocol.py")
            self.assertEqual((stage / "lora/server/protocol.py").read_text(), "fork:server/protocol.py")
            self.assertEqual((stage / "lora/server/lora_registry.py").read_text(), "fork:server/lora_registry.py")
            self.assertEqual((stage / "lora/startup.py").read_text(), "fork selector")
            self.assertEqual((stage / "lora/engine/host-step.metallib").read_text(), "fork:build/host-step.metallib")
            self.assertFalse((stage / "engine/host-step.metallib").exists())
            self.assertFalse((stage / "lora/server/unshipped-secret").exists())
            self.assertFalse((stage / "server/lora_registry.py").exists())


if __name__ == "__main__":
    unittest.main()
