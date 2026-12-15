import concurrent.futures
from pathlib import Path
import subprocess
import tempfile
import unittest

from lora.view import prepare_view


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.put(".gitignore", "build/\n.venv\ninstall/models/\n")
        self.put("Makefile", "all:; @true\n")
        self.put("lora/Makefile", "all:; @echo fork\n")
        self.put("runtime/base.cpp", "base\n")
        self.put("runtime/shared.hpp", "original\n")
        self.put("lora/runtime/shared.hpp", "fork\n")
        self.put("server/server.py", "original\n")
        self.put("lora/server/server.py", "fork\n")

    def put(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_overlay_generation_and_outputs(self):
        first = prepare_view(self.root)
        self.assertEqual((first / "runtime/shared.hpp").read_text(), "fork\n")
        self.assertFalse((first / "runtime/shared.hpp").is_symlink())
        self.assertEqual((first / "server/server.py").read_text(), "fork\n")
        self.assertEqual((first / "Makefile").read_text(), "all:; @echo fork\n")
        self.assertEqual((first / ".venv").readlink(), self.root / ".venv")
        self.assertEqual((first / "install/models").readlink(), self.root / "install/models")
        (first / "build/splash").write_text("binary")
        self.assertEqual(prepare_view(self.root), first)
        self.assertEqual((first / "build/splash").read_text(), "binary")

        (self.root / "lora/runtime/shared.hpp").unlink()
        second = prepare_view(self.root)
        self.assertNotEqual(first, second)
        self.assertEqual((second / "runtime/shared.hpp").read_text(), "original\n")
        self.assertEqual((first / "runtime/shared.hpp").read_text(), "fork\n")
        self.assertEqual((first / "build/splash").read_text(), "binary")
        self.assertEqual((self.root / "build/lora-engine/source").resolve(), second)

    def test_concurrent_publishers_share_complete_generation(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(prepare_view, [self.root] * 4))
        self.assertTrue(all(path == results[0] for path in results))
        self.assertEqual((results[0] / "runtime/shared.hpp").read_text(), "fork\n")

    def test_refuses_to_replace_non_view(self):
        path = self.root / "build/lora-engine/source"
        path.mkdir(parents=True)
        (path / "important").write_text("keep")
        with self.assertRaises(FileExistsError):
            prepare_view(self.root)
        self.assertEqual((path / "important").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
