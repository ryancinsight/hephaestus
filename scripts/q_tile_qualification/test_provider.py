"""Exercise actual immutable Atlas checkout and process helpers, no Rust build."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from .process import git, load_provider, source


class ProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provider_root = Path(os.environ["Q_TILE_ATLAS_TEST_ROOT"])
        cls.provider, cls.strict = load_provider(cls.provider_root)

    def fixture(self, directory: str) -> tuple[Path, str]:
        root = Path(directory).resolve()
        git(root, "init", "-q")
        (root / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
        (root / "Cargo.lock").write_text("version = 4\n", encoding="utf-8")
        (root / ".gitignore").write_text(".cargo/\n", encoding="utf-8")
        git(root, "add", ".")
        git(root, "-c", "user.name=Source Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "fixture")
        git(root, "remote", "add", "origin", "https://github.com/ryancinsight/hephaestus.git")
        return root, git(root, "rev-parse", "HEAD").decode().strip()

    def test_hidden_tracked_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, sha = self.fixture(tmp)
            self.assertEqual(source(root, sha, self.strict)["head"], sha)
            git(root, "update-index", "--assume-unchanged", "Cargo.toml")
            (root / "Cargo.toml").write_text("[workspace]\nresolver = \"1\"\n")
            self.assertEqual(git(root, "status", "--porcelain"), b"")
            with self.assertRaises(ValueError):
                source(root, sha, self.strict)

    def test_ignored_cargo_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, sha = self.fixture(tmp)
            self.assertEqual(source(root, sha, self.strict)["head"], sha)
            (root / ".cargo").mkdir()
            (root / ".cargo/config.toml").write_text('[build]\nrustflags = ["--cfg", "fake"]\n')
            self.assertEqual(git(root, "status", "--porcelain"), b"")
            with self.assertRaises(ValueError):
                source(root, sha, self.strict)

    def test_ambient_selection_and_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, sha = self.fixture(tmp)
            with patch.dict(os.environ, {"GIT_GRAFT_FILE": "/nonexistent"}):
                with self.assertRaises(ValueError):
                    source(root, sha, self.strict)
            git(root, "remote", "set-url", "origin", "https://github.com/foreign/other.git")
            with self.assertRaises(ValueError):
                source(root, sha, self.strict)

    def test_exact_loaded_process(self):
        result = self.provider.run([sys.executable, "-c", "print('provider-smoke')"],
                                   timeout=5, stdout_limit=128, stderr_limit=128)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"provider-smoke\n")
        with self.assertRaises(self.provider.ProcessTreeOutputLimit):
            self.provider.run([sys.executable, "-c", "print('x'*4096)"], timeout=5,
                              stdout_limit=32, stderr_limit=128)
        with self.assertRaises(ValueError):
            load_provider(self.provider_root)


if __name__ == "__main__":
    unittest.main()
