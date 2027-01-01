"""Direct fail-closed controls over the diagnostic overlay allowlist."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qualify_q_tile import OVERLAY_ADDED, OVERLAY_CRITICAL, OVERLAY_MODIFIED, QR, verify_overlay


class OverlayTests(unittest.TestCase):
    def test_exact_scope(self):
        def names(extra=()):
            entries = [(s, p) for s, paths in (("M", OVERLAY_MODIFIED), ("A", OVERLAY_ADDED))
                       for p in paths] + list(extra)
            return ("\0".join(x for row in entries for x in row) + "\0").encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate, portable = root / "candidate", root / "portable"
            def hashes(path):
                return (OVERLAY_MODIFIED | OVERLAY_CRITICAL).get(str(path.relative_to(
                    candidate if path.is_relative_to(candidate) else portable)), "same")
            with patch("qualify_q_tile.git", return_value=names()), patch("qualify_q_tile.digest", side_effect=hashes):
                verify_overlay(candidate, "candidate", portable)
            for extra in ((("M", "Cargo.lock"),), (("M", str(QR / "accumulate.rs")),),
                          (("A", next(iter(OVERLAY_ADDED))),)):
                with patch("qualify_q_tile.git", return_value=names(extra)), self.assertRaises(ValueError):
                    verify_overlay(candidate, "candidate", portable)
            with patch("qualify_q_tile.git", return_value=names()), patch("qualify_q_tile.digest", return_value="wrong"), self.assertRaises(ValueError):
                verify_overlay(candidate, "candidate", portable)
            for relative in OVERLAY_CRITICAL:
                def altered(path):
                    return "wrong" if path == candidate / relative else hashes(path)
                with self.subTest(added_source=relative), patch("qualify_q_tile.git", return_value=names()), patch("qualify_q_tile.digest", side_effect=altered), self.assertRaises(ValueError):
                    verify_overlay(candidate, "candidate", portable)


if __name__ == "__main__":
    unittest.main()
