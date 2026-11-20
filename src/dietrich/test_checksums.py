"""Checksum compatibility with Python versions lacking hashlib.file_digest."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .checksums import file_checksum


class ChecksumTests(unittest.TestCase):
    def test_empty_and_multichunk_files_without_file_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.bin"
            with patch.dict(vars(hashlib)):
                vars(hashlib).pop("file_digest", None)
                self.assertFalse(hasattr(hashlib, "file_digest"))
                for contents in (b"", b"dataset", bytes(range(256)) * 8193):
                    path.write_bytes(contents)
                    for algorithm in ("md5", "sha256"):
                        with self.subTest(length=len(contents), algorithm=algorithm):
                            expected = hashlib.new(algorithm, contents).hexdigest()
                            self.assertEqual(file_checksum(path, algorithm), expected)


if __name__ == "__main__":
    unittest.main()
