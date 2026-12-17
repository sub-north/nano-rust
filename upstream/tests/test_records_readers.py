# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""records.read_object and records.file_sha256: what the places that call them rely on, in rows."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import records


class SharedReaderTests(unittest.TestCase):
    def test_the_contract_in_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root, default, long = Path(directory), object(), "x" * (2 * 1024 * 1024)
            for name, data, expected in (
                    ("object", b'{"a": [1, "caf\xc3\xa9"]}', {"a": [1, "café"]}),
                    ("large", b'{"a": "' + long.encode() + b'"}', {"a": long}),  # no bound
                    ("list", b"[1]", default), ("null", b"null", default), ("text", b'"x"', default),
                    ("cut", b"{", default), ("empty", b"", default), ("latin-1", b'{"a": "\xe9"}', default)):
                (root / name).write_bytes(data)
                self.assertEqual(records.read_object(root / name, default), expected, name)
            (root / "link").symlink_to(root / "object")  # a link is followed
            self.assertEqual(records.read_object(root / "link", default), {"a": [1, "café"]})
            empty = {}
            self.assertIs(records.read_object(root / "absent", empty), empty)  # the default itself, no copy
            self.assertIs(records.read_object(root, default), default)  # a directory: an OSError
            self.assertRaises(TypeError, records.read_object, None, default)  # what is no path leaves
            with patch.object(Path, "read_text", return_value="{}") as read:  # UTF-8 by name, not the locale's
                records.read_object(root / "object", default)
            read.assert_called_once_with(encoding="utf-8")
            for name in ("object", "empty", "large", "link"):
                whole = hashlib.sha256((root / name).read_bytes()).hexdigest()
                self.assertEqual(records.file_sha256(root / name), whole, name)
            self.assertRaises(FileNotFoundError, records.file_sha256, root / "absent")
            self.assertRaises(IsADirectoryError, records.file_sha256, root)
