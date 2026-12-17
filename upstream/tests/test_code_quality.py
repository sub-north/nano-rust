# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The size total cannot tell deleted documentation from simplified code; these numbers can."""
import tempfile
import unittest
from pathlib import Path

from nanolize import code_quality, code_size

ORIGINAL = '''"""Module docstring."""
# a comment that explains why


def area(width, height):
    """Return the area of a rectangle."""
    return width * height


def _private(value):
    return value


class Box:
    """A box."""

    def scale(self, factor):
        return factor
'''
STRIPPED = '''def area(width, height):
    return width * height


def _private(value):
    return value


class Box:
    def scale(self, factor):
        return factor
'''


class CodeQualityTests(unittest.TestCase):
    def measure(self, files, original=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "candidate"
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            before = None
            if original is not None:
                before = Path(directory) / "original"
                for name, text in original.items():
                    (before / name).parent.mkdir(parents=True, exist_ok=True)
                    (before / name).write_text(text)
            encoder = code_size._tokenizer()
            inventory = {name: {"tokens": len(encoder.encode_ordinary(text))} for name, text in files.items()}
            return code_quality.measure_quality(root, inventory, encoder, before)

    def test_deleting_documentation_leaves_the_code_tokens_unchanged(self):
        documented, stripped = self.measure({"pkg/box.py": ORIGINAL}), self.measure({"pkg/box.py": STRIPPED})
        self.assertEqual(documented["composition"]["python_code_tokens"], stripped["composition"]["python_code_tokens"])
        self.assertGreater(documented["composition"]["python_docstring_tokens"], 0)
        self.assertGreater(documented["composition"]["python_comment_tokens"], 0)
        self.assertEqual(stripped["composition"]["python_docstring_tokens"], 0)

    def test_lines_are_counted_as_the_parser_counts_them(self):
        # Before: lines were split wherever str.splitlines splits (a form feed, a line separator in
        # a string, a next-line character in a comment), so every docstring and comment after such a
        # character was cut out of the wrong line: documentation was counted as code and code was lost.
        encoder = code_size._tokenizer()
        plain = code_quality.python_composition(ORIGINAL, encoder)
        bare = code_quality.python_composition(STRIPPED, encoder)
        self.assertEqual(plain["code_tokens"], bare["code_tokens"])
        variants = {
            "a form feed between definitions": ORIGINAL.replace("\n\n\ndef area", "\n\x0c\n\ndef area"),
            "a line separator inside a string": ORIGINAL.replace('docstring."""\n', 'docstring."""\nSEPARATOR = "a\u2028b"\n'),
            "a next-line character in a comment": ORIGINAL.replace("explains why", "explains\x85why"),
            "carriage return and line feed": ORIGINAL.replace("\n", "\r\n"),
            "carriage returns alone": ORIGINAL.replace("\n", "\r"),
        }
        for name, text in variants.items():
            with self.subTest(name):
                found = code_quality.python_composition(text, encoder)
                self.assertEqual(found["docstring_tokens"], plain["docstring_tokens"])
                self.assertEqual(found["documented"], plain["documented"])
                extra = 'SEPARATOR = "a\u2028b"\n' if "separator" in name else ""
                self.assertEqual(found["code_tokens"], code_quality.python_composition(extra + STRIPPED, encoder)["code_tokens"])
                self.assertGreater(found["comment_tokens"], 0)

    def test_documentation_counts_public_definitions_only(self):
        documented, stripped = self.measure({"pkg/box.py": ORIGINAL}), self.measure({"pkg/box.py": STRIPPED})
        self.assertEqual(documented["documentation"], {"public_definitions": 3, "documented": 2, "documented_percent": 66.7})
        self.assertEqual(stripped["documentation"]["documented_percent"], 0.0)

    def test_a_large_literal_table_is_data_not_code(self):
        table = "TABLE = [" + ", ".join(f'{{"id": {i}, "name": "category {i}"}}' for i in range(400)) + "]\n"
        measured = self.measure({"pkg/data.py": table + "def lookup(i):\n    return TABLE[i]\n"})
        self.assertGreater(measured["composition"]["python_data_literal_tokens"], code_quality.DATA_LITERAL_TOKENS)
        self.assertLess(measured["composition"]["python_code_tokens"], 40)

    def test_the_rewrite_share_compares_files_at_the_same_path(self):
        measured = self.measure({"pkg/box.py": STRIPPED, "pkg/new.py": "x = 1\n"}, original={"pkg/box.py": ORIGINAL})
        self.assertEqual(measured["rewrite"]["files_at_an_original_path"], 1)
        self.assertEqual(measured["rewrite"]["unchanged_percent"], 100.0)  # the original minus its documentation
        rewritten = STRIPPED.replace("return width * height", "return height * width")
        self.assertLess(self.measure({"pkg/box.py": rewritten}, original={"pkg/box.py": ORIGINAL})["rewrite"]["unchanged_percent"], 100.0)

    def test_a_docstring_on_the_line_of_its_definition_leaves_the_definition(self):
        one_line = 'def area(width, height): """Return the area."""; return width * height\n'
        measured = self.measure({"pkg/box.py": one_line})
        self.assertGreater(measured["composition"]["python_code_tokens"], 8)
        self.assertEqual(measured["documentation"]["documented"], 1)

    def test_public_follows_all_and_skips_what_is_nested_or_private(self):
        text = ('__all__ = ["shown"]\n\ndef shown():\n    def inner():\n        return 1\n    return inner\n\n'
                'def hidden():\n    return 2\n\nclass _Private:\n    def method(self):\n        return 3\n')
        self.assertEqual(self.measure({"pkg/m.py": text})["documentation"]["public_definitions"], 1)

    def test_other_text_and_unparsable_python_count_as_code(self):
        measured = self.measure({"config.yaml": "a: 1\n", "bad.py": "def broken(:\n"})
        self.assertEqual(measured["composition"]["python_files"], 0)
        self.assertEqual(measured["composition"]["unparsed_python_files"], 1)
        self.assertEqual(measured["composition"]["code_tokens"], measured["composition"]["other_tokens"])


if __name__ == "__main__":
    unittest.main()
