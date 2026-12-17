# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pinned tokenizer counts with no network and no cache: its vocabulary ships with nanolize.

tiktoken fetches the rank file of an encoding on first use and keeps it in a cache directory. An
author's session is told not to use the network and starts with an empty temporary directory, so
every test here refuses any connection and gives tiktoken an empty cache directory.
"""
import hashlib
import os
import socket
import tempfile
import threading
import tomllib
import unittest
from importlib.resources import files
from pathlib import Path
from unittest import mock

import requests
import tiktoken
import tiktoken.load
import tiktoken.registry
from tiktoken_ext import openai_public

from nanolize import code_size

ROOT = Path(__file__).resolve().parents[1]
# Where tiktoken 0.12.0 fetches the rank file from; its cache names the copy by the SHA-1 of this address.
ADDRESS = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
SAMPLE = "def run(value):\n    return value * 2\n"


def refused(*_, **__):
    raise AssertionError("the tokenizer tried to use the network")


class Offline(unittest.TestCase):
    """No connection can be made, tiktoken's cache directory is empty, and no encoder is built yet."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name)
        self.cache = self.top / "cache"
        self.cache.mkdir()
        code_size._tokenizer.cache_clear()  # an encoder another test built is no evidence
        self.addCleanup(code_size._tokenizer.cache_clear)
        for patch in (mock.patch.dict(os.environ, {"TIKTOKEN_CACHE_DIR": str(self.cache)}),
                      mock.patch.object(socket.socket, "connect", refused),
                      mock.patch.object(socket.socket, "connect_ex", refused),
                      mock.patch.object(socket, "create_connection", refused),
                      mock.patch.object(socket, "getaddrinfo", refused),
                      mock.patch.object(requests.Session, "request", refused)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("DATA_GYM_CACHE_DIR", None)  # restored with the rest by the first patch


class OfflineTokenizerTests(Offline):
    def test_the_shipped_vocabulary_is_the_pinned_one(self):
        shipped = files("nanolize").joinpath(*code_size.RANKS)
        data = shipped.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), code_size.TOKENIZER["ranks_sha256"])
        self.assertEqual((len(data), data.count(b"\n"), data.count(b"\r")), (1681126, 100256, 0))
        self.assertEqual(code_size.RANKS, ("tokenizer", code_size.TOKENIZER["encoding"] + ".tiktoken"))

    def test_git_hands_the_vocabulary_out_byte_for_byte(self):
        attributes = (ROOT / ".gitattributes").read_text().split("\n")
        self.assertIn("src/nanolize/" + "/".join(code_size.RANKS) + " binary", attributes)

    def test_the_vocabulary_is_declared_package_data(self):
        declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["nanolize"]
        shipped = {"tokenizer/" + path.name for path in (ROOT / "src/nanolize/tokenizer").iterdir() if path.is_file()}
        self.assertEqual(shipped, {"tokenizer/cl100k_base.tiktoken", "tokenizer/README.md"})
        self.assertLessEqual(shipped, set(declared))

    def test_counting_needs_no_network_and_no_cache(self):
        before, registered = dict(os.environ), dict(tiktoken.registry.ENCODINGS)
        encoder = code_size._tokenizer()
        self.assertEqual(encoder.encode_ordinary("hello world"), [15339, 1917])
        self.assertEqual(len(encoder.encode_ordinary(SAMPLE)), 11)
        # special_tokens "ordinary_text": a file that spells a special token holds its characters, not the token.
        self.assertEqual(encoder.encode_ordinary("<|endoftext|>"), [27, 91, 8862, 728, 428, 91, 29])
        (self.top / "repository").mkdir()
        (self.top / "repository/core.py").write_text(SAMPLE)
        (self.top / "repository/labels.txt").write_text("hello world")
        measured = code_size.measure_code_size(self.top / "repository")
        self.assertEqual((measured["source_tokens"], measured["configuration_tokens"], measured["complete"]), (11, 2, True))
        self.assertEqual(measured["tokenizer"], code_size.TOKENIZER)
        # Nothing was fetched into the cache, and the process is as it was: its environment, and tiktoken's
        # own registry and loader (another caller of tiktoken in this process gets what it always got).
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual((dict(os.environ), dict(tiktoken.registry.ENCODINGS)), (before, registered))
        self.assertIs(openai_public.load_tiktoken_bpe, tiktoken.load.load_tiktoken_bpe)

    def test_the_encoder_is_tiktokens_own_cl100k_base(self):
        ours = code_size._tokenizer()
        # tiktoken's own way to the encoding, over the same bytes: its cache holds the file under the
        # name it gives the address, so it builds the encoder as after a download, and fetches nothing.
        (self.cache / hashlib.sha1(ADDRESS.encode()).hexdigest()).write_bytes(
            files("nanolize").joinpath(*code_size.RANKS).read_bytes())
        with mock.patch.dict(tiktoken.registry.ENCODINGS, clear=True):
            theirs = tiktoken.get_encoding(code_size.TOKENIZER["encoding"])
        self.assertIsNot(ours, theirs)
        self.assertEqual((ours.name, ours.n_vocab, ours.max_token_value), (theirs.name, theirs.n_vocab, theirs.max_token_value))
        self.assertEqual((ours._pat_str, ours._special_tokens), (theirs._pat_str, theirs._special_tokens))
        self.assertEqual(ours._mergeable_ranks, theirs._mergeable_ranks)
        for text in (SAMPLE, (ROOT / "src/nanolize/code_size.py").read_text(), "naïve café 中文 🙂\r\n\tx = 'it''s'  \n\n",
                     "<|endoftext|><|fim_prefix|> 12345678 it's we'll"):
            self.assertEqual(ours.encode_ordinary(text), theirs.encode_ordinary(text))

    def test_builders_in_several_threads_get_the_same_counts(self):
        counts = []
        threads = [threading.Thread(target=lambda: counts.append(len(code_size._tokenizer().encode_ordinary(SAMPLE))))
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(counts, [11] * 4)
        self.assertIs(openai_public.load_tiktoken_bpe, tiktoken.load.load_tiktoken_bpe)


class BrokenVocabularyTests(Offline):
    """A vocabulary that is missing or altered is an error that names the file; nothing is fetched instead."""

    def package(self, data=None):
        """A stand-in for the installed package directory, holding ``data`` as its rank file (none: no file)."""
        package = self.top / "package"
        (package / "tokenizer").mkdir(parents=True)
        if data is not None:
            (package / "tokenizer" / code_size.RANKS[1]).write_bytes(data)
        patch = mock.patch.object(code_size, "files", lambda name: package)
        patch.start()
        self.addCleanup(patch.stop)
        return str(package / "tokenizer" / code_size.RANKS[1])

    def test_a_missing_vocabulary_is_named_and_nothing_is_downloaded(self):
        path = self.package()
        with self.assertRaises(RuntimeError) as raised:
            code_size._tokenizer()
        self.assertIn("cannot be read: " + path, str(raised.exception))
        self.assertIn("no fallback tokenizer is allowed", str(raised.exception))
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_an_altered_vocabulary_is_refused_by_its_digest(self):
        good = files("nanolize").joinpath(*code_size.RANKS).read_bytes()
        for label, data in (("another line ending", good.replace(b"\n", b"\r\n")), ("cut short", good[:-12]), ("empty", b"")):
            with self.subTest(label):
                path = self.package(data)
                with self.assertRaises(RuntimeError) as raised:
                    code_size._tokenizer()
                self.assertIn("is not the pinned one: " + path + " has SHA-256 " + hashlib.sha256(data).hexdigest()
                              + ", expected " + code_size.TOKENIZER["ranks_sha256"], str(raised.exception))
                (self.top / "package" / "tokenizer" / code_size.RANKS[1]).unlink()
                (self.top / "package" / "tokenizer").rmdir()
                (self.top / "package").rmdir()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_a_measurement_fails_rather_than_count_with_something_else(self):
        self.package(b"IQ== 0\n")
        (self.top / "repository").mkdir()
        (self.top / "repository/core.py").write_text(SAMPLE)
        with self.assertRaisesRegex(RuntimeError, "not the pinned one"):
            code_size.measure_code_size(self.top / "repository")
        # A reader that only adds what carried files hold says nothing instead of a wrong number.
        self.assertIsNone(code_size.carried_tokens(self.top / "repository", {"excluded_files": {
            "core.py": {"category": "carried", "sha256": hashlib.sha256(SAMPLE.encode()).hexdigest(), "bytes": len(SAMPLE)}}}))

    def test_another_tiktoken_than_the_pinned_one_is_refused(self):
        with mock.patch.object(code_size, "version", lambda name: "0.13.0"):
            with self.assertRaisesRegex(RuntimeError, r"requires tiktoken==0\.12\.0"):
                code_size._tokenizer()


if __name__ == "__main__":
    unittest.main()
