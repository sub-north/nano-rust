# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which candidate a save that did not return had sealed (advice.sealed_saves), read from a journal alone.

A save seals its candidate before its journal line is written, so a worker killed in between leaves a
candidate that only the state head names. The mainline gives such a candidate to the save that made it.
An import of a pair's draft seals a candidate the same way, made "by author" too; it is the import's.
"""
import unittest

from nanolize.job_tools import ledger
from nanolize.strategies import advice


def line(tool, status="ok", *candidates):
    return {"tool": tool, "status": status, "seq": 1, "caller": "strategy:fixed",
            "artifacts": [{"id": "candidate-" + str(number), "kind": "candidate", "sha256": "0" * 64}
                          for number in candidates]}


def progress(*numbers):
    """A state head that holds the records of the candidates ``numbers``."""
    return {ledger.HEAD: {"records": {"candidate-" + str(number): "0" * 64 for number in numbers}}}


AUTHOR = {"by": "author", "mode": "initial"}
IMPORTED = {**AUTHOR, "draft": {"job_id": "d" * 32}}


class SealedSavesTests(unittest.TestCase):
    def found(self, history, made, *numbers):
        return advice.sealed_saves(history, progress(*numbers), lambda item: made[item["id"]])

    def test_a_save_that_did_not_return_is_given_the_candidate_only_the_state_head_names(self):
        history = [line("run_agent"), line("save_candidate", "interrupted")]
        self.assertEqual(self.found(history, {"candidate-1": AUTHOR}, 1), {1: "candidate-1"})
        # One that sealed nothing has none, and a candidate a line names is that line's.
        self.assertEqual(self.found(history, {}), {})
        named = [line("save_candidate", "ok", 1), line("run_agent"), line("save_candidate", "interrupted")]
        self.assertEqual(self.found(named, {"candidate-1": AUTHOR, "candidate-2": AUTHOR}, 1, 2), {2: "candidate-2"})

    def test_the_candidate_of_an_import_that_did_not_return_is_not_a_later_saves(self):
        # The import of a pair's draft was killed after it sealed candidate-1, and later a save was killed
        # after it sealed candidate-2. Before: the save was given candidate-1, the import's.
        history = [line("import_draft", "interrupted"), line("run_agent"), line("save_candidate", "interrupted")]
        made = {"candidate-1": IMPORTED, "candidate-2": AUTHOR}
        self.assertEqual(self.found(history, made, 1, 2), {2: "candidate-2"})
        # A save that sealed nothing after such an import has no candidate (before: the import's).
        self.assertEqual(self.found(history, made, 1), {})


if __name__ == "__main__":
    unittest.main()
