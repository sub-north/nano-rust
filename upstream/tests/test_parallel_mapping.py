# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The report mapping in a merge of candidates' parts and in a parallel group's split.

Every real author writes nanolize-report-mapping.json at the top of its drafts: which files it wrote
for which capability, beside what it found there. The offline authors of the other test modules do
not, so nothing showed what a merge makes of that file: requests of a split that wrote different
files each changed the mapping, the merge took it for a path the earlier request keeps, and every
later request was written again by one author after the other (seen in a real run with parallel
mode on: `conflicts: [{path: nanolize-report-mapping.json, kept: 1, dropped: [2]}]`, `rerun: [2]`).

- A merge never copies the mapping for a part that names its files by changed_since, and never
  lists it as a conflict or as deleted: it combines the parts' mappings into the drafts' own.
- Each part adds the entries its candidate's mapping holds beyond the mapping of the candidate it
  started from; an entry is added once, a file only when the merged drafts hold it, none is removed.
- A file two requests really both changed is a conflict as before: the earlier request keeps it and
  the later one is written again.

The authors here are test_parallel_agents' offline author, which also writes the mapping as a real
one does.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_parallel_agents as parallel
from nanolize import execution, rewrite
from nanolize.job_tools import authoring
from nanolize.strategies import advice

NAME = rewrite.REPORT_MAPPING
# What a real author does with the mapping: it reads the one it finds and adds the files it wrote, each under its
# capability. "more" writes a third file; "ghost" maps a file it did not write; "targets" names a check's target;
# "nomap" leaves no mapping and "badmap" one that is none.
MAPPING = """mapping = root / 'nanolize-report-mapping.json'
value = json.loads(mapping.read_text()) if mapping.exists() else {'schema_version': 1, 'capabilities': {}}
if 'more' in actions: (root / 'more.py').write_text('LIMIT = 3\\n')
for action, capability, name in (('good', 'core', 'core.py'), ('bad', 'core', 'core.py'), ('util', 'helper', 'util.py'),
                                 ('more', 'more', 'more.py'), ('ghost', 'ghost', 'ghost.py')):
    if action in actions and name not in value['capabilities'].setdefault(capability, []):
        value['capabilities'][capability].append(name)
if 'targets' in actions: value.setdefault('check_targets', {}).setdefault('suite', []).append('helper')
if 'nomap' in actions: mapping.unlink(missing_ok=True)
elif 'badmap' in actions: mapping.write_text('{ no mapping')
else: mapping.write_text(json.dumps(value))
"""


class Job(parallel.Job):
    """test_parallel_agents' controller job whose authors also write the report mapping."""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(parallel, "RUNNER", parallel.RUNNER + MAPPING))

    def mapping(self, candidate_id=None):
        """The report mapping a candidate's archive holds (the drafts' own without an id); None without one."""
        root = self.job_dir / "candidates" / candidate_id if candidate_id else self.job_dir / "authoring"
        return json.loads((root / NAME).read_text()) if (root / NAME).is_file() else None

    def reported(self):
        """The mapping the job keeps for its report: the one of the candidate it integrated last."""
        return execution._read(self.job_dir / "report-mapping.json")["mapping"]

    def split_line(self):
        return [op for op in self.job_state().history if op["tool"] == "run_parallel_agents"][-1]


class SplitTests(Job, unittest.TestCase):
    def test_a_split_combines_the_authors_mappings_and_writes_no_request_again_for_them(self):
        self.start(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        base = self.candidate("good")
        self.assertEqual(self.mapping(base), {"schema_version": 1, "capabilities": {"core": ["core.py"]}})
        split = self.group("split", "util", "more")
        # Each request wrote its own file and added it to the mapping it found: no path was lost, none is written again.
        self.assertEqual((split["outcome"], split["conflicts"], split["rerun"], split["deleted"]), ("done", [], [], []))
        first, second = (entry["candidate_id"] for entry in split["requests"])
        self.assertEqual((self.mapping(first)["capabilities"], self.mapping(second)["capabilities"]),
                         ({"core": ["core.py"], "helper": ["util.py"]}, {"core": ["core.py"], "more": ["more.py"]}))
        combined = {"schema_version": 1, "capabilities": {"core": ["core.py"], "helper": ["util.py"], "more": ["more.py"]}}
        self.assertEqual((self.mapping(split["candidate_id"]), self.mapping(), self.reported()), (combined,) * 3)
        # The mapping is no file a request copied; each copied the one file it wrote.
        self.assertEqual([part["files"] for part in split["merge"]["parts"]], [1, 1])
        self.assertEqual(sorted(self.drafts()), ["core.py", "more.py", NAME, "util.py"])
        # A split whose line was never written (its worker died after the merge was sealed) is read the same way.
        self.assertEqual(advice._sealed_split(self.job_state(), {**self.split_line(), "status": "stopped", "result": None},
                                              2)["rerun"], [])

    def test_a_first_split_without_a_base_combines_them_too(self):
        self.start(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        split = self.group("split", "good", "util")  # no candidate yet: each request's part names all its files
        self.assertEqual((split["outcome"], split["conflicts"], split["rerun"]), ("done", [], []))
        self.assertEqual(self.mapping(split["candidate_id"]),
                         {"schema_version": 1, "capabilities": {"core": ["core.py"], "helper": ["util.py"]}})
        self.assertEqual([part["files"] for part in split["merge"]["parts"]], [1, 1])

    def test_a_file_two_requests_both_changed_is_still_a_conflict_and_the_later_request_is_written_again(self):
        self.start(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        split = self.group("split", "bad", "good util more")  # both write core.py, with other bytes
        self.assertEqual((split["outcome"], split["conflicts"], split["rerun"]),
                         ("partial", [{"path": "core.py", "kept": 1, "dropped": [2]}], [2]))
        # What the later request wrote beside the lost file is merged, with its entries of the mapping.
        self.assertEqual((sorted(self.drafts()), self.mapping(split["candidate_id"])["capabilities"]),
                         (["core.py", "more.py", NAME, "util.py"],
                          {"core": ["core.py"], "helper": ["util.py"], "more": ["more.py"]}))
        self.assertEqual(advice._sealed_split(self.job_state(), {**self.split_line(), "status": "stopped", "result": None},
                                              2)["rerun"], [2])

    def test_only_what_a_request_added_to_a_mapping_that_is_one_is_combined(self):
        self.start(parallel={"enabled": True, "max_agents": 2}, max_attempts=6)
        self.candidate("good")
        split = self.group("split", "util badmap", "more targets ghost", "bad nomap")
        self.assertEqual((split["outcome"], split["conflicts"], split["rerun"]), ("done", [], []))
        # The first request's file is no mapping and the third left none: they add nothing, and nothing is lost by
        # it. The second adds its file and its check target; the file it mapped and did not write is left out.
        self.assertEqual(self.mapping(split["candidate_id"]),
                         {"schema_version": 1, "capabilities": {"core": ["core.py"], "more": ["more.py"]},
                          "check_targets": {"suite": ["helper"]}})
        self.assertEqual(sorted(self.drafts()), ["core.py", "more.py", NAME, "util.py"])


class MergeTests(Job, unittest.TestCase):
    def test_parts_by_changed_since_no_longer_overlap_in_the_mapping(self):
        self.start(max_attempts=6)
        base = self.candidate("good")
        first = self.candidate("util")
        self.call("restore_candidate", candidate_id=base, reason="Back to the base")
        second = self.candidate("more")
        parts = [{"candidate_id": first, "changed_since": base}, {"candidate_id": second, "changed_since": base}]
        merged = self.call("merge_candidate_parts", parts=parts, reason="Both")  # on_conflict refuse, the default
        self.assertEqual((merged["outcome"], merged["deleted"], [part["files"] for part in merged["parts"]]),
                         ("done", [], [1, 1]))
        # The drafts held the second's files; the first adds its file and its entry.
        self.assertEqual(self.mapping(merged["candidate_id"]),
                         {"schema_version": 1, "capabilities": {"core": ["core.py"], "more": ["more.py"], "helper": ["util.py"]}})
        self.assertEqual(self.reported(), self.mapping(merged["candidate_id"]))

    def test_a_part_that_names_the_mapping_among_its_paths_copies_it_as_its_candidate_holds_it(self):
        self.start(max_attempts=6)
        self.candidate("good")
        first = self.candidate("util")
        self.candidate("more")
        merged = self.call("merge_candidate_parts", reason="The first's mapping",
                           parts=[{"candidate_id": first, "paths": [NAME]}])
        self.assertEqual((merged["outcome"], merged["parts"][0]["files"]), ("done", 1))
        self.assertEqual(self.mapping(merged["candidate_id"])["capabilities"], {"core": ["core.py"], "helper": ["util.py"]})
        # Named by paths without it, a part brings the entries of the files it names and no other.
        again = self.call("merge_candidate_parts", reason="The helper", parts=[{"candidate_id": first, "paths": ["util.py"]}])
        self.assertEqual((again["outcome"], self.mapping()["capabilities"]),
                         ("done", {"core": ["core.py"], "helper": ["util.py"]}))


class MappingTests(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as base:
            if text is not None:
                (Path(base) / NAME).write_text(text)
            return authoring.report_mapping(base)

    def test_a_file_that_is_no_mapping_takes_no_part(self):
        self.assertEqual(self.read('{"schema_version": 1, "capabilities": {"core": ["core.py"]}}'),
                         {"capabilities": {"core": ["core.py"]}, "check_targets": {}})
        for text in (None, "{ no mapping", "[]", '{"schema_version": 2, "capabilities": {}}',
                     '{"schema_version": true, "capabilities": {}}', '{"schema_version": 1, "capabilities": []}',
                     '{"schema_version": 1, "capabilities": {"core": "core.py"}}',
                     '{"schema_version": 1, "capabilities": {"core": [1]}}',
                     '{"schema_version": 1, "capabilities": {}, "check_targets": []}'):
            self.assertIsNone(self.read(text), text)

    def test_the_mapping_is_no_file_of_a_part(self):
        self.assertEqual(authoring.merged_files(["core.py", NAME, "pkg/" + NAME]), ["core.py", "pkg/" + NAME])


if __name__ == "__main__":
    unittest.main()
