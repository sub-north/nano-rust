# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The selected capabilities are cut into scopes for short author sessions; a controller sees them."""
import copy
import json
import sys
import unittest
import unittest.mock

import test_execution as fixture
import test_next_candidates as candidates
from nanolize import prompts
from nanolize import code_size, execution, scopes
from nanolize.strategies import Step, controller

STEP = Step("compare_behavior", {})  # the step a round would take unasked
# core and extra as one group that is too large for one session, cut by its files into two parts.
PARTS = [{"id": "scope-1", "capabilities": ["core", "extra"], "tokens": 1, "files": ["core.py"], "part": 1, "parts": 2,
          "after": []},
         {"id": "scope-2", "capabilities": ["core", "extra"], "tokens": 1, "files": ["extra.py"], "part": 2, "parts": 2,
          "after": ["scope-1"]}]


def plan(nodes, kept=None, tokens=None, contracts=(), imports=None):
    """nodes: (id, files). tokens: path -> original tokens. imports: the plan's file_imports (path -> the files
    it imports); None for a plan that carries no import table."""
    return {"selection": {"kept": kept or [name for name, _ in nodes]},
            "capabilities": [{"id": name, "files": list(files)} for name, files in nodes],
            "size_measurement": {"inventory": {path: {"tokens": count} for path, count in (tokens or {}).items()}},
            "manifest": {"knowledge": {"contracts": list(contracts)}},
            **({} if imports is None else {"file_imports": imports})}


class PartitionTests(unittest.TestCase):
    def test_scopes_are_bounded_ordered_and_own_disjoint_files(self):
        found = scopes.partition(plan(
            [("app", []), ("config", ["config.py"]), ("boxes", ["boxes.py", "shared.py"]), ("masks", ["masks.py", "shared.py"]),
             ("export", ["export.py"]), ("zoo", ["zoo.py"]), ("retired", ["old.py"])],
            kept=["app", "config", "boxes", "masks", "export", "zoo"],
            tokens={"config.py": 20, "boxes.py": 30, "shared.py": 10, "masks.py": 25, "export.py": 40, "zoo.py": 500, "old.py": 99}),
            max_tokens=100)
        self.assertEqual(found, [
            {"id": "scope-1", "capabilities": ["config", "boxes", "masks"], "tokens": 85, "after": []},  # boxes and masks share a file
            {"id": "scope-2", "capabilities": ["export"], "tokens": 40, "after": []},
            {"id": "scope-3", "capabilities": ["zoo"], "tokens": 500, "after": []}])                      # larger than a scope: its own
        owned = [set(path for name in scope["capabilities"] for path in dict(
            [("config", ["config.py"]), ("boxes", ["boxes.py", "shared.py"]), ("masks", ["masks.py", "shared.py"]),
             ("export", ["export.py"]), ("zoo", ["zoo.py"])])[name]) for scope in found]
        self.assertFalse(owned[0] & owned[1] or owned[0] & owned[2] or owned[1] & owned[2])
        self.assertEqual(scopes.partition(plan([("app", [])])), [])  # nothing owns a file: nothing to cut

    def test_no_scope_precedes_the_scope_of_what_its_capabilities_build_on(self):
        # Before: groups kept the order of their first capability. C shares a file with A, so the
        # scope of A and C came before the scope of B, which is C's parent.
        plan = {"selection": {"kept": ["A", "B", "C", "D"]},
                "capabilities": [{"id": "A", "files": ["x.py"]}, {"id": "B", "files": ["y.py"]},
                                 {"id": "C", "files": ["x.py", "z.py"], "parent": "B"},
                                 {"id": "D", "files": ["w.py"], "depends_on": ["C"]}],
                "size_measurement": {"inventory": {name: {"tokens": 60} for name in ("x.py", "y.py", "z.py", "w.py")}}}
        found = [scope["capabilities"] for scope in scopes.partition(plan, max_tokens=150)]
        self.assertEqual(found, [["B"], ["A", "C"], ["D"]])
        # Capabilities that build on each other in a circle keep the plan's order; nothing is lost.
        plan["capabilities"][1]["depends_on"] = ["D"]
        circular = [scope["capabilities"] for scope in scopes.partition(plan, max_tokens=150)]
        self.assertEqual(sorted(name for scope in circular for name in scope), ["A", "B", "C", "D"])

    def test_a_group_larger_than_a_scope_is_cut_by_its_files_into_parts(self):
        # Change 6.2: capabilities that share files cannot be told apart, so a group of them used to
        # be one scope however large (162,827 tokens in a measured repository, under a limit of 45,000).
        nodes = [("io", ["io.py"]), ("boxes", ["a.py", "b.py", "shared.py"]), ("masks", ["c.py", "d.py", "shared.py"]),
                 ("huge", ["huge.py"])]
        tokens = {"io.py": 30, "a.py": 60, "b.py": 50, "c.py": 40, "d.py": 70, "shared.py": 20, "huge.py": 400}
        contracts = [{"id": "k-a", "capabilities": ["boxes"], "statement": "Original declaration/type inventory for a.py."},
                     {"id": "k-d", "capabilities": ["masks"], "statement": "Original declaration/type inventory for d.py."},
                     {"id": "k-shared", "capabilities": ["boxes", "masks"], "statement": "Inventory for shared.py."},
                     {"id": "k-general", "capabilities": ["boxes"], "statement": "Boxes are axis-aligned."},
                     {"id": "k-details", "capabilities": ["masks"], "statement": "Public resource data.",
                      "details": {"inputs": ["resource_name=c.py"]}},
                     {"id": "k-io", "capabilities": ["io"], "statement": "Inventory for io.py."}]
        whole = plan(nodes, tokens=tokens, contracts=contracts)
        found = scopes.partition(whole, max_tokens=100)
        self.assertEqual(found, [  # a later part builds on the part before it (after)
            {"id": "scope-1", "capabilities": ["io"], "tokens": 30, "after": []},
            {"id": "scope-2", "capabilities": ["boxes", "masks"], "tokens": 60, "part": 1, "parts": 3, "after": []},  # a.py
            {"id": "scope-3", "capabilities": ["boxes", "masks"], "tokens": 90, "part": 2, "parts": 3,                # b.py, c.py
             "after": ["scope-2"]},
            {"id": "scope-4", "capabilities": ["boxes", "masks"], "tokens": 90, "part": 3, "parts": 3,                # d.py, shared.py
             "after": ["scope-3"]},
            {"id": "scope-5", "capabilities": ["huge"], "tokens": 400, "after": []}])                               # one file: indivisible
        self.assertTrue(all(scope["tokens"] <= 100 for scope in found[:4]))
        self.assertNotIn("files", json.dumps(found))  # a scope names no original path
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            parts = [scopes.find(whole, name)["files"] for name in ("scope-2", "scope-3", "scope-4")]
            self.assertEqual(parts, [["a.py"], ["b.py", "c.py"], ["d.py", "shared.py"]])
            self.assertIsNone(scopes.find(whole, "scope-9"))
            # Each part's author gets the records of its files and those that name no file of the group.
            told = [scopes.brief(whole, ["boxes", "masks"], scope=name) for name in ("scope-2", "scope-3", "scope-4")]
            self.assertEqual([item["knowledge_ids"] for item in told],
                             [["k-a", "k-general"], ["k-details", "k-general"], ["k-d", "k-shared", "k-general"]])
            # A part's own records come first, so a long list of general records never crowds them out
            # (before: every part of a group with over 200 general records got the same 200 ids).
            many = [{"id": "g%d" % index, "capabilities": ["boxes"], "statement": "A general rule."}
                    for index in range(scopes.MAX_KNOWLEDGE_IDS + 50)]
            crowded = plan(nodes, tokens=tokens, contracts=many + contracts)
            first = [scopes.brief(crowded, ["boxes", "masks"], scope=name)["knowledge_ids"] for name in ("scope-2", "scope-3", "scope-4")]
            self.assertEqual([ids[:2] for ids in first], [["k-a", "g0"], ["k-details", "g0"], ["k-d", "k-shared"]])
            self.assertEqual(len({tuple(ids) for ids in first}), 3)
            # A part's own records are all listed, however many: a file whose records were cut would be no part's.
            own = [{"id": "own%d" % index, "capabilities": ["boxes"], "statement": "Declaration %d of a.py." % index}
                   for index in range(scopes.MAX_KNOWLEDGE_IDS + 30)]
            whole_part = scopes.brief(plan(nodes, tokens=tokens, contracts=many + own), ["boxes", "masks"], scope="scope-2")
            self.assertEqual(whole_part["knowledge_ids"], [item["id"] for item in own])
            self.assertEqual(whole_part["omitted_knowledge_ids"], len(many))
            self.assertEqual([(item["scope"], item["part"], item["parts"]) for item in told],
                             [("scope-2", 1, 3), ("scope-3", 2, 3), ("scope-4", 3, 3)])
            self.assertIn("part 2 of 3", told[1]["rule"])
            # Which files are the part's is said where the original's files are lent (source_reference.part).
            self.assertIn("the original files that .nanolize-rewrite/reference.json names under part", told[1]["rule"])
            self.assertIn("the calls for the other parts write what those implement", told[1]["rule"])
            # Where that index names no part (none of the part's files could be lent), the rule says what then.
            self.assertIn("Where reference.json names no part", told[1]["rule"])
            # The division is the first draft's. A repair, an optimization or a review that names a part's scope
            # is for the scope's capabilities, whichever file what it deals with is in: before, it read that the
            # other parts' files were not its to write.
            later = scopes.brief(whole, ["boxes", "masks"], scope="scope-3", drafting=False)
            self.assertEqual((later["rule"], later["scope"], "part" in later), (prompts.text("author.scope.rule"), "scope-3", False))
            self.assertEqual(later["knowledge_ids"], [item["id"] for item in contracts if item["id"] != "k-io"])
            # A scope that is no part of a larger group: the brief as before, with its id.
            whole_scope = scopes.brief(whole, ["io"], scope="scope-1")
            self.assertEqual((whole_scope["knowledge_ids"], whole_scope["scope"], "part" in whole_scope), (["k-io"], "scope-1", False))
            self.assertIn("Leave the files of other capabilities", whole_scope["rule"])

    def test_a_resource_file_beside_a_group_in_parts_is_no_part_s_and_each_part_is_told_who_provides_it(self):
        # A part is source files: a resource beside the group's source (a manual page, a template, a data file) is
        # lent to every part and stands in no part's list. Before: each part read that "the other original files
        # of these capabilities" are written by the calls for the other parts, and no text said who writes a
        # resource. In a probe four of four authors of the part whose module reads the manual page and the
        # completion script left both files out, as the next part's to write.
        from nanolize import source_reference
        whole = plan([("cli", ["pkg/cli.py", "pkg/pages.py"])], tokens={"pkg/cli.py": 60, "pkg/pages.py": 60, "pkg/tool.1": 20},
                     imports={"pkg/cli.py": ["pkg/pages.py"]})
        for path, entry in whole["size_measurement"]["inventory"].items():
            entry["category"] = "source" if path.endswith(".py") else "configuration"
        seal = {"protected_files": [], "frozen_test_modules": []}
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            parts = [scopes.find(whole, name) for name in ("scope-1", "scope-2")]
            told = [source_reference.describe(whole, ["cli"], sealed=seal, scope=name) for name in ("scope-1", "scope-2")]
            rules = [scopes.brief(whole, ["cli"], scope=name)["rule"] for name in ("scope-1", "scope-2")]
        self.assertEqual([part["files"] for part in parts], [["pkg/pages.py"], ["pkg/cli.py"]])
        for index, own in zip(told, (["pkg/pages.py"], ["pkg/cli.py"])):
            self.assertEqual((index["part"]["files"], index["resources"]), (own, ["pkg/tool.1"]))
            self.assertIn("the parts are their original source files, divided", index["part"]["note"])
            self.assertIn("The other source files of these capabilities are here to read", index["part"]["note"])
            self.assertIn("A file listed under resources belongs to no part: where the code of your part or a file the "
                          "job keeps reads or installs it and the workspace does not hold it yet, provide it in this "
                          "call, as use says.", index["part"]["note"])
            # What use says of such a file: at its path, with the original's content.
            self.assertIn("put it into your workspace at its path with the original's content, unchanged", index["use"])
        for rule in rules:
            self.assertIn("The other original source files of these capabilities are lent for reading only: the calls "
                          "for the other parts write what those implement", rule)
            self.assertNotIn("The other original files of these capabilities", rule)
        # Who provides a resource is said once, in the index, beside the list: a part reads its rule and the
        # index's part note in the same call, and for a while both held the sentence, the rule also in a job
        # that lends no resource. Each wording of a part's rule speaks of source files and of nothing else.
        # (A part none of whose own files is lent has no part note: it reads what the index says of a listed
        # file, and its rule holds no contrary sentence.)
        for graph, internal in ((False, False), (True, False), (True, True)):
            others = scopes.rule({"part": 1, "parts": 2}, graph, internal=internal)
            self.assertIn("The other original source files of these capabilities", others)
            self.assertNotIn("resources", others)

    def test_the_count_of_a_part_s_files_passes_over_a_path_it_cannot_look_at(self):
        # The author of an earlier part may leave a directory on the way to a part's file that cannot be
        # searched. The count is a fact for the part's brief and no reason to stop its call: before, the
        # PermissionError of the look ended the step, where the same job went on without the count.
        import os
        import tempfile
        import types
        from pathlib import Path
        from nanolize.job_tools import authoring
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "authoring"
            (root / "sub").mkdir(parents=True)
            (root / "a.py").write_text("A = 1\n", encoding="utf-8")
            (root / "sub" / "b.py").write_text("B = 1\n", encoding="utf-8")
            ctx = types.SimpleNamespace(job_dir=Path(folder), read=lambda name: {})
            part = {"id": "scope-2", "part": 2, "parts": 2, "files": ["a.py", "sub/b.py", "gone.py"]}
            with unittest.mock.patch.object(scopes, "find", return_value=part):
                self.assertEqual(authoring.part_present(ctx, "scope-2"), 2)
                os.chmod(root / "sub", 0)
                try:
                    if os.access(root / "sub" / "b.py", os.F_OK):
                        self.skipTest("this user looks past a directory's mode")
                    self.assertEqual(authoring.part_present(ctx, "scope-2"), 1)
                finally:
                    os.chmod(root / "sub", 0o700)

    def test_a_part_is_told_how_many_of_its_files_are_already_there_and_nothing_of_whether_they_are_finished(self):
        # A fact its caller counts in the call's workspace (job_tools.authoring.part_present), with the words on
        # what the part's work then is. No call is left out for it: every part gets its author.
        nodes = [("io", ["io.py"]), ("boxes", ["a.py", "b.py", "shared.py"]), ("masks", ["c.py", "d.py", "shared.py"])]
        tokens = {"io.py": 30, "a.py": 60, "b.py": 50, "c.py": 40, "d.py": 70, "shared.py": 20}
        whole = plan(nodes, tokens=tokens)
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            self.assertEqual(scopes.find(whole, "scope-3")["files"], ["b.py", "c.py"])
            told = scopes.brief(whole, ["boxes", "masks"], "scope-3", present=1)
            self.assertEqual(told["present"], {"files": 1, "of": 2, "note": prompts.text("author.scope.part_rule.present")})
            for nothing in (0, None):
                self.assertNotIn("present", scopes.brief(whole, ["boxes", "masks"], "scope-3", present=nothing))
            # A scope that is no part of a larger group, a call that names no scope, and a call that writes no
            # first draft (a repair of the scope) are told nothing of the kind.
            self.assertNotIn("present", scopes.brief(whole, ["io"], "scope-1", present=1))
            self.assertNotIn("present", scopes.brief(whole, ["boxes", "masks"], present=1))
            self.assertNotIn("present", scopes.brief(whole, ["boxes", "masks"], "scope-3", present=1, drafting=False))
        self.assertFalse(hasattr(scopes, "written"))  # nothing reads from the files whether a part is finished

    def test_no_record_of_a_large_group_is_told_to_no_part_on_a_graph_contract(self):
        # A graph contract's records name no file, so every part of a group is told the group's records. Before:
        # each part's list was cut at the same 200, so on a group of 320 records 120 were told to no part (and
        # on the plan of a measured run 316 of 516), where each part used to be dealt its own entries uncut.
        files = ["m/a.py", "m/b.py", "m/c.py"]
        interface = ["Public callable m.f%d(x)" % index for index in range(300)]
        records = [{"id": "i-%d" % index, "capabilities": ["model"], "kind": "interface", "statement": entry}
                   for index, entry in enumerate(interface)]
        records += [{"id": "b-%d" % index, "capabilities": ["model"], "kind": "behavior", "statement": "Behavior %d" % index}
                    for index in range(20)]
        whole = {"selection": {"kept": ["model", "other"]},
                 "capabilities": [{"id": "model", "files": files}, {"id": "other", "files": ["o.py"]}],
                 "size_measurement": {"inventory": {**{path: {"tokens": 60} for path in files}, "o.py": {"tokens": 10}}},
                 "manifest": {"capabilities": [{"id": "model", "surface": "external", "interface": interface},
                                               {"id": "other", "surface": "external", "interface": interface[:1]}],
                              "knowledge": {"contracts": records + [
                                  {"id": "o-%d" % index, "capabilities": ["other"], "kind": "behavior", "statement": "Other"}
                                  for index in range(scopes.MAX_KNOWLEDGE_IDS + 30)]}}}
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            parts = [scope["id"] for scope in scopes.partition(whole) if scope.get("parts")]
            told = [scopes.brief(whole, ["model"], name) for name in parts]
            self.assertEqual(len(parts), 3)
            for item in told:
                self.assertEqual(item["knowledge_ids"], [record["id"] for record in records])
                self.assertNotIn("omitted_knowledge_ids", item)
            # The bound still holds for a scope that is no part, as it did.
            plain = scopes.brief(whole, ["other"], "scope-4")
            self.assertEqual((len(plain["knowledge_ids"]), plain["omitted_knowledge_ids"]), (scopes.MAX_KNOWLEDGE_IDS, 30))

    def test_a_group_larger_than_a_scope_is_cut_in_the_order_its_files_import_each_other(self):
        # Before: in path order, whatever the files import. The parts are written one after the other, and on a
        # measured package (detectron2/modeling, 40 files) 16 pairs of files had the importing file in an
        # earlier part than the imported one, 13 of them from an __init__.py, which sorts first in its
        # directory: its author wrote imports of modules no call had written yet.
        files = ["pkg/__init__.py", "pkg/base.py", "pkg/heads.py", "pkg/layers.py", "pkg/zoo.py"]
        imports = {"pkg/__init__.py": ["pkg/heads.py", "pkg/zoo.py"], "pkg/heads.py": ["other.py", "pkg/base.py", "pkg/layers.py"],
                   "pkg/zoo.py": ["pkg/heads.py"], "other.py": ["pkg/zoo.py"]}
        nodes = [("other", ["other.py"]), ("model", files)]
        tokens = {"other.py": 10, **{path: 40 for path in files}}

        def parts(whole, limit=100):
            return [scope["files"] for scope in scopes._scopes(whole, limit) if scope.get("parts")]

        whole = plan(nodes, tokens=tokens, imports=imports)
        # base.py and layers.py, which import nothing, in path order; then heads.py, zoo.py and the package's file,
        # each after what it imports. A file of another group (other.py) orders nothing.
        self.assertEqual(parts(whole), [["pkg/base.py", "pkg/layers.py"], ["pkg/heads.py", "pkg/zoo.py"], ["pkg/__init__.py"]])
        self.assertEqual(scopes.partition(whole, max_tokens=100), [
            {"id": "scope-1", "capabilities": ["other"], "tokens": 10, "after": []},
            {"id": "scope-2", "capabilities": ["model"], "tokens": 80, "part": 1, "parts": 3, "after": []},
            {"id": "scope-3", "capabilities": ["model"], "tokens": 80, "part": 2, "parts": 3, "after": ["scope-2"]},
            {"id": "scope-4", "capabilities": ["model"], "tokens": 40, "part": 3, "parts": 3, "after": ["scope-3"]}])
        # A plan that carries no table, and one whose table orders nothing of the group, are cut in path order.
        in_path_order = [["pkg/__init__.py", "pkg/base.py"], ["pkg/heads.py", "pkg/layers.py"], ["pkg/zoo.py"]]
        self.assertEqual(parts(plan(nodes, tokens=tokens)), in_path_order)
        self.assertEqual(parts(plan(nodes, tokens=tokens, imports={})), in_path_order)
        self.assertEqual(parts(plan(nodes, tokens=tokens, imports={"other.py": ["pkg/zoo.py"]})), in_path_order)
        # Files that import each other in a circle stay in one part where a part can hold them: the part
        # that has no room for all of them is closed (base.py alone), and the next one takes them.
        circular = {**imports, "pkg/layers.py": ["pkg/zoo.py"]}  # layers -> zoo -> heads -> layers
        whole = plan(nodes, tokens={**tokens, "pkg/layers.py": 20, "pkg/zoo.py": 20}, imports=circular)
        self.assertEqual(parts(whole), [["pkg/base.py"], ["pkg/heads.py", "pkg/layers.py", "pkg/zoo.py"], ["pkg/__init__.py"]])
        # A circle that no part can hold is cut by its files in path order, in the part that is being filled:
        # only there does a file import one of a later part (heads.py imports layers.py).
        self.assertEqual(parts(plan(nodes, tokens=tokens, imports=circular)),
                         [["pkg/base.py", "pkg/heads.py"], ["pkg/layers.py", "pkg/zoo.py"], ["pkg/__init__.py"]])
        # The same plan is always cut the same way, and every file is in one part.
        self.assertEqual(parts(plan(nodes, tokens=tokens, imports=circular)), parts(plan(nodes, tokens=tokens, imports=circular)))
        self.assertEqual(sorted(path for part in parts(whole) for path in part), files)
        # The brief of a part and what it is lent go by the same cut (find).
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            self.assertEqual(scopes.find(plan(nodes, tokens=tokens, imports=imports), "scope-4")["files"], ["pkg/__init__.py"])

    def test_the_order_of_a_cut_follows_the_imports_and_falls_back_to_the_path_order(self):
        order = scopes._import_order
        self.assertEqual(order({"b.py", "a.py", "c.py"}, None), [["a.py"], ["b.py"], ["c.py"]])
        self.assertEqual(order({"b.py", "a.py", "c.py"}, {}), [["a.py"], ["b.py"], ["c.py"]])
        # A file after what it imports; what the imports leave open is in path order.
        self.assertEqual(order(["a.py", "b.py", "c.py", "d.py"], {"a.py": ["c.py"], "b.py": ["d.py", "gone.py"], "c.py": ["c.py"]}),
                         [["c.py"], ["a.py"], ["d.py"], ["b.py"]])
        # Two circles and a file that imports both: each circle is one entry, in path order.
        table = {"a.py": ["b.py", "x.py"], "b.py": ["a.py"], "x.py": ["y.py"], "y.py": ["z.py"], "z.py": ["x.py"], "top.py": ["a.py"]}
        self.assertEqual(order(["top.py", "a.py", "b.py", "x.py", "y.py", "z.py"], table),
                         [["x.py", "y.py", "z.py"], ["a.py", "b.py"], ["top.py"]])
        # A chain of imports longer than the interpreter's stack is deep.
        chain = ["m%05d.py" % index for index in range(sys.getrecursionlimit() * 3)]
        self.assertEqual(order(chain, {name: [after] for name, after in zip(chain, chain[1:])}), [[name] for name in reversed(chain)])

    def test_a_small_graph_is_one_scope(self):
        self.assertEqual(scopes.partition(plan([("core", ["core.py"]), ("extra", ["extra.py"])], tokens={"core.py": 100, "extra.py": 50})),
                         [{"id": "scope-1", "capabilities": ["core", "extra"], "tokens": 150, "after": []}])

    def test_a_capability_whose_every_file_is_kept_is_in_no_scope_and_a_kept_file_is_no_file_of_one(self):
        # The manifest's carry: files every candidate holds as the original's, which no author writes. Before,
        # a capability that owns nothing else was in a scope with none of its tokens, and an author was called
        # for it (one its host carried before the review, and now one a job keeps at the end of its freeze).
        kept = plan([("core", ["core.py"]), ("extra", ["extra.py"]), ("mixed", ["mixed.py", "table.py"])],
                    tokens={"core.py": 100, "extra.py": 50, "mixed.py": 30})
        kept["manifest"]["carry"] = ["extra.py", "table.py"]
        self.assertEqual(scopes.partition(kept), [{"id": "scope-1", "capabilities": ["core", "mixed"], "tokens": 130, "after": []}])
        self.assertEqual(scopes._scopes(kept)[0]["files"], ["core.py", "mixed.py"])
        # Nothing but kept code: no scope, and nobody to call.
        kept["manifest"]["carry"] = ["core.py", "extra.py", "mixed.py", "table.py"]
        self.assertEqual(scopes.partition(kept), [])
        # A plan that carries nothing is cut as before.
        kept["manifest"]["carry"] = []
        self.assertEqual([scope["capabilities"] for scope in scopes.partition(kept)], [["core", "extra", "mixed"]])

    def test_the_brief_names_the_capabilities_their_knowledge_and_what_to_leave_alone(self):
        contracts = [{"id": "k-core-1", "capabilities": ["core"]}, {"id": "k-both", "capabilities": ["core", "extra"]},
                     {"id": "k-extra", "capabilities": ["extra"]}, {"id": "k-global", "capabilities": []}]
        told = scopes.brief(plan([("core", ["core.py"])], contracts=contracts), ["core"])
        self.assertEqual((told["capabilities"], told["knowledge_ids"]), (["core"], ["k-core-1", "k-both"]))
        self.assertIn("Leave the files of other capabilities", told["rule"])
        self.assertIsNone(scopes.brief(plan([("core", ["core.py"])]), []))
        many = [{"id": "k%d" % index, "capabilities": ["core"]} for index in range(scopes.MAX_KNOWLEDGE_IDS + 5)]
        self.assertEqual(scopes.brief(plan([("core", ["core.py"])], contracts=many), ["core"])["omitted_knowledge_ids"], 5)

    def test_a_scope_holds_up_to_72000_tokens_of_original_source(self):
        # Before: 45,000. The selection of a measured plan (199,901 tokens) was five scopes, each in a layer of
        # its own; these three capabilities were two scopes, written one after the other.
        nodes, tokens = [("core", ["core.py"]), ("boxes", ["boxes.py"]), ("masks", ["masks.py"])], {
            "core.py": 30_000, "boxes.py": 30_000, "masks.py": 30_000}
        whole = plan(nodes, tokens=tokens, imports={})  # a plan as plans are made now: it carries an import table
        self.assertEqual(scopes.MAX_TOKENS, 72_000)
        self.assertEqual([(scope["capabilities"], scope["tokens"]) for scope in scopes.partition(whole)],
                         [(["core", "boxes"], 60_000), (["masks"], 30_000)])
        # A plan without a table was made under the limit of 45,000 and keeps it (the test below).
        self.assertEqual([scope["capabilities"] for scope in scopes.partition(plan(nodes, tokens=tokens))],
                         [["core"], ["boxes"], ["masks"]])

    def test_a_plan_without_an_import_table_keeps_the_scopes_it_was_cut_into(self):
        # A scope is an id and the files the partition gives it, computed again from plan.json by every call. A job
        # that was started before the limit was raised and the cut ordered, and is resumed by a later version,
        # has written some of its scopes: cut by the new rules, the same ids would name other files (here
        # scope-2 would be masks.py and no longer boxes.py, and the model's parts would be two and not three).
        nodes = [("core", ["core.py"]), ("boxes", ["boxes.py"]), ("masks", ["masks.py"]),
                 ("model", ["m/__init__.py", "m/a.py", "m/b.py"])]
        tokens = {"core.py": 30_000, "boxes.py": 30_000, "masks.py": 30_000, "m/__init__.py": 20_000, "m/a.py": 30_000,
                  "m/b.py": 30_000}
        earlier = json.loads(json.dumps(plan(nodes, tokens=tokens)))  # as the job saved it: no file_imports
        self.assertEqual((scopes.EARLIER_MAX_TOKENS, "file_imports" in earlier), (45_000, False))
        cut = [(scope["id"], scope["files"], scope.get("part")) for scope in scopes._scopes(earlier)]
        self.assertEqual(cut, [("scope-1", ["core.py"], None), ("scope-2", ["boxes.py"], None), ("scope-3", ["masks.py"], None),
                               ("scope-4", ["m/__init__.py"], 1), ("scope-5", ["m/a.py"], 2), ("scope-6", ["m/b.py"], 3)])
        # Everything that reads a scope goes by the same cut: the scopes a controller sees, the scope of a call
        # (its files, its brief, its share of the size target) and the layers.
        self.assertEqual([scope["id"] for scope in scopes.partition(earlier)], [name for name, _, _ in cut])
        self.assertEqual(scopes.find(earlier, "scope-5")["files"], ["m/a.py"])
        self.assertEqual((scopes.brief(earlier, ["model"], "scope-5")["part"], scopes.brief(earlier, ["model"], "scope-5")["parts"]),
                         (2, 3))
        self.assertEqual(scopes.size_share({**earlier, "source_budget": {"target_tokens": 85_000}}, "scope-2")["share_tokens"], 15_000)
        self.assertEqual(len(scopes.layers(scopes.partition(earlier))), 3)
        self.assertIsNone(scopes.find(earlier, "scope-7"))
        # The same selection planned now carries a table and is cut by the rules of now.
        now = plan(nodes, tokens=tokens, imports={"m/__init__.py": ["m/a.py", "m/b.py"]})
        self.assertEqual([(scope["id"], scope["files"], scope.get("part")) for scope in scopes._scopes(now)],
                         [("scope-1", ["core.py", "boxes.py"], None), ("scope-2", ["masks.py"], None),
                          ("scope-3", ["m/a.py", "m/b.py"], 1), ("scope-4", ["m/__init__.py"], 2)])
        # A limit lower than the earlier one holds for a plan without a table too, and a limit given by the caller for any.
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 20_000):
            self.assertEqual(len(scopes.partition(earlier)), 6)
            self.assertEqual([scope["files"] for scope in scopes._scopes(earlier)][3:], [["m/__init__.py"], ["m/a.py"], ["m/b.py"]])
        self.assertEqual(len(scopes.partition(earlier, max_tokens=200_000)), 1)

    def test_a_larger_scope_names_more_knowledge_records(self):
        # Before: 200 for a scope of any size. That was the bound of a scope of at most 45,000 tokens; at 72,000
        # the briefs of a measured plan's three scopes left out 173, 137 and 157 records, where its five scopes
        # of 45,000 had left out 5, 99, 6, 59 and none. A scope names 200 for every 45,000 tokens it holds, a
        # part of them counted as the whole: what the scopes of 45,000 that held as much named together.
        self.assertEqual((scopes.MAX_KNOWLEDGE_IDS, scopes.KNOWLEDGE_TOKENS), (200, 45_000))
        self.assertEqual([scopes.knowledge_bound(tokens) for tokens in (0, 1, 45_000, 45_001, 72_000, 90_000, 90_001)],
                         [200, 200, 200, 400, 400, 400, 600])
        records = [{"id": "k%d" % index, "capabilities": [name]} for name in ("small", "large") for index in range(450)]
        whole = plan([("small", ["small.py"]), ("large", ["large.py"])], tokens={"small.py": 20_000, "large.py": 60_000},
                     contracts=records, imports={})
        self.assertEqual([scope["tokens"] for scope in scopes.partition(whole)], [20_000, 60_000])
        small, large = scopes.brief(whole, ["small"], "scope-1"), scopes.brief(whole, ["large"], "scope-2")
        self.assertEqual((len(small["knowledge_ids"]), small["omitted_knowledge_ids"]), (200, 250))
        self.assertEqual((len(large["knowledge_ids"]), large["omitted_knowledge_ids"]), (400, 50))
        self.assertEqual(large["knowledge_ids"], ["k%d" % index for index in range(400)])  # the first ones, in the library's order
        # A call that names no scope is told as before.
        self.assertEqual(len(scopes.brief(whole, ["large"])["knowledge_ids"]), 200)
        # A part of a group cut by its files: the bound is that of the part's own size, and its own records are all named.
        named = [{"id": "own%d" % index, "capabilities": ["group"], "statement": "Declaration %d of a.py." % index}
                 for index in range(10)]
        general = [{"id": "g%d" % index, "capabilities": ["group"], "statement": "A general rule."} for index in range(500)]
        cut = plan([("group", ["a.py", "b.py"])], tokens={"a.py": 50_000, "b.py": 40_000}, contracts=general + named, imports={})
        first, second = (scopes.brief(cut, ["group"], name) for name in ("scope-1", "scope-2"))
        self.assertEqual((first["part"], len(first["knowledge_ids"]), first["omitted_knowledge_ids"]), (1, 400, 110))
        self.assertEqual(first["knowledge_ids"][:10], [item["id"] for item in named])
        self.assertEqual((second["part"], len(second["knowledge_ids"]), second["omitted_knowledge_ids"]), (2, 200, 300))


    def test_each_scope_has_a_share_of_the_size_target_in_proportion_to_its_original_source(self):
        # Before: the brief of a scope said nothing of size, so the author of the first scope went by the whole
        # project's target while the other scopes were unwritten ("the target is the whole project's, two
        # capabilities are still to write": a first implementation of 55% against an advisory 50%).
        whole = plan([("io", ["io.py"]), ("boxes", ["a.py", "b.py"]), ("zoo", ["zoo.py"]), ("retired", ["old.py"])],
                     kept=["io", "boxes", "zoo"], tokens={"io.py": 100, "a.py": 250, "b.py": 150, "zoo.py": 500, "old.py": 99})
        whole["source_budget"] = {"target_tokens": 640, "baseline_tokens": 1280, "target_percent": 50}
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 400):
            self.assertEqual([(scope["id"], scope["tokens"]) for scope in scopes.partition(whole)],
                             [("scope-1", 100), ("scope-2", 400), ("scope-3", 500)])
            shares = [scopes.size_share(whole, name) for name in ("scope-1", "scope-2", "scope-3")]
            self.assertEqual(shares, [
                {"share_tokens": 64, "scope_original_tokens": 100, "selected_original_tokens": 1000, "target_tokens": 640},
                {"share_tokens": 256, "scope_original_tokens": 400, "selected_original_tokens": 1000, "target_tokens": 640},
                {"share_tokens": 320, "scope_original_tokens": 500, "selected_original_tokens": 1000, "target_tokens": 640}])
            self.assertEqual(sum(item["share_tokens"] for item in shares), 640)  # the shares are the target, divided
            # What the verifier's own files count in every candidate is no scope's to write: the target that is
            # left for the workspace is what is divided (rewrite.verifier_tokens).
            held = scopes.size_share(whole, "scope-2", held=40)
            self.assertEqual((held["target_tokens"], held["share_tokens"]), (600, 240))
            self.assertIsNone(scopes.size_share(whole, "scope-9"))
            self.assertIsNone(scopes.size_share({**whole, "source_budget": {}}, "scope-1"))  # a plan that names no target
            # The brief of a call carries the share it is given, with the words on how to read it, and none unasked.
            told = scopes.brief(whole, ["boxes"], "scope-2", size={**shares[1], "workspace_tokens_at_start": 70})
            self.assertEqual(told["size"], {**shares[1], "workspace_tokens_at_start": 70,
                                            "note": prompts.text("author.scope.size")})
            self.assertNotIn("size", scopes.brief(whole, ["boxes"], "scope-2"))
            self.assertNotIn("size", scopes.brief(whole, ["boxes"], size=shares[1]))  # a call that names no scope
        for said in ("share_tokens", "target_tokens", "scope_original_tokens", "selected_original_tokens",
                     "workspace_tokens_at_start", "advisory"):
            self.assertIn(said, prompts.text("author.scope.size"))


    def test_a_share_that_is_not_below_the_scopes_original_is_not_told(self):
        # A selection that leaves capabilities out keeps a target that is a percentage of the whole original, so
        # the target can hold more than all the selected source. Before: every scope was then told to write "to
        # about" a share larger than its own original (1.38 times, on the plan of a measured run).
        whole = plan([("io", ["io.py"]), ("boxes", ["a.py", "b.py"]), ("zoo", ["zoo.py"]), ("retired", ["old.py"])],
                     kept=["io", "boxes", "zoo"], tokens={"io.py": 100, "a.py": 250, "b.py": 150, "zoo.py": 500, "old.py": 9000})
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 400):
            def shares(target, held=0):
                budget = {"target_tokens": target, "baseline_tokens": 10_000, "target_percent": target / 100}
                return [scopes.size_share({**whole, "source_budget": budget}, name, held)
                        for name in ("scope-1", "scope-2", "scope-3")]
            rest = {"selected_original_tokens": 1000, "target_tokens": 1380}
            self.assertEqual(shares(1380), [{"scope_original_tokens": 100, **rest}, {"scope_original_tokens": 400, **rest},
                                            {"scope_original_tokens": 500, **rest}])  # no number to write to
            # A share equal to the scope's original binds nothing either; one token less is told.
            self.assertTrue(all("share_tokens" not in found for found in shares(1000)))
            self.assertEqual([found.get("share_tokens") for found in shares(999)], [99, 399, 499])
            self.assertEqual([found.get("share_tokens") for found in shares(1380, held=381)], [99, 399, 499])
            # The verifier's own files count as much as the target or more: no size of the workspace meets it,
            # which is said so (before: "target_tokens": 0 and "share_tokens": 0, to be written "to about").
            for held in (640, 10_000):
                self.assertEqual(shares(640, held)[1], {"scope_original_tokens": 400, "selected_original_tokens": 1000,
                                                        "candidate_target_tokens": 640, "verifier_tokens": held})
            # And where they leave less than one token for a scope: no share of 0 is told either (before:
            # "share_tokens": 0 with the words "write this scope to about share_tokens").
            self.assertEqual(shares(640, 639), [{"scope_original_tokens": tokens, "selected_original_tokens": 1000,
                                                 "candidate_target_tokens": 640, "verifier_tokens": 639}
                                                for tokens in (100, 400, 500)])
            nearly = shares(640, 637)  # three tokens are left: the smallest scope's part of them is none
            self.assertEqual([found.get("share_tokens") for found in nearly], [None, 1, 1])
            self.assertEqual(nearly[0], {"scope_original_tokens": 100, "selected_original_tokens": 1000,
                                         "candidate_target_tokens": 640, "verifier_tokens": 637})
            self.assertTrue(all("share_tokens" not in found or found["share_tokens"] > 0
                                for held in range(600, 660) for found in shares(640, held)))
            # The words beside the numbers say which of the three it is, and none tells a size it does not give.
            told = {name: scopes.brief(whole, ["boxes"], "scope-2", size=found)["size"] for name, found in
                    (("share", shares(640)[1]), ("unbound", shares(1380)[1]), ("unmeetable", shares(640, 640)[1]))}
            self.assertEqual({name: found["note"] for name, found in told.items()},
                             {"share": prompts.text("author.scope.size"), "unbound": prompts.text("author.scope.size.unbound"),
                              "unmeetable": prompts.text("author.scope.size.unmeetable")})
            self.assertEqual(told["share"]["share_tokens"], 256)
        for name, said in (("author.scope.size.unbound", "no number to write this scope to"),
                           ("author.scope.size.unmeetable", "no number to aim for")):
            self.assertNotIn("share_tokens", prompts.text(name))
            self.assertIn(said, prompts.text(name))
        self.assertIn("does not bind this scope", prompts.text("author.scope.size.unbound"))
        self.assertIn("gives this scope no size to write to", prompts.text("author.scope.size.unmeetable"))
        self.assertIn("less than one token for this scope", prompts.text("author.scope.size.unmeetable"))
        # A scope that holds no measured source has no share: none, not a share of 0.
        empty = plan([("io", ["io.py"]), ("zoo", ["zoo.py"])], tokens={"io.py": 100, "zoo.py": 0})
        empty["source_budget"] = {"target_tokens": 60}
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 50):
            self.assertEqual([scope["tokens"] for scope in scopes.partition(empty)], [100, 0])
            self.assertEqual(scopes.size_share(empty, "scope-1")["share_tokens"], 60)
            self.assertIsNone(scopes.size_share(empty, "scope-2"))
        self.assertIsNone(scopes.size_share({**empty, "source_budget": ["no", "budget"]}, "scope-1"))  # no plan's budget


def stated(nodes, tokens, limit, imports=None, includes=None):
    """A plan that says how it is cut, as planning writes one now (the plan's ``scopes``). nodes: (id, files, what
    it depends on); imports: the plan's import table; includes: what its C and C++ files include."""
    return {"selection": {"kept": [name for name, _, _ in nodes]},
            "capabilities": [{"id": name, "files": list(files), "depends_on": list(needs)} for name, files, needs in nodes],
            "size_measurement": {"inventory": {path: {"tokens": count} for path, count in tokens.items()}},
            "file_imports": imports or {},
            "scopes": {"rule": scopes.RULE, "max_tokens": limit, **({"includes": includes} if includes else {})}}


class StatedCutTests(unittest.TestCase):
    """A plan that says how it is cut (the plan's ``scopes``) is cut so that fewer scopes wait for others."""

    def cut(self, plan):
        found = scopes.partition(plan)
        named = {scope["id"]: scope["capabilities"] for scope in found}
        return [[named[name] for name in layer] for layer in scopes.layers(found)]

    def test_a_group_is_written_in_the_earliest_layer_it_can_be(self):
        # Before: a group went into the scope filled last, or opened the next one. So the code nothing builds on
        # (spare) filled the second scope, what builds on that scope's pipeline went into a third, and training,
        # which only builds on the base, stood there too: three scopes, one after the other.
        nodes = [("base", ["base.py"], []), ("pipeline", ["pipeline.py"], ["base"]), ("spare", ["spare.py"], []),
                 ("serving", ["serving.py"], ["pipeline"]), ("training", ["training.py"], ["base"])]
        tokens = {"base.py": 70, "pipeline.py": 60, "spare.py": 30, "serving.py": 40, "training.py": 50}
        plan = stated(nodes, tokens, 100)
        self.assertEqual(self.cut(plan), [[["base", "spare"]], [["pipeline", "serving"], ["training"]]])
        self.assertEqual([scope["after"] for scope in scopes.partition(plan)], [[], ["scope-1"], ["scope-1"]])
        # A plan made before plans said so is cut as its version cut it.
        earlier = {key: value for key, value in plan.items() if key != "scopes"}
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            self.assertEqual(self.cut(earlier), [[["base"]], [["pipeline", "spare"]], [["serving", "training"]]])
        # The limit is the plan's, and one set lower holds for every plan.
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 70):
            self.assertEqual([scope["tokens"] for scope in scopes.partition(plan)], [70, 30, 60, 50, 40])

    def test_a_small_scope_joins_a_scope_that_stands_no_later_than_what_builds_on_it(self):
        # tools is small and nothing has room for it where it could stand first: it is written with the scope of
        # the one capability that builds on it, and no session is spent on it alone.
        nodes = [("base", ["base.py"], []), ("wrappers", ["wrappers.py"], ["base"]), ("tools", ["tools.py"], ["base"]),
                 ("server", ["server.py"], ["wrappers", "tools"])]
        plan = stated(nodes, {"base.py": 100, "wrappers.py": 100, "tools.py": 10, "server.py": 50}, 100)
        self.assertEqual(self.cut(plan), [[["base"]], [["wrappers"]], [["server", "tools"]]])

    def test_the_parts_of_a_group_build_on_the_parts_their_files_import(self):
        # One capability too large for a scope, every file a part. Before: each part was written after the part
        # before it, in path order where nothing imports anything, so four parts were four layers.
        nodes = [("kernel", ["a.py", "b.py", "table.py", "types.py"], [])]
        tokens = {name: 60 for name in nodes[0][1]}
        plan = stated(nodes, tokens, 100, imports={"a.py": ["types.py"], "b.py": ["types.py"]})
        found = scopes._scopes(plan)
        # What the others import comes first; the files that only use it build on its part and on no other.
        self.assertEqual([(scope["files"], scope["after"]) for scope in found], [
            (["types.py"], []), (["table.py"], []), (["a.py"], ["scope-1"]), (["b.py"], ["scope-1"])])
        self.assertEqual(scopes.layers(found), [["scope-1", "scope-2"], ["scope-3", "scope-4"]])
        # What C and C++ include counts as an import (the plan's scopes.includes): a header before what includes it.
        sources = stated([("codec", ["codec.cpp", "codec.h", "tables.cpp"], [])], {"codec.cpp": 60, "codec.h": 60, "tables.cpp": 60},
                         100, includes={"codec.cpp": ["codec.h"]})
        self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(sources)], [
            (["codec.h"], []), (["tables.cpp"], []), (["codec.cpp"], ["scope-1"])])
        # A file whose imports no plan holds is written after every earlier part, as before.
        other = stated([("engine", ["one.go", "two.go"], [])], {"one.go": 60, "two.go": 60}, 100)
        self.assertEqual([scope["after"] for scope in scopes._scopes(other)], [[], ["scope-1"]])

    def test_the_files_of_a_group_fill_its_parts_first_fit_where_their_imports_allow(self):
        # The shape of a measured plan: two small headers, a file larger than a part that includes one of them,
        # and the file that includes both. Before, only the part filled last was asked: the headers stood in a
        # part alone (1,457 tokens there), and the last file opened a third part.
        files = {"data.h": 2, "unicode.h": 10, "data.cpp": 300, "unicode.cpp": 40}
        includes = {"data.cpp": ["data.h"], "unicode.cpp": ["data.h", "unicode.h"]}
        group = stated([("unicode", list(files), [])], files, 100, includes=includes)
        self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(group)], [
            (["data.h", "unicode.h", "unicode.cpp"], []), (["data.cpp"], ["scope-1"])])
        # A plan made before plans said how they are cut is cut as it was: in path order, each part after the last.
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):
            earlier = {key: value for key, value in group.items() if key != "scopes"}
            self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(earlier)], [
                (["data.cpp"], []), (["data.h", "unicode.cpp", "unicode.h"], ["scope-1"])])
        # The earliest part with room, not the last one: two files that include a header of the first part
        # are written with it, though a part was opened in between.
        files = {"api.h": 30, "base.h": 10, "big.cpp": 90, "impl.cpp": 40, "late.cpp": 20}
        includes = {"big.cpp": ["base.h"], "impl.cpp": ["api.h"], "late.cpp": ["base.h"]}
        self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(
            stated([("codec", list(files), [])], files, 100, includes=includes))], [
            (["api.h", "base.h", "impl.cpp", "late.cpp"], []), (["big.cpp"], ["scope-1"])])
        # No part comes to wait for another because of a file that joined it: z.cpp includes a header of the
        # first part, which is full, and the second part has room for it. With it there, y.h and all that
        # includes y.h would be written after the first part; it opens a part of its own.
        files = {"a.h": 90, "y.h": 60, "w.cpp": 10, "z.cpp": 30}
        includes = {"w.cpp": ["y.h"], "z.cpp": ["a.h"]}
        self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(
            stated([("codec", list(files), [])], files, 100, includes=includes))], [
            (["a.h"], []), (["y.h", "w.cpp"], []), (["z.cpp"], ["scope-1"])])
        # A part with a file whose imports no plan holds is written after every earlier part (as before), so a
        # file that includes a header of the first part joins it without a new wait.
        files = {"a.h": 90, "m.go": 50, "z.cpp": 30}
        self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(
            stated([("codec", list(files), [])], files, 100, includes={"z.cpp": ["a.h"]}))], [
            (["a.h"], []), (["m.go", "z.cpp"], ["scope-1"])])
        # Files whose imports no plan holds are cut as before: the part filled last, or the next one.
        files = {"a.go": 60, "b.go": 60, "c.go": 30}
        self.assertEqual([(scope["files"], scope["after"]) for scope in scopes._scopes(
            stated([("engine", list(files), [])], files, 100))], [(["a.go"], []), (["b.go", "c.go"], ["scope-1"])])

    def test_what_the_languages_table_calls_c_is_a_file_whose_includes_a_plan_holds(self):
        # .cu and .cuh are C++ in the table: two parts of such files that include nothing of each other are
        # written at the same time. A file of a suffix the table has not (.inc) is written after every earlier part.
        files = {"kernel.cu": 60, "ops.cuh": 60}
        self.assertEqual([scope["after"] for scope in scopes._scopes(stated([("gpu", list(files), [])], files, 100))], [[], []])
        files = {"kernel.cu": 60, "detail.ipp": 60}
        self.assertEqual([scope["after"] for scope in scopes._scopes(stated([("gpu", list(files), [])], files, 100))], [[], []])
        files = {"kernel.cu": 60, "table.inc": 60}
        self.assertEqual([scope["after"] for scope in scopes._scopes(stated([("gpu", list(files), [])], files, 100))],
                         [[], ["scope-1"]])

    def test_a_small_scope_joins_an_earlier_scope_it_builds_on_where_no_scope_of_its_layer_takes_it(self):
        # The shape of a measured plan: a capability of 5,027 tokens that builds on the parts of a large group
        # stood alone in the last layer, a session for itself. It is written with a scope it builds on that no
        # other scope builds on: the two stand in its layer, and no scope stands later than it stood.
        nodes = [("base", ["base.py"], []), ("context", ["c1.py", "c2.py"], ["base"]), ("saver", ["saver.py"], ["base"]),
                 ("api", ["api.py"], ["context", "saver"])]
        tokens = {"base.py": 90, "c1.py": 80, "c2.py": 80, "saver.py": 60, "api.py": 10}
        plan = stated(nodes, tokens, 100)
        self.assertEqual(self.cut(plan), [[["base"]], [["context"], ["context"]], [["saver", "api"]]])
        self.assertEqual([(scope["tokens"], scope["after"]) for scope in scopes.partition(plan)], [
            (90, []), (80, ["scope-1"]), (80, ["scope-1"]), (70, ["scope-1", "scope-2", "scope-3"])])
        # With what it uses: not with an earlier scope that it does not build on, though that one is smaller.
        plan = stated([nodes[0], ("extra", ["extra.py"], []), *nodes[1:]], {**tokens, "extra.py": 50}, 100)
        self.assertEqual(self.cut(plan), [[["base"], ["extra"]], [["context"], ["context"]], [["saver", "api"]]])
        # Of two scopes it builds on, the smaller one is moved to its layer.
        plan = stated([*nodes[:3], ("loader", ["loader.py"], ["base"]), ("api", ["api.py"], ["context", "saver", "loader"])],
                      {**tokens, "saver.py": 70, "loader.py": 40}, 100)
        self.assertEqual(self.cut(plan), [[["base"]], [["context"], ["context"], ["saver"]], [["loader", "api"]]])
        # Not with a scope that another scope builds on before that layer's end: tools is written in the last
        # layer on saver, and would wait a layer longer. Of what is left, the parts of the large group have
        # room, and no scope of the small one's kind: it joins a part, which is then the group's last part.
        nodes.append(("tools", ["tools.py"], ["saver"]))
        plan = stated(nodes, {**tokens, "tools.py": 95}, 100)
        self.assertEqual(self.cut(plan), [[["base"]], [["context"], ["saver"]], [["context", "api"], ["tools"]]])
        found = scopes._scopes(plan)
        self.assertEqual([(scope["id"], scope["files"], scope.get("part"), scope.get("parts"), scope["after"]) for scope in found], [
            ("scope-1", ["base.py"], None, None, []), ("scope-2", ["c2.py"], 1, 2, ["scope-1"]),
            ("scope-3", ["saver.py"], None, None, ["scope-1"]),
            ("scope-4", ["c1.py", "api.py"], 2, 2, ["scope-1", "scope-2", "scope-3"]),
            ("scope-5", ["tools.py"], None, None, ["scope-3"])])
        # A scope of more than a quarter of the limit is no small one: it keeps its session.
        plan = stated(nodes[:4], {**tokens, "api.py": 25}, 100)
        self.assertEqual(self.cut(plan), [[["base"]], [["context"], ["context"], ["saver"]], [["api"]]])

    def test_a_part_that_holds_other_capabilities_whole_is_told_which_and_reads_its_group_s_records(self):
        nodes = [("base", ["base.py"], []), ("context", ["c1.py", "c2.py"], ["base"]), ("saver", ["saver.py"], ["base"]),
                 ("api", ["api.py"], ["context", "saver"]), ("tools", ["tools.py"], ["saver"])]
        plan = stated(nodes, {"base.py": 90, "c1.py": 80, "c2.py": 80, "saver.py": 60, "api.py": 10, "tools.py": 95}, 100)
        plan["manifest"] = {"knowledge": {"contracts": [
            {"id": "k-c1", "capabilities": ["context"], "statement": "Declarations of c1.py."},
            {"id": "k-c2", "capabilities": ["context"], "statement": "Declarations of c2.py."},
            {"id": "k-api", "capabilities": ["api"], "statement": "Declarations of api.py."},
            {"id": "k-general", "capabilities": ["context"], "statement": "A context is created once."}]}}
        mixed, other = (scopes.brief(plan, ["context", "api"], scope="scope-4"), scopes.brief(plan, ["context"], scope="scope-2"))
        self.assertEqual((mixed["part"], mixed["parts"], mixed["whole"]),
                         (2, 2, {"capabilities": ["api"], "note": prompts.text("author.scope.part_rule.whole")}))
        # Its own records are those of its part's file and of the capability it holds whole; the record of the
        # other part's file is the other call's. Before such scopes, the parts of a group were found as the
        # scopes of the same capabilities, which this one is not.
        self.assertEqual(mixed["knowledge_ids"], ["k-c1", "k-api", "k-general"])
        self.assertEqual((other["part"], other["parts"], other["knowledge_ids"], "whole" in other),
                         (1, 2, ["k-c2", "k-general"], False))
        self.assertIn("part 2 of 2", mixed["rule"])
        self.assertIn("this call alone writes them", prompts.text("author.scope.part_rule.whole"))
        # The index of the lent files names the part's file and the whole capability's as the call's own.
        from nanolize import source_reference
        lent = ["base.py", "c1.py", "c2.py", "saver.py", "api.py"]
        self.assertEqual(source_reference.part(plan, "scope-4", lent)["files"], ["c1.py", "api.py"])
        self.assertEqual(source_reference.part(plan, "scope-2", lent)["files"], ["c2.py"])
        # A repair that names the scope is for its capabilities, as for any part: no part and nothing whole.
        later = scopes.brief(plan, ["context", "api"], scope="scope-4", drafting=False)
        self.assertEqual(("part" in later, "whole" in later), (False, False))
        self.assertEqual(scopes.whole(plan, "scope-4"), ["api"])
        self.assertEqual([scopes.whole(plan, name) for name in ("scope-1", "scope-2", "scope-9")], [[], [], []])

    def test_the_records_of_a_capability_held_whole_are_its_scope_s_whichever_file_they_name(self):
        nodes = [("base", ["base.py"], []), ("context", ["c1.py", "c2.py"], ["base"]), ("saver", ["saver.py"], ["base"]),
                 ("api", ["api.py"], ["context", "saver"]), ("tools", ["tools.py"], ["saver"])]
        plan = stated(nodes, {"base.py": 90, "c1.py": 80, "c2.py": 80, "saver.py": 60, "api.py": 10, "tools.py": 95}, 100)
        group = [{"id": "g%d" % number, "capabilities": ["context"], "statement": "A rule of the context."}
                 for number in range(scopes.MAX_KNOWLEDGE_IDS + 30)]
        plan["manifest"] = {"knowledge": {"contracts": [
            # Records of the GROUP that say what it does for the api's file: one that names no file of the group,
            # and one that names a file of the other part too.
            {"id": "k-ctx-api", "capabilities": ["context"], "statement": "The context serves what api.py asks."},
            {"id": "k-ctx-both", "capabilities": ["context"], "statement": "What api.py asks is kept in c2.py."},
            *group,
            # The same kind of record behind the group's 230 general ones.
            {"id": "k-ctx-late", "capabilities": ["context"], "statement": "The context closes what api.py opened."},
            {"id": "k-c1", "capabilities": ["context"], "statement": "Declarations of c1.py."},
            # What the api calls in the file of the other part, and a record of the api that names no file.
            {"id": "k-api-c2", "capabilities": ["api"], "statement": "The api calls open() of c2.py."},
            {"id": "k-api", "capabilities": ["api"], "statement": "The api is stable."}]}}
        # Before, a record was the part's only where it names one of the scope's files or no file of the group:
        # the first of the api's two was listed for no call (the other part's call is for the context alone),
        # and the second stood behind the group's 230 records under one bound, with none of it listed.
        # The part that holds the api: every record that names a file of its scope, the api's file among them,
        # and every record of the api, are its own, first and under no bound (the one behind the 230 too).
        mixed = scopes.brief(plan, ["context", "api"], scope="scope-4")
        self.assertEqual(mixed["knowledge_ids"][:7],
                         ["k-ctx-api", "k-ctx-both", "k-ctx-late", "k-c1", "k-api-c2", "k-api", "g0"])
        self.assertEqual(len(mixed["knowledge_ids"]), scopes.MAX_KNOWLEDGE_IDS)
        # The other part of the group. The group's record that names api.py names no file of the group, and is
        # this part's too, as where the api is a scope of its own: before, it was listed for the part that took
        # the api alone. The record that also names this part's file is its own; the api's are not its call's.
        other = scopes.brief(plan, ["context"], scope="scope-2")["knowledge_ids"]
        self.assertEqual(other[:3], ["k-ctx-both", "k-ctx-api", "g0"])
        self.assertFalse({"k-api-c2", "k-api", "k-c1"} & set(other))
        self.assertNotIn("k-ctx-late", other)  # a general record behind the bound, as on the earlier cut below
        earlier = {key: value for key, value in plan.items() if key != "scopes"}
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 100):  # the same plan cut as before: the api a scope of its own
            parts = [scopes.brief(earlier, ["context"], scope=scope["id"])["knowledge_ids"]
                     for scope in scopes.partition(earlier) if scope.get("parts")]
            self.assertEqual([("k-ctx-api" in ids[:3], "k-ctx-late" in ids) for ids in parts], [(True, False)] * 2)
        # A repair of the scope reads the records of its capabilities under one bound: the api's first, as when
        # the api was a scope of its own.
        later = scopes.brief(plan, ["context", "api"], scope="scope-4", drafting=False)
        self.assertEqual((later["knowledge_ids"][:5], len(later["knowledge_ids"])),
                         (["k-api-c2", "k-api", "k-ctx-api", "k-ctx-both", "g0"], scopes.MAX_KNOWLEDGE_IDS))
        # A scope that holds nothing whole lists its records in the manifest's order, as before.
        self.assertEqual(scopes.brief(plan, ["context"], scope="scope-2", drafting=False)["knowledge_ids"][:3],
                         ["k-ctx-api", "k-ctx-both", "g0"])

    def test_the_rule_of_a_part_is_its_group_s_whatever_a_capability_it_holds_whole_declares(self):
        # A graph-contract manifest: the context has no external contract entry of its own, the api has one. The
        # part that took the api reads the rule of a part of an internal group, as the other part does. Before, the
        # api's entry made it the rule of a group with entries, "which is the external contract entries of these
        # capabilities that they define", for the context's file too.
        nodes = [("base", ["base.py"], []), ("context", ["c1.py", "c2.py"], ["base"]), ("saver", ["saver.py"], ["base"]),
                 ("api", ["api.py"], ["context", "saver"]), ("tools", ["tools.py"], ["saver"])]
        plan = stated(nodes, {"base.py": 90, "c1.py": 80, "c2.py": 80, "saver.py": 60, "api.py": 10, "tools.py": 95}, 100)
        plan["manifest"] = {"capabilities": [
            {"id": "base", "surface": "external", "interface": ["Public callable base.f()"]},
            {"id": "context", "surface": "internal"}, {"id": "saver", "surface": "internal"},
            {"id": "api", "surface": "external", "interface": ["Public callable api.run()"]},
            {"id": "tools", "surface": "internal"}], "knowledge": {"contracts": []}}
        told = {"part": 2, "parts": 2, "others": prompts.text("author.scope.part_rule.others")}
        mixed = scopes.brief(plan, ["context", "api"], scope="scope-4")
        self.assertEqual((mixed["rule"], mixed["whole"]["capabilities"]),
                         (prompts.render("author.scope.part_rule.internal", **told), ["api"]))
        self.assertEqual(scopes.brief(plan, ["context"], scope="scope-2")["rule"],
                         prompts.render("author.scope.part_rule.internal", **{**told, "part": 1}))
        # The note beside the capability held whole says how it is written and of which capabilities the rule speaks.
        for said in ("the capabilities of this call that are not listed here", "write the listed ones whole",
                     "the original files of theirs that it is lent"):
            self.assertIn(said, prompts.text("author.scope.part_rule.whole"))
        # A group with an entry of its own reads the rule of such a group, as before.
        plan["manifest"]["capabilities"][1] = {"id": "context", "surface": "external", "interface": ["Public callable c.g()"]}
        self.assertEqual(scopes.brief(plan, ["context", "api"], scope="scope-4")["rule"],
                         prompts.render("author.scope.part_rule.graph", **told))

    def test_the_rules_of_the_fit_and_of_the_join_that_small_plans_tell_apart(self):
        cut = lambda plan: [(scope["capabilities"], scope["files"], scope.get("part"), scope["after"])  # noqa: E731
                            for scope in scopes._scopes(plan)]
        # The EARLIEST part with room: two parts have room for c.h, and it goes beside a.h.
        files = {"a.h": 60, "b.h": 60, "c.h": 20}
        self.assertEqual(cut(stated([("lib", list(files), [])], files, 100)),
                         [(["lib"], ["a.h", "c.h"], 1, []), (["lib"], ["b.h"], 2, [])])
        # A later part that is written after the imported one already takes the file: c.cpp goes beside b.cpp.
        files = {"a.h": 90, "b.cpp": 40, "c.cpp": 40}
        self.assertEqual(cut(stated([("lib", list(files), [])], files, 100, includes={"b.cpp": ["a.h"], "c.cpp": ["a.h"]})),
                         [(["lib"], ["a.h"], 1, []), (["lib"], ["b.cpp", "c.cpp"], 2, ["scope-1"])])
        # And so does a part that is written after it through another part: d.cpp goes beside c.cpp.
        files = {"a.h": 90, "b.h": 90, "c.cpp": 40, "d.cpp": 40}
        self.assertEqual(cut(stated([("lib", list(files), [])], files, 100,
                                    includes={"b.h": ["a.h"], "c.cpp": ["b.h"], "d.cpp": ["a.h"]})),
                         [(["lib"], ["a.h"], 1, []), (["lib"], ["b.h"], 2, ["scope-1"]),
                          (["lib"], ["c.cpp", "d.cpp"], 3, ["scope-1", "scope-2"])])
        # A circle of files larger than a part is cut as before: its first file fills the part filled last.
        files = {"a.py": 30, "x.py": 60, "y.py": 60}
        self.assertEqual(cut(stated([("lib", list(files), [])], files, 100, imports={"x.py": ["y.py"], "y.py": ["x.py"]})),
                         [(["lib"], ["a.py", "x.py"], 1, []), (["lib"], ["y.py"], 2, ["scope-1"])])
        # Of several earlier scopes the one that then stands earliest, before the smallest: x is written with g2.py
        # (the second layer), not with h2.py, which is smaller and would stand in the third with it.
        nodes = [("g", ["g1.py", "g2.py"], []), ("h", ["h1.py", "h2.py"], []), ("x", ["x.py"], ["g", "h"])]
        self.assertEqual(cut(stated(nodes, {"g1.py": 80, "g2.py": 70, "h1.py": 60, "h2.py": 55, "x.py": 10}, 100,
                                    imports={"g2.py": ["g1.py"]})),
                         [(["g"], ["g1.py"], 1, []), (["h"], ["h1.py"], 1, []), (["h"], ["h2.py"], 2, []),
                          (["g", "x"], ["g2.py", "x.py"], 2, ["scope-1", "scope-2", "scope-3"])])
        # A small scope that is no part joins a part of its layer where no scope of its kind has room.
        nodes = [("g", ["g1.py", "g2.py"], []), ("x", ["x.py"], [])]
        self.assertEqual(cut(stated(nodes, {"g1.py": 60, "g2.py": 60, "x.py": 10}, 100)),
                         [(["g", "x"], ["g1.py", "x.py"], 1, []), (["g"], ["g2.py"], 2, [])])
        # A small part joins an earlier scope of other capabilities that its group builds on.
        nodes = [("base", ["base.py"], []), ("g", ["a.py", "b.py"], ["base"])]
        self.assertEqual(cut(stated(nodes, {"base.py": 50, "a.py": 95, "b.py": 10}, 100)),
                         [(["base", "g"], ["base.py", "b.py"], 1, []), (["g"], ["a.py"], 2, ["scope-1"])])
        # The scopes of its layer or later are asked by layer, the earliest first, whatever was made first: the
        # small scope is written with the one of the second layer.
        nodes = [("base", ["base.py"], []), ("mid", ["mid.py"], ["base"]), ("late", ["late.py"], ["mid"]),
                 ("side", ["side.py"], ["base"]), ("small", ["small.py"], [])]
        plan = stated(nodes, {"base.py": 95, "mid.py": 95, "late.py": 60, "side.py": 60, "small.py": 10}, 100)
        self.assertEqual(self.cut(plan), [[["base"]], [["mid"], ["side", "small"]], [["late"]]])
        # Never with a scope of a layer in which another scope that builds on the small one stands: that one
        # would wait a layer longer. Both parts of g build on the small scope, and it keeps its session.
        nodes = [("small", ["small.py"], []), ("g", ["g1.py", "g2.py"], ["small"])]
        self.assertEqual(self.cut(stated(nodes, {"small.py": 10, "g1.py": 60, "g2.py": 60}, 100)), [[["small"]], [["g"], ["g"]]])

    def test_the_files_whose_imports_a_plan_is_taken_to_hold_are_python_s_and_those_of_c_and_c_plus_plus(self):
        # The cut of a plan that says how it is cut asks the languages table which files those are: a change of the
        # table for a suffix that an inventory holds would cut a saved plan differently under the same rule. Of the
        # suffixes a source inventory can hold, these ten are such files, in lower case and in capitals.
        from nanolize import repository
        tabled = {".py", ".c", ".cc", ".cpp", ".cu", ".cuh", ".cxx", ".h", ".hpp", ".hxx"}
        self.assertEqual({suffix for suffix in repository.SOURCE_SUFFIXES if scopes._tabled("pkg/name" + suffix)}, tabled)
        self.assertEqual({suffix for suffix in repository.SOURCE_SUFFIXES if scopes._tabled("PKG/NAME" + suffix.upper())}, tabled)

    def test_a_small_part_joins_another_part_of_its_group_and_never_a_part_of_another_group(self):
        # b.py imports the file that is larger than a part, so it does not join the part of a.py as the parts are
        # filled (that part would wait for the large file). Alone it is a session for 8 tokens: it joins that
        # part all the same, which is then written after the large file, and the parts are numbered as they stand.
        files = {"big.py": 260, "a.py": 130, "b.py": 8}
        plan = stated([("engine", list(files), [])], files, 200, imports={"b.py": ["big.py"]})
        self.assertEqual([(scope["files"], scope.get("part"), scope.get("parts"), scope["after"]) for scope in scopes._scopes(plan)],
                         [(["big.py"], 1, 2, []), (["a.py", "b.py"], 2, 2, ["scope-1"])])
        # Where no part of its group has room, it joins the scope that builds on it: that scope is then the
        # group's last part, with its own capability whole.
        plan = stated([("engine", list(files), []), ("tool", ["tool.py"], ["engine"])], {**files, "a.py": 195, "tool.py": 100},
                      200, imports={"b.py": ["big.py"]})
        self.assertEqual([(scope["capabilities"], scope["files"], scope.get("part"), scope.get("parts")) for scope in scopes._scopes(plan)],
                         [(["engine"], ["big.py"], 1, 3), (["engine"], ["a.py"], 2, 3), (["tool", "engine"], ["tool.py", "b.py"], 3, 3)])
        self.assertEqual(scopes.brief(plan, ["tool", "engine"], scope="scope-3")["whole"]["capabilities"], ["tool"])
        # Two groups in parts: the small part of the first finds room only in the parts of the second, whose
        # author would be one part of each group. It keeps its session.
        files = {"x1.py": 90, "x2.py": 90, "x3.py": 20, "y1.py": 70, "y2.py": 70}
        plan = stated([("first", ["x1.py", "x2.py", "x3.py"], []), ("second", ["y1.py", "y2.py"], [])], files, 100)
        self.assertEqual([(scope["capabilities"], scope["files"]) for scope in scopes._scopes(plan)], [
            (["first"], ["x1.py"]), (["first"], ["x2.py"]), (["first"], ["x3.py"]), (["second"], ["y1.py"]),
            (["second"], ["y2.py"])])

    def test_a_small_scope_joins_a_scope_of_its_kind_before_a_part_of_a_group(self):
        # The parts of the large group stand in the first layer and have room; tool is a scope of whole
        # capabilities as the small one is, a layer later. The small scope is written with tool.
        nodes = [("base", ["base.py"], []), ("large", ["p1.py", "p2.py"], []), ("tool", ["tool.py"], ["base"]),
                 ("small", ["small.py"], [])]
        plan = stated(nodes, {"base.py": 95, "p1.py": 80, "p2.py": 80, "tool.py": 60, "small.py": 10}, 100)
        self.assertEqual(self.cut(plan), [[["base"], ["large"], ["large"]], [["tool", "small"]]])

    def test_the_ways_of_writing_the_scopes_are_told_with_their_minutes_and_what_they_leave_blind(self):
        nodes = [("base", ["base.py"], []), ("model", ["model.py"], ["base"]), ("tools", ["tools.py"], ["model"])]
        plan = stated(nodes, {"base.py": 100, "model.py": 100, "tools.py": 100}, 100,
                      imports={"model.py": ["base.py"], "tools.py": ["base.py", "model.py"]})
        chain = [["scope-1"], ["scope-2"], ["scope-3"]]
        # An author for every scope: one group takes a third of the layers' time, and two groups twice one's.
        self.assertEqual(scopes.ways(plan, 8), [
            {"way": "layers", "groups": chain, "minutes": 45, "blind": 0.0},
            {"way": "one", "groups": [["scope-1", "scope-2", "scope-3"]], "minutes": 15, "blind": 1.0, "mainline": True},
            {"way": "two", "groups": [["scope-1"], ["scope-2", "scope-3"]], "minutes": 30, "blind": 0.33}])
        # More scopes than authors: a second group costs no more time, and two thirds of the imports find new code.
        told = scopes.ways(plan, 1)
        self.assertEqual([(way["way"], way["minutes"], way.get("mainline", False)) for way in told],
                         [("layers", 45, False), ("one", 45, False), ("two", 45, True)])
        # An owner who keeps the layers has them as the mainline's.
        self.assertEqual([way["way"] for way in scopes.ways(plan, 8, layered=True) if way.get("mainline")], ["layers"])
        # Two layers have no place to divide them that the layers are not.
        self.assertEqual([way["way"] for way in scopes.ways(stated(nodes[:2], {"base.py": 100, "model.py": 100}, 100), 8)],
                         ["layers", "one"])

    def test_capabilities_that_build_on_each_other_in_a_circle_are_named(self):
        nodes = [("a", ["a.py"], ["c"]), ("b", ["b.py"], ["a"]), ("c", ["c.py"], ["b"]), ("d", ["d.py"], ["a"])]
        plan = stated(nodes, {"a.py": 1, "b.py": 1, "c.py": 1, "d.py": 1}, 100)
        self.assertEqual(scopes.circles(plan), [["a", "b", "c"]])
        self.assertEqual(scopes.circles(stated(nodes[3:], {"d.py": 1}, 100)), [])
        # A circle through a capability that the selection leaves out is none: nothing of it is written.
        self.assertEqual(scopes.circles({**plan, "selection": {"kept": ["a", "b", "d"]}}), [])
        # The circles are those of what the cut orders, the groups of capabilities that share a file: a builds
        # on c, b builds on a, and b and c share a file. No capability builds on itself through others, and the
        # manifest's order decides all the same which of the two groups is written first. Before, no word.
        shared = stated([("a", ["a.py"], ["c"]), ("b", ["b.py", "both.py"], ["a"]), ("c", ["c.py", "both.py"], [])],
                        {"a.py": 1, "b.py": 1, "c.py": 1, "both.py": 1}, 100)
        self.assertEqual(scopes.circles(shared), [["a", "b", "c"]])
        # And capabilities of ONE group that build on each other are no circle: one scope holds them.
        one = stated([("a", ["a.py", "both.py"], ["b"]), ("b", ["b.py", "both.py"], ["a"])], {"a.py": 1, "b.py": 1, "both.py": 1}, 100)
        self.assertEqual((scopes.circles(one), [scope["capabilities"] for scope in scopes.partition(one)]), ([], [["a", "b"]]))

    def test_a_plan_is_cut_by_the_rule_it_states_and_by_no_other(self):
        nodes = [("base", ["base.py"], []), ("model", ["model.py"], ["base"])]
        plan = stated(nodes, {"base.py": 100, "model.py": 100}, 100)
        self.assertEqual(len(scopes.partition(plan)), 2)
        # Before, the rule's number was read by nothing: a plan that stated a later rule was cut by this one.
        for number in (3, 1, "2", None):
            with self.assertRaises(scopes.UnknownRule) as refused:
                scopes.partition({**plan, "scopes": {**plan["scopes"], "rule": number}})
            self.assertIn("cut by rule " + repr(number), str(refused.exception))
            self.assertIn("This version cuts a plan by rule 2", str(refused.exception))
        # A plan whose ``scopes`` state no rule states none this version has, an empty object too: before, the cut
        # took an empty one for a plan that says nothing, while the job's gate and a plan read again refused it.
        for block in ({}, {"max_tokens": 100}):
            with self.assertRaises(scopes.UnknownRule) as refused:
                scopes.partition({**plan, "scopes": block})
            self.assertIn("cut by rule None", str(refused.exception))
        self.assertEqual(len(scopes.partition({**plan, "scopes": None}, max_tokens=100)), 2)  # says nothing: as before
        # The refusal is no error that a reader of a job's plan takes for "this plan has no scopes": those
        # readers catch these four where a plan cannot be read, and went on with one call for the whole
        # selection when the refusal was a ValueError.
        self.assertFalse(issubclass(scopes.UnknownRule, (ValueError, KeyError, OSError, TypeError, AttributeError)))
        for reader in (scopes.ways, scopes.circles):
            self.assertEqual(reader(plan, 8) if reader is scopes.ways else reader(plan), reader(plan, 8) if reader is scopes.ways else [])
        with self.assertRaises(scopes.UnknownRule):
            scopes.ways({**plan, "scopes": {**plan["scopes"], "rule": 3}}, 8)
        with self.assertRaises(scopes.UnknownRule):
            scopes.find({**plan, "scopes": {**plan["scopes"], "rule": 3}}, "scope-1")
        # The limit is the plan's, whatever this version's is by then (a lower one of this version still holds).
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 9000):
            self.assertEqual([scope["tokens"] for scope in scopes.partition(stated(nodes, {"base.py": 100, "model.py": 100}, 250))], [200])
            self.assertEqual(len(scopes.partition(plan)), 2)

    def test_a_group_is_placed_in_a_scope_of_its_kind_of_its_layer_or_earlier_the_earliest_first(self):
        # A group that is no small one never joins a part of a group: x builds on the two parts of g, the
        # second has room, and x is a scope of its own.
        nodes = [("g", ["g1.py", "g2.py"], []), ("x", ["x.py"], ["g"])]
        plan = stated(nodes, {"g1.py": 60, "g2.py": 60, "x.py": 30}, 100, imports={"g2.py": ["g1.py"]})
        self.assertEqual(self.cut(plan), [[["g"]], [["g"]], [["x"]]])
        # Nor a scope of a later layer than its own: x builds on nothing, base has no room, mid stands in the
        # second layer with room. x is written in the first layer.
        nodes = [("base", ["base.py"], []), ("mid", ["mid.py"], ["base"]), ("x", ["x.py"], [])]
        self.assertEqual(self.cut(stated(nodes, {"base.py": 95, "mid.py": 60, "x.py": 30}, 100)), [[["base"], ["x"]], [["mid"]]])
        # The scopes are asked by layer, the earliest first, whatever was made first: x builds on side, which
        # has room, and is written with it, not with mid, which was made before side and stands a layer later.
        nodes = [("base", ["base.py"], []), ("mid", ["mid.py"], ["base"]), ("side", ["side.py"], []), ("x", ["x.py"], ["side"])]
        self.assertEqual(self.cut(stated(nodes, {"base.py": 95, "mid.py": 60, "side.py": 60, "x.py": 30}, 100)),
                         [[["base"], ["side", "x"]], [["mid"]]])

    def test_two_layers_are_written_as_two_groups_where_that_takes_little_longer_and_the_15_percent_are_exact(self):
        told = lambda plan, width: [(way["way"], way["minutes"], way["blind"], way.get("mainline", False))  # noqa: E731
                                    for way in scopes.ways(plan, width)]
        # Two layers of two scopes, two authors at a time: the layers take as long as one group and leave no
        # import blind. Before, the two groups were only looked at for more than two layers, and such a plan was
        # always written in one group.
        nodes = [("base1", ["base1.py"], []), ("base2", ["base2.py"], []),
                 ("top1", ["top1.py"], ["base1", "base2"]), ("top2", ["top2.py"], ["base1", "base2"])]
        plan = stated(nodes, {name + ".py": 100 for name, _, _ in nodes}, 100,
                      imports={"top1.py": ["base1.py", "base2.py"], "top2.py": ["base1.py", "base2.py"]})
        self.assertEqual(told(plan, 2), [("layers", 30, 0.0, True), ("one", 30, 1.0, False)])
        # An author for every scope: one group takes half the time, and is the mainline's as before.
        self.assertEqual(told(plan, 8), [("layers", 30, 0.0, False), ("one", 15, 1.0, True)])
        # The 15% are taken of the minutes before they are rounded: 56.5 and 64.6 minutes are 14.3% apart, and
        # told as 56 and 65 they were more than 15%, so one group was taken.
        sizes = [64373, 68797, 59071, 25393, 18863, 36043]
        chain = stated([("c%d" % number, ["f%d.py" % number], ["c%d" % (number - 1)] if number else [])
                        for number in range(len(sizes))], {"f%d.py" % number: size for number, size in enumerate(sizes)}, 72000)
        self.assertEqual([(way["way"], way["minutes"], way.get("mainline", False)) for way in scopes.ways(chain, 4)][1:],
                         [("one", 56, False), ("two", 65, True)])
        # More than 15% longer: one group. (A third longer here; with the threshold at 90% it would be two.)
        nodes = [("a", ["a.py"], []), ("b", ["b.py"], ["a"]), ("c", ["c.py"], ["b"])]
        uneven = stated(nodes, {"a.py": 60000, "b.py": 35000, "c.py": 35000}, 60000)
        self.assertEqual([(way["way"], way["minutes"], way.get("mainline", False)) for way in scopes.ways(uneven, 8)],
                         [("layers", 88, False), ("one", 35, True), ("two", 61, False)])
        # Of two places to divide the layers that end as soon, the one that leaves fewer imports blind: the
        # third scope's file imports the second's, so the first two are one group.
        nodes = [("base", ["base.py"], []), ("model", ["model.py"], ["base"]), ("tools", ["tools.py"], ["model"])]
        even = stated(nodes, {"base.py": 100, "model.py": 100, "tools.py": 100}, 100, imports={"tools.py": ["model.py"]})
        self.assertEqual([(way["groups"], way["blind"]) for way in scopes.ways(even, 1) if way["way"] == "two"],
                         [([["scope-1", "scope-2"], ["scope-3"]], 0.0)])
        # What C and C++ files include counts as an import does: written in one group, the file that includes the
        # other scope's header reads the original's.
        headers = stated([("api", ["api.h"], []), ("impl", ["impl.cpp"], ["api"])], {"api.h": 100, "impl.cpp": 100}, 100,
                         includes={"impl.cpp": ["api.h"]})
        self.assertEqual([(way["way"], way["blind"]) for way in scopes.ways(headers, 8)], [("layers", 0.0), ("one", 1.0)])


class FixedJobScopeTests(unittest.TestCase):
    """Change 6.2: a fixed job writes its first implementation scope by scope too (before: only a
    controller job could, and a fixed job's one session grew with the whole repository)."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def selection(self, controller, percent=50):
        return {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": percent,
                "locked": [], "excluded": []}  # core and extra: two capabilities that own files

    def scoped_runner(self, fail_in=None):
        """An author that writes what the session's scope names and keeps a line about every session."""
        self.runner.write_text(
            "from pathlib import Path\nimport json, sys\n"
            "root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()\n"
            "told = control / 'scope.json'\n"
            "scope = json.loads(told.read_text()) if told.is_file() else None\n"
            "lent = control / 'reference'\n"
            "with (control / 'sessions.jsonl').open('a') as stream:\n"
            "    stream.write(json.dumps({'scope': scope, 'prompted': 'scope.json names it' in prompt,\n"
            "                             'lent': sorted(p.name for p in lent.rglob('*') if p.is_file()),\n"
            "                             'files': sorted(p.name for p in root.glob('*.py'))}) + '\\n')\n"
            "wanted = scope['capabilities'] if scope else ['core', 'extra']\n"
            f"if {fail_in!r} in wanted: sys.exit(7)\n"
            f"if 'core' in wanted: (root / 'core.py').write_text({fixture.GOOD!r})\n"
            "if 'extra' in wanted: (root / 'extra.py').write_text('def export(value):\\n    return str(value)\\n')\n")

    def finish(self, **options):
        self.manifest["checks"].append({"name": "export-contract", "argv": [sys.executable, "-B", "-c",
            "from extra import export; print(export(7))"], "capabilities": ["extra"], "compare": "output"})
        controller = self.controller(**options)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        sessions = [json.loads(line) for line in self.control(job, "sessions.jsonl").read_text().splitlines()]
        return job, controller.status(job["job_id"]), sessions

    def test_the_first_implementation_is_one_call_of_one_session_for_each_scope(self):
        self.scoped_runner()
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 1):  # every capability with files is a scope of its own
            job, result, sessions = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        # Two sessions, in the order of the scopes (extra builds on core), each told its scope by the prompt.
        self.assertEqual([(item["scope"]["session"], item["scope"]["sessions"], item["scope"]["capabilities"], item["prompted"])
                          for item in sessions], [(1, 2, ["core"], True), (2, 2, ["extra"], True)])
        self.assertEqual(sessions[1]["scope"]["scope"], "scope-2")
        # Each session reads the original of its own scope and of what that scope builds on, not of the rest.
        self.assertEqual([item["lent"] for item in sessions], [["core.py"], ["core.py", "extra.py"]])
        from nanolize import source_reference
        self.assertEqual([(call["mode"], call["scope"], call["capabilities"])
                          for call in source_reference.granted(self.private(job, "."))["calls"]],
                         [("initial", "scope-1", ["core"]), ("initial", "scope-2", ["extra"])])
        self.assertIn("core.py", sessions[1]["files"])  # the second session finds what the first wrote
        # One author call, one attempt: the sessions are not counted apart.
        self.assertEqual(result["result"]["attempts"], 1)
        self.assertEqual(json.loads(self.private(job, "rewrite-progress.json").read_text())["author_attempts"], 1)
        self.assertEqual(len(execution.author_usage(self.private(job, "."))), 2)  # each session's usage is on record
        self.assertFalse(self.control(job, "scope.json").exists())  # the scope leaves with its session
        events = [event["message"] for event in result["events"]]
        self.assertIn("Author session 2 of 2 of the first implementation: one scope of the selected graph.", events)

    def test_each_session_is_told_its_scopes_share_of_the_size_target(self):
        self.scoped_runner()
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 1):
            job, result, sessions = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        size = result["result"]["size"]
        told = [item["scope"]["size"] for item in sessions]
        plan = json.loads(self.private(job, "plan.json").read_text())
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 1):
            found = scopes.partition(plan)
        selected = sum(scope["tokens"] for scope in found)
        self.assertEqual([item["scope_original_tokens"] for item in told], [scope["tokens"] for scope in found])
        self.assertEqual([(item["target_tokens"], item["selected_original_tokens"]) for item in told],
                         [(size["target_tokens"], selected)] * 2)
        self.assertEqual([item["share_tokens"] for item in told],
                         [size["target_tokens"] * scope["tokens"] // selected for scope in found])
        self.assertLess(told[0]["share_tokens"], size["target_tokens"])  # no session is handed the whole target
        # What the workspace counted when each session started: nothing, then what the first session wrote.
        self.assertEqual(told[0]["workspace_tokens_at_start"], 0)
        self.assertEqual(told[1]["workspace_tokens_at_start"],
                         len(code_size._tokenizer().encode_ordinary(fixture.GOOD)))
        self.assertEqual({item["note"] for item in told}, {prompts.text("author.scope.size")})
        self.assertIn("its share of the size target", prompts.text("author.prompt.session_note"))

    def parts_runner(self, whole):
        """An author for one part of core and extra, which are one group cut by its files (PARTS): it writes its
        part's file, and with ``whole`` the first part's author writes the second part's file as well."""
        self.runner.write_text(
            "from pathlib import Path\nimport json, sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "told = control / 'scope.json'\n"
            "scope = json.loads(told.read_text()) if told.is_file() else None\n"
            "index = control / 'reference.json'\n"
            "with (control / 'sessions.jsonl').open('a') as stream:\n"
            "    stream.write(json.dumps({'scope': scope, 'part': json.loads(index.read_text()).get('part')\n"
            "                             if index.is_file() else None}) + '\\n')\n"
            "part = scope['part'] if scope else None\n"
            f"if part in (1, None): (root / 'core.py').write_text({fixture.GOOD!r})\n"
            f"if part in (2, None) or {whole!r}: (root / 'extra.py').write_text('def export(value):\\n    return str(value)\\n')\n")

    def test_every_part_gets_its_session_whatever_an_earlier_session_wrote(self):
        # The first part's session writes the second part's file too. The second part's session runs all the
        # same, as on main: whether that file is the part's finished code is its author's to judge, and its
        # scope.json says, as a fact, that one of its part's files is already there.
        self.parts_runner(whole=True)
        with unittest.mock.patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(PARTS)):
            job, result, sessions = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual([(item["scope"]["session"], item["scope"]["part"]) for item in sessions], [(1, 1), (2, 2)])
        events = [event["message"] for event in result["events"]]
        self.assertIn("Author session 2 of 2 of the first implementation: one scope of the selected graph.", events)
        self.assertFalse([message for message in events if "is not run" in message])
        self.assertEqual([item["scope"].get("present") for item in sessions],
                         [None, {"files": 1, "of": 1, "note": prompts.text("author.scope.part_rule.present")}])
        # Each part's author was told which of the lent files are its part, and that the rest is another call's.
        self.assertEqual([{key: item["part"][key] for key in ("part", "parts", "files")} for item in sessions],
                         [{"part": 1, "parts": 2, "files": ["core.py"]}, {"part": 2, "parts": 2, "files": ["extra.py"]}])
        self.assertIn("names under part", sessions[0]["scope"]["rule"])

    def test_a_session_for_a_part_that_is_still_to_write_is_told_of_no_file_of_its_part(self):
        self.parts_runner(whole=False)
        with unittest.mock.patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(PARTS)):
            job, result, sessions = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual([(item["scope"]["session"], item["scope"]["part"], item["part"]["files"]) for item in sessions],
                         [(1, 1, ["core.py"]), (2, 2, ["extra.py"])])
        self.assertEqual([item["scope"].get("present") for item in sessions], [None, None])

    def test_a_session_is_told_no_share_where_the_target_holds_as_much_as_its_scopes_original(self):
        # The owner keeps all of the original's size (100%): each scope's part of that target is its own original,
        # which is no size to write "to about". Before: share_tokens was that number.
        self.scoped_runner()
        self.selection = lambda controller, percent=100: FixedJobScopeTests.selection(self, controller, 100)
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 1):
            job, result, sessions = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        told = [item["scope"]["size"] for item in sessions]
        self.assertEqual([sorted(item) for item in told],
                         [["note", "scope_original_tokens", "selected_original_tokens", "target_tokens"]] * 2)
        self.assertEqual({item["note"] for item in told}, {prompts.text("author.scope.size.unbound")})
        self.assertTrue(all(item["target_tokens"] >= item["selected_original_tokens"] for item in told))

    def test_a_small_selection_is_one_session_as_before_and_its_prompt_says_nothing_of_scopes(self):
        self.scoped_runner()
        job, result, sessions = self.finish()  # the real limit: this graph is one scope
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual([(item["scope"], item["prompted"]) for item in sessions], [(None, False)])

    def test_a_session_that_fails_ends_the_call_with_what_was_written_and_the_repair_is_one_session(self):
        self.scoped_runner(fail_in="extra")
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 1):
            job, result, sessions = self.finish(max_attempts=2)
        # core was written, extra was not: the candidate is compared, and the repair call is not scoped.
        first = json.loads(self.private(job, "attempts/1/runner.json").read_text())
        self.assertEqual(first["exit_code"], 7)
        self.assertEqual([item["scope"] and item["scope"]["capabilities"] for item in sessions][:2], [["core"], ["extra"]])
        self.assertTrue(all(item["scope"] is None for item in sessions[2:]))
        # The repair is no session: its prompt says nothing of a scope, and it reads the whole selection's original.
        self.assertEqual([(item["prompted"], item["lent"]) for item in sessions[2:3]], [(False, ["core.py", "extra.py"])])
        self.assertGreaterEqual(len(sessions), 3)


class ControllerScopeTests(candidates.NextJob, unittest.TestCase):
    def test_a_controller_sees_the_scopes_and_an_author_called_for_capabilities_gets_its_brief(self):
        self.start()
        context = controller._context(self.job_state(), STEP, 1, 900, None)
        self.assertEqual([(scope["id"], scope["capabilities"]) for scope in context["scopes"]], [("scope-1", ["core"])])
        self.call("run_agent", instructions="good", capabilities=["core"])
        self.assertEqual(self.seen(1)["scope_brief"]["capabilities"], ["core"])
        self.call("run_agent", instructions="good")  # a call that names no capability has no brief
        self.assertNotIn("scope_brief", self.seen(2))
        # A call names a scope by its id: its capabilities are the scope's, and the brief says which scope.
        self.call("run_agent", instructions="good", scope="scope-1")
        told = self.seen(3)
        self.assertEqual((told["controller_request"]["capabilities"], told["controller_request"]["scope"]), (["core"], "scope-1"))
        self.assertEqual((told["scope_brief"]["capabilities"], told["scope_brief"]["scope"]), (["core"], "scope-1"))
        for refused in ({"scope": "scope-9"}, {"scope": "scope-1", "capabilities": ["extra"]}):
            result = self.call("run_agent", instructions="good", **refused)
            self.assertEqual(result["outcome"], "blocked", result)
        self.assertIn("scope set to that scope's id", prompts.text("controller.guide"))

    def test_the_context_is_written_stable_parts_first_and_its_indexes_have_a_window(self):
        self.start()
        self.candidate("good")
        state = self.job_state()
        context = controller._context(state, STEP, 2, 900, None)
        keys = list(json.loads(controller._line(context)))
        stable = [key for key in controller.STABLE_FIRST if key in context]
        self.assertEqual(keys[:len(stable)], stable)                       # what a job never changes, then what only grows
        self.assertEqual(keys[len(stable):], sorted(set(context) - set(stable)))  # then the rest, sorted as before
        self.assertEqual(json.loads(controller._line(context)), json.loads(json.dumps(context, default=str)))  # the same data
        self.assertEqual(controller._line({"b": 1, "a": 2}), '{"a": 2, "b": 1}')  # any other value: sorted keys
        self.assertNotIn("omitted_operations", context)
        with unittest.mock.patch.object(controller, "INDEXED", 3), unittest.mock.patch.object(controller, "INDEX_STEP", 1):
            windowed = controller._indexes(state)
        self.assertEqual(len(windowed["operations"]), 3)
        self.assertEqual(windowed["operations"], context["operations"][-3:])  # the newest
        self.assertEqual(windowed["omitted_operations"], len(context["operations"]) - 3)
        # The window moves a step at a time. Before: it moved with every new entry, so the index, which
        # is written early for the model service's cache, began differently in every round of a long job.
        starts = [controller._window(list(range(count)))[0] for count in range(298, 512)]
        self.assertEqual(sorted(set(starts)), [0, 100, 200, 300])
        self.assertEqual([controller._window(list(range(count)))[0] for count in (300, 301, 400, 401, 500, 501)],
                         [0, 100, 100, 200, 200, 300])
        self.assertTrue(all(200 < len(controller._window(list(range(count)))[1]) <= 300 for count in range(301, 2000)))
        self.assertIn("omitted_operations", prompts.text("controller.guide"))  # the guide says the indexes have a window


class ControllerScopeSizeTests(candidates.NextJob, unittest.TestCase):
    """A controller job whose selection keeps core and extra (extra depends on core), each a scope of its own."""

    def selection(self, controller, percent=50):
        return {**candidates.NextJob.selection(self, controller, percent), "excluded": []}

    def setUp(self):
        candidates.NextJob.setUp(self)
        self.enterContext(unittest.mock.patch.object(scopes, "MAX_TOKENS", 1))

    def test_a_session_that_ends_well_and_writes_nothing_for_an_unwritten_scope_is_said_on_the_record(self):
        # 2026-11-28: no command of four author sessions could start. Each said that it had changed nothing
        # and ended with exit status 0; each was a completed call, the candidates saved after them held an
        # earlier candidate's files, and the job went on to the next scope with nothing on its record.
        from nanolize.job_tools import authoring
        self.start(max_attempts=8)
        said = lambda: [event for event in candidates.read(self.job_dir / "public.json")["events"]  # noqa: E731
                        if event.get("codes") == [authoring.WROTE_NOTHING]]
        self.assertEqual(self.call("run_agent", instructions="good", scope="scope-1")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="The first scope")["outcome"], "done")
        self.assertEqual(said(), [])
        # The second scope's session ends well with nothing written, in a workspace that holds the first scope's files.
        empty = self.call("run_agent", instructions="idle", scope="scope-2")
        self.assertEqual((empty["outcome"], empty["exit_code"]), ("completed", 0))  # counted as made, as before
        (event,) = said()
        self.assertEqual(event["message"], "The author session for the scope scope-2 (attempt " + str(empty["attempt"])
                         + ") ended with exit status 0 and wrote nothing: no generated file changed, and none of the "
                         "scope's files is in the workspace. The scope is unwritten. The call is counted as made and "
                         "the job goes on; what the session said last is in the job's private runner.log.")
        # Not said of a session that found its scope written and left it, of one that wrote, nor of a repair.
        self.assertEqual(self.call("run_agent", instructions="idle", scope="scope-1")["outcome"], "completed")
        self.assertEqual(self.call("run_agent", instructions="util", scope="scope-2")["outcome"], "completed")
        self.assertEqual(self.call("run_agent", role="repair", instructions="idle", scope="scope-2")["outcome"], "completed")
        self.assertEqual(len(said()), 1)

    def test_an_implement_call_for_a_scope_is_told_its_share_of_the_size_target_and_no_other_call_is(self):
        self.start(max_attempts=6)
        if True:
            plan = json.loads((self.job_dir / "plan.json").read_text())
            found = scopes.partition(plan)
            selected, target = sum(scope["tokens"] for scope in found), plan["source_budget"]["target_tokens"]
            self.assertEqual(self.call("run_agent", instructions="good", scope="scope-1")["outcome"], "completed")
            first = self.seen(1)["scope_brief"]["size"]
            self.assertEqual(first, {"share_tokens": target * found[0]["tokens"] // selected,
                                     "scope_original_tokens": found[0]["tokens"], "selected_original_tokens": selected,
                                     "target_tokens": target, "workspace_tokens_at_start": 0,
                                     "note": prompts.text("author.scope.size")})
            self.assertLess(first["share_tokens"], target)  # before: this author went by the whole project's target
            self.assertEqual(self.call("save_candidate", reason="The first scope")["outcome"], "done")
            # The next scope's author starts in a workspace that holds the first scope's files, and is told so.
            self.assertEqual(self.call("run_agent", instructions="util", scope="scope-2")["outcome"], "completed")
            second = self.seen(2)["scope_brief"]["size"]
            self.assertEqual((second["share_tokens"], second["workspace_tokens_at_start"]),
                             (target * found[1]["tokens"] // selected, len(code_size._tokenizer().encode_ordinary(candidates.GOOD))))
            # A parallel group's request for a scope is told its share too, with what its own workspace counts.
            ids = [self.call("create_implementation_workspace", reason="One scope")["workspace_id"] for _ in range(2)]
            batch = self.call("run_workspace_agents", requests=[
                {"workspace_id": ids[0], "scope": "scope-1", "instructions": "good"},
                {"workspace_id": ids[1], "scope": "scope-2", "role": "repair", "instructions": "util"}])
            self.assertEqual(batch["outcome"], "done", batch)
            seen = [candidates.read(self.job_dir / "implementation-workspaces" / name / "authoring" / ".nanolize-rewrite"
                                    / "seen-1.json")["scope_brief"] for name in ids]
            self.assertEqual((seen[0]["size"]["share_tokens"], seen[0]["size"]["workspace_tokens_at_start"]),
                             (first["share_tokens"], 0))
            # Only the first draft is written to a size: a repair is told to mind none, a call that names
            # capabilities and no scope has no scope's share, and a call for the whole selection has no brief.
            self.assertNotIn("size", seen[1])
            self.assertEqual(self.call("run_agent", role="repair", instructions="good", scope="scope-1")["outcome"], "completed")
            self.assertNotIn("size", self.seen(3)["scope_brief"])
            self.assertEqual(self.call("run_agent", instructions="good", capabilities=["core"])["outcome"], "completed")
            self.assertNotIn("size", self.seen(4)["scope_brief"])


if __name__ == "__main__":
    unittest.main()
