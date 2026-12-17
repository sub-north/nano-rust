# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How many files a manifest keeps as the original's, and what a contract says of them when they are many.

A selection's core may need most of a large repository beside itself (the scope check's ``closing``). What it
needs is kept as the original's, so the list of kept files is as long as that: thousands of files. The bound on
the list is what a snapshot holds (repository.MAX_FILES); what a session reads of the list has a bound of its
own, and says what it leaves out. Whatever the length, a kept file is the original's bytes in every candidate
and no author writes it: the refusal of a draft at a kept path asks the plan, never the contract's list.
"""
import hashlib
import json
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from nanolize import capabilities, execution, prompts, repository, rewrite


class CarryBoundTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def add(self, files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Kept files")
        self.original_head = self.git("rev-parse", "HEAD")

    def test_a_manifest_keeps_as_many_files_as_a_snapshot_holds_and_one_more_is_refused_with_both_numbers(self):
        # The bound is the snapshot's own: a capability's files are source files of the snapshot, so what a
        # selection needs beyond itself always has room. Before, it was 2,000, and a core whose closing is
        # 3,663 files could only be planned with all of them rewritten.
        self.assertEqual(capabilities.MAX_CARRIED, repository.MAX_FILES)
        kept = {"kept/%05d.dat" % number: b"row %d\n" % number for number in range(capabilities.MAX_CARRIED + 1)}
        self.add(kept)
        names = sorted(kept)
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": names[:-1]})
        self.assertEqual(capabilities.carried_paths(plan), names[:-1])
        # Each is recorded with the digest of the original's bytes, counted on neither side, and the plan is whole.
        recorded = plan["size_measurement"]["excluded_files"]
        self.assertEqual({name: (recorded[name]["category"], recorded[name]["sha256"]) for name in names[:-1]},
                         {name: ("carried", hashlib.sha256(kept[name]).hexdigest()) for name in names[:-1]})
        self.assertTrue(plan["size_measurement"]["complete"])
        self.assertEqual(capabilities.carried_report(plan)["files"], capabilities.MAX_CARRIED)
        with self.assertRaisesRegex(ValueError, "Manifest carry names {:,} files, and a manifest carries at most {:,}".format(
                capabilities.MAX_CARRIED + 1, capabilities.MAX_CARRIED)):
            capabilities.plan_capabilities(self.root, {**self.manifest, "carry": names})

    def test_a_job_that_keeps_four_thousand_files_holds_each_as_the_original_wrote_it_and_refuses_a_draft_at_one(self):
        kept = {"kept/%04d.json" % number: b'{"row": %d}\n' % number for number in range(4000)}
        self.add(kept)
        target = sorted(kept)[-1]  # one the contract's list does not name: the refusal does not ask the list
        self.runner.write_text(
            "from pathlib import Path\nimport sys\nroot, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"(root / 'core.py').write_text({fixture.GOOD!r})\n(root / 'extra.py').unlink(missing_ok=True)\n"
            f"if n == 1:\n    (root / 'kept').mkdir(); (root / {target!r}).write_text('mine')\n"
            "else:\n    import shutil; shutil.rmtree(root / 'kept', ignore_errors=True)\n")
        controller = self.controller(carry=sorted(kept))
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        # The author's draft at a kept path was refused as that, by name.
        seen = json.loads(self.control(job, "seen-2.json").read_text())["rejected_output"]
        self.assertEqual(seen["categories"], {"kept_file": [target]})
        # What is delivered holds every one of them byte for byte, and says how many nobody wrote.
        delivered = self.private(job, "worktree")
        self.assertEqual({name: (delivered / name).read_bytes() for name in kept}, kept)
        self.assertEqual(result["result"]["carried_files"]["files"], 4000)
        # The contract names as many as it has room for and says what it leaves out, in numbers and in words.
        listed = json.loads(self.control(job, "contract.json").read_text())["carried_files"]
        self.assertEqual((listed["paths"], listed["files"], listed["paths_not_listed"]),
                         (sorted(kept)[:rewrite.MAX_CARRIED_PATHS], 4000, 4000 - rewrite.MAX_CARRIED_PATHS))
        self.assertNotIn(target, listed["paths"])
        self.assertEqual(listed["note"], prompts.text("author.contract.carried_files") + " "
                         + prompts.text("author.contract.carried_files_paths_cut"))

    def bulk(self):
        """A plan whose capability ``bulk`` is kept whole as the original's because the scope needs it: three
        Python files (one binds three names, one two, one none) and a table, beside a kept file of no capability.
        The core, which an author writes, imports the second of the three."""
        files = {"bulk/a.py": b"A = 1\nB = 2\nC = 3\n", "bulk/b.py": b"D = 4\nE = 5\n", "bulk/c.py": b"# binds nothing\n",
                 "bulk/table.json": b"{}\n", "aaa.json": b"{}\n"}
        self.add({**files, "core.py": b"from bulk.b import D\n\n\ndef read(config, key, default):\n"
                                      b"    return config.get(key, default)\n"})
        manifest = {**self.manifest,
                    "capabilities": [*self.manifest["capabilities"],
                                     {"id": "bulk", "label": "Bulk", "parent": "app", "paths": ["bulk"]}],
                    "carry": sorted(files), "carried_capabilities": [{"capability": "bulk", "reason": "needed_by_scope"}]}
        plan = capabilities.plan_capabilities(self.root, manifest, locked=["bulk"])
        self.assertEqual(capabilities.wholly_carried(plan), {"bulk"})
        return plan, sorted(files)

    @staticmethod
    def names_before(plan):
        """rewrite._carried_names as it was while a contract listed every kept path: every carried Python file in
        path order, the last one that got any room with as many names as fitted."""
        import ast
        from nanolize.static_imports import _defined
        root, measured = Path(plan["root"]), plan["size_measurement"]["excluded_files"]
        names, left = {}, rewrite.MAX_CARRIED_NAMES
        for path in capabilities.carried_paths(plan):
            if not path.endswith(".py") or left <= 0:
                continue
            data = (root / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != (measured.get(path) or {}).get("sha256"):
                continue
            names[path] = sorted(_defined(ast.parse(data))[0] - {"*"})[:left]
            left -= len(names[path])
        return names

    def test_a_contract_whose_lists_have_room_is_what_the_earlier_code_made_of_it(self):
        plan, files = self.bulk()
        said = rewrite.contract(plan)["carried_files"]
        self.assertEqual(said, {"paths": files, "note": prompts.text("author.contract.carried_files"),
                                "names": {"bulk/a.py": ["A", "B", "C"], "bulk/b.py": ["D", "E"], "bulk/c.py": []}})
        # Held against the earlier code itself, not against a table written here: the paths as the plan carries
        # them, the names as that code read them, the note alone.
        self.assertEqual(said, {"paths": capabilities.carried_paths(plan), "names": self.names_before(plan),
                                "note": prompts.text("author.contract.carried_files")})
        # At the bound of the paths nothing is left out and nothing is said.
        with patch.object(rewrite, "MAX_CARRIED_PATHS", len(files)):
            self.assertEqual(rewrite.contract(plan)["carried_files"], said)
        # Where the names end exactly with the room, the earlier code left the files after them out without a
        # word (the file that binds nothing among them); now they are counted, unread.
        with patch.object(rewrite, "MAX_CARRIED_NAMES", 5):
            exact, before = rewrite.contract(plan)["carried_files"], self.names_before(plan)
        self.assertEqual((exact["names"], exact["names_not_listed"]), (before, 1))
        self.assertEqual(sorted(before), ["bulk/a.py", "bulk/b.py"])

    def test_a_contract_that_cannot_list_every_kept_file_names_first_what_the_authored_code_touches_and_counts_the_rest(self):
        plan, files = self.bulk()
        self.assertEqual(rewrite._touched(plan), {"bulk/b.py"})  # the kept file the core imports: what a call is lent
        with patch.object(rewrite, "MAX_CARRIED_PATHS", 4):
            said = rewrite.contract(plan)["carried_files"]
        # Before, every path was listed whatever their number: of a core that keeps 3,663 files beside itself,
        # 189 of the 223 thousand bytes of the contract every author reads.
        self.assertEqual((said["paths"], said["files"], said["paths_not_listed"]),
                         (["bulk/b.py", "bulk/a.py", "bulk/c.py", "aaa.json"], 5, 1))
        self.assertEqual(said["note"], prompts.text("author.contract.carried_files") + " "
                         + prompts.text("author.contract.carried_files_paths_cut"))
        self.assertIn("omitted_files", said["note"])  # lending has a bound of its own, and the sentence says so
        self.assertNotIn("names_not_listed", said)  # the names are all there
        self.assertEqual(sorted(said["names"]), ["bulk/a.py", "bulk/b.py", "bulk/c.py"])
        # With room for one path it is the one the authored code imports, not the first Python file by its path.
        with patch.object(rewrite, "MAX_CARRIED_PATHS", 1):
            self.assertEqual(rewrite.contract(plan)["carried_files"]["paths"], ["bulk/b.py"])
        # The file it does not name is kept like the others: the plan says so, which is what integration asks.
        self.assertIn("bulk/table.json", capabilities.carried_paths(plan))

    def test_a_kept_file_s_names_are_listed_whole_or_not_at_all_and_the_files_left_out_are_counted(self):
        plan, _ = self.bulk()
        # Room for four names: a.py's three, and not b.py's two. Before, b.py was listed with one of its two
        # names, which read as all it binds.
        with patch.object(rewrite, "MAX_CARRIED_NAMES", 4):
            said = rewrite.contract(plan)["carried_files"]
        self.assertEqual((said["names"], said["names_not_listed"]), ({"bulk/a.py": ["A", "B", "C"], "bulk/c.py": []}, 1))
        self.assertEqual(said["note"], prompts.text("author.contract.carried_files") + " "
                         + prompts.text("author.contract.carried_files_names_cut"))
        self.assertNotIn("paths_not_listed", said)
        # A file that does not fit takes no room from one after it that does; once the room is used, what
        # follows is counted and not read.
        with patch.object(rewrite, "MAX_CARRIED_NAMES", 2), patch("nanolize.static_imports._defined",
                                                                  wraps=__import__("nanolize.static_imports").static_imports._defined) as read:
            said = rewrite.contract(plan)["carried_files"]
        self.assertEqual((said["names"], said["names_not_listed"]), ({"bulk/b.py": ["D", "E"]}, 2))
        self.assertEqual(read.call_count, 2)  # a.py and b.py; c.py stands after the room is used
        # The names are of files the list names, never of one it leaves out, and no more keys than paths: with
        # room for one path, the one the authored code touches, its names alone.
        with patch.object(rewrite, "MAX_CARRIED_PATHS", 1):
            said = rewrite.contract(plan)["carried_files"]
        self.assertEqual((said["paths"], said["names"], "names_not_listed" in said), (["bulk/b.py"], {"bulk/b.py": ["D", "E"]}, False))
        # Both lists cut: both numbers, both sentences, in that order.
        with patch.object(rewrite, "MAX_CARRIED_NAMES", 0), patch.object(rewrite, "MAX_CARRIED_PATHS", 2):
            said = rewrite.contract(plan)["carried_files"]
        self.assertEqual((said["paths"], said["files"], said["paths_not_listed"], said["names"], said["names_not_listed"]),
                         (["bulk/b.py", "bulk/a.py"], 5, 3, {}, 2))
        self.assertEqual(said["note"], " ".join(prompts.text("author.contract.carried_files" + part)
                                                for part in ("", "_paths_cut", "_names_cut")))

    def test_the_tails_of_ten_thousand_kept_paths_are_read_once(self):
        # Reducing the knowledge to what an author needs of a kept file held every trailing part of every kept
        # path against every other path of the original: nineteen seconds at ten thousand kept files, for every
        # compilation. The answer is the earlier one (the carry tests hold it against that code); here its time.
        import time
        from nanolize.knowledge import carried_contracts
        kept = ["pkg/part%03d/data/set%04d/table%05d.json" % (n % 97, n % 1009, n) for n in range(10000)]
        others = ["src/mod%03d/deep/er/file%05d.py" % (n % 89, n) for n in range(10000)]
        record = {"id": "k1", "kind": "data", "status": "reviewed", "capabilities": ["core"], "evidence_ids": [], "details": {},
                  "statement": "The table table00007.json holds one row."}
        began = time.monotonic()
        reduced = carried_contracts([record], kept, [*kept, *others])
        self.assertLess(time.monotonic() - began, 10)
        self.assertIn("Carried file pkg/part007/data/set0007/table00007.json", reduced[0]["statement"])

    def test_the_skill_s_script_copies_what_goes_with_a_capability_and_a_declaration_alone_keeps_nothing(self):
        # A host is told to put the files of what the scope needs under carry; they can be thousands, so the
        # skill gives the step as a script over the scope check's own list. It is run here as the skill prints it.
        from nanolize import scope_baseline, scope_check
        skill = (Path(__file__).resolve().parents[1] / "skills/nanolize-run/SKILL.md").read_text()
        start = skill.index("       python3 -c 'import json, sys; \\\n")
        last = "         REPORT.json MANIFEST.json ID [ID ...]\n"
        raw = skill[start:skill.index(last, start)]  # every line but the one the host replaces, indented as printed
        # The kept core imports the library, which a selection of the core leaves out; a table lies beside it.
        self.add({"core.py": b"from bulk.a import A\n\n\ndef read(config, key, default):\n    return config.get(key, default)\n",
                  "bulk/a.py": b"A = 1\n", "bulk/b.py": b"B = 2\n", "bulk/table.json": b"{}\n", "data/table.json": b"{}\n"})
        manifest = {**self.manifest, "carry": ["data/table.json"],
                    "capabilities": [*self.manifest["capabilities"],
                                     {"id": "bulk", "label": "Bulk", "parent": "app", "paths": ["bulk"]}]}
        declared = {**manifest, "carried_capabilities": [{"capability": "bulk", "reason": "needed_by_scope"}]}
        # The declaration without the files is refused: it keeps nothing by itself.
        with self.assertRaisesRegex(ValueError, "carried_capabilities names bulk"):
            capabilities.plan_capabilities(self.root, declared, locked=["bulk"])
        report = scope_check.check_scope(self.root, capabilities.plan_capabilities(self.root, manifest, excluded=["extra", "bulk"]))
        closing = report["closing"]
        self.assertEqual((closing["capabilities"], closing["files"], closing["carry"]),
                         (["bulk"], 3, {"bulk": ["bulk/a.py", "bulk/b.py", "bulk/table.json"]}))
        files = {"report": self.base / "report.json", "manifest": self.base / "manifest.json"}
        files["report"].write_text(json.dumps(report))
        files["manifest"].write_text(json.dumps(declared))
        # Run as a shell runs the lines a host copies: once with the indentation they are printed with in the
        # skill's list, once as a renderer shows them. (Printed as a here-document, the raw lines ended in an
        # indented EOF that no shell takes for the end.)
        for lines in (raw, textwrap.dedent(raw)):
            files["manifest"].write_text(json.dumps(declared))
            command = lines.replace("python3 ", "'%s' " % sys.executable, 1) + " '%s' '%s' bulk\n" % (files["report"], files["manifest"])
            said = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
            self.assertEqual((said.returncode, said.stdout, said.stderr), (0, "3 files of 1 capabilities; 4 under carry\n", ""))
        written = json.loads(files["manifest"].read_text())
        self.assertEqual(written, {**declared, "carry": ["bulk/a.py", "bulk/b.py", "bulk/table.json", "data/table.json"]})
        # The plan of that manifest keeps the capability whole, and nothing beside it is left for nobody.
        whole = capabilities.plan_capabilities(self.root, written, locked=closing["locked"], excluded=["extra"])
        self.assertEqual((capabilities.wholly_carried(whole), scope_baseline.kept_alone(whole)), ({"bulk"}, {}))
        self.assertNotIn("closing", scope_check.check_scope(self.root, whole))


if __name__ == "__main__":
    unittest.main()
