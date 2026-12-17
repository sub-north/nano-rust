# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What kept code names of what a selection drops: the check, the agent's advice and the Submit.

Before: a capability could be kept as the original's code although its files name code that the
same selection drops. Nobody edits kept code, so the result named files that were not there. In a
real run of detectron2 the review's agent proposed to keep the build script (setup.py), its owner
took the advice, and the selection dropped three research projects whose directories the script
lists as packages: every behavior check passed and the delivery failed its installation
("package directory 'projects/PointRend/point_rend' does not exist"), which no repair could mend.

Now the kept files of a selection are read for such names (kept_names.check): paths and modules in
strings, joined paths, lists of sources in build files, imports. The review's agent is told what
each capability's files name and the rule; what it proposes to keep against the rule is taken out
of ``carried`` again and the page says so (review_chat: ``unkept``); and a submission whose kept
code names dropped code is held back like a finding of the scope check, until it is changed or
carries a written reason. No model and no job runs here.
"""
import http.client
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import effort_runner, kept_names, prompts, review_chat
from nanolize.capabilities import plan_capabilities
from nanolize.execution import ExecutionController
from nanolize.execution_server import ReviewServer, _code_digest

CODE = "ABCD-EFGH-JKLM"
KEPT = {"salt": "5a" * 16, "sha256": _code_digest("5a" * 16, CODE)}
REASON = "The projects are installed from their own repositories in this deployment."

FILES = {
    "setup.py": '''"""The build script. The first project lies in projects/alpha/alpha_pkg."""
import os
from setuptools import setup

# projects/beta/beta_pkg is joined below
PROJECTS = {
    "tiny.projects.alpha": "projects/alpha/alpha_pkg",
}
EXTRA = os.path.join("projects", "beta", "beta_pkg")
setup(name="tiny", packages=["tiny"] + list(PROJECTS), package_dir=PROJECTS)
''',
    "tiny/__init__.py": "from .core import answer\n",
    "tiny/core.py": "def answer():\n    return 42\n",
    "tiny/plugins.py": '''try:
    from .fancy import shine
except ImportError:
    shine = None
else:
    from . import fancy_more


def load():
    from tiny.heavy import crunch
    return crunch


NAMES = ["tiny.fancy"]
''',
    "tiny/fancy.py": "def shine():\n    return 1\n" + "# fancy\n" * 12,
    "tiny/fancy_more.py": "def more():\n    return 2\n" + "# fancy\n" * 12,
    "tiny/heavy.py": "def crunch():\n    return 3\n" + "# heavy\n" * 12,
    "projects/alpha/alpha_pkg/__init__.py": "from .model import build\n",
    "projects/alpha/alpha_pkg/model.py": "def build():\n    return 'alpha'\n" + "# alpha\n" * 12,
    "projects/beta/beta_pkg/__init__.py": "def beta():\n    return 'beta'\n" + "# beta\n" * 12,
    "native/CMakeLists.txt": "add_library(k kernels/keep.cu kernels/gone.cu)\n# kernels/gone.cu was added in 2019\n",
    "native/kernels/keep.cu": '#include "gone.h"\n// see gone.h for the layout\nint keep() { return 1; }\n',
    "native/kernels/gone.cu": "int gone() { return 2; }\n",
    "native/kernels/gone.h": "int gone();\n",
    "README.md": "The first project lies in projects/alpha/alpha_pkg, the second in projects/beta/beta_pkg.\n",
    "test_core.py": "from tiny.core import answer\nassert answer()==42\n",
}
DROPS = ["alpha", "beta", "fancy", "heavy", "kernel-gone"]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-kept-names-")))
        self.root = self.base / "repo"
        for name, text in FILES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = {"schema_version": 1, "name": "Tiny", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["tiny/__init__.py", "tiny/core.py"]},
            {"id": "packaging", "label": "Package build script", "paths": ["setup.py"]},
            {"id": "plugins", "label": "Plugins", "paths": ["tiny/plugins.py"], "depends_on": ["core"]},
            {"id": "fancy", "label": "Fancy output", "paths": ["tiny/fancy.py", "tiny/fancy_more.py"]},
            {"id": "heavy", "label": "Heavy math", "paths": ["tiny/heavy.py"]},
            {"id": "alpha", "label": "Project Alpha", "paths": ["projects/alpha"]},
            {"id": "beta", "label": "Project Beta", "paths": ["projects/beta"]},
            {"id": "native", "label": "Native kernel", "paths": ["native/kernels/keep.cu"]},
            {"id": "kernel-gone", "label": "Old kernel", "paths": ["native/kernels/gone.cu", "native/kernels/gone.h"]}]}
        # (every capability has a check of its own, so that a job of any selection is ready to start)
        self.manifest["checks"] = [{"name": "check-" + node["id"], "argv": [sys.executable, "-B", "test_core.py"], "capabilities": [node["id"]],
                                    "inputs": ["test_core.py"], "compare": "output"} for node in self.manifest["capabilities"]]
        self.state = self.base / "state"
        self.secret = "private-test-token-" + "A" * 48
        self.enterContext(patch.object(ExecutionController, "_start", return_value=None))  # no worker is launched

    def planned(self, excluded=DROPS, **manifest):
        return plan_capabilities(self.root, {**self.manifest, **manifest}, excluded=list(excluded))

    def found(self, report, held=True):
        return sorted((item["file"], item["path"], item["kind"]) for item in report["findings"] if bool(item.get("quiet")) != held)

    def controller(self, **manifest):
        return ExecutionController(self.root, {**self.manifest, **manifest}, self.state / "jobs", runner_argv=[sys.executable, "-c", "pass"],
                                   allow_execution=True, strategy="fixed")

    def selection(self, controller, excluded=DROPS, **more):
        return {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": 50,
                "locked": [], "excluded": list(excluded), **more}


class CheckTests(Fixture):
    def test_a_kept_build_script_that_lists_the_packages_of_dropped_projects_is_found(self):
        report = kept_names.check(self.root, self.planned(), ["packaging"])
        # The path in the dictionary and the one that is joined; the docstring and the comment are prose and say nothing.
        self.assertEqual(self.found(report), [("setup.py", "projects/alpha/alpha_pkg", "directory"), ("setup.py", "projects/beta/beta_pkg", "directory")])
        by_path = {item["path"]: item for item in report["findings"]}
        first = by_path["projects/alpha/alpha_pkg"]
        self.assertEqual((first["line"], first["names"], first["capabilities"], first["kept"], first["reason"], first["sites"]),
                         (7, "projects/alpha/alpha_pkg", ["alpha"], ["packaging"], "owner_choice", 1))
        self.assertEqual((by_path["projects/beta/beta_pkg"]["line"], by_path["projects/beta/beta_pkg"]["names"]), (9, "projects/beta/beta_pkg"))
        self.assertEqual((report["holding"], report["quiet"], report["total"]), (2, 0, 2))
        self.assertEqual(kept_names.unkept(report, ["packaging", "plugins"]), [{"capability": "packaging", "names": ["alpha", "beta"]}])
        # In words: for any reader the capabilities by their labels and no path; for the owner the files and lines.
        labels = kept_names.labels_of(self.planned())
        said = kept_names.sentence(report, labels)
        self.assertIn('"Package build script" names code of "Project Alpha", "Project Beta"', said)
        self.assertIn("2 names in 1 kept capability", said)
        self.assertIn("scope_reason", said)
        self.assertNotIn("setup.py", said)
        self.assertNotIn("projects/", said)
        self.assertEqual(kept_names.words(first, labels), 'setup.py:7 names projects/alpha/alpha_pkg (the directory projects/alpha/alpha_pkg of "Project Alpha")')

    def test_a_selection_that_keeps_what_the_script_names_or_does_not_keep_the_script_has_nothing_to_find(self):
        self.assertEqual(kept_names.check(self.root, self.planned(["fancy", "heavy", "kernel-gone"]), ["packaging"])["findings"], [])
        self.assertEqual(kept_names.check(self.root, self.planned())["findings"], [])  # the script is rewritten for the selection
        # One of the two projects stays: the other one is still named.
        report = kept_names.check(self.root, self.planned(["beta", "fancy", "heavy", "kernel-gone"]), ["packaging"])
        self.assertEqual(self.found(report), [("setup.py", "projects/beta/beta_pkg", "directory")])
        # A capability that the selection itself leaves out is not kept, whatever the list says.
        self.assertEqual(kept_names.check(self.root, self.planned(DROPS + ["packaging"]), ["packaging"])["findings"], [])

    def test_imports_and_modules_in_strings_are_read_and_a_guarded_import_holds_nothing_back(self):
        report = kept_names.check(self.root, self.planned(), ["plugins"])
        # The lazy import and the module named in a string hold back ...
        self.assertEqual(self.found(report), [("tiny/plugins.py", "tiny/fancy.py", "module"), ("tiny/plugins.py", "tiny/heavy.py", "import")])
        # ... the import under a try that takes the failed import does not, nor the one in its else, which runs
        # only where the optional module is there (detectron2's export package loads its caffe2 part so).
        quiet = [(item["path"], item["quiet"], item["line"]) for item in report["findings"] if item.get("quiet")]
        self.assertEqual(quiet, [("tiny/fancy_more.py", "guarded", 6)])
        self.assertEqual(kept_names.unkept(report, ["plugins"]), [{"capability": "plugins", "names": ["fancy", "heavy"]}])
        # A clause that raises needs the module after all, and one for every exception names no failed import.
        for clause in ("except ImportError:\n    raise SystemExit('fancy is needed')\n", "except Exception:\n    shine = None\n"):
            (self.root / "tiny/plugins.py").write_text("try:\n    from .fancy import shine\n" + clause)
            again = kept_names.check(self.root, self.planned(), ["plugins"])
            self.assertEqual(self.found(again), [("tiny/plugins.py", "tiny/fancy.py", "import")], clause)

    def test_files_the_manifest_carries_are_read_as_text_and_prose_is_not_read(self):
        carried = {"carry": ["native/CMakeLists.txt", "native/kernels/keep.cu", "README.md"]}
        report = kept_names.check(self.root, self.planned(**carried))
        # The build file's list of sources and the kernel's include, each beside the file that says it; the
        # comments say nothing, and a README that names dropped projects breaks nothing.
        self.assertEqual(self.found(report), [("native/CMakeLists.txt", "native/kernels/gone.cu", "file"), ("native/kernels/keep.cu", "native/kernels/gone.h", "file")])
        self.assertEqual({item["file"]: (item["line"], item["sites"], item["reason"]) for item in report["findings"]},
                         {"native/CMakeLists.txt": (1, 2, "file_choice"), "native/kernels/keep.cu": (1, 2, "file_choice")})
        self.assertEqual((report["read"], report["unread"]), (2, {}))
        self.assertEqual([item["capabilities"] for item in report["findings"]], [["kernel-gone"], ["kernel-gone"]])
        # With the old kernel selected nothing is dropped that they name.
        self.assertEqual(kept_names.check(self.root, self.planned(["alpha", "beta", "fancy", "heavy"], **carried))["findings"], [])

    def test_what_cannot_be_read_or_parsed_stops_nothing(self):
        planned = self.planned()
        # A file that is no Python any parser takes is read as text: the path in it is still found.
        (self.root / "setup.py").write_text("print 'building'\nPROJECTS = {'a': 'projects/alpha/alpha_pkg'}\n# projects/beta/beta_pkg\n")
        report = kept_names.check(self.root, planned, ["packaging"])
        self.assertEqual(self.found(report), [("setup.py", "projects/alpha/alpha_pkg", "directory")])
        self.assertEqual(self.found(report, held=False), [("setup.py", "projects/beta/beta_pkg", "directory")])
        # A binary file, a file that is gone and one that is too large are left out, and the check says so.
        (self.root / "setup.py").write_bytes(b"\0\1\2 projects/alpha/alpha_pkg")
        self.assertEqual(kept_names.check(self.root, planned, ["packaging"])["findings"], [])
        (self.root / "setup.py").unlink()
        self.assertEqual(kept_names.check(self.root, planned, ["packaging"])["unread"], {"missing": 1})
        (self.root / "setup.py").write_text("X = 'projects/alpha/alpha_pkg'\n" + "#" * (kept_names.MAX_SOURCE + 1))
        self.assertEqual(kept_names.check(self.root, planned, ["packaging"])["unread"], {"large": 1})
        # A directory that is no repository of Git's: the plan's own files are what a name can mean.
        self.assertEqual(kept_names.tracked(self.base), frozenset())
        (self.root / "setup.py").write_text(FILES["setup.py"])
        self.assertEqual(len(kept_names.check(self.root, planned, ["packaging"], files=frozenset())["findings"]), 2)

    def test_what_each_capability_names_is_read_once_for_the_agent(self):
        names = kept_names.named(self.root, self.planned([]))
        self.assertEqual(names["packaging"], ["alpha", "beta"])
        # What a capability depends on is never dropped under it, so it is not told (plugins needs core by its manifest).
        self.assertEqual(names["plugins"], ["fancy", "heavy"])
        self.assertNotIn("core", names)
        self.assertNotIn("alpha", names)   # a project that names only itself names nobody

    def test_the_gate_of_a_submission_holds_back_and_a_written_reason_starts_it(self):
        planned = self.planned()
        self.assertIsNone(kept_names.submitted(self.root, planned))
        with self.assertRaises(kept_names.KeptNamesDropped) as raised:
            kept_names.submitted(self.root, planned, carried=["packaging"])
        self.assertIn('"Package build script" names code of', str(raised.exception))
        self.assertEqual(raised.exception.details[0], 'setup.py:7 names projects/alpha/alpha_pkg (the directory projects/alpha/alpha_pkg of "Project Alpha")')
        waived = kept_names.submitted(self.root, planned, REASON, carried=["packaging"])
        self.assertEqual((waived["decision"], waived["reason"], waived["report"]["holding"]), ("waived", REASON, 2))
        self.assertIn("names code that it drops (2 names; kept: \"Package build script\")", kept_names.started_anyway(waived, kept_names.labels_of(planned)))
        with self.assertRaisesRegex(ValueError, "scope_reason must be text"):
            kept_names.submitted(self.root, planned, "   ", carried=["packaging"])
        # A check that cannot be made refuses nothing, and says that it was not made.
        with patch.object(kept_names, "check", side_effect=OSError("no such device")):
            self.assertEqual(kept_names.submitted(self.root, planned, carried=["packaging"])["decision"], "unavailable")


class AgentTests(Fixture):
    def asked(self, answer, call):
        calls = []
        with patch.object(effort_runner, "run_agent", side_effect=lambda *args, **kwargs: calls.append(args) or answer):
            result = call()
        [(_, _, prompt, _, _)] = calls
        return result, prompt.rsplit("\n", 1)[0], json.loads(prompt.splitlines()[-1])

    def option(self, title, excluded=(), carried=()):
        return {"title": title, "when": "When " + title.lower() + " is wanted.", "summary": "It does " + title.lower() + ".",
                "selection": {"locked": [], "excluded": list(excluded), "carried": list(carried)}}

    def test_the_agent_is_told_what_each_capability_names_and_the_rule(self):
        controller = self.controller()
        chat = {"status": "completed", "result": {"reply": "Fine.", "selection": None, "view": None}}
        _, instructions, context = self.asked(chat, lambda: review_chat.reply(controller, [{"role": "user", "text": "What should stay?"}], {"locked": [], "excluded": []}))
        by_id = {node["id"]: node for node in context["capabilities"]}
        self.assertEqual((by_id["packaging"]["names"], by_id["plugins"]["names"]), (["alpha", "beta"], ["fancy", "heavy"]))
        self.assertNotIn("names", by_id["core"])
        # Both of its tasks end with the same paragraphs on kept code that names other code (one entry of the catalog).
        rule = prompts.text("review_chat.kept_names")
        self.assertTrue(instructions.endswith("\n\n" + rule))
        self.assertTrue(review_chat._advice_prompt("{}").endswith("\n\n" + rule + "\n{}"))
        for said in ("code that is kept as the original's is never edited, by anyone.",
                     "setup.py, setup.cfg, pyproject.toml, MANIFEST.in, CMakeLists.txt, a Makefile, package.json",
                     "`names` (where a capability has it) lists the capabilities whose code its files name",
                     "takes out again what names dropped code, with a note that says which and why"):
            self.assertIn(said, rule)
        self.assertIn("offer the two ways out: to leave it to be rewritten, or to select what it names", instructions)
        self.assertIn("A build or packaging file belongs in `carried` only in an option that drops nothing of what it names", prompts.text("review_chat.advice"))

    def test_an_option_that_keeps_a_script_which_names_what_it_drops_is_offered_without_keeping_it(self):
        controller = self.controller()
        advice = {"status": "completed", "result": {"options": [
            self.option("Core library", excluded=DROPS, carried=["packaging", "plugins"]),
            self.option("Everything", carried=["packaging"]),
            self.option("Without the projects", excluded=["alpha", "beta"], carried=["plugins"])]}}
        result, _, context = self.asked(advice, lambda: review_chat.advise(controller, {"locked": [], "excluded": []}))
        core, everything, library = result["options"]
        # What names dropped code is not kept as the original's, and the option says which and what it names ...
        self.assertEqual(core["selection"]["carried"], [])
        self.assertEqual(core["unkept"], [{"capability": "packaging", "names": ["alpha", "beta"]}, {"capability": "plugins", "names": ["fancy", "heavy"]}])
        self.assertEqual((core["held"], core["kept"]), (0, 4))
        # ... the same capability is kept where the option drops nothing of what it names.
        self.assertEqual((everything["selection"]["carried"], everything["held"], "unkept" in everything), (["packaging"], 1, False))
        self.assertEqual((library["selection"]["carried"], "unkept" in library), (["plugins"], False))
        self.assertEqual({node["id"]: node.get("names") for node in context["capabilities"]}["packaging"], ["alpha", "beta"])

    def test_a_reply_that_keeps_such_a_script_has_it_taken_out_and_says_so(self):
        controller = self.controller()
        chat = {"status": "completed", "result": {"reply": "I kept the build script as it is.", "view": None,
                                                  "selection": {"locked": [], "excluded": DROPS, "carried": ["packaging"]}}}
        result, _, _ = self.asked(chat, lambda: review_chat.reply(controller, [{"role": "user", "text": "Keep one more as it is"}],
                                                                  {"locked": [], "excluded": DROPS, "carried": []}))
        self.assertEqual(result["selection"], {"locked": [], "excluded": DROPS, "carried": []})
        self.assertEqual(result["unkept"], [{"capability": "packaging", "names": ["alpha", "beta"]}])
        # Where nothing it names is dropped the answer goes through as it is.
        chat["result"]["selection"] = {"locked": [], "excluded": [], "carried": ["packaging"]}
        result, _, _ = self.asked(chat, lambda: review_chat.reply(controller, [{"role": "user", "text": "Keep it"}], {"locked": [], "excluded": []}))
        self.assertEqual((result["selection"]["carried"], "unkept" in result), (["packaging"], False))


class SubmitTests(Fixture):
    def post(self, server, body, key):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=120)
        try:
            connection.request("POST", "/api/jobs", body=json.dumps(body),
                               headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.secret, "Idempotency-Key": key})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def review(self):
        self.served = self.controller()
        server = ReviewServer(self.served, auth_token=self.secret, document=b"<html>Review</html>", submit=KEPT)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def jobs(self):
        directory = self.state / "jobs" / "jobs"
        return sorted(path.name for path in directory.iterdir()) if directory.is_dir() else []

    def test_the_page_s_submit_is_held_back_before_the_review_is_made_again_and_starts_with_a_reason(self):
        server = self.review()
        body = lambda **more: {**self.selection(self.served, carried=["packaging"]), "operation_contract_digest": self.served.operation_contract_digest, **more}
        with patch.object(ExecutionController, "keeping", side_effect=AssertionError("the review is not made again for a selection that is held back")):
            status, answer = self.post(server, body(), "page-request-0001")
        # The scope check's code, so that every client asks for the written reason the same way; labels, and no path.
        self.assertEqual((status, answer["code"]), (422, "scope_check_blocked"))
        self.assertIn('"Package build script" names code of "Project Alpha", "Project Beta"', answer["error"])
        self.assertEqual(answer["kept_names"], [{"capability": "packaging", "names": ["alpha", "beta"]}])  # in ids, for the page's own words
        self.assertNotIn("setup.py", json.dumps(answer))
        self.assertNotIn("detail", answer)
        self.assertEqual(self.jobs(), [])
        # With the reason the job starts, says in counts that it did, and keeps the findings and the reason.
        status, job = self.post(server, body(scope_reason=REASON), "page-request-0002")
        self.assertEqual((status, job["status"]), (202, "queued"))
        directory = self.state / "jobs" / "jobs" / job["job_id"]
        record = json.loads((directory / kept_names.JOB_RECORD).read_text())
        self.assertEqual((record["decision"], record["reason"], [item["path"] for item in record["report"]["findings"]]),
                         ("waived", REASON, ["projects/alpha/alpha_pkg", "projects/beta/beta_pkg"]))
        events = json.loads((directory / "public.json").read_text())["events"]
        self.assertEqual([event["message"] for event in events if event.get("codes") == ["kept_names_waived"]],
                         ['Kept code of this selection names code that it drops (2 names; kept: "Package build script"). The job started with its owner\'s '
                          "written reason, and kept code is never edited: an installation or an import that needs those names can fail."])
        # A selection that keeps the script and drops nothing it names, and one that does not keep it, start as ever.
        for at, choice in enumerate([self.selection(self.served, ["fancy", "heavy", "kernel-gone"], carried=["packaging"]), self.selection(self.served)]):
            status, job = self.post(server, {**choice, "operation_contract_digest": self.served.operation_contract_digest}, "page-request-001%d" % at)
            self.assertEqual((status, job["status"]), (202, "queued"), choice)
            self.assertFalse((self.state / "jobs" / "jobs" / job["job_id"] / kept_names.JOB_RECORD).exists())

    def test_a_review_whose_own_manifest_carries_such_a_file_is_held_back_by_the_job_s_gate(self):
        # The run's own settings keep the build file (carry= at its start): no page's choice, the same hazard.
        controller = self.controller(carry=["native/CMakeLists.txt"])
        with self.assertRaises(kept_names.KeptNamesDropped) as raised:
            controller.submit(self.selection(controller), "request-0001")
        self.assertEqual(raised.exception.details, ['native/CMakeLists.txt:1 names kernels/gone.cu (the file native/kernels/gone.cu of "Old kernel"), 2 times'])
        self.assertEqual(raised.exception.holders, [{"capability": None, "names": ["kernel-gone"]}])  # a kept file of no capability
        self.assertEqual(self.jobs(), [])
        job = controller.submit(self.selection(controller), "request-0002", scope_reason=REASON)
        self.assertEqual(job["status"], "queued")
        job = controller.submit(self.selection(controller, ["alpha", "beta", "fancy", "heavy"]), "request-0003")
        self.assertEqual(job["status"], "queued")


if __name__ == "__main__":
    unittest.main()
