# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge of the selected capabilities, frozen selection, and bounded package regression tests."""
import contextlib
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nanolize.capabilities import plan_capabilities
from nanolize.knowledge import (
    build_knowledge, compile_knowledge, normalize_knowledge, query_knowledge,
    read_knowledge_package, write_knowledge_package,
)
from nanolize import rewrite
from nanolize.rewrite_policy import rewrite_policy


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="knowledge-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = self.root / "original"
        self.original.mkdir()
        (self.original / "core.py").write_text("raise RuntimeError('target must never execute')\n")
        (self.original / "optional.py").write_text("raise RuntimeError('target must never execute')\n")
        self.manifest = {"schema_version": 1, "name": "Example", "goal": "Implement selected capabilities.",
            "capabilities": [
                {"id": "core", "label": "Core", "description": "Return a structured result.", "paths": ["core.py"], "required": True,
                 "features": [{"id": "result", "label": "Results", "description": "Describe processing results."}]},
                {"id": "optional", "label": "Optional", "description": "Render an optional report.", "paths": ["optional.py"], "depends_on": ["core"]}],
            "checks": []}

    def plan(self, enrichment=None, excluded=None):
        manifest = copy.deepcopy(self.manifest)
        if enrichment is not None:
            manifest["knowledge"] = build_knowledge(manifest, enrichment)
        return plan_capabilities(self.original, manifest, excluded=excluded or [])

    def item(self, identifier="api", caps=None, **changes):
        return {"id": identifier, "capabilities": ["core"] if caps is None else caps,
                "kind": "interface", "statement": "The result contains one integer.",
                "status": "reviewed", "evidence_ids": [], "details": {"outputs": ["One integer."]}, **changes}

    def enrichment(self, *items, **extra):
        return {"schema_version": 1, "contracts": list(items), **extra}

    def test_static_summaries_keep_unknowns_and_never_read_implementation(self):
        library = build_knowledge(self.manifest)
        self.assertEqual(set(library), {"schema_version", "overview", "source_binding", "capabilities_sha256", "contracts", "relations", "evidence"})
        self.assertEqual(library["source_binding"], {})
        self.assertEqual({c["capabilities"][0] for c in library["contracts"] if c["kind"] == "unknown"}, {"core", "optional"})
        self.assertNotIn("raise RuntimeError", json.dumps(library))
        self.assertFalse(any(c["details"] for c in library["contracts"]))
        self.assertTrue(all(c["status"] in {"reviewed", "unknown"} for c in library["contracts"]))

    def test_enrichment_is_separate_and_does_not_clear_unknowns(self):
        library = build_knowledge(self.manifest, self.enrichment(self.item()))
        self.assertIn("api", {c["id"] for c in library["contracts"]})
        self.assertTrue(any(c["kind"] == "unknown" and c["capabilities"] == ["core"] for c in library["contracts"]))
        again = build_knowledge({**self.manifest, "knowledge": library})
        self.assertEqual(again, library)
        with self.assertRaisesRegex(ValueError, "Duplicate contract"):
            build_knowledge({**self.manifest, "knowledge": library}, self.enrichment(self.item()))

    def test_source_binding_rejects_changed_graph_and_unbound_library(self):
        understanding = {"graph_sha256": "a" * 64, "source": {"content_sha256": "b" * 64, "git_head": "c" * 40},
                         "nodes": [], "relations": [], "review_status": "owner_reviewed"}
        library = build_knowledge({**self.manifest, "understanding": understanding})
        self.assertEqual(library["source_binding"]["graph_sha256"], "a" * 64)
        with self.assertRaisesRegex(ValueError, "differs"):
            normalize_knowledge(library, ["core", "optional"], {**understanding, "graph_sha256": "d" * 64})
        with self.assertRaisesRegex(ValueError, "differs"):
            normalize_knowledge(library, ["core", "optional"])
        with self.assertRaisesRegex(ValueError, "differs"):
            build_knowledge({**self.manifest, "understanding": understanding}, {"schema_version": 1, "source_binding": {}})

    def test_graph_relationships_are_evidence_with_their_counts_and_no_requirement(self):
        # The block of a bound manifest: one relation for a pair, with how many references of each kind.
        understanding = {"graph_sha256": "a" * 64, "source": {"content_sha256": "b" * 64, "git_head": "c" * 40},
            "review_status": "owner_reviewed",
            "nodes": [{"capability_id": "core", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 2}],
            "relations": [{"source": "core", "target": "optional", "kind": "related", "evidence": "extracted",
                           "counts": {"imports": 2, "calls": 3}, "from_init": 0, "modules": 0}]}
        library = build_knowledge({**self.manifest, "understanding": understanding})
        related = [r for r in library["relations"] if r["kind"] == "related"]
        self.assertEqual([(r["source"], r["target"], r["status"]) for r in related], [("core", "optional", "extracted")])
        evidence = next(e for e in library["evidence"] if e["id"] in related[0]["evidence_ids"])
        self.assertEqual(evidence["kind"], "graph")
        self.assertIn("resolved through an import: calls 3, imports 2.", evidence["description"])
        self.assertNotIn("Graphify", json.dumps(library))
        # Nothing of the block is a requirement, and the host's summaries stay reviewed with a block as without.
        self.assertEqual([(r["source"], r["target"]) for r in library["relations"] if r["kind"] == "required"],
                         [(n["id"], target) for n in self.manifest["capabilities"] for target in n.get("depends_on", [])])
        self.assertEqual({c["status"] for c in library["contracts"]}, {c["status"] for c in build_knowledge(self.manifest)["contracts"]})

    def test_dangling_capability_and_evidence_and_duplicate_ids_rejected(self):
        cases = [self.item(caps=["missing"]), self.item(evidence_ids=["absent"]), self.item(caps=["core", "core"])]
        for item in cases:
            with self.subTest(item=item), self.assertRaises(ValueError):
                build_knowledge(self.manifest, self.enrichment(item))
        with self.assertRaises(ValueError):
            build_knowledge(self.manifest, self.enrichment(self.item(), self.item()))

    def test_observation_requires_provenance_and_required_relations_require_review(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            build_knowledge(self.manifest, self.enrichment(self.item(status="observed")))
        library = build_knowledge(self.manifest, self.enrichment(self.item(status="observed", evidence_ids=["observation"]),
            evidence=[{"id": "observation", "kind": "observation", "description": "A caller-supplied observation; no runner was invoked."}]))
        self.assertTrue(any(c["status"] == "observed" for c in library["contracts"]))
        with self.assertRaisesRegex(ValueError, "explicit review"):
            build_knowledge(self.manifest, self.enrichment(relations=[{"id": "r", "source": "core", "target": "optional", "kind": "required", "status": "extracted", "evidence_ids": []}]))

    def test_source_payloads_absolute_paths_ast_and_nonfinite_values_rejected(self):
        for statement in ["def f(): return 1", "```python\nprint(1)\n```", "Read /lustre/private/impl.py", "Read C:\\Users\\me\\impl.py", "ast.FunctionDef body", "A" * 201]:
            with self.subTest(statement=statement), self.assertRaises(ValueError):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        with self.assertRaises(ValueError):
            build_knowledge(self.manifest, {"schema_version": 1, "overview": float("nan")})
        with self.assertRaises(ValueError):
            build_knowledge(self.manifest, self.enrichment(self.item(details={"inputs": {"ast": "body"}})))

    def test_private_absolute_paths_are_rejected_but_portable_locations_kept(self):
        for statement in ["Read /data/workspace/x/impl.py", "Read /nfs/x or /Volumes/y", "Read \\\\host\\share\\x",
                          "Read path:/data/x", "Read [/nfs/x]", "Read a,/home/u"]:
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, "absolute location"):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        for statement in ["Output goes to /dev/null or /tmp/out.", "It reads /etc/hosts and caches in ~/.cache/tool."]:
            build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        # python-dotenv: a fact of a test whose parameters are 'C:\\Users' and 'C:\\Users\\' was dropped. The bare
        # directory names no host and no user, as /home names none; what lies in it does.
        for statement in ["The values 'C:\\Users' and 'C:\\Users\\' read back as they were written.",
                          "The value C:\\Windows is kept, and so is /home."]:
            build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        # python-dotenv: three facts named the test's own value "/path/to/script.py". The placeholder directory
        # of documentation and tests names no host, whatever file it ends in.
        for statement in ['A main module with a file attribute such as "/path/to/script.py" is not interactive.',
                          "Given C:\\path\\to\\setup.py or /path/to/pkg/mod.py the name is kept."]:
            build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        for statement in ["Saved in C:\\Users\\alice", "Found in C:\\Windows\\System32", "In C:\\Program Files (x86)\\Tool\\x.dll",
                          "In c:/programdata/tool", "Imported from /app/path/to/mod.py", "Read /pathology/to/x.py",
                          "Read /home/alice/path/to/x.py", "In D:\\work\\path\\to\\x.py"]:
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, "absolute location"):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))

    def test_a_typographic_quotation_mark_ends_a_path_as_an_ascii_quote_does(self):
        # python-dotenv: a fact that quoted a test's value as “C:\Users\” was refused (the matched text was
        # 'C:\Users\”,': the closing mark read as what lies in the profile directory); with ASCII quotes it was kept.
        from nanolize.knowledge import local_location
        for statement in ["Round trips keep “C:\\Users\\”, “C:\\Users” and “a\\b” as they were written.",
                          "The values ‘C:\\Users\\’ and «C:\\Windows\\» are kept, and so is „C:\\\\Users\\\\“.",
                          "The value 「C:\\Users\\」 is kept, and so are /home/” and “~alice/”."]:
            with self.subTest(statement=statement):
                self.assertIsNone(local_location(statement))
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        for mark in "‘’‚‛“”„‟«»‹›「」『』＂＇":  # whichever mark closes the quotation
            with self.subTest(mark=mark):
                self.assertIsNone(local_location("It keeps " + mark + "C:\\Users\\" + mark + ", then the rest."))
                # What lies in the directory is a location in these quotes too, and the mark is no part of it.
                self.assertEqual(local_location("Saved in " + mark + "C:\\Users\\alice" + mark + ", then the rest."),
                                 "C:\\Users\\alice")
                self.assertEqual(local_location("Read /home/alice/notes" + mark + ", then the rest."), "/home/alice/notes")
        for statement in ["Saved in “C:\\Users\\alice”.", "Saved as ‘C:\\Users\\alice\\x.txt’, then read.",
                          "Found in «C:\\Windows\\System32».", "Shared as “\\\\host\\share\\x”.", "In “D:\\work\\repo\\x.py”.",
                          "As “~alice/project/x”.", "Kept in /lustre/fs1/project/x”, then read.",
                          "A name with one: C:\\Users\\O’Brien\\x.txt"]:
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, "absolute location"):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))

    def test_a_path_may_start_after_a_typographic_quotation_mark_as_after_an_ascii_quote(self):
        # Review: a host path right after a typographic mark was no location (“/home/alice/notes” reached an
        # author, '/home/alice/notes' did not), and a public view left it and “C:\Users\alice” unredacted.
        from nanolize.knowledge import _LOCAL, local_location
        # The home directory is a directory of this run and refused wherever it stands, in a file: URL too:
        # one that no statement here names, so that the host these tests run on decides nothing.
        self.enterContext(mock.patch.object(Path, "home", return_value=Path("/home/runner-of-these-tests")))
        marks = "‘’‚‛“”„‟«»‹›「」『』＂＇"
        refused = ['Saved in "/home/alice/notes" then.', 'Kept in "/lustre/fs1/project/x".', 'See "/srv2/app/mod.py".',
                   'In "C:\\Users\\alice", then', 'As "~alice/project/x".', 'Shared as "\\\\host\\share\\x".',
                   'Built with "-I/home/alice/include".',
                   'Linked as "//data/share/x".', 'Under "/c/Users/alice/x" and "/tmp/out".']
        # What is a product value in ASCII quotes is one in these: nothing but a host path is newly refused.
        kept = ['The route "/app" and the command "/sendMessage" are answered.', 'It reads "/etc/hosts" and "/dev/null".',
                'Output goes to "/tmp/out" and "~/.cache/tool".', 'A file attribute such as "/path/to/script.py" is kept.',
                'It answers "GET /data/items" and "POST /home/feed".', 'It fetches "https://example.com/home/user/data".',
                'Relative "./data/x" and "../home/u" stay relative.', 'The placeholder "{repo}/data/x" is expanded.',
                'An example such as "C:\\path\\to\\wheel.whl" keeps its backslashes.',
                'Static files are served under "/app/static/site.css".', 'The route "/users/42/posts" lists them.',
                'The values "C:\\Users\\" and "/home" are kept.', 'The page "/docs/index.html" links to "/static/app.js".',
                'Fetched from "file:///home/alice/x.txt".']
        for mark in marks:
            for statement in refused + kept:
                with self.subTest(mark=mark, statement=statement):
                    self.assertEqual(local_location(statement.replace('"', mark)), local_location(statement))
        self.assertTrue(all(local_location(statement) for statement in refused))
        self.assertFalse(any(local_location(statement) for statement in kept))
        for statement in ["Saved in “/home/alice/notes” then.", "Kept in ‘/lustre/fs1/project/x’.", "See «/srv2/app/mod.py»."]:
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, "absolute location"):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        for statement in ["The route “/app” and the file “/etc/hosts” stay values.", "It answers “GET /data/items”."]:
            build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        # A public view redacts after a mark what it redacts after a quote.
        for mark in marks:
            for text in ("Saved in %s/home/alice/notes%s then.", "Kept in %sC:\\Users\\alice%s.", "See %s\\\\host\\share%s."):
                with self.subTest(mark=mark, text=text):
                    self.assertNotRegex(_LOCAL.sub("<path>", text % (mark, mark)), "alice|host")
        self.assertEqual(_LOCAL.sub("<path>", "It reads “/etc/hosts” and answers “GET /data/items”."),
                         "It reads “/etc/hosts” and answers “GET /data/items”.")
        # Long runs of marks and slashes are read once.
        import time
        started = time.perf_counter()
        for text in ("“/a" * 80000, "/home/" + "”" * 200000, "“/a/b”" * 40000):
            local_location(text)
            _LOCAL.sub("<path>", text)
        self.assertLess(time.perf_counter() - started, 20)

    def test_a_location_of_a_host_is_still_rejected_wherever_it_appears(self):
        # What the filter is for, written before it was narrowed to let product values through.
        for statement in ["Reads /home/alice/project/impl.py", "Open /Users/alice/x.txt", "Copied to /root/work/x",
                          "Mounted at /mnt/disk/x", "See /lustre/fs1/project/x", "Kept in /var/folders/ab/T/x",
                          "Installed in /opt/conda/envs/x/lib", "Built in /workspace/repo/x.py", "Cached in /scratch/u/x",
                          "Saved as C:\\Users\\alice\\x.txt", "Saved as C:/Users/alice/x.txt", "Saved as C:\\\\Users\\\\alice",
                          "In D:\\Program Files\\Tool\\x.dll",
                          "Shared as \\\\host\\share\\x", "Shared as \\\\\\\\host\\\\share\\\\x", "'/home/alice/x'", "=/data/x/y",
                          "Saved as c:\\users\\alice\\x.txt", "Linked as //data/share/x"]:
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, "absolute location"):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))

    def test_a_host_path_under_an_unlisted_directory_is_rejected_by_what_it_names(self):
        # Review of the narrowed rule: with the home and working directories elsewhere (a container, a CI
        # runner, a cluster) these reached an author. A file of source code, a home directory at any depth
        # and the directories only hosts have are refused whatever the path starts with.
        from nanolize.knowledge import local_location
        for statement in ["Imported from /app/src/pkg/mod.py", "The checkout is /project/alice/repo/setup.py",
                          "CI ran /builds/group/proj/tests/test_a.py", "The runner has /github/workspace/src/a.py",
                          "The runner has /__w/repo/repo/src/a.py", "Loaded /usr/local/lib/python3.11/site-packages/pkg/mod.py",
                          "On macOS /users/alice/x.py", "Settings in /srv2/job/setup.cfg and /ci/job/pyproject.toml",
                          "Linked /nix/store/abc-python/lib/x.so", "From /miniconda3/envs/x/lib/python3.11/site-packages/a.py",
                          "In D:\\work\\repo\\x.py", "In C:\\Temp\\x.py", "In E:/jenkins/workspace/job/x.py", "Read C:\\private\\impl.py",
                          "On /cluster/home/alice/x", "On /global/homes/a/alice/x", "On /export/home/alice/x",
                          "On /System/Volumes/Data/Users/alice/x", "Under /c/Users/alice/x", "Under /cygdrive/c/Users/alice/x",
                          "Under /mnt/c/Users/alice/x", "On /pscratch/sd/a/alice/x", "On /scratch2/alice/x", "On /work/alice/x",
                          "On /net/host/alice/x", "On /lustre2/alice/x", "On /media/alice/USB/x", "In /run/user/1000/x",
                          "In /run/media/alice/x", "In /Library/Frameworks/Python.framework/Versions/x",
                          "In /Applications/Xcode.app/Contents/x", "In /kaggle/working/x", "In /dbfs/mnt/x", "In /fsx/alice/x",
                          "In /nix/store/abc/bin/x", "As \\\\?\\D:\\work\\repo", "As ~alice/project/x",
                          "In /content/drive/MyDrive/x", "Twice /home//alice/x",
                          "Built with -I/home/alice/include -L/opt/lib/x", "-I/home/alice/include"]:
            with self.subTest(statement=statement):
                self.assertIsNotNone(local_location(statement))

    def test_a_file_url_is_a_value_of_the_product_unless_it_points_into_a_directory_of_this_run(self):
        # packaging: a test value was file:///home/user/project, PEP 610's own example of a direct URL. A path
        # could start after the slashes of a file: URL and was then judged like a path of a host, so the fact
        # that stated the value was dropped and its test stayed without one. Five assertions of this file
        # pinned that, by the owner's decision no longer: the path of such a URL is a value, and only a URL
        # into a directory this run uses is refused.
        from nanolize.knowledge import local_location, written_in
        # Review: with a home directory of /home/user or /home/alice the URLs below point into a directory of
        # this run and half of this test failed. The home directory is one that no statement here names.
        self.enterContext(mock.patch.object(Path, "home", return_value=Path("/home/runner-of-these-tests")))
        kept = ["A directory record with the URL file:///home/user/project and editable true is accepted.",
                "The URL file://localhost/home/user/project is kept as given.",
                "The URL file:///C:/Users/user/project is kept as given.",
                "The URL file:///srv/wheels/pkg-1.0-py3-none-any.whl is kept.",
                "A direct reference such as name @ file:///absolute/path is parsed.",
                "The requirement pip @ file:///localbuilds/pip-1.3.1.zip keeps its URL.",
                "Fetched from file:///home/alice/x.txt", "Fetched from file:/home/alice/x.txt",
                "Fetched from file:///C:/Users/alice/x", "From file://localhost/home/alice/x",
                "Installed from FILE:///opt/wheels/pkg.whl (the scheme in capitals).",
                "Both file:///home/user/a and 'file:///srv/b/c.py' are local.", "See file:///project/alice/x",
                # The path of such a URL: on a drive, after more slashes, with what a URL may carry behind it.
                "From file://C:/Users/alice/x.py", "From file:/C:/Users/alice/x", "From file:////home/alice/x",
                "Installed from file:///srv/wheels/pkg-1.0.whl#sha256=0a1b2c&subdirectory=src (a hash and a query).",
                "Cloned from git+file:///home/alice/repo.git@main#egg=pkg", "Two of them: file:///a,file:///home/alice/b",
                "Linked as [the wheel](file:///home/alice/pkg.whl) in the page."]
        for statement in kept:
            with self.subTest(statement=statement):
                self.assertIsNone(local_location(statement))
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        # A directory of this run is refused wherever it stands, in such a URL too: the home directory, the
        # working directory, a root the caller names and a directory text is written in.
        self.assertEqual(local_location("The copy is at file:///home/runner-of-these-tests/work/x and stays."),
                         "/home/runner-of-these-tests/work/x")
        here = os.getcwd()
        if len(Path(here).parts) > 2:  # a working directory of /app is no text to refuse
            self.assertEqual(local_location("The copy is at file://" + here + "/work/x and stays."), here + "/work/x")
        self.assertEqual(local_location("It read file:///tmp/job-1/worktree/setup.txt.", ["/tmp/job-1"]),
                         "/tmp/job-1/worktree/setup.txt.")
        self.assertIsNone(local_location("It read file:///tmp/job-1/worktree/setup.txt."))
        with written_in("/srv2/build/tree"):
            self.assertEqual(local_location("From file://localhost/srv2/build/tree/a.txt"), "/srv2/build/tree/a.txt")
        # A verifier: a directory of this run that a URL has to spell with percent-encoding was compared with
        # the URL as it is written, so file:///opt/nanolize%20audit/tree/config.ini was accepted for the run
        # root "/opt/nanolize audit/tree", where main refused it. The URL's path is compared decoded as well.
        root = "/opt/nanolize audit/tree"
        encoded = "The current input is " + (Path(root) / "config.ini").as_uri() + "."
        self.assertIn("nanolize%20audit", encoded)
        self.assertEqual(local_location("The current input is file://" + root + "/config.ini.", [root]), root + "/config.ini.")
        self.assertEqual(local_location(encoded, [root]), root + "/config.ini.")
        self.assertEqual(local_location("See /lustre/fs1/x first, then " + encoded, [root]), "/lustre/fs1/x")
        with written_in("/srv2/build tree/work"):
            self.assertEqual(local_location("From file://localhost/srv2/build%20tree/work/a.txt"), "/srv2/build tree/work/a.txt")
        # A URL elsewhere with such a spelling stays a value, and one that is not this run's directory when decoded.
        for statement in ["The public artifact URL file:///srv/public%20packages/pkg.whl is preserved.",
                          "The URL file:///opt/nanolize%20audit/trees/config.ini is another directory."]:
            self.assertIsNone(local_location(statement, [root]), statement)
        # What stands beside the URL is judged as it always was, and the first location is the one reported.
        self.assertEqual(local_location("From file:///home/user/project, copied to /home/alice/notes"), "/home/alice/notes")
        # Review: the URL was read up to the next blank, quote or bracket, so a path of a host glued to it
        # (in a list, in a link, in the next line of a recorded value) was let through with it. The URL ends
        # where another path can begin, and what follows is judged as it always was.
        for statement, found in [("Found in file:///wheels,/home/alice/b.txt", "/home/alice/b.txt"),
                                 ("See [file:///x](/home/alice/doc.md) for it.", "/home/alice/doc.md"),
                                 ("It printed file:///home/alice/x.txt\\n/home/alice/y.txt", "/home/alice/y.txt"),
                                 ("It printed file:///home/alice/x.txt\\\\n/lustre/fs1/y.txt", "/lustre/fs1/y.txt"),
                                 ("It printed file:///home/alice/x.txt\\tC:\\Users\\alice\\y", "C:\\Users\\alice\\y"),
                                 # Second review: more than one escape (an escaped CRLF, an empty line between).
                                 ("It printed file:///home/alice/x.txt\\r\\n/home/alice/y.txt", "/home/alice/y.txt"),
                                 ("It printed file:///home/alice/x.txt\\n\\n/mnt/disk/y.txt", "/mnt/disk/y.txt"),
                                 # Second review: an option or a key that ends in -file is no URL's scheme.
                                 ("Started with --log-file:/home/alice/run.log", "/home/alice/run.log"),
                                 ("Signed with key-file:/srv/keys/id.pem", "/srv/keys/id.pem"),
                                 ("Passed file:///x?config=/home/alice/app.cfg", "/home/alice/app.cfg"),
                                 ("Set to file:///srv/a:/home/alice/b", "/home/alice/b"),
                                 ("Given file:///a{/data/x/y}", "/data/x/y}"), ("Given file:///a[/mnt/disk/x]", "/mnt/disk/x]"),
                                 ("Not such a URL: file:C:\\Users\\alice\\x", "C:\\Users\\alice\\x"),
                                 ("Not such a URL: file:\\\\server\\share\\x", "\\\\server\\share\\x"),
                                 ("Not such a URL: logfile:/home/alice/run.log", "/home/alice/run.log")]:
            with self.subTest(statement=statement):
                self.assertEqual(local_location(statement), found)
                with self.assertRaisesRegex(ValueError, "absolute location"):
                    build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
        self.assertEqual(local_location("Read /lustre/fs1/x and then file:///home/user/project"), "/lustre/fs1/x")
        self.assertEqual(local_location("In /home/alice/a, under /tmp/job-1/b.", ["/tmp/job-1"]), "/home/alice/a,")
        self.assertEqual(local_location("Under /tmp/job-1/b, in /home/alice/a.", ["/tmp/job-1"]), "/tmp/job-1/b,")
        # A path of a host without the scheme is still one, and so is the path of another scheme without a host.
        for statement in ["Reads /home/user/project", "'/home/alice/x'", "Opened sqlite:///home/alice/app.db",
                          "Built with -I/home/alice/include", "A profile: C:/Users/alice/x"]:
            with self.subTest(statement=statement):
                self.assertIsNotNone(local_location(statement))

    def test_product_values_that_only_look_like_locations_are_kept(self):
        # Before: URL paths, routes, example paths and escaped newlines were refused as absolute locations
        # (five runs lost facts and designed tests to it; one manifest's interface sentence failed the plan).
        for statement in ["The cookie path '/app' is compared exactly, so 'app' removes nothing.",
                          "A URL path component such as '/a' is kept quoted.",
                          "The bot calls /sendMessage, then /editMessageText.",
                          "Redirects pass through /redirect/1 and /cookies/set.",
                          "A direct reference such as name @ file:///absolute/path is parsed.",
                          "A reference to gopher:/foo/com is refused as a URL.",
                          "https://example.com/home/user/data is fetched once.",
                          "GET /data/items lists them and POST /home/feed adds one.", "http://data/x is one host.",
                          "OPTIONS /data/items is allowed and TRACE /home/x is not.",
                          "The dump is exactly \"KEY:\\\\n  SUB: 1\\\\n\".", "A one-letter key dumps as a:\\\\n  b: 1",
                          "A Windows example such as C:\\path\\to\\wheel.whl keeps its backslashes.",
                          "A mixed path such as C:\\dir/sub\\file is normalized.", "Relative ./data/x and ../home/u stay relative.",
                          "The placeholder {repo}/data/x is expanded.",
                          # as the rule before the narrowing kept them
                          "Files matching **/data/*.csv are included.", "The layout is <repo>/data/raw.",
                          "http://[::1]/data/x is fetched.", "The key 'a/data/b' is split.",
                          # a route may start like a host directory that is as often a route's first word
                          "The cookie path is '/app/session'.", "Static files are served under /app/static/site.css.",
                          "The route /users/42/posts lists them.", "The route /projects/7/issues lists them.",
                          "Uploads go to /builds/latest/x.", "Relative tests/test_a.py and ./pkg/mod.py are no locations.",
                          "The page /docs/index.html links to /static/app.js."]:
            with self.subTest(statement=statement):
                build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))

    def test_the_directories_this_run_uses_are_refused_whatever_the_pattern_says(self):
        from nanolize.knowledge import _text, local_location
        self.assertIsNone(local_location("Output goes to /tmp/out."))
        self.assertEqual(local_location("It read /tmp/job-1/worktree/setup.txt.", roots=["/tmp/job-1"]),
                         "/tmp/job-1/worktree/setup.txt.")
        self.assertIsNone(local_location("It read /tmp/job-10/setup.txt.", roots=["/tmp/job-1"]))
        # Everything under the top-level directory of a root, unless that is a portable system directory.
        self.assertIsNone(local_location("The state is in /proj/other/original/notes"))
        self.assertIsNotNone(local_location("The state is in /proj/other/original/notes", roots=["/proj/alice/run"]))
        self.assertIsNone(local_location("The route is '/proj'", roots=["/proj/alice/run"]))
        self.assertIsNotNone(local_location("Kept in /app/cache/x", roots=["/app"]))
        self.assertIsNone(local_location("The cookie path is '/app'.", roots=["/app"]))
        # A directory itself is refused wherever it stands: after a flag, a request line, a URL, a bracket.
        for text in ("cc -I/proj/alice/run/tree/include", "GET /proj/alice/run/tree/x", "see http://h/proj/alice/run/tree/x",
                     "(x)/proj/alice/run/tree/y", "<repo>/proj/alice/run"):
            with self.subTest(text=text):
                self.assertIsNotNone(local_location(text, roots=["/proj/alice/run"]))
        # The home and working directories always count, as themselves.
        for directory in (str(Path.home()), os.getcwd()):
            if len(Path(directory).parts) > 2:
                for text in ("It read " + directory + "/x.txt", "Built with -I" + directory + "/include",
                             "GET " + directory + "/.ssh/id_rsa returns it", "see https://intranet.example" + directory + "/notes",
                             "(dir)" + directory + "/x"):
                    with self.subTest(text=text), self.assertRaisesRegex(ValueError, "absolute location"):
                        _text(text)
        # What leaves this host also keeps temporary directories out.
        self.assertIsNotNone(local_location("Output goes to /tmp/out.", temporary=True))
        self.assertIsNotNone(local_location("Output goes to /var/tmp/out.", temporary=True))
        self.assertIsNone(local_location("Output goes to /dev/null and '/a'.", temporary=True))

    def test_a_frozen_text_is_judged_the_same_wherever_it_is_checked_again(self):
        # Review: the home and working directories widened to everything under their top-level directory,
        # so a plan made here was refused where a bundle is verified (a container whose working directory is
        # /app/ci, a runner whose home is /github/home) for a product value the rule is meant to keep.
        from unittest.mock import patch
        from nanolize.capabilities import replan
        from nanolize.knowledge import _text, local_location, written_in
        manifest = copy.deepcopy(self.manifest)
        manifest["capabilities"][0]["description"] = "Static files are served under /app/static/site.css."
        manifest["capabilities"][0]["features"][0]["description"] = "The cookie path is '/app/session'; /github/webhook/push is called."
        plan = plan_capabilities(self.original, manifest)
        with patch("os.getcwd", return_value="/app/ci"), patch.object(Path, "home", return_value=Path("/github/home")):
            self.assertEqual(replan(plan), {key: value for key, value in plan.items() if key != "operation_contract_digest"})
            self.assertIsNone(local_location("Static files are served under /app/static/site.css."))
            self.assertIsNotNone(local_location("It ran in /app/ci/checkout and kept /github/home/.cache"))
        # Where text is written, the directory it was written in is refused, and nothing beside it: a job
        # that plans the same manifest under another directory accepts what the owner's planning accepted.
        with written_in("/app/ci/checkout"):
            self.assertIsNone(local_location("Static files are served under /app/static/site.css."))
            with self.assertRaisesRegex(ValueError, "absolute location"):
                _text("Built from -I/app/ci/checkout/include")
        with written_in("/app"):  # a checkout that is a top-level directory is everything under it
            self.assertIsNotNone(local_location("Static files are served under /app/static/site.css."))
            self.assertIsNone(local_location("The cookie path is '/app'."))
        self.assertIsNone(local_location("Built from -I/app/ci/checkout/include"))
        # Where a model wrote it, everything beside its workspace counts as well.
        self.assertIsNotNone(local_location("Static files are served under /app/static/site.css.", roots=["/app/ci/job/workspace"]))
        # Compiling what an author reads is such a place: the plan's checkout may not be named, however it is written.
        manifest["capabilities"][0]["description"] = "Built with -I" + str(self.original) + "/include"
        with self.assertRaisesRegex(ValueError, "capability core description contains an absolute location"):
            compile_knowledge(plan_capabilities(self.original, manifest))
        # So is planning a manifest whose text is its contract.
        manifest["capabilities"][0].update(description="Return a structured result.", surface="external",
                                           interface=["run() reads GET " + str(self.original) + "/data"])
        with self.assertRaisesRegex(ValueError, r"capability core interface\[0\] contains an absolute location"):
            plan_capabilities(self.original, manifest)

    def test_a_refused_text_names_its_capability_and_entry_and_never_echoes_it(self):
        # Before: "interface entry contains an absolute location" for a manifest of dozens of nodes.
        from nanolize.graph_contract import node_fields
        private = "Reads /home/alice/project/impl.py"
        with self.assertRaisesRegex(ValueError, r"^capability telegram interface\[1\] contains an absolute location$"):
            node_fields({"id": "telegram", "interface": ["send(text) posts one message", private]})
        with self.assertRaisesRegex(ValueError, r"^capability telegram interface\[0\] contains implementation-like content$"):
            node_fields({"id": "telegram", "interface": ["def send(text): return post(text)"]})
        self.manifest["capabilities"][1]["description"] = private
        with self.assertRaisesRegex(ValueError, r"^capability optional description contains an absolute location$"):
            build_knowledge(self.manifest)
        self.manifest["capabilities"][1]["description"] = "Render an optional report."
        self.manifest["capabilities"][0]["features"].append({"id": "second", "label": "Second", "description": private})
        with self.assertRaisesRegex(ValueError, r"^capability core features\[1\].description contains an absolute location$"):
            build_knowledge(self.manifest)
        self.manifest["capabilities"][0]["features"].pop()
        with self.assertRaisesRegex(ValueError, r"^contract api statement contains an absolute location$"):
            build_knowledge(self.manifest, self.enrichment(self.item(statement=private)))
        with self.assertRaisesRegex(ValueError, r"^contract api details.outputs\[0\] contains an absolute location$"):
            build_knowledge(self.manifest, self.enrichment(self.item(details={"outputs": [private]})))

    def test_source_payloads_in_evidence_and_defaults_are_rejected(self):
        with self.assertRaises(ValueError):
            build_knowledge(self.manifest, self.enrichment(self.item(details={"defaults": ["def body(): return 1"]})))
        with self.assertRaises(ValueError):
            build_knowledge(self.manifest, self.enrichment(evidence=[{"id": "private", "kind": "graph", "description": "Look at /home/secret/source.py"}]))

    def test_a_record_of_an_earlier_version_is_recognized_and_refused_with_one_message(self):
        # An earlier version wrote facts of tests into a plan's knowledge (records with the checks and tests
        # they came from), pointed checks to them, and kept a source_reference setting and a facts switch in
        # a job's configuration. This version has none of them: it says whose the record is, reads nothing.
        from nanolize.knowledge import earlier_version
        plan = self.plan()
        self.assertIsNone(earlier_version(plan))
        self.assertIsNone(earlier_version(plan, {"check_validation": {"design": True}, "original_overlap": {"mode": "on"}}))
        self.assertIsNone(earlier_version())
        fact = {**self.item("fact.0123456789abcdef.1", kind="behavior", details={}), "tested_by": ["output"],
                "cases": ["tests/test_core.py::test_result"]}
        library = build_knowledge(self.manifest)
        for more in ({"tested_by": []}, {"cases": []}, {"tested_by": ["output"], "cases": ["t.py::test"]}):
            marked = {**self.manifest, "knowledge": {**library, "contracts": [
                *library["contracts"], {key: value for key, value in fact.items() if key not in ("tested_by", "cases")} | more]}}
            for given in (marked, {"manifest": marked}):
                self.assertIn("written by an earlier version of nanolize: the knowledge holds test facts",
                              earlier_version(given))
            # Planning such a manifest is refused with the same words, not with a complaint about a field.
            with self.assertRaisesRegex(ValueError, "written by an earlier version of nanolize: the knowledge holds test facts"):
                plan_capabilities(self.original, marked)
        # An id that starts with "fact." marks nothing: an owner's library may name a record so, and a check
        # may point to it. (Review: such a plan was planned, captured and verified, and then its bundle and
        # its report were refused as an earlier version's.)
        named = {**self.manifest, "knowledge": {**library, "contracts": [
            *library["contracts"], {key: value for key, value in fact.items() if key not in ("tested_by", "cases")}]},
            "checks": [{"name": "output", "argv": ["true"], "capabilities": ["core"], "knowledge_ids": [fact["id"]]}]}
        self.assertIsNone(earlier_version({"manifest": named}))
        self.assertIsNone(earlier_version(plan_capabilities(self.original, named)))
        # A comparison's record of the author's workspace, as an earlier version wrote it.
        self.assertIn("its author's workspace was recorded as one without original source",
                      earlier_version(evidence={"original_source_copied_to_authoring": False, "limitations": []}))
        self.assertIsNone(earlier_version(evidence={"original_source_lent_read_only": True}))
        self.assertIn("the job has the source_reference setting", earlier_version(config={"source_reference": "never"}))
        self.assertIn("the job has the source_reference setting", earlier_version(plan, {"source_reference": "on_failed_check"}))
        for policy in ({"facts": True}, {"facts": False, "design": True}):
            self.assertIn("the leaf test policy has the facts switch", earlier_version(config={"check_validation": policy}))
            self.assertIn("the leaf test policy has the facts switch", earlier_version(policy=policy))
        message = earlier_version(policy={"facts": False})
        self.assertIn("Use the version that wrote it, or start a new run with this one.", message)
        # Malformed input is no earlier version: whoever reads the record says what is wrong with it.
        for odd in ({"manifest": []}, {"manifest": {"knowledge": [], "checks": {}}}, {"manifest": {"checks": [3, {"knowledge_ids": 4}]}},
                    {"manifest": {"knowledge": {"contracts": 5}}}, {"knowledge": {"contracts": {"tested_by": []}}}, [], "plan"):
            self.assertIsNone(earlier_version(odd, odd, odd, odd))

    def test_what_an_author_is_told_says_that_original_source_is_lent_and_nowhere_that_it_never_saw_it(self):
        # Before: the contract told its author to use "a fresh agent context that has not read original source or
        # tests" and never to obtain original source, the knowledge that original source belongs to the verifier,
        # and the workspace's record that no original source was copied. Every author call is lent the source of
        # its capabilities now, so each of them says that, and what stays forbidden: tests, copying, importing.
        from nanolize import knowledge, prompts
        plan = self.plan()
        body = rewrite.contract(plan)
        told = " ".join(body["instructions"])
        self.assertIn("consult the original's source files this call is lent under .nanolize-rewrite/reference/", told)
        self.assertIn("Use a fresh agent context that has not read the original's tests.", told)
        self.assertIn("of the original, read only the files lent under .nanolize-rewrite/reference/. Do not copy a source "
                      "file, a function body, a comment or a docstring from them", told)
        self.assertIn("do not import or run them", told)
        self.assertIn("or read outside this authoring workspace", told)  # the sentence that keeps it out of the repository
        self.assertIn("Original tests remain verifier-owned.", told)
        self.assertIn("Each author call is lent, read-only, the original's source and resource files", body["limitations"][0])
        package = compile_knowledge(plan)
        self.assertIn("its source is read only from the files a job lends for a call", " ".join(package["limitations"]))
        self.assertEqual(package["limitations"], knowledge.LIMITATIONS)
        record = rewrite.make_workspace(self.root / "authoring", plan)
        self.assertEqual((record["original_source_lent_read_only"], record["original_tests_copied_to_authoring"],
                          record["original_history_copied_to_authoring"]), (True, False, False))
        self.assertNotIn("original_source_copied_to_authoring", record)
        self.assertFalse((self.root / "authoring" / ".nanolize-rewrite" / "reference").exists())  # nothing is lent by making it
        host = prompts.text("host.mcp_instructions")
        self.assertIn("is lent, read-only for each call, the original's source of the capabilities that call works on", host)
        self.assertIn("no author sees a test", host)
        overview = (self.root / "authoring" / ".nanolize-rewrite" / "knowledge" / "overview.md").read_text()
        for text in (told, " ".join(body["limitations"]), " ".join(package["limitations"]), json.dumps(record), host, overview):
            for gone in ("source-free", "has not read original source", "obtain original source", "source_reference on_failed_check",
                         "original source and frozen tests belong to the verifier", "test facts", "write_test_facts", "facts:false"):
                self.assertNotIn(gone, text)

    def test_compile_selects_only_kept_and_global_requirements(self):
        plan = self.plan(self.enrichment(self.item("global", caps=[]), self.item("excluded", caps=["optional"])), excluded=["optional"])
        package = compile_knowledge(plan)
        self.assertEqual(package["scope"]["kept"], ["core"])
        self.assertEqual(package["scope"]["removed_count"], 1)
        self.assertEqual({n["id"] for n in package["capabilities"]}, {"core"})
        self.assertIn("global", {c["id"] for c in package["contracts"]})
        self.assertNotIn("excluded", {c["id"] for c in package["contracts"]})
        self.assertNotIn("core.py", json.dumps(package))
        self.assertNotIn(str(self.original), json.dumps(package))
        self.assertFalse(package["behavior_verified"])
        self.assertEqual(package["bindings"]["manifest_sha256"], plan["manifest_sha256"])
        # Only bindings something checks remain; the package digest seals the rest.
        self.assertEqual(set(package["bindings"]), {"manifest_sha256", "capabilities_sha256", "source_binding"})

    def test_mixed_contract_is_blocked_not_silently_applied(self):
        package = compile_knowledge(self.plan(self.enrichment(self.item("mixed", ["core", "optional"], statement="Cross-scope unique wording.")), excluded=["optional"]))
        self.assertEqual(package["blocking_issues"][0]["code"], "mixed_scope_contract")
        self.assertEqual(package["blocking_issues"][0]["capabilities"], ["core"])
        self.assertNotIn("Cross-scope unique wording", json.dumps(package))
        self.assertTrue(any(c["kind"] == "unknown" and "spans" in c["statement"] for c in package["contracts"]))

    def test_required_enrichment_does_not_restore_excluded_capabilities(self):
        relation = {"id": "core-needs-optional", "source": "core", "target": "optional", "kind": "required", "status": "reviewed", "evidence_ids": []}
        package = compile_knowledge(self.plan(self.enrichment(relations=[relation]), excluded=["optional"]))
        self.assertEqual(package["scope"]["kept"], ["core"])
        self.assertEqual(package["blocking_issues"][0]["code"], "excluded_required_relationship")
        self.assertEqual(package["relations"], [])

    def test_frozen_plan_tampering_is_rejected_without_live_source_reads(self):
        plan = self.plan()
        for change in [lambda p: p["selection"]["kept"].remove("optional"),
                       lambda p: p["manifest"].update(goal="Unapproved change"),
                       lambda p: p.update(retain_percent=5),
                       lambda p: p["baseline"].update(source_lines=0),
                       lambda p: p["inventory"]["core.py"].update(lines=1000)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                changed = copy.deepcopy(plan); change(changed); compile_knowledge(changed)
        (self.original / "core.py").unlink()
        self.assertTrue(compile_knowledge(plan)["package_sha256"])

    def test_query_preserves_globals_and_reports_truncation(self):
        contracts = [self.item("global", caps=[], statement="Preserve the global invariant.")]
        contracts += [self.item("case-" + str(i), statement="A matching requirement " + str(i)) for i in range(8)]
        package = compile_knowledge(self.plan(self.enrichment(*contracts)))
        result = query_knowledge(package, capability_id="core", query="matching", limit=2)
        self.assertEqual(result["global_contracts"][0]["id"], "global")
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual(result["omitted_contracts"], 6)
        self.assertTrue(result["truncated"])
        self.assertFalse(result["global_contracts_truncated"])
        with self.assertRaises(ValueError): query_knowledge(package, capability_id="missing")
        with self.assertRaises(ValueError): query_knowledge(package, limit=True)
        with self.assertRaises(ValueError): query_knowledge(package, limit=101)

    def test_global_requirements_have_a_hard_budget_instead_of_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "Global requirements"):
            build_knowledge(self.manifest, self.enrichment(*(self.item("global-" + str(i), caps=[]) for i in range(129))))

    def test_package_round_trip_and_exclusive_output(self):
        package = compile_knowledge(self.plan())
        target = self.root / "package"
        receipt = write_knowledge_package(package, target)
        self.assertEqual(read_knowledge_package(target), package)
        self.assertEqual(set(receipt["files"]), {"index.json", "overview.md", "capabilities.json", "contracts.jsonl", "relations.jsonl", "evidence.jsonl"})
        with self.assertRaises(FileExistsError): write_knowledge_package(package, target)
        self.assertEqual(receipt["package_sha256"], package["package_sha256"])

    def test_package_rejects_modified_fixed_files_and_unknown_files(self):
        package = compile_knowledge(self.plan())
        for name in ["overview.md", "contracts.jsonl", "capabilities.json"]:
            target = self.root / name.replace(".", "-")
            write_knowledge_package(package, target)
            (target / name).write_text("changed")
            with self.subTest(name=name), self.assertRaises(ValueError): read_knowledge_package(target)
        target = self.root / "extra"
        write_knowledge_package(package, target)
        (target / "original.py").write_text("source")
        with self.assertRaises(ValueError): read_knowledge_package(target)

    def test_package_rejects_symlinks_and_hardlinks(self):
        package = compile_knowledge(self.plan())
        target = self.root / "package"
        write_knowledge_package(package, target)
        linked = self.root / "link"
        linked.symlink_to(target, target_is_directory=True)
        with self.assertRaises(ValueError): read_knowledge_package(linked)
        with self.assertRaises(ValueError): write_knowledge_package(package, linked)
        os.link(target / "contracts.jsonl", self.root / "extra-link")
        with self.assertRaises(ValueError): read_knowledge_package(target)

    @unittest.skipUnless(Path("/var").is_symlink(), "/var is a system alias on macOS only")
    def test_a_system_alias_at_the_filesystem_root_is_no_redirection(self):
        # Before: /var -> private/var refused every package under macOS's default temporary directory.
        package = compile_knowledge(self.plan())
        temporary = tempfile.TemporaryDirectory(dir="/var/tmp")
        self.addCleanup(temporary.cleanup)
        target = Path(temporary.name) / "package"
        self.assertTrue(str(target).startswith("/var/"))
        write_knowledge_package(package, target)
        self.assertEqual(read_knowledge_package(target)["package_sha256"], package["package_sha256"])
        # A link a user placed below it still redirects, so it is still refused.
        (Path(temporary.name) / "via").symlink_to(temporary.name, target_is_directory=True)
        with self.assertRaises(ValueError):
            write_knowledge_package(package, Path(temporary.name) / "via" / "other")

    def test_query_refuses_modified_package_even_if_manifest_binding_is_unchanged(self):
        package = compile_knowledge(self.plan())
        package["overview"] = "Changed"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            query_knowledge(package)

    def test_evidence_rejects_relative_source_paths_and_symbol_ids(self):
        for description in ["See pkg/internal.py", "Symbol file:pkg.py:OriginalFunction"]:
            with self.subTest(description=description), self.assertRaises(ValueError):
                build_knowledge(self.manifest, self.enrichment(evidence=[{"id": "e", "kind": "graph", "description": description}]))

    def test_query_has_byte_budget_without_dropping_global_constraints(self):
        contracts = [self.item("global", caps=[], statement="Preserve all global invariants.")]
        contracts += [self.item("long-" + str(i), statement="Requirement " + ("word " * 600),
                               details={"inputs": ["A declared input. " * 80] * 5}) for i in range(30)]
        package = compile_knowledge(self.plan(self.enrichment(*contracts)))
        result = query_knowledge(package, limit=100)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False).encode()), 256 * 1024)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["global_contracts"][0]["id"], "global")
        self.assertGreater(result["omitted_contracts"], 0)

    def test_changed_human_semantics_reject_existing_knowledge(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["knowledge"] = build_knowledge(manifest, self.enrichment(self.item()))
        for change in [lambda m: m["capabilities"][0].update(description="Return a different result."),
                       lambda m: m["capabilities"][0].update(label="Changed label"),
                       lambda m: m.update(goal="Changed semantic objective")]:
            changed = copy.deepcopy(manifest); change(changed)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "stale"):
                build_knowledge(changed)
            with self.assertRaisesRegex(ValueError, "stale"):
                plan_capabilities(self.original, changed)
        self.assertEqual(build_knowledge(manifest), manifest["knowledge"])
        manifest["capabilities"][0]["paths"] = ["a-new-layout.py"]
        self.assertEqual(build_knowledge(manifest), manifest["knowledge"])

    def test_descriptive_slashes_and_public_http_paths_are_not_local_sources(self):
        for statement in ["Run on CPU / GPU", "POST /v1/completions accepts input.", "Return application/json."]:
            library = build_knowledge(self.manifest, self.enrichment(self.item(statement=statement)))
            self.assertIn(statement, [c["statement"] for c in library["contracts"]])

    def test_index_rejects_duplicate_json_keys(self):
        package = compile_knowledge(self.plan())
        target = self.root / "package"
        write_knowledge_package(package, target)
        (target / "index.json").write_text('{"schema_version":1,"schema_version":1}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_knowledge_package(target)

    def test_token_budget_includes_configuration_and_survives_source_removal(self):
        (self.original / "settings.json").write_text('{"automatic":true,"values":[1,2,3]}\n')
        plan = self.plan()
        package = compile_knowledge(plan)
        budget = package["source_budget"]
        self.assertEqual(budget["metric"], "tokens")
        self.assertGreater(plan["baseline"]["configuration_tokens"], 0)
        self.assertEqual(budget["baseline_tokens"], plan["baseline"]["source_tokens"] + plan["baseline"]["configuration_tokens"])
        self.assertEqual(budget["tokenizer"], plan["size_measurement"]["tokenizer"])
        self.assertNotIn('"inventory":', json.dumps(package))
        (self.original / "settings.json").unlink()
        from nanolize import knowledge
        knowledge._COMPILED.clear()  # compiled again, not the package this process kept of the plan
        self.assertEqual(compile_knowledge(plan), package)
        self.assertEqual(rewrite.contract(plan)["source_budget"], budget)

    def test_typed_automatic_diagnostic_performance_facts_keep_evidence_and_unknowns(self):
        details = {
            "type_annotations": ["The mapped transform parameter is a sequence of strings and the return annotation is an integer."],
            "inputs": ["A sequence of UTF-8 text values."],
            "errors": ["An invalid element raises TypeError."],
            "automatic_behavior": ["The default transform is selected without caller configuration."],
            "diagnostics": ["Retain the warning emitted for an empty sequence."],
            "performance": ["Compare throughput and peak memory on the reviewed text batch workload."],
            "legacy_inputs": ["Existing JSON input documents remain accepted."],
            "callers": ["Existing positional and named invocation forms remain accepted."],
        }
        package = compile_knowledge(self.plan(self.enrichment(
            self.item("typed", details=details, evidence_ids=["review"]),
            evidence=[{"id": "review", "kind": "review", "description": "Owner-reviewed semantic facts; performance has not been executed."}])))
        self.assertEqual(package["rewrite_policy"], rewrite_policy())
        for dimension in package["requirement_evidence"]["core"].values():
            self.assertEqual(dimension["status"], "evidence_available")
            self.assertFalse(dimension["verified"])
            self.assertFalse(dimension["complete_specification_established"])
            self.assertEqual(dimension["contract_ids"], ["typed"])
            self.assertTrue(dimension["evidence_ids"])
        self.assertTrue(all(x["status"] == "unknown" for x in package["requirement_evidence"]["optional"].values()))
        query = query_knowledge(package, capability_id="optional", query="does-not-match")
        self.assertEqual(query["matches"], [])
        self.assertEqual(query["rewrite_policy"], package["rewrite_policy"])
        self.assertEqual(query["requirement_evidence"]["optional"]["performance"]["status"], "unknown")
        target = self.root / "typed-package"
        write_knowledge_package(package, target)
        self.assertEqual(read_knowledge_package(target), package)
        overview = (target / "overview.md").read_text()
        self.assertIn("SOURCE + CONFIGURATION", overview)
        self.assertIn("opcode interpreter", overview)
        self.assertIn("not that the implementation", overview)

    def test_unsupported_or_inferred_facts_do_not_establish_requirement_evidence(self):
        for status, evidence in [("reviewed", []), ("inferred", ["review"]), ("unknown", ["review"])]:
            package = compile_knowledge(self.plan(self.enrichment(self.item(
                status=status, evidence_ids=evidence, details={"performance": ["Performance is not established."]}),
                evidence=[{"id": "review", "kind": "review", "description": "A structural hypothesis only."}])))
            self.assertEqual(package["requirement_evidence"]["core"]["performance"]["status"], "unknown")
            self.assertFalse(package["behavior_verified"])

    def test_resealed_package_cannot_relabel_policy_or_evidence_or_tokenizer(self):
        from nanolize.knowledge import _digest
        package = compile_knowledge(self.plan())
        changes = [
            lambda p: p["rewrite_policy"]["requirements"].pop(),
            lambda p: p["requirement_evidence"]["core"]["performance"].update(verified=True),
            lambda p: p["source_budget"]["tokenizer"].update(encoding="different"),
            lambda p: p["source_budget"].update(target_tokens=p["source_budget"]["target_tokens"] + 1),
        ]
        for change in changes:
            altered = copy.deepcopy(package)
            change(altered)
            altered["package_sha256"] = _digest({k: v for k, v in altered.items() if k != "package_sha256"})
            with self.subTest(change=change), self.assertRaises(ValueError):
                query_knowledge(altered)

    def test_line_count_plans_are_refused_before_authoring(self):
        from nanolize.capabilities import replan
        plan = {**self.plan(), "size_measurement": None}
        with self.assertRaisesRegex(ValueError, "token measurement"):
            replan(plan)
        with self.assertRaisesRegex(ValueError, "token measurement"):
            rewrite.contract(plan)


class KeptPackageTests(unittest.TestCase):
    """A process compiles the knowledge of a plan once (compile_knowledge keeps the package under the
    digest of what the compilation read), and what it keeps is never handed out for anything else."""
    plan, item, enrichment = KnowledgeTests.plan, KnowledgeTests.item, KnowledgeTests.enrichment

    def setUp(self):
        from nanolize import knowledge
        KnowledgeTests.setUp(self)
        knowledge._COMPILED.clear()  # what the tests before this one compiled in this process
        self.addCleanup(knowledge._COMPILED.clear)

    @contextlib.contextmanager
    def compilations(self):
        """While the block runs: the compilations that were made, as a mock of them; a package that was
        kept is handed out without one."""
        from nanolize import knowledge
        with mock.patch.object(knowledge, "_compile", wraps=knowledge._compile) as compiled:
            yield compiled

    def fresh(self, plan):
        """The package of ``plan`` as a process that kept nothing compiles it."""
        from nanolize import knowledge
        knowledge._COMPILED.clear()
        try:
            return compile_knowledge(plan)
        finally:
            knowledge._COMPILED.clear()

    def controls(self, workspace):
        return {str(found.relative_to(workspace)): found.read_bytes()
                for found in sorted((workspace / rewrite.CONTROL).rglob("*")) if found.is_file()}

    def test_a_plan_is_compiled_once_and_every_caller_gets_a_package_of_its_own(self):
        # Making one author's workspace compiled the plan twice (the contract counts the package's records, the
        # knowledge is the package), installing its inputs twice more, every time from the same plan.json.
        plan = self.plan(self.enrichment(self.item()))
        expected = self.fresh(plan)
        with self.compilations() as compiled:
            first = compile_knowledge(plan)
            again = compile_knowledge(copy.deepcopy(plan))
            self.assertEqual(compiled.call_count, 1)
            self.assertEqual(rewrite.contract(plan)["knowledge"]["contract_count"], len(expected["contracts"]))
            self.assertEqual(compiled.call_count, 1)
        self.assertEqual([json.dumps(first), json.dumps(again)], [json.dumps(expected)] * 2)  # the order of its keys too
        # What a caller does to its package, no other caller sees.
        self.assertIsNot(again, first)
        first["contracts"].clear()
        first["scope"]["kept"].append("another")
        again["limitations"][0] = "Changed."
        self.assertEqual(json.dumps(compile_knowledge(plan)), json.dumps(expected))
        # A workspace made from the kept package holds the bytes of one made by a process that kept nothing.
        self.fresh(plan)
        with self.compilations() as compiled:
            rewrite.make_workspace(self.root / "one", plan)
            self.assertEqual(compiled.call_count, 1)  # twice, before
            rewrite.make_workspace(self.root / "two", plan)
            self.assertEqual(compiled.call_count, 1)
        self.assertEqual(self.controls(self.root / "two"), self.controls(self.root / "one"))
        self.assertEqual(read_knowledge_package(self.root / "two" / rewrite.CONTROL / "knowledge"), expected)

    def test_a_plan_that_changed_is_compiled_again(self):
        # In one job the plan changes: an authorization writes new requirements, a diagnostic contract selects
        # part of them for a while, and the contract in force comes back afterwards. Same checkout, same job.
        from nanolize import knowledge
        whole = self.plan(self.enrichment(self.item()))
        part = self.plan(self.enrichment(self.item()), excluded=["optional"])
        reworded = copy.deepcopy(self.manifest)
        reworded["capabilities"][0]["description"] = "Return a structured result with a status."
        reworded = plan_capabilities(self.original, reworded, excluded=[])
        expected = [self.fresh(plan) for plan in (whole, part, reworded)]
        self.assertEqual(len({package["package_sha256"] for package in expected}), 3)
        with self.compilations() as compiled:
            self.assertEqual([compile_knowledge(plan) for plan in (whole, part, reworded)], expected)
            self.assertEqual(compiled.call_count, 3)
            self.assertEqual(compile_knowledge(part)["scope"]["kept"], ["core"])
            self.assertEqual([compile_knowledge(plan) for plan in (reworded, whole, part)], [expected[2], *expected[:2]])
            self.assertEqual(compiled.call_count, 3)
        # A plan that was altered, not planned again, is refused as it was: the plan it was made of is kept, it is not.
        kept = len(knowledge._COMPILED)
        for change in (lambda p: p["selection"]["kept"].remove("optional"), lambda p: p["manifest"].update(goal="Unapproved change"),
                       lambda p: p.update(retain_percent=5), lambda p: p["inventory"]["core.py"].update(lines=1000)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                changed = copy.deepcopy(whole); change(changed); compile_knowledge(changed)
        # What is no plan at all is refused with the same words, and nothing is kept of it.
        for value, message in ((None, "frozen capability plan"), ([], "frozen capability plan"), ("plan", "frozen capability plan"),
                               ({**whole, "more": {1, 2}}, "finite, bounded JSON"), ({**whole, "more": float("nan")}, "finite, bounded JSON")):
            with self.subTest(value=type(value)), self.assertRaisesRegex(ValueError, message):
                compile_knowledge(value)
        self.assertEqual(len(knowledge._COMPILED), kept)

    def test_the_order_of_a_plans_keys_is_no_other_plan(self):
        # install_controls passes the plan as plan.json holds it, other callers pass the one they hold. The package
        # is written in canonical form, so one package serves both; the contract is written with the keys in the
        # order they were built in, so it is built from the plan that was passed every time.
        def reversed_keys(value):
            if isinstance(value, dict):
                return {key: reversed_keys(value[key]) for key in reversed(list(value))}
            return [reversed_keys(item) for item in value] if isinstance(value, list) else value
        (self.original / "data").mkdir()
        (self.original / "data" / "table.json").write_text('{"rows": [1, 2, 3]}\n')
        self.manifest["carry"] = ["data/table.json"]  # its records are reduced by what the plan's inventory names
        plan = self.plan(self.enrichment(
            self.item(), self.item("other", ["core", "optional"], kind="behavior", statement="A report names its result."),
            self.item("rows", kind="data", statement="Declarative metadata data/table.json: one row for each entry.")))
        self.assertTrue(any(item["statement"].startswith("Carried file data/table.json (JSON)")
                            for item in compile_knowledge(plan)["contracts"]))
        other = reversed_keys(plan)
        self.assertEqual(other, plan)
        self.assertNotEqual(json.dumps(other), json.dumps(plan))
        expected = self.fresh(other)
        self.assertEqual(json.dumps(self.fresh(plan)), json.dumps(expected))  # compiled from either, the same bytes
        compile_knowledge(other)
        with self.compilations() as compiled:
            self.assertEqual(json.dumps(compile_knowledge(plan)), json.dumps(expected))
            contracts = [json.dumps(rewrite.contract(passed)) for passed in (plan, other)]
            self.assertEqual(compiled.call_count, 0)
        # Each contract is the one a process that kept nothing builds from the plan it was passed.
        for passed, contract in zip((plan, other), contracts):
            self.fresh(passed)
            self.assertEqual(json.dumps(rewrite.contract(passed)), contract)

    def test_a_kept_package_is_not_handed_out_where_the_plan_is_refused(self):
        # The directories of a run decide whether text is refused (local_location): those a caller names, the home
        # and the working directory. A package compiled where the plan's text names none of them says nothing
        # about a place where it names one.
        from nanolize.knowledge import written_in
        manifest = copy.deepcopy(self.manifest)
        manifest["capabilities"][0]["description"] = "Static files are served under /app/static/site.css."
        plan = plan_capabilities(self.original, manifest, excluded=[])
        package = compile_knowledge(plan)
        with written_in("/app"), self.assertRaisesRegex(ValueError, "capability core description contains an absolute location"):
            compile_knowledge(plan)
        with mock.patch("os.getcwd", return_value="/app/static"), self.assertRaisesRegex(ValueError, "absolute location"):
            compile_knowledge(plan)
        with mock.patch.object(Path, "home", return_value=Path("/app/static")), self.assertRaisesRegex(ValueError, "absolute location"):
            compile_knowledge(plan)
        # Where the plan's text names none of them, the place makes another key and the same package.
        with self.compilations() as compiled:
            with mock.patch("os.getcwd", return_value="/srv/ci/checkout"):
                self.assertEqual(compile_knowledge(plan), package)
            self.assertEqual(compiled.call_count, 1)
            # Back where it was compiled first, it is the kept one.
            self.assertEqual(compile_knowledge(plan), package)
            self.assertEqual(compiled.call_count, 1)

    def test_a_kept_package_is_not_handed_out_under_another_rewrite_policy(self):
        # The policy is text of the prompt catalog, which is read again when its file changes: a package states it.
        from nanolize import knowledge
        plan = self.plan()
        package = compile_knowledge(plan)
        edited = rewrite_policy()
        edited["requirements"][0]["requirement"] += " And nothing else."
        with mock.patch.object(knowledge, "rewrite_policy", lambda graph=False: copy.deepcopy(edited)):
            self.assertEqual(compile_knowledge(plan)["rewrite_policy"], edited)
        self.assertEqual(compile_knowledge(plan), package)
        self.assertNotEqual(package["rewrite_policy"], edited)

    def test_only_the_packages_asked_for_last_are_kept(self):
        from nanolize import knowledge

        def plan(number):
            manifest = copy.deepcopy(self.manifest)
            manifest["goal"] = "Implement selected capabilities, edition %d." % number
            return plan_capabilities(self.original, manifest, excluded=[])
        plans = [plan(number) for number in range(knowledge._KEPT + 1)]
        with self.compilations() as compiled:
            packages = [compile_knowledge(item) for item in plans]
            self.assertEqual((compiled.call_count, len(knowledge._COMPILED)), (len(plans), knowledge._KEPT))
            self.assertEqual(compile_knowledge(plans[-1]), packages[-1])   # kept
            self.assertEqual(compile_knowledge(plans[1]), packages[1])     # kept, and now the one asked for last
            self.assertEqual(compiled.call_count, len(plans))
            self.assertEqual(compile_knowledge(plans[0]), packages[0])     # compiled again: plans[2] makes room
            self.assertEqual(compile_knowledge(plans[1]), packages[1])
            self.assertEqual(compiled.call_count, len(plans) + 1)
            self.assertEqual(compile_knowledge(plans[2]), packages[2])
            self.assertEqual((compiled.call_count, len(knowledge._COMPILED)), (len(plans) + 2, knowledge._KEPT))


if __name__ == "__main__":
    unittest.main()
