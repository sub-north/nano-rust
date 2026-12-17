# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directories an install left outside the tree (dependencies): the manifest's field, and that every
check finds each directory at its path of the tree it runs in, mounted where a sandbox program can do
that and copied for the run where none can. No package is installed: the "install" is a directory
made here in the form a prepared environment has (a receipt, the manifests it installed from, the
directory), and the checks are Python commands that read what a Node program would resolve.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import check_sandbox, dependencies
from nanolize import verification as legacy
from nanolize.capabilities import plan_capabilities

READS = [sys.executable, "-B", "-c"]
DEP = "print(open('node_modules/dep/index.js').read())"


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-dependencies-")
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.root, self.environment = self.top / "repository", self.top / "environment"
        self.install = self.environment / "project/node_modules"
        (self.root / "src").mkdir(parents=True)
        (self.root / "packages/core").mkdir(parents=True)
        (self.root / "src/app.mjs").write_text("export const twice = (value) => value * 2;\n")
        (self.root / "packages/core/index.js").write_text("// of the tree\n")
        (self.root / ".gitignore").write_text("node_modules\n")
        # The environment as its preparation leaves it: the manifests it installed from, and the install.
        (self.environment / "project/packages/core").mkdir(parents=True)
        (self.environment / "project/package.json").write_text('{"name": "fixture", "workspaces": ["packages/*"]}\n')
        (self.environment / "project/packages/core/package.json").write_text('{"name": "@fixture/core"}\n')
        self.install.mkdir()
        (self.install / "dep").mkdir()
        (self.install / "dep/index.js").write_text("// of the install\n")
        (self.install / "dep/package.json").write_text('{"name": "dep"}\n')
        (self.install / ".package-lock.json").write_text('{"packages": {"node_modules/dep": {"version": "1.0.0"}}}\n')
        (self.install / ".cache").mkdir()
        (self.install / ".cache/kept.txt").write_text("the install's own\n")
        # A workspace's link: relative, so it leads into whatever tree the directory stands in.
        os.symlink("../packages/core", self.install / "core")
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.entry = {"path": "node_modules", "directory": str(self.install)}
        self.receipt([self.entry])

    def receipt(self, entries, environment=None, **more):
        """The receipt of a prepared environment, as its preparation leaves it: ready, naming its own
        directory of manifests, and listing what the install left."""
        home = environment or self.environment
        home.joinpath(dependencies.RECEIPT).write_text(json.dumps(
            {"schema_version": 1, "operation": "test_environment", "status": "ready",
             "project_dir": str(home / "project"), "dependencies": entries, **more}))

    def release(self):
        """The fixture's own package at version 1.0.0, and what a lock file installs of it beside the
        workspace's link: the registry's 0.9.0 under another name (for tests that run against it) and its
        0.8.0 below a package that needs it."""
        (self.environment / "project/packages/core/package.json").write_text('{"name": "@fixture/core", "version": "1.0.0"}\n')
        for place, version in (("core-published", "0.9.0"), ("dep/node_modules/@fixture/core", "0.8.0")):
            (self.install / place).mkdir(parents=True)
            (self.install / place / "package.json").write_text('{"name": "@fixture/core", "version": "%s"}\n' % version)
            (self.install / place / "index.js").write_text("// the release %s\n" % version)

    def rest(self, *more):
        """Let the environment come to rest: its receipt, its install's directory and what the install
        recorded (and ``more``) get a time of ten seconds ago. What is read of a directory is kept only
        once its time has moved on, since a change within the step of that time would not show."""
        old = time.time_ns() - 10 * 10 ** 9
        for place in (self.environment / dependencies.RECEIPT, self.install, self.install / ".package-lock.json", *more):
            os.utime(place, ns=(old, old))

    def check(self, program, **more):
        return legacy._checks([{"name": "reads", "argv": [*READS, program], "compare": "output", **more}])[0]

    def ran(self, program=DEP, **more):
        """(status, what the check printed, why it was not started or what it wrote to stderr)."""
        result = legacy._run_check(self.root, self.check(program, **more))
        return (result["status"], (result.get("stdout") or "").strip(),
                str(result.get("error") or result.get("reason") or (result.get("stderr") or "").strip()[-400:]))

    def lent(self, **more):
        return self.ran(dependencies=[self.entry], **more)


class ManifestTests(Fixture):
    def manifest(self, **more):
        return {"schema_version": 1, "name": "Fixture", "goal": "Lend what an install left",
                "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True, "paths": ["src/app.mjs"]}],
                "checks": [{"name": "reads", "capabilities": ["app"], "compare": "output", "argv": [*READS, DEP]}], **more}

    def test_the_manifests_entries_are_part_of_every_check_of_it(self):
        plan = plan_capabilities(self.root, self.manifest(dependency_directories=[self.entry]), excluded=[])
        self.assertEqual(plan["manifest"]["dependency_directories"], [self.entry])
        self.assertEqual([check["dependencies"] for check in scoped._all_checks(plan)], [[self.entry]])
        # An owner's delivery check or installation step has them too, where it names none itself.
        step = scoped.with_directories(plan["manifest"], {"name": "step", "argv": ["true"]})
        self.assertEqual(step["dependencies"], [self.entry])
        # A manifest that declares none is as it was: no field on a check, none in the plan.
        bare = plan_capabilities(self.root, self.manifest(), excluded=[])
        self.assertNotIn("dependency_directories", bare["manifest"])
        self.assertNotIn("dependencies", scoped._all_checks(bare)[0])
        self.assertNotEqual(plan["manifest_sha256"], bare["manifest_sha256"])  # a changed list is a changed manifest

    def test_a_candidate_whose_authored_file_reaches_for_a_release_is_not_verified(self):
        # Through the comparison a job makes of a candidate: the baseline of an install that holds releases
        # of the project's own package, then a tree whose authored file has one of them do its work.
        self.release()
        plan = plan_capabilities(self.root, self.manifest(dependency_directories=[self.entry]), excluded=[])
        baseline = self.top / "baseline.json"
        scoped.capture_capability_baseline(self.root, plan, output=baseline, allow_execution=True,
                                           check_validation=False, _require_readiness=False)
        frozen = scoped.load_frozen_baseline(baseline)[2]
        self.assertEqual(frozen["environment"]["dependencies"][0]["read"]["releases"], 2)  # the record says so
        same = scoped.verify_capability_scope(self.root, baseline, allow_execution=True)
        self.assertNotIn("authored_file_names_own_release", [issue["code"] for issue in same["issues"]])
        (self.root / "src/app.mjs").write_text('export * from "core-published";\n')
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "candidate"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        report = scoped.verify_capability_scope(self.root, baseline, allow_execution=True)
        self.assertEqual(([issue.get("paths") for issue in report["issues"] if issue["code"] == "authored_file_names_own_release"],
                          report["status"]), ([["src/app.mjs"]], "unverified"))
        # A defect of the candidate that its author repairs: the file is fed back with what was found in it,
        # and nothing is frozen.
        from nanolize.repair_policy import classify_verification_failures
        decision = classify_verification_failures(plan, report)
        issue, = [issue for issue in report["issues"] if issue["code"] == "authored_file_names_own_release"]
        self.assertEqual((decision["candidate_defects"], decision["blocking_issues"]),
                         ([{"code": "authored_file_names_own_release", "paths": ["src/app.mjs"],
                            "detail": decision["candidate_defects"][0]["detail"], "reaches": issue["reaches"]}], []))
        self.assertIn("imports core-published, which is the release", issue["reaches"]["src/app.mjs"][0])
        # What was found is said once, under reaches; the text is the issue's sentences for every such finding.
        self.assertTrue(decision["candidate_defects"][0]["detail"].endswith("What was found is under reaches, file by file: 1 file."))
        self.assertNotIn(issue["reaches"]["src/app.mjs"][0], decision["candidate_defects"][0]["detail"])

    def test_an_entry_that_is_not_in_its_form_is_refused(self):
        inside = self.root / "vendored/node_modules"
        inside.mkdir(parents=True)
        link = self.install.parent / "link"
        os.symlink(self.install, link)
        for entries in (
                [{"path": "lib", "directory": str(self.install)}],                 # no directory an install leaves
                [{"path": "../node_modules", "directory": str(self.install)}],     # out of the tree
                [{"path": "/node_modules", "directory": str(self.install)}],
                [{"path": ".git/node_modules", "directory": str(self.install)}],   # in Git's own store
                [{"path": "node_modules", "directory": "relative/node_modules"}],
                [{"path": "node_modules", "directory": str(self.install), "writable": True}],
                [{"path": "node_modules", "directory": str(self.install / "missing")}],
                [{"path": "node_modules", "directory": str(link)}],                # through a link
                [{"path": "node_modules", "directory": str(inside)}],              # inside the repository
                [{"path": "node_modules", "directory": str(self.root.parent)}],    # around it
                [self.entry, {"path": "node_modules", "directory": str(self.install.parent)}],      # a path twice
                [self.entry, {"path": "node_modules/dep/node_modules", "directory": str(self.install / "dep")}],
                "node_modules", [["node_modules", str(self.install)]],
        ):
            with self.assertRaisesRegex(ValueError, "dependency_directories"):
                plan_capabilities(self.root, self.manifest(dependency_directories=entries), excluded=[])
        # A package's own directory beside the root's is an entry of its own.
        nested = self.environment / "project/packages/core/node_modules"
        nested.mkdir(parents=True)
        both = [self.entry, {"path": "packages/core/node_modules", "directory": str(nested)}]
        self.receipt(both)
        self.assertEqual(dependencies.listed(both, self.root), sorted(both, key=lambda entry: entry["path"]))
        with self.assertRaisesRegex(ValueError, "dependencies"):
            legacy._checks([{"name": "x", "argv": ["true"], "dependencies": [{"path": "lib", "directory": "/opt/lib"}]}])

    def test_only_a_prepared_environments_directory_is_lent(self):
        # A manifest names places of the machine. One that is of no prepared environment (the account's
        # home directory, a system directory, a directory somebody made) is refused when the manifest is
        # planned, and a check that carries such an entry is not started: nothing of it is shown or copied.
        made = self.top / "somewhere/node_modules"
        (made / "dep").mkdir(parents=True)
        (made / "dep/index.js").write_text("// of no environment\n")
        unlisted = self.environment / "project/other/node_modules"  # in the environment, and not in its receipt
        unlisted.mkdir(parents=True)
        for directory in (made, unlisted, Path("/usr"), Path.home().resolve()):
            entry = {"path": "node_modules", "directory": str(directory)}
            with self.assertRaisesRegex(ValueError, "prepared test environment"):
                dependencies.listed([entry], self.root)
        # A receipt somewhere above a directory makes nothing lendable: the place of an environment's
        # install is given by the entry (<environment>/project/<path>), and its receipt says that it is
        # ready and names that directory as its own.
        secrets = self.top / "home/secrets/node_modules"
        secrets.mkdir(parents=True)
        (secrets / "token").write_text("a secret\n")
        forged = {"path": "node_modules", "directory": str(secrets)}
        self.receipt([forged], self.top / "home")
        with self.assertRaisesRegex(ValueError, "prepared test environment"):
            dependencies.listed([forged], self.root)
        for change in ({"status": "running"}, {"operation": "something"}, {"project_dir": str(self.top / "elsewhere")}):
            self.receipt([self.entry], **change)
            self.assertIsNone(dependencies.environment("node_modules", str(self.install)), change)
        self.receipt([self.entry])
        self.assertEqual(dependencies.environment("node_modules", str(self.install)), self.environment)
        status, said, why = self.ran(dependencies=[{"path": "node_modules", "directory": str(made)}])
        self.assertNotEqual(status, "passed")
        self.assertIn("prepared test environment", why)
        self.assertFalse((self.root / "node_modules").exists())

    def test_a_job_tells_every_check_it_runs_what_its_manifest_lends(self):
        config = {"job_id": "job1", "manifest": {"dependency_directories": [self.entry]}}
        told = json.loads(check_sandbox.told(config)[check_sandbox.TOLD])
        self.assertEqual(told["dependencies"], [["node_modules", str(self.install)]])
        self.assertEqual(check_sandbox.told({"job_id": "job1", "manifest": {}}), {})  # nothing declared: nothing told
        # A check that carries nothing itself (a designed test's, an owner's) finds the directory in the job.
        self.assertEqual(self.ran()[0], "failed")
        with check_sandbox.declaring(config):
            self.assertEqual(self.ran()[:2], ("passed", "// of the install"))
            # And inside a block that names a side for declared caches the entries are still told.
            caches = self.top / "caches"
            caches.mkdir()
            with check_sandbox.sided("candidate", {"cache_directories": [str(caches)]}):
                self.assertEqual(check_sandbox._told()["dependencies"], [("node_modules", str(self.install))])
        # One directory for a path: what the check carries itself stands before what its job tells.
        other = [{"path": "node_modules", "directory": "/elsewhere/node_modules"}]
        self.assertEqual(dependencies.of_check({"dependencies": [self.entry]}, [("node_modules", "/elsewhere/node_modules")]),
                         [("node_modules", str(self.install))])
        self.assertEqual(dependencies.of_check({"dependencies": other}, []), [("node_modules", "/elsewhere/node_modules")])


class LendingTests(Fixture):
    """Each test runs as the machine runs checks: confined where a sandbox program is usable here."""

    def test_a_check_finds_the_directory_at_its_path_of_the_tree(self):
        self.assertEqual(self.ran()[0], "failed")  # a tree of the commit has no such directory
        self.assertEqual(self.lent()[:2], ("passed", "// of the install"))
        # The tree is as a commit's again: nothing of the install stays in it.
        left = self.root / "node_modules"
        self.assertTrue(not left.exists() or list(left.iterdir()) == [])
        status = subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=self.root, capture_output=True, text=True)
        self.assertNotIn("dep", status.stdout)

    def test_a_relative_link_in_the_directory_leads_into_the_tree_the_check_runs_in(self):
        self.assertEqual(self.lent(program="print(open('node_modules/core/index.js').read())")[:2],
                         ("passed", "// of the tree"))

    def test_every_tree_runs_with_the_lent_install_also_one_that_has_its_own(self):
        # A tree with a directory of its own at the path (a recipe built one, a developer's checkout): the
        # lent install stands over it for the check, so the original and a candidate never run with two
        # installs under one record. The tree's own is as it was afterwards.
        (self.root / "node_modules/dep").mkdir(parents=True)
        (self.root / "node_modules/dep/index.js").write_text("// built in the tree\n")
        self.assertEqual(self.lent()[:2], ("passed", "// of the install"))
        self.assertEqual((self.root / "node_modules/dep/index.js").read_text(), "// built in the tree\n")

    def test_a_place_that_is_a_link_or_a_file_keeps_the_check_from_starting(self):
        os.symlink(self.top, self.root / "node_modules")
        status, said, why = self.lent()
        self.assertNotEqual(status, "passed")
        self.assertIn("a link or a file there", why)

    def test_a_path_whose_directory_the_tree_has_not_is_left_out(self):
        nested = self.environment / "project/packages/gone/node_modules"
        nested.mkdir(parents=True)
        entry = {"path": "packages/gone/node_modules", "directory": str(nested)}
        self.receipt([self.entry, entry])
        self.assertEqual(self.ran("import os; print(os.path.exists('packages/gone'))", dependencies=[entry])[:2],
                         ("passed", "False"))
        self.assertFalse((self.root / "packages/gone").exists())

    def test_a_checks_time_is_its_commands_and_what_lending_took_is_kept_apart(self):
        # A check of 48.7 seconds was recorded with 613: its clock started before its install was lent and
        # stopped after the install was taken away again, and its timeout ran meanwhile. So it was a heavy
        # check that nobody repeats or knocks out, and a quick one could run out of its own time before its
        # process had started. The stand-in: lending takes 2.2 seconds, taking away 0.3, and the check has 2
        # seconds for a command that prints one word.
        confine = check_sandbox.confine

        def slow(seconds):
            def staged(*args, **options):
                command, env, done = confine(*args, **options)
                time.sleep(seconds)

                def late():
                    time.sleep(0.3)
                    done()
                return command, env, late
            return staged
        with patch.object(check_sandbox, "confine", slow(2.2)):
            result = legacy._run_check(self.root, self.check(DEP, dependencies=[self.entry], timeout=2))
        self.assertEqual((result["status"], result["stdout"].strip()), ("passed", "// of the install"), result.get("error"))
        self.assertLess(result["duration_seconds"], 2)            # the command's own time
        self.assertGreaterEqual(result["staging_seconds"], 2.5)   # before its start and after its end
        # A caller that has a deadline of its own gives it, and the run ends by it: lending that takes a second
        # leaves a command of 30 seconds one more second of the two the caller had, not its whole timeout.
        began = time.monotonic()
        with patch.object(check_sandbox, "confine", slow(1.0)):
            ended = legacy._run_check(self.root, {**self.check("import time; time.sleep(30)", dependencies=[self.entry], timeout=30),
                                                  "_until": began + 2.0})
        self.assertEqual(ended["status"], "timed_out")
        self.assertLess(time.monotonic() - began, 6)
        self.assertLess(ended["duration_seconds"], 1.5)
        # A check whose places cannot be put in order has no command's time at all.
        (self.top / "loose/node_modules").mkdir(parents=True)  # of no prepared environment: not lent, the check not started
        refused = legacy._run_check(self.root, self.check(DEP, dependencies=[
            {"path": "node_modules", "directory": str(self.top / "loose/node_modules")}]))
        self.assertEqual((refused["status"], refused["duration_seconds"]), ("execution_failed", 0.0), refused.get("error"))
        self.assertGreaterEqual(refused["staging_seconds"], 0.0)

    def test_nothing_a_check_writes_reaches_the_install(self):
        writes = ("import pathlib\n"
                  "for name in ('node_modules/dep/index.js', 'node_modules/new.js'):\n"
                  "    try:\n        pathlib.Path(name).write_text('changed')\n    except OSError as error:\n"
                  "        print('refused')\n"
                  "cache = pathlib.Path('node_modules/.cache')\n"
                  "print(sorted(item.name for item in cache.iterdir()))\n"
                  "(cache / 'run.txt').write_text('of this check')\n")
        status, said, error = self.lent(program=writes)
        self.assertEqual(status, "passed", error)
        self.assertEqual((self.install / "dep/index.js").read_text(), "// of the install\n")
        self.assertFalse((self.install / "new.js").exists())
        self.assertEqual(sorted(item.name for item in (self.install / ".cache").iterdir()), ["kept.txt"])
        self.assertEqual(said.splitlines()[-1], "[]")  # the cache starts empty, where it is mounted and where copied
        if check_sandbox.lending() != check_sandbox.COPY:
            # Mounted, the directory is for reading, and its cache is an empty one of the check's own.
            self.assertEqual(said.splitlines(), ["refused", "refused", "[]"])
            self.assertEqual(self.lent(program=writes)[1].splitlines()[-1], "[]")  # and of no other check

    def test_a_check_writes_where_a_bundler_and_a_test_runner_write_and_finds_each_place_empty(self):
        # Vite writes a TypeScript configuration it bundled to node_modules/.vite-temp before it loads it, and
        # vitest keeps its caches in .vitest, .vitest-cache or below .vite: a check writes to each of them that
        # the install holds, finds each empty whatever the install or an earlier run left there, and the
        # install stays as it was.
        held = (".vite", ".vite-temp", ".vitest", ".vitest-cache", ".cache")
        for name in held:
            (self.install / name).mkdir(exist_ok=True)
            (self.install / name / "results.json").write_text("an earlier run's\n")
        before = {name: sorted(item.name for item in (self.install / name).iterdir()) for name in held}
        writes = ("import pathlib\n"
                  "for name in %r:\n"
                  "    place = pathlib.Path('node_modules') / name\n"
                  "    print(name, sorted(item.name for item in place.iterdir()))\n"
                  "    (place / 'run.mjs').write_text('of this check')\n" % (held,))
        for _ in range(2):  # and the second check finds nothing of the first
            status, said, error = self.lent(program=writes)
            self.assertEqual((status, said.splitlines()), ("passed", [name + " []" for name in held]), error)
        self.assertEqual({name: sorted(item.name for item in (self.install / name).iterdir()) for name in held}, before)

    def test_only_a_scratch_directory_the_install_holds_gets_one_of_the_checks_own(self):
        (self.install / ".vite-temp").mkdir()
        (self.install / ".vitest-cache").write_text("a file of that name is the install's\n")
        place = self.root / "node_modules"
        binds = dependencies.mounts([(place, self.install)], self.top / "own")
        self.assertEqual(binds[:3], ["--ro-bind", str(self.install), str(place)])
        self.assertEqual([binds[index + 2] for index, word in enumerate(binds) if word == "--bind"],
                         [str(place / ".vite-temp"), str(place / ".cache")])

    def test_a_directory_that_holds_the_originals_code_is_not_lent(self):
        # An install can hold the project's own packages in a way that does not go through the tree: a
        # link to an absolute path, or a copy of a workspace package. A candidate's check would then run
        # the original's package whatever the candidate's tree holds: an author could empty the package
        # and every check would still pass. Such a directory is refused when the manifest is planned,
        # and a check that is given it is not started.
        (self.root / "packages/core/index.js").write_text("// emptied by an author\n")  # the tree of a candidate
        reads = "print(open('node_modules/%s/index.js').read())"
        self.assertEqual(self.lent(program=reads % "core")[:2], ("passed", "// emptied by an author"))  # through the tree
        original = self.top / "original/packages/core"
        original.mkdir(parents=True)
        (original / "index.js").write_text("// of the original\n")
        for name, make, word in (
                ("core_abs", lambda place: os.symlink(original, place), "absolute path"),
                ("core_out", lambda place: os.symlink("../../original/packages/core", place), "out of the tree"),
                ("@fixture", lambda place: (shutil.copytree(original, place / "core"),
                                            (place / "core/package.json").write_text('{"name": "@fixture/core"}')),
                 "copy of one of the project's own packages"),
                # The same copy under another name (an alias): what it is is said by its own package.json.
                ("alias", lambda place: (shutil.copytree(original, place),
                                         (place / "package.json").write_text('{"name": "@fixture/core"}')),
                 "copy of one of the project's own packages"),
                # A link whose way passes through another link: where it lands the text alone does not show.
                # (up leads to the tree's root; through it, the second one leads out of the tree.)
                ("esc", lambda place: (os.symlink("..", place.parent / "up"), os.symlink("up/../../original/packages/core", place)),
                 "passes through another link"),
                # The same pair written the other way round: the second link first leaves the directory and
                # comes back into it through the first. By its text it lands in the tree; in fact it leaves it.
                ("back", lambda place: (os.symlink("..", place.parent / "up"),
                                        os.symlink("../node_modules/up/../original/packages/core", place)),
                 "comes back into it")):
            make(self.install / name)
            with self.assertRaisesRegex(ValueError, word):
                dependencies.listed([self.entry], self.root)
            status, said, why = self.lent(program=reads % ("@fixture/core" if name == "@fixture" else name))
            self.assertNotEqual(status, "passed", name)
            self.assertNotIn("// of the original", said)
            self.assertIn(word, why)
            entry = self.install / name
            shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
            (self.install / "up").unlink(missing_ok=True)
        # A package of the same name as a dependency's, and a link that stays inside, are as they should be.
        os.symlink("dep", self.install / "alias")
        self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        self.assertEqual(self.lent(program=reads % "alias")[:2], ("passed", "// of the install"))


    def test_a_link_of_one_lent_directory_does_not_pass_through_a_link_of_another(self):
        # A workspace has a directory for each package beside the root's. A link of one may end in the
        # other (a package's link into the root's install); it may not pass through a link of the other,
        # which decides where it goes: with the root's `up -> ..` this one leaves the tree, whatever its
        # text says.
        (self.root / "packages/core/index.js").write_text("// emptied by an author\n")
        original = self.top / "original/packages/core"
        original.mkdir(parents=True)
        (original / "index.js").write_text("// of the original\n")
        nested = self.environment / "project/packages/core/node_modules"
        nested.mkdir()
        os.symlink("../../../node_modules/dep", nested / "dep")
        entry = {"path": "packages/core/node_modules", "directory": str(nested)}
        self.receipt([self.entry, entry])
        reads = "print(open('packages/core/node_modules/%s/index.js').read())"
        self.assertEqual(dependencies.listed([self.entry, entry], self.root), sorted([self.entry, entry], key=str))
        self.assertEqual(self.ran(reads % "dep", dependencies=[self.entry, entry])[:2], ("passed", "// of the install"))
        os.symlink("..", self.install / "up")
        os.symlink("../../../node_modules/up/../original/packages/core", nested / "esc")
        with self.assertRaisesRegex(ValueError, "passes through another link"):
            dependencies.listed([self.entry, entry], self.root)
        status, said, why = self.ran(reads % "esc", dependencies=[self.entry, entry])
        self.assertNotEqual(status, "passed")
        self.assertNotIn("// of the original", said)
        self.assertIn("passes through another link", why)


    def test_what_was_read_of_a_directory_holds_only_while_its_neighbours_stand_where_they_stood(self):
        # What a link of this directory passes depends on where the directories beside it stand. A second
        # read with the same neighbour at another path answered what the first had, and a link that leaves
        # the tree through the neighbour's `hop -> ..` was not refused.
        beside = self.environment / "project/packages/a/node_modules"
        beside.mkdir(parents=True)
        os.symlink("..", beside / "hop")
        os.symlink("../packages/a/node_modules/hop/../../../../outside", self.install / "esc")
        read = lambda path: dependencies.read("node_modules", str(self.install), (), [(path, str(beside))])["refused"]  # noqa: E731
        self.assertEqual(read("packages/b/node_modules"), [])  # the neighbour stands elsewhere: the way passes no link
        # The same neighbours told in another order are the same neighbours: the directory is not walked again.
        third = self.environment / "project/packages/c/node_modules"
        third.mkdir(parents=True)
        pair = [("packages/b/node_modules", str(beside)), ("packages/c/node_modules", str(third))]
        self.rest(beside, third)
        first = dependencies.read("node_modules", str(self.install), (), pair)
        self.assertIs(dependencies.read("node_modules", str(self.install), (), pair[::-1]), first)
        self.assertEqual(read("packages/a/node_modules"), [{"entry": "esc", "why": "link_through_link"}])
        self.assertEqual(read("packages/b/node_modules"), [])


    def test_a_release_of_one_of_the_projects_own_packages_is_lent_and_a_copy_of_it_is_not(self):
        # A lock file installs published releases of the project's own packages: under another name, for the
        # tests that run against an earlier version, and below a package that needs one. Each was refused as
        # a copy of the workspace's package, so no check of such a project could be lent its install. A
        # release has another version than the project's; a copy has the project's own, and is refused as
        # before, whatever its directory is called.
        self.release()
        self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        reads = "print(open('node_modules/%s/index.js').read())"
        self.assertEqual(self.lent(program=reads % "core-published")[:2], ("passed", "// the release 0.9.0"))
        self.assertEqual(self.lent(program=reads % "core")[:2], ("passed", "// of the tree"))  # the name itself: the tree's
        reading = dependencies.read("node_modules", str(self.install), dependencies.own_packages(self.environment / "project"))
        self.assertEqual((reading["refused"], reading["releases"], reading["releases_total"]), ([], [
            {"entry": "core-published", "name": "@fixture/core", "version": "0.9.0"},
            {"entry": "dep/node_modules/@fixture/core", "name": "@fixture/core", "version": "0.8.0"}], 2))
        # What a baseline records of the install says that they are there.
        record = dependencies.observed([self.check("print(1)", dependencies=[self.entry])])[0]["read"]
        self.assertEqual((record["releases"], record["released"]), (2, [
            "core-published (@fixture/core 0.9.0)", "dep/node_modules/@fixture/core (@fixture/core 0.8.0)"]))
        # The project's own version under another name is a copy: refused when the manifest is planned, and
        # a check that is given it is not started.
        (self.install / "core-copied").mkdir()
        (self.install / "core-copied/package.json").write_text('{"name": "@fixture/core", "version": "1.0.0"}\n')
        (self.install / "core-copied/index.js").write_text("// of the original\n")
        with self.assertRaisesRegex(ValueError, "core-copied is a copy of one of the project's own packages"):
            dependencies.listed([self.entry], self.root)
        status, said, why = self.lent(program=reads % "core-copied")
        self.assertNotEqual(status, "passed")
        self.assertNotIn("// of the original", said)
        shutil.rmtree(self.install / "core-copied")
        # A release under the package's own name at the top of the directory at the tree's root stands where
        # every import of that name looks: each check would run it, of the original and of a candidate,
        # whatever the tree's package holds. Refused, as it was. In a workspace package's own directory the
        # same release is what that package declares it depends on, and is lent.
        nested = self.environment / "project/packages/core/node_modules"
        (nested / "@fixture/core").mkdir(parents=True)
        (nested / "@fixture/core/package.json").write_text('{"name": "@fixture/core", "version": "0.9.0"}\n')
        (nested / "@fixture/core/index.js").write_text("// the release 0.9.0\n")
        entry = {"path": "packages/core/node_modules", "directory": str(nested)}
        self.receipt([self.entry, entry])
        self.assertEqual(len(dependencies.listed([self.entry, entry], self.root)), 2)
        self.assertEqual(self.ran(reads.replace("node_modules/", "packages/core/node_modules/") % "@fixture/core",
                                  dependencies=[self.entry, entry])[:2], ("passed", "// the release 0.9.0"))
        shutil.copytree(nested / "@fixture", self.install / "@fixture")
        shadows = "@fixture/core stands under the name of one of the project's own packages and is not the workspace's link"
        with self.assertRaisesRegex(ValueError, shadows):
            dependencies.listed([self.entry, entry], self.root)
        status, said, why = self.lent(program=reads % "@fixture/core")
        self.assertNotEqual(status, "passed")
        self.assertNotIn("// the release", said)
        # The place decides, not what stands there says of itself. Another package installed under the
        # project's name, and a link to the release in a package manager's store, are found by every import
        # of the name as well; the workspace's own link into the tree is what belongs there.
        def another_install():
            # What is read of an install holds for its top directory as it is: a change below it that an
            # install makes comes with a new time of the directory.
            os.utime(self.install, ns=(time.time_ns(), time.time_ns()))
        (self.install / "@fixture/core/package.json").write_text('{"name": "core-fork", "version": "3.0.0"}\n')
        another_install()
        with self.assertRaisesRegex(ValueError, shadows):
            dependencies.listed([self.entry, entry], self.root)
        shutil.rmtree(self.install / "@fixture/core")
        store = self.install / ".store/@fixture+core@0.9.0/node_modules/@fixture"
        shutil.copytree(nested / "@fixture", store)
        os.symlink("../.store/@fixture+core@0.9.0/node_modules/@fixture/core", self.install / "@fixture/core")
        another_install()
        with self.assertRaisesRegex(ValueError, shadows):
            dependencies.listed([self.entry, entry], self.root)
        self.assertNotEqual(self.lent(program=reads % "@fixture/core")[0], "passed")
        (self.install / "@fixture/core").unlink()
        os.symlink("../../packages/core", self.install / "@fixture/core")
        another_install()
        self.assertEqual(len(dependencies.listed([self.entry, entry], self.root)), 2)
        self.assertEqual(self.lent(program=reads % "@fixture/core")[:2], ("passed", "// of the tree"))
        shutil.rmtree(self.install / "@fixture")
        shutil.rmtree(self.install / ".store")
        (self.install / "core-copied").mkdir()
        (self.install / "core-copied/package.json").write_text('{"name": "@fixture/core", "version": "1.0.0"}\n')
        # Where nothing says which versions the project has, every package of its name is a copy, as before.
        names = dependencies.read("node_modules", str(self.install), {"@fixture/core"})
        self.assertEqual(sorted(item["entry"] for item in names["refused"]),
                         ["core-copied", "core-published", "dep/node_modules/@fixture/core"])

    def test_an_authored_file_that_reaches_for_a_release_is_told(self):
        # A release is lent for the original's tests and dependencies. An author's file that imports one has
        # the registry's package do the work that is judged: one line passes every check of the package.
        from nanolize.repository import collect_snapshot
        self.release()
        (self.root / "src/kept.mjs").write_text('import old from "core-published";\nexport default old;\n')
        (self.root / "src/other.mjs").write_text("export const other = 1;\n")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "more"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        old = collect_snapshot(self.root, analyze=False)

        def reach(files):
            for name, body in files.items():
                (self.root / name).write_text(body)
            return dependencies.authored_reach(self.root, head, old, collect_snapshot(self.root, analyze=False), [self.entry])
        self.assertEqual(reach({}), [])  # nothing was authored: a file of the original names one, as it did
        for body in ('module.exports = require("core-published");\n', "export * from 'core-published/index.js';\n",
                     "export * from '../node_modules/core-published/index.js';\n",
                     'export * from "../node_modules/dep/node_modules/@fixture/core";\n',
                     "const core = await import(`core-published`);\n"):
            self.assertEqual(reach({"src/app.mjs": body}), ["src/app.mjs"], body)
        # The package's own name is the tree's package, a dependency is a dependency, and a word is a word.
        for body in ('export * from "@fixture/core";\n', 'export * from "dep";\n', "export const name = 'core-published-notes';\n",
                     "// see core-published\nexport const twice = (value) => value * 2;\n"):
            self.assertEqual(reach({"src/app.mjs": body}), [], body)
        # A file that named the release in the original may go on naming it, and no other one.
        self.assertEqual(reach({"src/app.mjs": "export const twice = (value) => value * 2;\n",
                                "src/kept.mjs": 'import old from "core-published";\nexport default old ?? 1;\n'}), [])
        self.assertEqual(reach({"src/other.mjs": 'export * from "core-published";\n'}), ["src/other.mjs"])
        # Where no release is lent, nothing is read.
        self.assertEqual(dependencies.authored_reach(self.root, head, old, collect_snapshot(self.root, analyze=False), []), [])


    def test_a_checks_result_says_how_it_was_lent_its_install_and_runs_lent_differently_are_not_compared(self):
        # Said by the process that runs the check, of the machine it runs on: the process that compares may
        # be on another one (a login machine with a sandbox program, nodes without). With the sandbox program
        # the result is what it was.
        result = legacy._run_check(self.root, self.check(DEP, dependencies=[self.entry]))
        how = check_sandbox.lending()
        self.assertEqual(result.get("dependencies_lent"), None if how == check_sandbox.SANDBOX else how)
        self.assertNotIn("dependencies_lent", legacy._run_check(self.root, self.check("print(1)")))  # lent nothing
        self.assertNotIn("dependencies_lent", legacy._environment(self.root, [self.check(DEP, dependencies=[self.entry])]))
        passed = {"name": "reads", "status": "passed", "exit_code": 0, "stdout_sha256": "x", "stderr_sha256": "y"}
        check = self.check(DEP, dependencies=[self.entry])
        self.assertEqual(legacy.compare_result(check, {**passed, "dependencies_lent": "copy"},
                                               {**passed, "dependencies_lent": "namespace"}),
                         ("unverified", "dependencies_lent_differently"))
        self.assertEqual(legacy.compare_result(check, passed, {**passed, "dependencies_lent": "copy"})[1],
                         "dependencies_lent_differently")
        self.assertEqual(legacy.compare_result(check, {**passed, "dependencies_lent": "copy"},
                                               {**passed, "dependencies_lent": "copy"})[0], "passed")
        # A sandbox program's mount and the launcher's are the same mount: a baseline of the one and a
        # comparison of the other are compared (a login machine with the program, nodes without).
        self.assertEqual(legacy.compare_result(check, passed, {**passed, "dependencies_lent": "namespace"})[0], "passed")
        self.assertEqual(legacy.compare_result(check, {**passed, "dependencies_lent": "namespace"}, passed)[0], "passed")
        # Where it is not compared, an issue says what differed and what to do: nothing in the code is to repair.
        (issue,) = legacy.unverified_comparison_issues([{"name": "reads", "reason": "dependencies_lent_differently"}])
        self.assertEqual((issue["code"], issue["checks"]), ("dependencies_lent_differently", ["reads"]))
        self.assertRegex(issue["detail"], "mounted at its place in the tree, on the other it was copied into the tree.*"
                                          "run both on machines that lend the same way")

    def test_a_check_is_recorded_as_it_was_lent_whatever_the_machine_can_do_when_it_has_ended(self):
        # A machine that could not mount is asked again after a minute. A check whose install was copied
        # while the answer was no, and that ended after the answer had become yes, was recorded as one whose
        # install was mounted, and compared with a mounted baseline as if both were. The record says how
        # this check's places were put in order, decided once when they were.
        if check_sandbox.program() is not None:
            self.skipTest("with a sandbox program the machine is asked nothing")
        was, copied = dict(check_sandbox._PROBED), dependencies.copied

        def and_then_it_can(*arguments, **options):
            done = copied(*arguments, **options)
            check_sandbox._PROBED.update(answer=True, at=time.monotonic(), why="")  # before the check has ended
            return done
        try:
            check_sandbox._PROBED.update(answer=False, at=time.monotonic(), why="out of namespaces for a moment")
            with patch.dict(os.environ, {check_sandbox.MOUNTS: ""}), patch.object(dependencies, "copied", and_then_it_can):
                result = legacy._run_check(self.root, self.check(DEP, dependencies=[self.entry]))
                self.assertEqual(check_sandbox.lending(), check_sandbox.NAMESPACE)  # what the machine can do by now
        finally:
            check_sandbox._PROBED.update(was)
        self.assertEqual((result["status"], result["stdout"].strip(), result["dependencies_lent"]),
                         ("passed", "// of the install", "copy"))
        # A check that is lent a directory which does not stand in its tree was lent nothing.
        gone = {"path": "packages/gone/node_modules", "directory": str(self.environment / "project/packages/gone/node_modules")}
        (self.environment / "project/packages/gone/node_modules").mkdir(parents=True)
        self.receipt([self.entry, gone])
        self.assertNotIn("dependencies_lent", legacy._run_check(self.root, self.check("print(1)", dependencies=[gone])))

    def test_a_check_outside_the_sandbox_cannot_write_the_environment_its_install_lies_in(self):
        # A check that says it runs outside the sandbox sees the whole machine. The install it is lent was
        # for reading at the tree's place and writable at its own, with its receipt and what is kept of its
        # reading beside it. Wherever something is mounted for such a check, the environment is for reading.
        if check_sandbox.lending() == check_sandbox.COPY:
            self.skipTest("nothing is mounted here: the check runs as the account with everything in reach")
        writes = ("import pathlib\nfor place in %r:\n    try:\n        pathlib.Path(place).write_text('changed')\n"
                  "        print('written')\n    except OSError:\n        print('refused')\n"
                  % ([str(self.install / "dep/index.js"), "/proc/self/root" + str(self.install / "dep/index.js"),
                      str(self.environment / dependencies.RECEIPT), str(self.environment / dependencies.KEPT)],))
        self.assertEqual(self.ran(writes, dependencies=[self.entry], sandbox="none")[:2],
                         ("passed", "refused\nrefused\nrefused\nrefused"))
        self.assertEqual((self.install / "dep/index.js").read_text(), "// of the install\n")


class WithoutASandboxProgramTests(LendingTests):
    """The same, on a machine where nothing can be mounted (no sandbox program, and a kernel that lets
    no account mount for itself): the content is copied for the run."""

    def setUp(self):
        super().setUp()
        switched = patch.dict(os.environ, {check_sandbox.SWITCH: "none", check_sandbox.MOUNTS: "none"})
        switched.start()
        self.addCleanup(switched.stop)
        self.assertEqual(check_sandbox.lending(), check_sandbox.COPY)

    def test_every_tree_runs_with_the_lent_install_also_one_that_has_its_own(self):
        # Nothing can stand over the tree's own directory here: the check is not started, and says why,
        # where it would otherwise have run with another install than its record names.
        (self.root / "node_modules/dep").mkdir(parents=True)
        (self.root / "node_modules/dep/index.js").write_text("// built in the tree\n")
        status, said, why = self.lent()
        self.assertNotEqual(status, "passed")
        self.assertIn("a directory of its own there", why)
        self.assertEqual((self.root / "node_modules/dep/index.js").read_text(), "// built in the tree\n")

    def test_the_copy_is_there_for_the_run_and_gone_after_it(self):
        saw = "import os; print(sorted(os.listdir('node_modules')), os.path.islink('node_modules'))"
        self.assertEqual(self.lent(program=saw)[:2],
                         ("passed", "['.cache', '.package-lock.json', 'core', 'dep'] False"))
        self.assertFalse((self.root / "node_modules").exists())
        # Two runs at once share the copy; it goes with the last of them.
        first = dependencies.copied(self.root, [("node_modules", str(self.install))])
        second = dependencies.copied(self.root, [("node_modules", str(self.install))])
        first()
        self.assertTrue((self.root / "node_modules/dep/index.js").is_file())
        second()
        self.assertFalse((self.root / "node_modules").exists())

    def test_a_copy_that_fails_leaves_nothing_in_the_tree(self):
        # A part of an install left in the tree would be taken for the tree's own by every later check.
        def half(source, place, **options):
            Path(place).mkdir()
            (Path(place) / "half.js").write_text("a part\n")
            raise OSError("the copy broke off")
        failed = subprocess.CompletedProcess([], 1)
        with patch.object(dependencies.subprocess, "run", return_value=failed), \
                patch.object(dependencies.shutil, "copytree", half):
            with self.assertRaisesRegex(OSError, "broke off"):
                dependencies.copied(self.root, [("node_modules", str(self.install))])
        self.assertFalse((self.root / "node_modules").exists())
        self.assertEqual(dependencies._COPIES, {})
        self.assertEqual(self.lent()[:2], ("passed", "// of the install"))  # and the next check gets a whole one


class FingerprintTests(Fixture):
    def test_what_is_read_of_an_environments_directory_is_kept_beside_its_receipt_for_the_next_process(self):
        # Every process walked the install again before it lent it: a batch on a node, a comparison, a
        # session's sandbox (33 seconds for 87,816 entries on a shared file system). The reading depends on
        # the environment alone and is kept beside its receipt, for the state it was made in.
        kept = self.environment / dependencies.KEPT
        # Nothing is kept of an environment that changed a moment ago: its directory's time counts in steps
        # (whole seconds on a shared file system), and an entry added within the step of the last change
        # would not move it. It is read each time until it has come to rest.
        with patch.object(dependencies, "read", wraps=dependencies.read) as walked:
            self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
            self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        self.assertEqual((walked.call_count, kept.exists(), ("node_modules", str(self.install)) in dependencies._READ,
                          dependencies._KEPT_READ.get(str(self.environment))), (2, False, False, None))
        # At rest is a time that is some seconds away from now: also one that lies ahead (an install unpacked
        # with its archive's times), which a change brings back to the present. One that lay ahead was never
        # at rest, and every reading walked the install again.
        now = time.time_ns()
        self.assertEqual([dependencies._settled([now + shift * 10 ** 9]) for shift in (-3600, -10, -1, 0, 1, 10, 3600)],
                         [True, True, False, False, False, True, True])
        self.assertTrue(dependencies._settled([None, now - 10 * 10 ** 9]))
        self.rest()
        self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        saved = json.loads(kept.read_text())
        self.assertEqual((saved["state"]["reading"], sorted(saved["read"]), saved["read"]["node_modules"]["entries"]),
                         (dependencies.READING, ["node_modules"], 7))

        def another_process():
            dependencies._READ.clear()
            dependencies._KEPT_READ.clear()
        another_process()
        with patch.object(dependencies, "read", side_effect=AssertionError("the install was walked again")):
            self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
            self.assertEqual(dependencies.observed([self.check("print(1)", dependencies=[self.entry])])[0]["read"],
                             {"entries": 7, "links": 1, "refused": 0})
        # What the record holds for: the directory as it is, what its install recorded of itself, the
        # receipt, and the project's own packages. Each of them changed is read again.
        for change in (lambda: (self.install / "added").mkdir(),
                       lambda: (self.install / ".package-lock.json").write_text('{"packages": {}}\n'),
                       lambda: self.receipt([self.entry], note="written again"),
                       lambda: (self.environment / "project/packages/core/package.json").write_text(
                           '{"name": "@fixture/core", "version": "2.0.0"}\n')):
            change()
            another_process()
            with patch.object(dependencies, "read", side_effect=AssertionError("walked")):
                with self.assertRaisesRegex(AssertionError, "walked"):
                    dependencies.listed([self.entry], self.root)
            self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        # A record that says "nothing refused" of an install that has changed is not believed.
        os.symlink("/etc", self.install / "absolute")
        another_process()
        with self.assertRaisesRegex(ValueError, "absolute is a link to an absolute path"):
            dependencies.listed([self.entry], self.root)
        # A record whose content has not the form of a reading is not believed either.
        (self.install / "absolute").unlink()
        self.rest()
        another_process()
        self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        forged = json.loads(kept.read_text())
        forged["read"]["node_modules"] = "nothing refused"
        kept.write_text(json.dumps(forged))
        another_process()
        with patch.object(dependencies, "read", wraps=dependencies.read) as walked:
            self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])
        self.assertEqual(walked.call_count, 1)
        # And one that cannot be written is no failure: the next process reads again.
        kept.unlink()
        kept.mkdir()
        another_process()
        self.assertEqual(dependencies.listed([self.entry], self.root), [self.entry])

    def test_a_baseline_records_which_install_its_checks_were_lent(self):
        check = self.check("print(1)", dependencies=[self.entry])
        first = dependencies.observed([check])
        self.assertEqual([(item["path"], item["directory"], item["entries"], item["record"]["name"], item["environment"])
                          for item in first], [("node_modules", str(self.install), 4, ".package-lock.json", True)])
        self.assertEqual(first[0]["read"], {"entries": 7, "links": 1, "refused": 0})  # what was read of its links
        self.assertEqual(legacy._environment(self.root, [check])["dependencies"], first)
        self.assertEqual(dependencies.observed([check, check]), first)  # each directory once
        # Read as a check's lending reads it, with the entries lent beside it: one reading of a directory is
        # kept, and the record does not walk the install again.
        other = self.environment / "project/packages/core/node_modules"
        other.mkdir()
        both = [self.entry, {"path": "packages/core/node_modules", "directory": str(other)}]
        self.receipt(both)
        self.rest(other)
        kept = dependencies.read("node_modules", str(self.install), dependencies.own_packages(self.environment / "project"),
                                 [(item["path"], item["directory"]) for item in both])
        dependencies.observed([self.check("print(1)", dependencies=both)])
        self.assertIs(dependencies._READ[("node_modules", str(self.install))][1], kept)
        shutil.rmtree(other)
        self.receipt([self.entry])
        (self.install / ".package-lock.json").write_text('{"packages": {"node_modules/dep": {"version": "1.0.1"}}}\n')
        second = dependencies.observed([check])
        self.assertNotEqual(second, first)  # the same names, another version resolved
        (self.install / "added").mkdir()
        self.assertNotEqual(dependencies.observed([check]), second)  # another name
        gone = self.check("print(1)", dependencies=[{"path": "node_modules", "directory": str(self.install / "missing")}])
        self.assertEqual(dependencies.observed([gone])[0]["status"], "unavailable")
        # Checks that are lent nothing leave the observed environment as it was.
        self.assertNotIn("dependencies", legacy._environment(self.root, [self.check("print(1)")]))
        self.assertEqual(dependencies.observed([self.check("print(1)")]), [])



@unittest.skipUnless(check_sandbox._mountable(), "this machine lets no account make a user namespace with mounts of its own")
class MountedWithoutASandboxProgramTests(LendingTests):
    """The same, on a machine that has no sandbox program and whose kernel lets an account mount for
    itself (a compute node without bubblewrap): nanolize's own launcher mounts what is lent, in a
    namespace of the check's process, and the check runs as the account."""

    def setUp(self):
        super().setUp()
        switched = patch.dict(os.environ, {check_sandbox.SWITCH: "none"})
        switched.start()
        self.addCleanup(switched.stop)
        self.assertEqual((check_sandbox.kind(), check_sandbox.lending()), (None, check_sandbox.NAMESPACE))

    def test_the_check_runs_as_the_account_with_the_directory_mounted_and_nothing_is_copied(self):
        # An install of 87,816 entries took 23 minutes to copy on a shared file system and four to remove,
        # for every run of every check, where the nodes had no bubblewrap. The mount needs the kernel and
        # not that program.
        program = ("import os\nplace = os.path.realpath('node_modules')\n"
                   "print(os.getuid(), os.getgid(), any(line.split()[4] == place for line in open('/proc/self/mountinfo')),"
                   " sorted(os.listdir('node_modules')), open('node_modules/core/index.js').read().strip())")
        with patch.object(dependencies, "copied", side_effect=AssertionError("copied")):
            status, said, error = self.lent(program=program)
        self.assertEqual((status, said), ("passed", "%d %d True ['.cache', '.package-lock.json', 'core', 'dep'] // of the tree"
                                          % (os.getuid(), os.getgid())), error)
        self.assertEqual(sorted(item.name for item in (self.root / "node_modules").iterdir()), [])  # only the place stays
        # A launcher that cannot make its mounts never started the check's command: that is no check that ran
        # and failed, though the launcher's status is one a command could end with.
        with patch.object(dependencies, "bindings", return_value=[(str(self.install), str(self.root / "no/such/place"), False)]):
            refused = legacy._run_check(self.root, self.check(DEP, dependencies=[self.entry]))
        self.assertEqual((refused["status"], refused["exit_code"]), ("execution_failed", None))
        self.assertRegex(refused["error"], "^nanolize: the directories lent to this check could not be mounted")
        # The environment itself is for reading too, at its own place: a check that runs as the account could
        # otherwise write the install it is lent, its receipt, or what is kept of its reading.
        writes = ("import pathlib\nfor place in %r:\n    try:\n        pathlib.Path(place).write_text('changed')\n"
                  "        print('written')\n    except OSError:\n        print('refused')\n"
                  % ([str(self.install / "dep/index.js"), str(self.environment / dependencies.RECEIPT),
                      str(self.environment / dependencies.KEPT), str(self.environment / "new.txt")],))
        self.assertEqual(self.lent(program=writes)[:2], ("passed", "refused\nrefused\nrefused\nrefused"))
        self.assertEqual((self.install / "dep/index.js").read_text(), "// of the install\n")
        # A command that cannot be started is said as one, not as a check that ran and failed.
        missing = legacy._run_check(self.root, legacy._checks([{"name": "none", "argv": ["no-such-program-of-nanolize"],
                                                                "dependencies": [self.entry]}])[0])
        self.assertEqual(missing["status"], "execution_failed")



class LauncherTests(unittest.TestCase):
    """What can be said of the launcher on a machine whose kernel lets no account mount for itself: how it
    takes its arguments and what it says, without a namespace."""

    def test_the_launcher_takes_its_mounts_and_its_command_and_says_what_it_cannot_do(self):
        import contextlib
        import io
        from nanolize import lent_mounts
        mounts = [["/install", "/tree/node_modules", False], ["/own/.cache", "/tree/node_modules/.cache", True]]
        command = check_sandbox.launched([tuple(item) for item in mounts], ["node", "--test", "a b.mjs"])
        self.assertEqual((command[:4], json.loads(command[4]), command[5:]),
                         ([sys.executable, "-I", "-S", str(check_sandbox.LAUNCHER)], mounts, ["node", "--test", "a b.mjs"]))
        done = []
        with patch.object(lent_mounts, "mounted", done.append), \
                patch.object(os, "execvp", lambda program, argv: done.append((program, argv))):
            self.assertIsNone(lent_mounts.main(command[4:]))
        self.assertEqual(done, [mounts, ("node", ["node", "--test", "a b.mjs"])])  # the mounts first, then the command
        for arguments in ([], ["no list", "true"], [json.dumps([["/install", "/tree"]]), "true"], [json.dumps(mounts)]):
            said = io.StringIO()
            with contextlib.redirect_stderr(said), patch.object(lent_mounts, "mounted", done.append), \
                    patch.object(os, "execvp", side_effect=AssertionError("started")):
                self.assertEqual(lent_mounts.main(arguments), lent_mounts.FAILED, arguments)
            self.assertTrue(said.getvalue().startswith(lent_mounts.SAID), arguments)
        # A machine that could not mount is asked again after a while, and says why it copies: a batch whose
        # first question met a machine out of namespaces for a moment would otherwise copy to its end.
        was, calls = dict(check_sandbox._PROBED), []

        def asked(command, **options):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0 if len(calls) > 3 else lent_mounts.FAILED, b"",
                                               (lent_mounts.SAID + " ([Errno 28] no space left for a namespace)\n").encode())
        try:
            check_sandbox._PROBED.update(answer=None, at=0.0, why="")
            with patch.object(check_sandbox.subprocess, "run", asked):
                self.assertFalse(check_sandbox._mountable())                       # asked three times, refused
                self.assertEqual((len(calls), check_sandbox._PROBED["why"]),
                                 (3, lent_mounts.SAID + " ([Errno 28] no space left for a namespace)"))
                self.assertFalse(check_sandbox._mountable())                       # not asked again at once
                self.assertEqual(len(calls), 3)
                check_sandbox._PROBED["at"] -= check_sandbox.RETRY                 # a minute later
                self.assertTrue(check_sandbox._mountable())
                self.assertTrue(check_sandbox._mountable())                        # a yes holds
                self.assertEqual((len(calls), check_sandbox._PROBED["why"]), (4, ""))
        finally:
            check_sandbox._PROBED.update(was)
        # Its refusal is told from a command that ends with the same status: by the line, and by who was started.
        line = lent_mounts.SAID + " ([Errno 1] a user namespace with a mount namespace: Operation not permitted)"
        self.assertEqual(check_sandbox.refusal(command, lent_mounts.FAILED, "warning\n" + line + "\n"), line)
        self.assertIsNone(check_sandbox.refusal(["podman", "run", "x"], lent_mounts.FAILED, line))
        self.assertIsNone(check_sandbox.refusal(command, 1, line))
        self.assertIsNone(check_sandbox.refusal(command, lent_mounts.FAILED, "the command's own words"))

    def test_seconds_that_are_left_cross_to_another_machine_and_a_moment_of_this_ones_clock_does_not(self):
        # A caller's deadline is a moment on this machine's monotonic clock, which counts from this machine's
        # start. Sent to a compute node as it was, it lay in the past of a node that had been up longer, and
        # every check of the batch ran out of its time at once.
        now = time.monotonic()
        check = {"name": "c", "argv": ["true"], "timeout": 30, "_until": now + 5}
        (sent,), (plain,) = legacy._sent([check]), legacy._sent([{"name": "p", "timeout": 30}])
        self.assertNotIn("_until", sent)
        self.assertAlmostEqual(sent["_left"], 5, delta=0.5)
        self.assertEqual(plain, {"name": "p", "timeout": 30})
        (taken,) = legacy._received([sent])
        self.assertNotIn("_left", taken)
        self.assertAlmostEqual(taken["_until"] - time.monotonic(), 5, delta=0.5)
        # Through run_each: what a batch's request carries, and what the process that runs the checks makes of it.
        asked = []

        class Node:
            def call(self, function, seconds, **arguments):
                asked.append(arguments["checks"])
                return None  # no node took it: the checks run here

        with tempfile.TemporaryDirectory() as tree, patch("nanolize.check_executor.remote", return_value=Node()):
            standard = legacy._checks([{"name": "sleeps", "argv": [sys.executable, "-c", "import time; time.sleep(30)"],
                                        "timeout": 30}])[0]
            began = time.monotonic()
            (result,) = legacy.run_each(Path(tree), [{**standard, "_until": began + 1.5}])
            self.assertEqual((result["status"], ["_until" in check for check in asked[0]]), ("timed_out", [False]))
            self.assertLess(time.monotonic() - began, 10)
            # What passed between the counting and the taking (a wait for a node) is taken off, by the two
            # machines' times of day; a time of day that lies ahead takes nothing off.
            (waited,) = legacy._received([{**standard, "_left": 5.0, "_asked": time.time() - 3.0}])
            self.assertAlmostEqual(waited["_until"] - time.monotonic(), 2.0, delta=0.5)
            self.assertNotIn("_asked", waited)
            (ahead,) = legacy._received([{**standard, "_left": 5.0, "_asked": time.time() + 60}])
            self.assertAlmostEqual(ahead["_until"] - time.monotonic(), 5.0, delta=0.5)
            self.assertEqual(sorted(key for key in asked[0][0] if key.startswith("_")), ["_asked", "_left"])
            # A check that arrives with the seconds that are left ends by them, whatever this clock shows.
            began = time.monotonic()
            self.assertEqual(legacy._run_check(Path(tree), {**standard, "_left": 1.0})["status"], "timed_out")
            self.assertLess(time.monotonic() - began, 10)


if __name__ == "__main__":
    unittest.main()
