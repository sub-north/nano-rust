# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a Codex session that nanolize starts may read (codex_boundary).

Before: ``codex exec --sandbox workspace-write`` limited where an author wrote and nothing it
read, so the baseline, the worktrees with the original's source and tests, the plan and the
original repository were one ``cat`` away, and with TMPDIR above the job's directory they were
writable too. A read-only session (a controller, the review page's chat) read as much, and every
session took ``AGENTS.md``, the skills and, from its second start in a directory, the ``.codex``
configuration of its workspace.

The stand-ins here are programs named codex; no model is called. The classes at the end run
the real ``codex sandbox`` and Codex's own inspection commands, which call no model either, and
are skipped where Codex is not installed.
"""
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import test_execution as fixture
from nanolize import codex_boundary, confinement, effort_runner, execution, execution_backends, job_debug, review_chat
from nanolize import rewrite, runner_trial, runtime_guard

JOB = "0123456789abcdef0123456789abcdef"
SCRATCH = os.path.realpath(confinement.scratch_of(JOB))  # where that job's checks make their temporary trees
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
# A program in Codex's place. ``exec``: it says how it was started, answers a role's schema and
# writes the fixture's implementation; asked for its help, it names the option nanolize adds.
# ``sandbox``: it runs the command after ``--``, either as it is ("open") or, like a Codex that
# confines ("confined"), with every argument that names a denied path replaced by one that does
# not exist.
CODEX = """import json, os, pathlib, subprocess, sys, tomllib
here, argv = pathlib.Path(__file__).parent, sys.argv[1:]
def rules():
    table = next(item for item in argv if item.startswith("permissions.nanolize_session.filesystem="))
    return tomllib.loads("rules = " + table.split("=", 1)[1])["rules"]
if argv[:2] == ["exec", "--help"]:
    raise SystemExit(print("      --ignore-rules  Do not load user or project execpolicy `.rules` files"))
if argv[0] == "sandbox":
    command = argv[argv.index("--") + 1:]
    if (here / "kind").read_text() == "confined":
        found = rules()
        def out_of_sight(path):
            held = lambda rule: [name for name, value in found.items() if value == rule
                                 and (path == name or path.startswith(name + "/"))]
            return bool(held("deny")) and not held("write")
        command = [("/no-such-directory/" + str(index) if out_of_sight(item) else item) for index, item in enumerate(command)]
    raise SystemExit(subprocess.call(command))
prompt = sys.stdin.read()
seen = {"argv": argv, "cwd": os.getcwd(), "private": os.environ.get("NANOLIZE_PRIVATE_PATHS"),
        "tmpdir": os.environ.get("TMPDIR"), "tmpdir_made": os.path.isdir(os.environ.get("TMPDIR") or "/no-such")}
with (here / "seen.jsonl").open("a") as log:
    log.write(json.dumps(seen) + "\\n")
if "--output-last-message" in argv:
    pathlib.Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps({"ok": True}))
else:
    root = pathlib.Path(argv[argv.index("--cd") + 1])
    (root / "core.py").write_text(%r)
    (root / "extra.py").unlink(missing_ok=True)
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 2}}))
""" % fixture.GOOD


def table(argv, key):
    """The value of the ``-c key=...`` option of a command, as Codex parses it: TOML."""
    value = next(item for item in argv if item.startswith(key + "="))
    return tomllib.loads("value = " + value.split("=", 1)[1])["value"]


class StandIn(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(os.path.realpath(temporary.name))
        tools = self.base / "tools"
        tools.mkdir()
        self.codex = tools / "codex"
        self.codex.write_text("#!" + sys.executable + "\n" + CODEX)
        self.codex.chmod(stat.S_IRWXU)
        (tools / "kind").write_text("confined")
        home = self.base / "codex-home"
        home.mkdir()
        # The stand-in is the first codex on PATH as well, and its home is empty: never a real CLI or its records.
        self.enterContext(patch.dict(os.environ, {"CODEX_HOME": str(home), "CLAUDE_CONFIG_DIR": str(self.base / "claude-home"),
                                                  "PATH": str(tools) + os.pathsep + os.environ.get("PATH", "")}))
        # These scenes lie in the temporary directory, which every session is denied whole (TemporaryTests):
        # a rule for it would stand for every path of a scene. Here the rules of the paths themselves are read.
        self.enterContext(patch.object(codex_boundary, "shared_temporary", return_value=[]))

    def seen(self):
        return [json.loads(line) for line in (self.codex.parent / "seen.jsonl").read_text().splitlines()]

    def job(self, state="state", **config):
        """A job's directory as ExecutionController lays one out, with its saved configuration."""
        original = self.base / "original"
        original.mkdir(exist_ok=True)
        directory = self.base / state / "jobs" / JOB
        directory.mkdir(parents=True)
        (self.base / state / "registry.lock").write_text("")  # as the controller that registered the job left it
        saved = {"root": str(original), "job_dir": str(directory), **config}
        (directory / "config.json").write_text(json.dumps(saved))
        return directory, saved


class CommandTests(unittest.TestCase):
    def test_the_commands_nanolize_confines_are_codex_exec_in_one_of_two_sandbox_modes(self):
        for argv, expected in (
                (execution.DEFAULT_RUNNER, "workspace-write"), (effort_runner.default_runner(), "workspace-write"),
                (["/opt/bin/codex", "exec", "-s", "read-only", "-"], "read-only"),
                (["codex", "exec", "--sandbox=workspace-write", "-"], "workspace-write"),
                (["codex", "exec", "-sread-only", "-"], "read-only"),
                (["codex", "e", "--json", "-m", "some-model", "-s", "workspace-write", "-"], "workspace-write"),
                (["codex", "-c", 'sandbox_mode="workspace-write"', "exec", "-"], "workspace-write"),
                (["codex", "exec", "--config", "sandbox_mode='read-only'", "-"], "read-only"),
                (["codex", "-s", "read-only", "exec", "-"], "read-only"),
                # The last option counts, as on the command line, and an option before a setting.
                (["codex", "exec", "-s", "danger-full-access", "--sandbox", "read-only", "-"], "read-only"),
                (["codex", "exec", "-s", "workspace-write", "-c", 'sandbox_mode="danger-full-access"', "-"],
                 "workspace-write")):
            with self.subTest(argv=argv):
                self.assertEqual(codex_boundary.mode(argv), expected)

    def test_any_other_command_keeps_the_confinement_its_owner_chose(self):
        for argv in (
                ["codex", "exec", "--sandbox", "danger-full-access", "-"],
                ["codex", "exec", "-s", "read-only", "--sandbox", "danger-full-access", "-"],
                ["codex", "exec", "-c", "sandbox_mode=workspace-write", "-s", "danger-full-access", "-"],
                ["codex", "exec", "--dangerously-bypass-approvals-and-sandbox", "-s", "workspace-write", "-"],
                ["codex", "exec", "-s", "workspace-write", "-c", 'default_permissions="mine"', "-"],
                ["codex", "exec", "-s", "workspace-write", "-c", 'permissions.mine.extends=":workspace"', "-"],
                ["codex", "exec", "--json", "-"],                        # no mode: the owner's configuration decides
                ["codex", "review", "-s", "workspace-write"],            # not exec
                ["codex", "/some/file", "exec", "-s", "workspace-write"],  # exec is no subcommand here
                ["codex", "exec", "--", "-s", "workspace-write"],        # after the end of options: the prompt
                ["codex", "-m", "exec", "-s", "workspace-write"],        # a model named exec, and no subcommand
                [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", "/s.json"],
                ["my-codex", "exec", "-s", "workspace-write", "-"], []):
            with self.subTest(argv=argv):
                self.assertIsNone(codex_boundary.mode(argv))
        with patch.object(codex_boundary.os, "name", "nt"):  # the profile and its proof are POSIX's
            self.assertIsNone(codex_boundary.mode(execution.DEFAULT_RUNNER))
            self.assertEqual(codex_boundary.launch(execution.DEFAULT_RUNNER, "/w", ["/p"]), execution.DEFAULT_RUNNER)

    def test_every_form_in_which_the_command_line_takes_a_sandbox_mode_is_read_or_refused(self):
        # Read: the mode is replaced by the profile of the call.
        for argv, mode in ((["codex", "exec", "-s=workspace-write", "-"], "workspace-write"),
                           (["codex", "exec", "-sread-only", "-"], "read-only"),
                           (["codex", "exec", "--sandbox=read-only", "-"], "read-only"),
                           (["codex", "exec", "-c=sandbox_mode=\"workspace-write\"", "-"], "workspace-write"),
                           (["codex", "exec", "--full-auto", "-"], "workspace-write"),
                           (["codex", "--full-auto", "exec", "-"], "workspace-write")):
            with self.subTest(argv=argv):
                self.assertEqual(codex_boundary.mode(argv), mode)
                launched = codex_boundary.launch(argv, "/w", ["/p"])
                self.assertIn('default_permissions="' + codex_boundary.PROFILE + '"', launched)
                self.assertEqual([item for item in launched if codex_boundary._NAMES_MODE.match(item)], [])
        # Not read, because the option stands where only the command line itself knows what it is: such a command
        # would run in that mode with no boundary and no proof, so it is refused, when the job is configured too.
        for argv in (["codex", "exec", "-", "-s", "workspace-write"],
                     ["codex", "exec", "-", "--sandbox", "workspace-write"],
                     ["codex", "exec", "Summarize.", "--sandbox=read-only"],
                     ["codex", "exec", "-i", "a.png", "b.png", "-s", "workspace-write"],
                     ["codex", "exec", "-", "-c", "sandbox_mode=workspace-write"],
                     ["codex", "exec", "-", "--full-auto"],
                     # What takes the sandbox away or changes the profile after a mode nanolize did read: the
                     # session would run without the boundary nanolize gave it.
                     ["codex", "exec", "--sandbox", "workspace-write", "-", "--yolo"],
                     ["codex", "exec", "--sandbox", "workspace-write", "-", "--dangerously-bypass-approvals-and-sandbox"],
                     ["codex", "exec", "--sandbox", "read-only", "-", "-c", 'default_permissions="mine"'],
                     ["codex", "exec", "--sandbox", "read-only", "-", "-c", 'permissions.mine.extends=":workspace"'],
                     ["codex", "exec", "-s", "read-only", "-", '-csandbox_mode="danger-full-access"'],
                     ["codex", "exec", "-s", "read-only", "Summarize.", "--profile", "loose"]):
            with self.subTest(argv=argv):
                for function in (codex_boundary.mode, lambda command: codex_boundary.launch(command, "/w", ["/p"]),
                                 execution._runner_argv):
                    with self.assertRaisesRegex(ValueError, "names a sandbox mode where nanolize does not read it"):
                        function(argv)
        # A prompt that only mentions the words is no option, and an option after it that decides nothing of
        # the confinement stays the owner's.
        self.assertIsNone(codex_boundary.mode(["codex", "exec", "Explain what sandbox_mode does and what --sandbox means."]))
        self.assertEqual(codex_boundary.mode(["codex", "exec", "-s", "read-only", "-", "-c", 'model="small"', "--json"]),
                         "read-only")

    def test_a_confined_command_runs_under_the_profile_of_its_call_in_place_of_its_sandbox_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(os.path.realpath(directory))
            workspace, private, temporary = base / "state" / "work", base / "state", base / "state" / "tmp"
            workspace.mkdir(parents=True)
            owner = ["codex", "exec", "--json", "--disable", "plugins", "--sandbox", "workspace-write",
                     "-c", 'approval_policy="never"', "--cd", str(workspace), "-"]
            given = list(owner)
            argv = codex_boundary.launch(owner, workspace, [private, base / "original"], temporary=temporary)
            self.assertEqual(owner, given)  # the owner's command is what the job keeps
            # Everything else of the owner's stays, in its order, after what nanolize adds behind exec.
            self.assertEqual(argv, ["codex", "exec", *codex_boundary.ignored(workspace),
                                    *codex_boundary.profile("workspace-write", workspace, [private, base / "original"], temporary),
                                    "--json", "--disable", "plugins", "-c", 'approval_policy="never"', "--cd", str(workspace), "-"])
            self.assertNotIn("--sandbox", argv)
            self.assertNotIn("workspace-write", argv)
            self.assertEqual(table(argv, "default_permissions"), codex_boundary.PROFILE)
            self.assertEqual(table(argv, "permissions.nanolize_session.extends"), ":workspace")
            self.assertEqual(table(argv, "permissions.nanolize_session.filesystem"), {
                str(private): "deny", str(base / "original"): "deny", str(workspace): "write", str(temporary): "write"})
            # A read-only session: the same rules on the read-only profile, and no directory for temporary files.
            read_only = codex_boundary.launch(["codex", "-s", "read-only", "exec", "--cd", str(workspace), "-"], workspace, [private])
            self.assertEqual(read_only[:3], ["codex", "exec", "--ignore-rules"])
            self.assertEqual(table(read_only, "permissions.nanolize_session.extends"), ":read-only")
            self.assertEqual(table(read_only, "permissions.nanolize_session.filesystem"),
                             {str(private): "deny", str(workspace): "write"})
            for form in (["--sandbox=workspace-write"], ["-sworkspace-write"], ["-c", "sandbox_mode=\"workspace-write\""]):
                argv = codex_boundary.launch(["codex", "exec", *form, "--json", "-"], workspace, [private])
                self.assertEqual([item for item in argv if "workspace-write" in item or item == "--json"], ["--json"], form)
                self.assertEqual(table(argv, "permissions.nanolize_session.extends"), ":workspace")

    def test_every_codex_exec_ignores_what_its_workspace_says_about_agents_and_nothing_else_is_touched(self):
        with tempfile.TemporaryDirectory() as directory:
            real = Path(os.path.realpath(directory)) / "real"
            real.mkdir()
            link = real.parent / "link"
            link.symlink_to(real)
            options = codex_boundary.ignored(link)
            self.assertEqual(options[:5], ["--ignore-rules", "-c", "project_doc_max_bytes=0",
                                           "-c", "skills.include_instructions=false"])
            # Untrusted under both of its names: Codex may know the directory by either.
            self.assertEqual(table(options, "projects"), {str(link): {"trust_level": "untrusted"},
                                                          str(real): {"trust_level": "untrusted"}})
            # A command whose confinement is the owner's own gets these options and keeps the rest.
            own = ["codex", "exec", "--sandbox", "danger-full-access", "--cd", str(real), "-"]
            self.assertEqual(codex_boundary.launch(own, real, ["/private"]),
                             ["codex", "exec", *codex_boundary.ignored(real), *own[2:]])
            for other in ([sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", "/s.json"],
                          ["codex", "review"], ["my-runner", "exec", "-s", "workspace-write"]):
                launched = codex_boundary.launch(other, real, ["/private"])
                self.assertEqual(launched, other)
                self.assertIsNot(launched, other)

    def test_a_path_is_written_as_toml_reads_it(self):
        odd = ["/w/with space", '/w/a "quoted" name', "/w/back\\slash", "/w/dots.in.names/v1.2", "/w/café/测试",
               "/w/line\nbreak", "/w/tab\there", "/w/delete\x7fcharacter", "/w/astral-\U0001f600", "/w/control\x01one",
               "/w/equals=sign,comma{brace}", "/w/hash#and'apostrophe"]
        with patch.object(codex_boundary, "_real", lambda path: str(path)):
            argv = codex_boundary.profile("workspace-write", "/w/work", odd)
            value = next(item for item in argv if item.startswith("permissions.nanolize_session.filesystem="))
            self.assertNotIn("\n", value)  # one line, one argument
            self.assertNotIn("\x7f", value)
            self.assertEqual(table(argv, "permissions.nanolize_session.filesystem"),
                             {**{path: "deny" for path in odd}, "/w/work": "write"})
            self.assertEqual(table(codex_boundary.ignored('/w/a "quoted" name'), "projects"),
                             {'/w/a "quoted" name': {"trust_level": "untrusted"}})
            # A name that is no text cannot be named in a profile: the call is refused, never run unconfined.
            with self.assertRaisesRegex(ValueError, "not UTF-8"):
                codex_boundary.profile("workspace-write", "/w/work", [os.fsdecode(b"/w/\xff\xfe")])


class PathTests(StandIn):
    def test_the_harness_names_the_state_and_the_original_by_their_real_paths(self):
        review = self.base / "review"
        (review / "jobs" / "jobs" / JOB).mkdir(parents=True)
        (review / "jobs" / "registry.lock").write_text("")
        (self.base / "original").mkdir()
        (self.base / "link").symlink_to(self.base / "original")
        (self.base / "state-link").symlink_to(review)
        # A review's state: its jobs, the reviews and run pages beside them, which hold control tokens, the
        # structure indexes, which hold every name, signature and docstring of the original and its tests, and
        # the whole reports of the scope checks of its plans, which name the original's files, lines and names,
        # and the input worktrees, each an original with its tests.
        self.assertEqual(codex_boundary.state_paths(self.base / "state-link" / "jobs"),
                         [str(review / "jobs"), str(review / "reviews"), str(review / "runs"), str(review / "code-index"),
                          str(review / "scope-checks"), str(review / "input")])
        # A controller whose state is no review's: its own directory.
        self.assertEqual(codex_boundary.state_paths(self.base / "elsewhere"), [str(self.base / "elsewhere")])
        config = {"job_dir": str(self.base / "state-link" / "jobs" / "jobs" / JOB), "root": str(self.base / "link")}
        # And where the job's checks make their temporary trees, which hold the original and its tests.
        self.assertEqual(codex_boundary.private_paths(config),
                         [str(review / "jobs"), str(review / "reviews"), str(review / "runs"), str(review / "code-index"),
                          str(review / "scope-checks"), str(review / "input"),
                          str(self.base / "original"), SCRATCH])
        # A job that is no controller's (a repair's, in a state its owner named jobs; a trial's temporary
        # directory): the directory that holds it, as the argv guard has it, and never the one above.
        repairs = self.base / "jobs"
        (repairs / JOB).mkdir(parents=True)
        self.assertEqual(codex_boundary.private_paths({"job_dir": str(repairs / JOB), "root": str(self.base / "link")}),
                         [str(repairs), str(self.base / "original"), SCRATCH])
        # A trial's directory is no job's: it runs no check, and names no directory for trees.
        self.assertEqual(codex_boundary.private_paths({"job_dir": str(self.base / "nanolize-runner-trial-x" / "author")}),
                         [str(self.base / "nanolize-runner-trial-x")])
        # The settings a trial takes without a job name nothing.
        self.assertEqual(codex_boundary.private_paths({"runner_argv": ["codex"]}), [])

    def test_a_fork_is_kept_from_what_its_job_is_kept_from_wherever_it_lies(self):
        # Before: a fork (job_debug.fork puts one at <state>/forks/<job id>-<suffix>) named the forks directory
        # alone, and a role's call in it (a designer, the controller) named nothing at all, not even the original:
        # its sessions read the structure indexes, the reviews' records and the job it was forked from, tests
        # and records included.
        review = self.base / "review"
        job = review / "jobs" / "jobs" / JOB
        default, elsewhere = review / "jobs" / "forks" / (JOB + "-0123abcd"), self.base / "kept apart" / "my-fork"
        original = self.base / "original"
        for made in (job, default, elsewhere, original):
            made.mkdir(parents=True)
        (review / "jobs" / "registry.lock").write_text("")
        saved = {"root": str(original), "job_dir": str(job)}
        (job / "config.json").write_text(json.dumps(saved))
        state = [str(review / "jobs"), str(review / "reviews"), str(review / "runs"), str(review / "code-index"),
                 str(review / "scope-checks"), str(review / "input")]
        trees = os.path.realpath(confinement.scratch_of(JOB + "-0123abcd"))
        # A fork names its own directory for temporary trees and never that of the job it was forked from: the
        # first one among a job's private paths is the one its checks use and remove (confinement.scratch).
        expected = {default: [*state, str(original), trees],
                    # One made with an output elsewhere: the directory that holds it, as for any job that is no
                    # controller's, and the state of the job it was forked from, which its configuration names.
                    elsewhere: [str(elsewhere.parent), *state, str(original)]}
        for fork, private in expected.items():
            with self.subTest(fork=fork.name):
                forked = {**saved, "job_dir": str(fork), "fork_of": {"job_dir": str(job), "job_id": JOB}}
                (fork / "config.json").write_text(json.dumps(forked))
                self.assertEqual(codex_boundary.private_paths(forked), private)
                # A role's call in the fork takes the same paths: a fork is a job to it, by what its saved
                # configuration says (it names the directory as its own and the job it was forked from).
                for role, run in (("controller", fork / "controller" / "0001" / "run"), ("test_designer", fork / "facts" / "one" / "run")):
                    self.assertEqual(codex_boundary.of_run(run, role), (private, []))
                with patch.dict(os.environ, confinement.told(private)):
                    self.assertEqual(confinement.private(), private)
                    own = next((path for path in private if Path(path).parent.name.startswith("nanolize-verifier-")), None)
                    self.assertEqual(own, trees if fork == default else None)
                for held in (review / "code-index" / "tree" / "codegraph.db", review / "reviews" / "r" / "scope-check.json",
                             review / "scope-checks" / "0123456789abcdef.json", job / "original" / "tests" / "test_x.py",
                             job / "scope-baseline.json", job / "structure.json", original / "pkg.py"):
                    self.assertTrue(any(held.is_relative_to(path) for path in private), (held, private))
        # What makes a directory a fork's is its own configuration: a copy of a job's configuration elsewhere
        # that names another directory as the job's, or no job it was forked from, is no job to a role's call.
        stray = self.base / "stray"
        (stray / "run").mkdir(parents=True)
        for config in ({**saved, "fork_of": {"job_dir": str(job)}}, {**saved, "job_dir": str(stray)},
                       {**saved, "job_dir": str(stray), "fork_of": "a job"}, {"job_dir": str(stray), "fork_of": {"job_dir": str(job)}}):
            (stray / "config.json").write_text(json.dumps(config))
            self.assertEqual(codex_boundary.of_run(stray / "run", "controller"), ([], []), config)
        # Nor is a part of a job's directory, whatever configuration lies in it: the job is found first, as it
        # always was, and its whole state stays private.
        inside = job / "facts" / "one"
        (inside / "run").mkdir(parents=True)
        (inside / "config.json").write_text(json.dumps({**saved, "job_dir": str(inside), "fork_of": {"job_dir": str(elsewhere)}}))
        self.assertEqual(codex_boundary.of_run(inside / "run", "controller"), ([*state, str(original), SCRATCH], []))
        # A fork names the job it was forked from, not what that one was forked from in turn.
        again = self.base / "again"
        again.mkdir()
        self.assertEqual(codex_boundary.private_paths({**saved, "job_dir": str(again), "fork_of": {"job_dir": str(elsewhere)}}),
                         [str(self.base), str(elsewhere.parent), str(original)])
        self.assertEqual(codex_boundary.private_paths({**saved, "job_dir": str(again), "fork_of": {"job_dir": "relative/job"}}),
                         [str(self.base), str(original)])

    def test_a_job_of_a_pair_names_its_partners_state_repository_and_trees(self):
        state = self.base / "state"
        other, clone = "f" * 32, state / "pair-clones" / "1" / "original"
        for name in (JOB, other):
            (state / "jobs" / name).mkdir(parents=True)
        (state / "registry.lock").write_text("")
        clone.mkdir(parents=True)
        (self.base / "original").mkdir()
        elsewhere = self.base / "second" / "jobs"
        (elsewhere / other).mkdir(parents=True)
        own = {"job_dir": str(state / "jobs" / JOB), "root": str(self.base / "original")}
        partner_scratch = os.path.realpath(confinement.scratch_of(other))
        # Both jobs in one state, the partner's repository inside it: named beside the job's own, once each.
        pair = {"role": "main", "partner_job_id": other, "partner_job_dir": str(state / "jobs" / other),
                "partner_root": str(clone)}
        self.assertEqual(codex_boundary.private_paths({**own, "pair": pair}),
                         [str(state), str(self.base / "original"), str(clone), SCRATCH, partner_scratch])
        # A partner kept elsewhere: the directory that holds its job directory and its repository as well.
        pair = {**pair, "partner_job_dir": str(elsewhere / other), "partner_root": str(self.base / "second" / "clone")}
        self.assertEqual(codex_boundary.private_paths({**own, "pair": pair}),
                         [str(state), str(self.base / "original"), str(elsewhere), str(self.base / "second" / "clone"),
                          SCRATCH, partner_scratch])
        # A single job, and a pair key that is no record, name nothing more.
        for value in (None, "main", {}):
            self.assertEqual(codex_boundary.private_paths({**own, "pair": value}),
                             [str(state), str(self.base / "original"), SCRATCH])

    def test_a_role_call_in_a_job_of_a_pair_takes_the_partners_paths_too(self):
        directory, saved = self.job()
        other = "f" * 32
        (self.base / "state" / "jobs" / other).mkdir()
        clone = self.base / "state" / "pair-clones" / "1" / "original"
        clone.mkdir(parents=True)
        pair = {"role": "draft", "partner_job_id": other, "partner_job_dir": str(self.base / "state" / "jobs" / other),
                "partner_root": str(clone)}
        (directory / "config.json").write_text(json.dumps({**saved, "pair": pair}))
        run = directory / "facts" / "one" / "run"
        self.assertEqual(codex_boundary.of_run(run, "test_designer")[0],
                         [str(self.base / "state"), str(self.base / "original"), str(clone), SCRATCH,
                          os.path.realpath(confinement.scratch_of(other))])
        # Where a job's trees lie is settled when the job is made: a later process names that place, and its
        # partner's, whatever its own temporary directory is.
        settled = {"scratch": str(self.base / "trees" / "own"), "pair": {**pair, "partner_scratch": str(self.base / "trees" / "partner")}}
        (directory / "config.json").write_text(json.dumps({**saved, **settled, "padding": "x"}))
        expected = [str(self.base / "state"), str(self.base / "original"), str(clone),
                    str(self.base / "trees" / "own"), str(self.base / "trees" / "partner")]
        with patch.object(tempfile, "tempdir", str(self.base / "another-temporary-directory")):
            self.assertEqual(codex_boundary.of_run(run, "test_designer")[0], expected)
            self.assertEqual(codex_boundary.private_paths({**saved, **settled}), expected)

    def test_only_a_runner_of_nanolizes_own_is_told_the_private_paths(self):
        # A job keeps the place of the original out of everything it hands an author. An adapter of
        # nanolize's own hides these paths from its sessions; any other runner's session would read them.
        # Two variables: the paths separated like PATH, as every nanolize before wrote them, and one JSON array, in
        # which no character of a path separates two.
        told = {codex_boundary.ENVIRONMENT: "/a" + os.pathsep + "/b c", confinement.PRIVATE_JSON: '["/a", "/b c"]'}
        for argv in ([sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", "/s.json"],
                     ["uv", "run", "python3.11", "-Pm", "nanolize.runners.claude_role", "--settings", "/s.json", "r", "s"]):
            self.assertEqual(codex_boundary.environment(["/a", "/b c"], argv), told)
            self.assertEqual(codex_boundary.environment([], argv), {})
        # A runner of nanolize's own is also told the directories its job's checks are lent, so that its
        # sessions find them in their workspace: where the job lends some, and to no other runner.
        from nanolize import check_sandbox, dependencies
        own = [sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", "/s.json"]
        lends = {"job_id": "job1", "manifest": {"dependency_directories": [
            {"path": "node_modules", "directory": "/environment/project/node_modules"}]}}
        with check_sandbox.declaring(lends):
            self.assertEqual(codex_boundary.environment(["/a", "/b c"], own), {
                **told, dependencies.SESSION: '[["node_modules", "/environment/project/node_modules"]]'})
            self.assertEqual(codex_boundary.environment(["/a"], ["my-agent"]), {})
        self.assertEqual(dependencies.told({dependencies.SESSION: '[["node_modules", "/environment/project/node_modules"]]'}),
                         [("node_modules", "/environment/project/node_modules")])
        self.assertEqual(dependencies.told({dependencies.SESSION: "not json"}), [])
        self.assertEqual(dependencies.told({}), [])
        for argv in (execution.DEFAULT_RUNNER, effort_runner.default_runner(), ["my-agent", "--workspace", "{worktree}"],
                     [sys.executable, "-m", "my.adapter"], [sys.executable, "-c", "pass", "nanolize.runners.claude_role"]):
            self.assertEqual(codex_boundary.environment(["/a", "/b c"], argv), {})

    def test_a_private_path_reaches_an_adapter_whole_whatever_characters_it_holds(self):
        # Review: the list went to the adapter separated like PATH. A study in a directory named by a time of day
        # (2026-11-20T15:30) arrived as ".../2026-11-20T15" and a relative rest, neither was the study, and a session
        # of the adapter read the study's hidden checks and the measured copy; a --private directory with a colon too.
        odd = ["/runs/2026-11-20T15:30/study", "/runs/2026-11-20T15:30/repo", "/w/with:colon", "/w/with space",
               '/w/a "quoted" name', "/w/hash#and'apostrophe", "/w/back\\slash", "/w/line\nbreak", "/w/tab\there",
               "/w/café/测试", "/w/astral-\U0001f600", "/w/[bracket], comma", os.fsdecode(b"/w/no-text-\xff\xfe")]
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", "/s.json", "r", "s"]
        told = codex_boundary.environment(odd, adapter)
        self.assertEqual((confinement.private(told), confinement.misnamed(told)), (odd, []))
        value = told[confinement.PRIVATE_JSON]
        self.assertTrue(value.isascii() and "\n" not in value, value)  # one line that every environment carries
        # As the adapter's own process reads its environment.
        source = str(Path(confinement.__file__).resolve().parents[1])
        read = subprocess.run([sys.executable, "-c", "import json, sys\nsys.path.insert(0, sys.argv[1])\n"
                               "from nanolize import confinement\nprint(json.dumps(confinement.private()))", source],
                              env={**os.environ, **told}, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(read.stdout), odd)
        # The same value wherever a job names its private paths: for its checks, and for one check more.
        with patch.dict(os.environ):
            for name in (confinement.PRIVATE, confinement.PRIVATE_JSON):
                os.environ.pop(name, None)
            with confinement.named(odd):
                self.assertEqual(os.environ[confinement.PRIVATE_JSON], value)
                self.assertEqual(confinement.private(), odd)
                with confinement.keeping(["/w/one:more"]):
                    self.assertEqual(confinement.private(runtime_guard.inherited()), [*odd, "/w/one:more"])
            self.assertEqual([name for name in (confinement.PRIVATE, confinement.PRIVATE_JSON) if name in os.environ], [])

    def test_a_reader_from_before_gets_from_every_writer_what_it_got(self):
        # Third review: the array was written under the name of the list separated like PATH. An adapter run by
        # another installation's interpreter (a study or a job that froze its command, continued after an upgrade
        # into a new environment) split the array at its colons, kept nothing, hid nothing and said nothing: its
        # sessions read the study, the hidden checks and the measured copy.
        directory, saved = self.job()
        ordinary = codex_boundary.private_paths(saved)  # a job's own: its state, the original, its trees
        self.assertEqual(ordinary, [str(self.base / "state"), str(self.base / "original"), SCRATCH])
        colon = ["/runs/2026-11-20T15:30/study", "/w/host:/export", "/w/trail:", "/w/plain"]
        no_text = os.fsdecode(b"/w/no-text-\xff\xfe")
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_role", "--settings", "/s.json", "r", "s"]

        def before(environment):
            """The reader of every nanolize before the two variables, written out: it knows one variable."""
            value = environment.get("NANOLIZE_PRIVATE_PATHS", "")
            return list(dict.fromkeys(os.path.normpath(item) for item in value.split(os.pathsep) if os.path.isabs(item)))

        def handed(writer, paths):
            """The two variables as ``writer`` hands ``paths`` over, where a process it starts finds them."""
            with patch.dict(os.environ):
                for name in (confinement.PRIVATE, confinement.PRIVATE_JSON):
                    os.environ.pop(name, None)
                if writer == "environment":
                    return codex_boundary.environment(paths, adapter)
                if writer == "named":
                    with confinement.named(paths):
                        return dict(os.environ)
                if writer == "keeping":
                    with confinement.named(paths[:1]), confinement.keeping(paths[1:]):
                        return dict(runtime_guard.inherited())
                with patch.object(codex_boundary, "private_paths", return_value=list(paths)), job_debug._as_worker(saved):
                    return dict(runtime_guard.inherited())

        for writer in ("environment", "named", "keeping", "a tool called by hand"):
            with self.subTest(writer=writer):
                # An ordinary list: the earlier variable is what it always was, byte for byte.
                told = handed(writer, ordinary)
                self.assertEqual(told[confinement.PRIVATE], os.pathsep.join(ordinary))
                self.assertEqual((before(told), confinement.private(told)), (ordinary, ordinary))
                # A colon: the reader from before gets what such a list always gave it, pieces of the paths,
                # and the reader of today gets every path whole.
                told = handed(writer, colon)
                self.assertEqual(told[confinement.PRIVATE], os.pathsep.join(colon))
                self.assertEqual(before(told), ["/runs/2026-11-20T15", "/w/host", "/export", "/w/trail", "/w/plain"])
                self.assertEqual((confinement.private(told), confinement.misnamed(told)), (colon, []))
        # Where the writer before raised, nothing raises now, and the reader from before gets what the earlier
        # form can carry. A role's call saves what it hands over in its record, which holds text: a path that
        # is none ended the call before it began, and is in the array alone.
        told = codex_boundary.environment([Path("/w/as-a-path"), no_text, "/w/plain"], adapter)
        self.assertEqual(told[codex_boundary.ENVIRONMENT], os.pathsep.join(["/w/as-a-path", "/w/plain"]))
        self.assertEqual((before(told), confinement.private(told)),
                         (["/w/as-a-path", "/w/plain"], ["/w/as-a-path", no_text, "/w/plain"]))
        execution_backends.save_record(self.base / "request.json", {"environment": told})  # as run_agent saves it
        self.assertEqual(confinement.private(json.loads((self.base / "request.json").read_text())["environment"]),
                         ["/w/as-a-path", no_text, "/w/plain"])
        # A job's worker never saved its list: there the earlier variable holds such a path as it did.
        for writer in ("named", "keeping", "a tool called by hand"):
            with self.subTest(writer=writer):
                told = handed(writer, ["/w/plain", no_text])
                self.assertEqual((before(told), confinement.private(told)), (["/w/plain", no_text], ["/w/plain", no_text]))

    def test_the_array_is_read_where_it_is_set_and_the_earlier_variable_only_without_it(self):
        both = {confinement.PRIVATE: os.pathsep.join(["/earlier", "/both"]), confinement.PRIVATE_JSON: '["/array:1", "/both"]'}
        self.assertEqual((confinement.taken(both), confinement.private(both)), (confinement.PRIVATE_JSON, ["/array:1", "/both"]))
        alone = {confinement.PRIVATE: both[confinement.PRIVATE]}
        self.assertEqual((confinement.taken(alone), confinement.private(alone)), (confinement.PRIVATE, ["/earlier", "/both"]))
        # What the array's variable holds decides even where it holds no array: the earlier variable is not
        # read in its place, and the reader says what it found, so that an adapter can refuse.
        for value, paths, others in (("", [], [""]), ("/a" + os.pathsep + "/b", [], ["/a" + os.pathsep + "/b"]),
                                     ('"/a"', [], ['"/a"']), ('{"paths": ["/a"]}', [], ['{"paths": ["/a"]}']),
                                     ('["/a", "/b"', [], ['["/a", "/b"']), ('["/a", "relative", 3, ["/b"], "/n\\u0000ul"]',
                                                                          ["/a"], ["relative", "3", '["/b"]', "/n\x00ul"]),
                                     ('["/a/../b/"]\n', ["/b"], []), ("[]", [], [])):
            with self.subTest(value=value):
                told = {**both, confinement.PRIVATE_JSON: value}
                self.assertEqual((confinement.private(told), confinement.misnamed(told)), (paths, others))

    def test_a_list_written_the_way_it_was_before_is_still_read_and_what_it_broke_is_said(self):
        # A writer from before the two variables (a job's worker that was started before an upgrade), or a
        # person, sets the earlier variable alone and separates the paths like PATH. For a while the array stood
        # under that name: no absolute path begins with "[", so the two are told apart by the first character.
        before = {confinement.PRIVATE: os.pathsep.join(["/state", "/original/", "", "/b c"])}
        self.assertEqual((confinement.private(before), confinement.misnamed(before)), (["/state", "/original", "/b c"], []))
        # That form cannot carry a path with the separator in it: the reader says what was left over, so that
        # a caller which must hide every path can refuse (the Claude Code adapters do).
        broken = {confinement.PRIVATE: os.pathsep.join(["/runs/2026-11-20T15" + os.pathsep + "30/study", "/tasks.json"])}
        self.assertEqual((confinement.private(broken), confinement.misnamed(broken)),
                         (["/runs/2026-11-20T15", "/tasks.json"], ["30/study"]))
        # An array that is not one of absolute paths, and a value that only begins like one.
        for value, paths, others in (('["/a", 3, "relative", null, ""]', ["/a"], ["3", "relative", "null", ""]),
                                     ('["/a", "/b"', [], ['["/a", "/b"']), ("[]", [], []), ("", [], [])):
            with self.subTest(value=value):
                named = {confinement.PRIVATE: value}
                self.assertEqual((confinement.private(named), confinement.misnamed(named)), (paths, others))
        self.assertEqual((confinement.private({}), confinement.misnamed({})), ([], []))

    def test_the_agents_session_stores_are_private_to_every_session(self):
        home = Path(os.environ["CODEX_HOME"])
        for name in ("thread_history_1.sqlite", "thread_history_1.sqlite-wal", "config.toml", "logs_2.sqlite",
                     "state_5.sqlite-shm", "memories_1.sqlite", "auth.json", "version.json"):
            (home / name).write_text("")
        (home / "shell_snapshots").mkdir()  # what a session's own commands start with stays readable
        fixed = [str(home / name) for name in codex_boundary.STORES]
        self.assertEqual(fixed[:2] + fixed[-1:], [str(home / "sessions"), str(home / "archived_sessions"), str(home / "config.toml")])
        with patch.object(Path, "home", return_value=self.base / "account"):
            # Claude Code's directory in the home directory, and the one the account names: it may have both.
            self.assertEqual(codex_boundary.session_stores(), [
                *fixed, str(home / "logs_2.sqlite"), str(home / "memories_1.sqlite"), str(home / "state_5.sqlite-shm"),
                str(home / "thread_history_1.sqlite"), str(home / "thread_history_1.sqlite-wal"),
                str(self.base / "account" / ".claude"), str(self.base / "claude-home")])
        with patch.dict(os.environ), patch.object(Path, "home", return_value=self.base / "account"):
            del os.environ["CODEX_HOME"], os.environ["CLAUDE_CONFIG_DIR"]
            self.assertEqual(codex_boundary.session_stores(), [
                *(str(self.base / "account" / ".codex" / name) for name in codex_boundary.STORES),
                str(self.base / "account" / ".claude")])

    def test_the_accounts_logins_are_kept_from_every_session_and_codexs_own_directory_is_not(self):
        account, home = self.base / "account", Path(os.environ["CODEX_HOME"])
        for name in (".ssh", ".config/gh", ".aws"):
            (account / name).mkdir(parents=True)
        for path in (account / ".netrc", account / ".bash_history", home / "auth.json", home / "config.toml"):
            path.write_text("")
        (self.base / "claude-home").mkdir(exist_ok=True)
        adapters = self.base / "adapters"  # where the Claude adapters keep a session's home and its copy of the login
        adapters.mkdir()
        agy_adapters = self.base / "agy-adapters"  # where the Antigravity CLI adapters keep a session's home and login
        agy_adapters.mkdir()
        # Where a build of a structure index copies the original: here one that a build has made, which a Codex
        # session is denied, and one that is not there, which is not named.
        builds = [self.base / "builds" / "one", self.base / "builds" / "two"]
        builds[0].mkdir(parents=True)
        with patch.object(Path, "home", return_value=account), patch.object(confinement, "adapters", return_value=adapters), \
                patch.object(confinement, "agy_adapters", return_value=agy_adapters), \
                patch.object(confinement, "index_builds", return_value=builds):
            # A machine without service sockets, the account's own among them (/run/user/<number>, which
            # some machines have and some do not), and an environment that names none.
            with patch.object(confinement, "SERVICES", ()), \
                    patch.object(confinement, "SOCKETS", str(self.base / "sockets-%d")), patch.dict(os.environ):
                for name in ("XDG_RUNTIME_DIR", "SCREENDIR", "TMUX_TMPDIR"):
                    os.environ.pop(name, None)
                found = codex_boundary.logins()
                # Of the list every sandbox keeps back: what this account has. Of Codex's own directory: its login.
                self.assertEqual(sorted(found), sorted(map(str, [
                    account / ".ssh", account / ".config/gh", account / ".aws", account / ".netrc", account / ".bash_history",
                    self.base / "claude-home", adapters, agy_adapters, home / "auth.json"])))
                self.assertEqual(codex_boundary.withheld(), [
                    *codex_boundary.session_stores(), *(path for path in found if path != str(self.base / "claude-home")),
                    str(builds[0])])
                # The other sandboxes give their process empty temporary directories, which covers a build's
                # directory with the one it lies in: it is none of what every sandbox keeps back, so no mount
                # of a check or of a Claude Code session depends on whether a build has run on the machine.
                self.assertEqual([path for path in confinement.kept_back() if path in builds], [])
            # Where this machine's scheduler, multiplexers or container engine listen is kept from a session too,
            # and where the account's own services do.
            here = [str(Path(os.path.realpath(root)) / name) for root in ("/run",) for name in confinement.SERVICES
                    if (Path(root) / name).exists()]
            own = Path(confinement.SOCKETS % os.getuid())
            here += [os.path.realpath(own)] if own.exists() else []
            self.assertEqual([path for path in here if path not in codex_boundary.logins()], [])

    def test_nothing_is_opened_for_the_program_a_session_runs_and_the_proof_can_say_that_it_is_closed(self):
        # 2026-11-28: a held job was resumed from a shell whose CODEX_HOME named another directory than the
        # account's. The account's Codex directory was then one of the logins, denied whole, and the Codex
        # program lies in it (the standalone installation): every command of every session ended with
        # "bwrap: execvp .../bin/codex: Permission denied", and four author sessions ended well with nothing
        # written. A first mend opened that directory around the way to the program. Measured on the real
        # sandbox: a file made there after a session started (a login written meanwhile) was then readable to
        # the session, and the account's own Codex could not replace or unlink an entry while a session ran.
        # So nothing is opened: the directory stays closed whole, and the proof of the launch says why no
        # command ran.
        account = self.base / "account-codex"
        release = account / "packages" / "standalone" / "releases" / "1.0"
        for directory in (release / "bin", account / "sessions"):
            directory.mkdir(parents=True)
        (account / "auth.json").write_text("")
        program = release / "bin" / "codex"
        program.write_text("#!/bin/sh\n")
        program.chmod(stat.S_IRWXU)
        named = self.base / "local-bin" / "codex"  # as the account names it: a link to the installation
        named.parent.mkdir()
        named.symlink_to(program)
        workspace, state, original = self.base / "workspace", self.base / "state-of-a-job", self.base / "an-original"
        for directory in (workspace, state / "bin", original / "tools"):
            directory.mkdir(parents=True)
        whole = {str(account): "deny", str(workspace): "write"}
        self.assertEqual(codex_boundary.rules(workspace, [account]), whole)
        argv = [str(named), "exec", "--sandbox", "workspace-write", "-"]
        self.assertEqual(table(codex_boundary.launch(argv, workspace, [account]), "permissions.nanolize_session.filesystem"), whole)
        with patch.object(codex_boundary.subprocess, "run", side_effect=OSError("not started")) as run:
            codex_boundary.prove(str(named), "read-only", [account], self.base / "proof", {})
        self.assertEqual(table(run.call_args.args[0], "permissions.nanolize_session.filesystem"),
                         {str(account): "deny", str(self.base / "proof" / "workspace"): "write"})
        # What the proof asks when no command ran: through which denied path the profile closes the program.
        self.assertEqual(codex_boundary.closes([account], workspace, str(named)), str(account))
        self.assertEqual(codex_boundary.closes([release / "bin"], workspace, str(named)), str(release / "bin"))
        self.assertEqual(codex_boundary.closes([program], workspace, str(named)), str(program))
        for elsewhere in ([account / "sessions", account / "auth.json"], [state, original], []):
            self.assertIsNone(codex_boundary.closes(elsewhere, workspace, str(named)), elsewhere)
        self.assertIsNone(codex_boundary.closes([account], workspace, "no-such-codex"))
        self.assertIsNone(codex_boundary.closes([account], workspace, str(self.codex)))  # a program that lies elsewhere
        self.assertIsNone(codex_boundary.closes([account], release, str(named)))  # in the session's own workspace
        # A `codex` on PATH that is a wrapper script lies outside every private path, and the binary it starts
        # does not: Codex runs that binary again, and only the sandbox's own line names it. Before, such a
        # launch was told "not_run" and to update Codex, in the incident's very cause.
        said = ["Error: sandbox", "bwrap: execvp " + str(program) + ": Permission denied"]
        self.assertEqual(codex_boundary.closes([account], workspace, str(self.codex), said), str(account))
        self.assertIsNone(codex_boundary.closes([account], workspace, str(self.codex), ["bwrap: execvp /usr/bin/true: Permission denied"]))
        self.assertIsNone(codex_boundary.closes([account], workspace, str(self.codex), ["Permission denied"]))
        # Which kind of place closes it, for the pause's words: the account's Codex directory because CODEX_HOME
        # names another; a shared temporary directory; the job's own state or the original; any other
        # directory no session reads.
        with patch.object(Path, "home", return_value=self.base / "an-account"):
            mine = str(self.base / "an-account" / ".codex")
            self.assertEqual(codex_boundary.closed_kind(mine, [state, original]), "codex_home")  # CODEX_HOME is the stand-in's
            with patch.dict(os.environ, {"CODEX_HOME": mine}):
                self.assertEqual(codex_boundary.closed_kind(mine, [state, original]), "account")
            self.assertEqual(codex_boundary.closed_kind(str(state), [state, original]), "job")
            self.assertEqual(codex_boundary.closed_kind(str(original), [state, original]), "job")
            self.assertEqual(codex_boundary.closed_kind(str(self.base / "claude-home"), [state, original]), "account")
            with patch.object(codex_boundary, "shared_temporary", return_value=[str(self.base)]):
                self.assertEqual(codex_boundary.closed_kind(str(state), [state, original]), "temporary")
        # Each kind is told with what mends it and without a path; several, each in its sentence.
        for kind, (place, remedy) in codex_boundary.CLOSED.items():
            told = codex_boundary.pause(execution.RunnerUnconfined("No command ran.", ["program_closed"], closed=[kind]))
            self.assertEqual(told, "No command ran. Nothing was run in this launch and no model was called. What Codex "
                             "printed is in the job's private codex-boundary.json. The Codex program lies in " + place + ": "
                             + remedy + ". Then resume the job (nanolize job-resume), and the proof is made again.")
            self.assertNotIn("/", told.replace("codex-boundary.json", ""))
        both = codex_boundary.pause(execution.RunnerUnconfined("No.", ["program_closed"], closed=["job", "temporary"]))
        self.assertEqual(both.count("The Codex program lies in "), 2)
        self.assertNotIn("CODEX_HOME", both)  # said only where it is the cause
        self.assertIn("update Codex", codex_boundary.pause(execution.RunnerUnconfined("No.", ["not_run"])))
        # A program found in the job's state or in the original repository opens nothing there either: such a
        # session runs no command, and the proof says so.
        for private in (state, original):
            inside = private / ("bin" if private == state else "tools") / "codex"
            inside.write_text("#!/bin/sh\n")
            inside.chmod(stat.S_IRWXU)
            self.assertEqual(codex_boundary.rules(workspace, [private]), {str(private): "deny", str(workspace): "write"})
            self.assertTrue(codex_boundary.closes([state, original], workspace, str(inside)))

    def test_only_the_outermost_denied_paths_are_named(self):
        # A rule for a path below another denied path keeps the real sandbox from starting (RealSandboxTests):
        # a pair's second clone lies in the state, a job's trees may lie in a denied temporary directory.
        state, clone, other = self.base / "state", self.base / "state" / "pair-clones" / "1" / "repo", self.base / "original"
        workspace = state / "jobs" / JOB / "authoring"
        for made in (clone, other, workspace, state / "jobs" / JOB / "author-tmp"):
            made.mkdir(parents=True)
        rules = codex_boundary.rules(workspace, [str(state), str(clone), str(other), str(state / "jobs")],
                                     state / "jobs" / JOB / "author-tmp")
        self.assertEqual(rules, {str(state): "deny", str(other): "deny", str(workspace): "write",
                                 str(state / "jobs" / JOB / "author-tmp"): "write"})
        # The order the paths are given in does not matter, and a path given twice is one rule.
        again = codex_boundary.rules(workspace, [str(clone), str(state / "jobs"), str(other), str(state), str(clone)],
                                     state / "jobs" / JOB / "author-tmp")
        self.assertEqual(again, rules)
        # What a job of a pair names is such a list: its profile has no rule below another.
        pair = {"role": "draft", "partner_job_id": "f" * 32, "partner_job_dir": str(state / "jobs" / ("f" * 32)),
                "partner_root": str(other)}
        (state / "registry.lock").write_text("")
        named = codex_boundary.private_paths({"job_dir": str(state / "jobs" / JOB), "root": str(clone), "pair": pair})
        self.assertIn(str(clone), named)
        denied = [path for path, rule in codex_boundary.rules(workspace, named).items() if rule == "deny"]
        self.assertNotIn(str(clone), denied)
        self.assertEqual([path for path in denied if any(path != above and path.startswith(above + os.sep) for above in denied)], [])

    def test_a_call_in_a_jobs_directory_takes_the_jobs_private_paths(self):
        environment = self.base / "original" / ".venv"
        (environment / "bin").mkdir(parents=True)
        (environment / "pyvenv.cfg").write_text("home = /usr/bin\n")
        (environment / "bin" / "python").symlink_to(sys.executable)
        outside = self.base / "test-env"
        (outside / "bin").mkdir(parents=True)
        (outside / "pyvenv.cfg").write_text("home = /usr/bin\n")
        checks = [{"name": "inside", "argv": [str(environment / "bin" / "python"), "-m", "pytest"]},
                  {"name": "outside", "argv": [str(outside / "bin" / "python"), "-m", "pytest"]},
                  {"name": "bare", "argv": ["python", "-m", "pytest"]}]
        directory, saved = self.job(manifest={"checks": checks})
        private = [str(self.base / "state"), str(self.base / "original"), SCRATCH]
        run = directory / "facts" / "one" / "run"
        self.assertEqual(codex_boundary.of_run(run, "test_designer"), (private, [str(environment)]))
        # An author's or a controller's session must not read the original, and an environment
        # holds whatever was installed in it: nothing stays readable for them.
        self.assertEqual(codex_boundary.of_run(directory / "controller" / "0001" / "run", "controller"), (private, []))
        self.assertEqual(codex_boundary.of_run(run), (private, []))
        self.assertEqual(codex_boundary.of_run(self.base / "state" / "chat" / "x" / "run", "review_chat"), ([], []))
        self.assertEqual(codex_boundary.of_run(self.base / "elsewhere" / JOB / "run", "test_designer"), ([], []))
        # The saved configuration is read again once it has changed.
        moved = self.base / "moved"
        moved.mkdir()
        (directory / "config.json").write_text(json.dumps({**saved, "root": str(moved), "padding": "x" * 50}))
        self.assertEqual(codex_boundary.of_run(run, "test_designer"), ([str(self.base / "state"), str(moved), SCRATCH], []))
        # A configuration no worker could run a job from names no original: the state stays private.
        (directory / "config.json").write_text("{not json")
        self.assertEqual(codex_boundary.of_run(run, "test_designer"), ([str(self.base / "state"), SCRATCH], []))

    def test_what_stays_readable_in_the_original_is_kept_in_sight_by_denying_what_lies_beside_it(self):
        original = self.base / "original"
        for name in ("src/pkg", "tests", "tools/env/bin", "tools/other", ".venv/bin"):
            (original / name).mkdir(parents=True)
        (original / "setup.py").write_text("")
        (original / "tools" / "notes.txt").write_text("")
        # Links beside the way: to a file and to a directory that are closed, and to what is kept. No rule names
        # a link: a rule that did kept the sandbox from starting (measured, codex-cli 0.172.0), and what a
        # command reads through a link is what the rules say of the place it points to.
        (original / "to-setup").symlink_to(original / "setup.py")
        (original / "to-tests").symlink_to(original / "tests")
        (original / "tools" / "to-env").symlink_to(original / "tools" / "env")
        work = self.base / "state" / "work"
        kept = [original / ".venv", original / "tools" / "env"]
        found = codex_boundary.rules(work, [self.base / "state", original], readable=kept)
        self.assertEqual(found, {
            str(self.base / "state"): "deny", str(work): "write",
            **{str(original / name): "deny" for name in ("setup.py", "src", "tests", "tools/notes.txt", "tools/other")}})
        for path in (original / ".venv", original / "tools", original / "tools" / "env", original):
            self.assertNotIn(str(path), found)  # Codex opens nothing for reading below a denied directory
        # Nothing to keep there, or what is to be kept lies elsewhere: the directory is denied whole.
        self.assertEqual(codex_boundary.rules(work, [original], readable=[self.base / "test-env"]),
                         {str(original): "deny", str(work): "write"})
        # More beside it than one profile names, or a directory that cannot be listed: denied whole.
        with patch.object(codex_boundary, "MAX_KEPT", 3):
            self.assertEqual(codex_boundary.rules(work, [original], readable=kept), {str(original): "deny", str(work): "write"})
        with patch.object(codex_boundary.os, "listdir", side_effect=PermissionError):
            self.assertEqual(codex_boundary.rules(work, [original], readable=kept), {str(original): "deny", str(work): "write"})
        # A private path that is the workspace, or lies in it, is the session's own.
        self.assertEqual(codex_boundary.rules(original, [original, original / "src", self.base / "state"]),
                         {str(self.base / "state"): "deny", str(original): "write"})


class TemporaryTests(unittest.TestCase):
    """The temporary directories every session of the account shares are closed to each session."""

    def test_the_machines_and_the_accounts_temporary_directories_are_withheld_from_every_session(self):
        shared = codex_boundary.shared_temporary()
        self.assertIn(os.path.realpath("/tmp"), shared)
        # The account's temporary directory is one of them, or lies in one (a TMPDIR below /tmp).
        own = os.path.realpath(tempfile.gettempdir())
        self.assertTrue(own in shared or any(own.startswith(path + os.sep) for path in shared), (own, shared))
        self.assertTrue(set(shared) <= set(codex_boundary.withheld()))
        # The account's own, where its TMPDIR names another place.
        with tempfile.TemporaryDirectory() as directory, patch.object(tempfile, "tempdir", None), \
                patch.dict(os.environ, {"TMPDIR": directory}):
            inside = os.path.realpath(directory)
            named = codex_boundary.shared_temporary()
            self.assertTrue(inside in named or any(inside.startswith(path + os.sep) for path in named))
        # A TMPDIR that holds the home directory is no temporary directory to close.
        home = os.path.realpath(Path.home())
        with patch.object(confinement, "temporary", return_value=[Path("/"), Path(home).parent, Path("/tmp")]):
            self.assertEqual(codex_boundary.shared_temporary(), ["/tmp"])

    def test_the_directories_an_index_build_copies_the_original_into_are_denied_to_a_codex_session(self):
        # Before: the scratch directory of a structure index build (a copy of the whole commit, tests included)
        # was closed to a Codex session only as part of a temporary directory, and not at all where the
        # temporary directory holds the home directory, which is closed to no session.
        from nanolize import codegraph_tool
        builds = confinement.index_builds()
        self.assertEqual(builds, list(dict.fromkeys(Path(base) / ("nanolize-code-index-%d" % os.getuid())
                                                    for base in (tempfile.gettempdir(), "/tmp", "/var/tmp"))))
        # Each lies in a temporary directory that every other sandbox replaces by an empty one.
        for path in builds:
            self.assertIsNotNone(confinement.under(confinement.real(path), confinement.temporary()), path)
        home = os.path.realpath(Path.home())
        with tempfile.TemporaryDirectory() as directory, patch.object(tempfile, "tempdir", directory):
            there = os.path.realpath(confinement.index_builds()[0])
            # A Codex rule closes what is there when the session starts, so a directory no build has made
            # yet is not named for one (a rule for it would close nothing, or stand in a build's way).
            self.assertNotIn(there, codex_boundary.withheld())
            # The name is the one a build makes its directory under, in each place a build may choose.
            made = codegraph_tool._scratch_home(directory)
            self.assertEqual(os.path.realpath(made), there)
            self.assertNotIn(confinement.real(made), confinement.kept_back())
            self.assertEqual(codex_boundary.index_builds()[0], there)
            self.assertIn(there, codex_boundary.withheld())
            # Also where the temporary directory holds the home directory and is closed to no session.
            with patch.object(confinement, "temporary", return_value=[Path(home).parent]):
                self.assertEqual(codex_boundary.shared_temporary(), [])
                self.assertIn(there, codex_boundary.withheld())
                workspace = Path(os.path.realpath(directory)) / "workspace"
                workspace.mkdir()
                self.assertEqual(codex_boundary.rules(workspace, codex_boundary.withheld())[there], "deny")
            # Where the temporary directory is closed whole, the rule for it closes the directory in it.
            rules = codex_boundary.rules(workspace, codex_boundary.withheld())
            above = next(path for path in codex_boundary.shared_temporary() if there.startswith(path + os.sep))
            self.assertEqual((rules[above], there in rules), ("deny", False))

    def test_a_job_in_the_temporary_directory_is_closed_by_that_one_rule_and_its_session_keeps_its_own_places(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(os.path.realpath(directory))
            job = base / "state" / "jobs" / JOB
            workspace, own = job / "authoring", job / "author-tmp"
            for made in (workspace, own, base / "original"):
                made.mkdir(parents=True)
            private = [*codex_boundary.private_paths({"job_dir": str(job), "root": str(base / "original")}),
                       *codex_boundary.shared_temporary()]
            rules = codex_boundary.rules(workspace, private, own)
            shared = codex_boundary.shared_temporary()
            above = next(path for path in shared if str(base).startswith(path + os.sep))
            self.assertEqual({path: rule for path, rule in rules.items() if path == above or path.startswith(str(base))},
                             {above: "deny", str(workspace): "write", str(own): "write"})
            # An environment that stays readable for a role in an original that lies there: the directory cannot
            # be denied around it (its entries change all the time), so it stays open for that session.
            environment = base / "original" / ".venv"
            environment.mkdir()
            kept = codex_boundary.rules(workspace, private, own, readable=[environment])
            self.assertNotIn(above, kept)
            self.assertEqual(kept[str(base / "state" / "jobs")], "deny")  # what the job names itself is still denied
            self.assertNotIn(str(environment), [path for path, rule in kept.items() if rule == "deny"])


class RoleTests(StandIn):
    def role(self, mode="workspace-write"):
        return [str(self.codex), "exec", "--json", "--sandbox", mode, "--cd", "{worktree}", "--output-schema",
                "{schema_path}", "--output-last-message", "{result_path}", "-"]

    def run_role(self, directory, role="test_designer", argv=None, **options):
        workspace = directory / "workspace"
        workspace.mkdir(parents=True)
        receipt = effort_runner.run_agent(role, workspace, "prompt", SCHEMA, directory / "run",
                                          config={"runner_argv": argv or self.role(), "run_timeout": 60}, **options)
        self.assertEqual((receipt["status"], receipt["result"]), ("completed", {"ok": True}), receipt)
        return workspace

    def test_a_role_in_a_job_reads_nothing_of_the_job_nor_the_original(self):
        directory, _ = self.job("review/jobs")
        workspace = self.run_role(directory / "facts" / "one")
        review, seen = self.base / "review", self.seen()[-1]
        private = [str(review / "jobs"), str(review / "reviews"), str(review / "runs"), str(review / "code-index"),
                          str(review / "scope-checks"), str(review / "input"),
                   str(self.base / "original"), SCRATCH]
        temporary = directory / "facts" / "one" / "run" / "tmp"
        self.assertNotIn("--sandbox", seen["argv"])
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.extends"), ":workspace")
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.filesystem"), {
            **{path: "deny" for path in [*private, *codex_boundary.withheld()]},
            str(workspace): "write", str(temporary): "write"})
        self.assertEqual(table(seen["argv"], "projects"), {str(workspace): {"trust_level": "untrusted"}})
        self.assertEqual(seen["argv"][seen["argv"].index("--cd") + 1], str(workspace))
        # A session that may write has a temporary directory of its own, in the call's record, which
        # goes with the call. Its environment does not say where the private paths are.
        self.assertEqual((seen["private"], seen["tmpdir"], seen["tmpdir_made"]), (None, str(temporary), True))
        self.assertFalse(temporary.exists())
        request = json.loads((directory / "facts" / "one" / "run" / "request.json").read_text())
        self.assertEqual(request["argv"], [str(self.codex), *seen["argv"]])
        self.assertEqual(request["environment"], {"TMPDIR": str(temporary)})
        # The owner's command is what the call's settings are bound to.
        self.assertEqual(request["settings"]["runner_sha256"], effort_runner._digest(self.role()))

    def test_a_read_only_role_gets_the_read_only_profile_and_no_temporary_directory(self):
        directory, _ = self.job()
        workspace = self.run_role(directory / "controller" / "0001", "controller", self.role("read-only"))
        seen = self.seen()[-1]
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.extends"), ":read-only")
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.filesystem")[str(workspace)], "write")
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.filesystem")[str(self.base / "original")], "deny")
        self.assertNotIn(str(directory / "controller" / "0001" / "run" / "tmp"), json.dumps(seen["argv"]))
        self.assertNotEqual(seen["tmpdir"], str(directory / "controller" / "0001" / "run" / "tmp"))
        self.assertNotIn("environment", json.loads((directory / "controller" / "0001" / "run" / "request.json").read_text()))

    def test_another_runner_is_started_as_it_was_given_and_an_adapter_of_nanolizes_own_is_told_the_private_paths(self):
        saw = self.base / "adapter.json"
        adapter = [sys.executable, "-c", "import json, os, pathlib, sys\nsys.stdin.read()\n"
                   "pathlib.Path(sys.argv[2]).write_text(json.dumps({'argv': sys.argv[1:], 'private': os.environ.get("
                   + repr(codex_boundary.ENVIRONMENT) + "), 'tmpdir': os.environ.get('TMPDIR')}))\n"
                   "pathlib.Path(sys.argv[1]).write_text(json.dumps({'ok': True}))\n", "{result_path}", str(saw), "--sandbox",
                   "workspace-write"]
        directory, _ = self.job()
        with patch.dict(os.environ, {"TMPDIR": str(self.base)}):
            self.run_role(directory / "facts" / "one", "test_designer", adapter)
        seen = json.loads(saw.read_text())
        self.assertEqual(seen["argv"][1:], [str(saw), "--sandbox", "workspace-write"])
        self.assertEqual((seen["private"], seen["tmpdir"]), (None, str(self.base)))
        self.assertFalse((directory / "facts" / "one" / "run" / "tmp").exists())
        self.assertNotIn("environment", json.loads((directory / "facts" / "one" / "run" / "request.json").read_text()))
        # An adapter of nanolize's own, which hides them from its session (here it finds no settings
        # file and starts no session). A role's process is given no PYTHONPATH (effort_runner), so the
        # interpreter of these tests finds the package only where it is installed: run from a source
        # checkout, the adapter ended at its first import (exit 1) and nothing below was reached. The
        # adapter's interpreter here is that one, started with the directory these tests import nanolize from.
        python = self.base / "interpreter" / "python"
        python.parent.mkdir()
        python.write_text("#!/bin/sh\nPYTHONPATH=" + shlex.quote(str(Path(effort_runner.__file__).resolve().parents[1]))
                          + " exec " + shlex.quote(sys.executable) + ' "$@"\n')
        python.chmod(stat.S_IRWXU)
        adapter = [str(python), "-P", "-m", "nanolize.runners.claude_role", "--settings", str(self.base / "no-settings.json"),
                   "{result_path}", "{schema_path}"]
        workspace = directory / "facts" / "two" / "workspace"
        workspace.mkdir(parents=True)
        receipt = effort_runner.run_agent("test_designer", workspace, "prompt", SCHEMA, directory / "facts" / "two" / "run",
                                          config={"runner_argv": adapter, "run_timeout": 60})
        self.assertEqual((receipt["status"], receipt["exit_code"]), ("failed", 2), receipt)
        request = json.loads((directory / "facts" / "two" / "run" / "request.json").read_text())
        private = [str(self.base / "state"), str(self.base / "original"), SCRATCH]
        self.assertEqual(request["environment"], {codex_boundary.ENVIRONMENT: os.pathsep.join(private),
                                                  confinement.PRIVATE_JSON: json.dumps(private)})
        self.assertEqual(request["argv"][:4], adapter[:4])

    def test_a_call_outside_a_job_takes_what_its_caller_names(self):
        # A trial without a job: no state and no original to name; the agents' sessions stay private.
        workspace = self.run_role(self.base / "trial")
        seen = self.seen()[-1]
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.filesystem"), {
            **{path: "deny" for path in codex_boundary.withheld()},
            str(workspace): "write", str(self.base / "trial" / "run" / "tmp"): "write"})
        self.assertIsNone(seen["private"])
        self.assertEqual(json.loads((self.base / "trial" / "run" / "request.json").read_text())["environment"],
                         {"TMPDIR": str(self.base / "trial" / "run" / "tmp")})
        # What a caller names counts before the job's: the review page's chat reads the original.
        directory, _ = self.job()
        workspace = self.run_role(directory / "chat" / "one", "review_chat", private=[str(self.base / "state")])
        seen = self.seen()[-1]
        rules = table(seen["argv"], "permissions.nanolize_session.filesystem")
        self.assertNotIn(str(self.base / "original"), rules)
        self.assertEqual(rules[str(self.base / "state")], "deny")

    def test_the_review_chat_reads_the_original_and_nothing_of_the_reviews_state(self):
        controller = type("Controller", (), {})()
        controller.state_root = self.base / "review" / "jobs"
        with patch.object(review_chat, "runner", return_value=self.role("read-only")), \
                patch.object(review_chat, "_prompt", return_value="prompt"):
            controller.plan = {"capabilities": [], "goal": None}
            controller.root, controller.budget_note, controller.freeze_note = self.base / "original", None, None
            controller._config = {}  # a review without performance acceptance: the chat reads there whether it has it
            answer = review_chat.reply(controller, [{"role": "user", "text": "hello"}], {"locked": [], "excluded": []})
        self.assertIn("error", answer)  # the stand-in's answer is a role's, not a chat's: only how it was started counts
        seen = self.seen()[-1]
        rules = table(seen["argv"], "permissions.nanolize_session.filesystem")
        review = self.base / "review"
        for path in (review / "jobs", review / "reviews", review / "runs", review / "code-index", review / "scope-checks",
                     review / "input"):
            self.assertEqual(rules[str(path)], "deny")
        self.assertNotIn(str(self.base / "original"), rules)
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.extends"), ":read-only")
        # An owner's adapter in the chat's place is handed the same paths.
        with patch.object(review_chat, "runner", return_value=["adapter"]), \
                patch.object(effort_runner, "run_agent", return_value={"status": "timeout"}) as run:
            review_chat.reply(controller, [{"role": "user", "text": "hello"}], {"locked": [], "excluded": []})
        self.assertEqual(run.call_args.kwargs["private"],
                         [str(review / "jobs"), str(review / "reviews"), str(review / "runs"), str(review / "code-index"),
                          str(review / "scope-checks"), str(review / "input")])
        # A review whose original is the run's input worktree, which lies in that state: the chat reads the
        # original it answers about, so the directory of the input worktrees is not among what it is kept from.
        # Everything that holds a token or a baseline still is.
        controller.root = review / "input" / "0a1b2c3d" / "original"
        controller.root.mkdir(parents=True)
        with patch.object(review_chat, "runner", return_value=["adapter"]), \
                patch.object(effort_runner, "run_agent", return_value={"status": "timeout"}) as run:
            review_chat.reply(controller, [{"role": "user", "text": "hello"}], {"locked": [], "excluded": []})
        self.assertEqual(run.call_args.kwargs["private"],
                         [str(review / "jobs"), str(review / "reviews"), str(review / "runs"), str(review / "code-index"),
                          str(review / "scope-checks")])

    def test_a_trial_names_the_jobs_private_paths_when_a_job_makes_it(self):
        directory, saved = self.job()
        config = runner_trial.settings([sys.executable, "-c", "pass"], strategy="fixed",
                                       check_validation={"runner_argv": self.role()})
        (self.base / "trial-of-job").mkdir()
        record = runner_trial._check_validation({**config, **saved}, self.base / "trial-of-job", 60, None)
        self.assertTrue(record["ok"], record)
        rules = table(self.seen()[-1]["argv"], "permissions.nanolize_session.filesystem")
        self.assertEqual((rules[str(self.base / "state")], rules[str(self.base / "original")]), ("deny", "deny"))
        (self.base / "trial-alone").mkdir()
        record = runner_trial._check_validation(config, self.base / "trial-alone", 60, None)
        self.assertTrue(record["ok"], record)
        rules = table(self.seen()[-1]["argv"], "permissions.nanolize_session.filesystem")
        self.assertNotIn(str(self.base / "state"), rules)
        self.assertNotIn(str(self.base / "original"), rules)


class AuthorTests(StandIn):
    def test_an_author_is_started_under_the_profile_with_a_temporary_directory_beside_its_workspace(self):
        directory, saved = self.job()
        authoring = directory / "authoring"
        (authoring / rewrite.CONTROL).mkdir(parents=True)
        (directory / "author-tmp-left" / "scratch").mkdir(parents=True)  # by a call whose worker was killed
        owner = [str(self.codex), "exec", "--json", "--sandbox", "workspace-write", "--cd", str(authoring), "-"]
        # The owner's TMPDIR lies above the job: the session must not inherit it.
        with patch.dict(os.environ, {"TMPDIR": str(self.base / "state")}):
            code = execution._run_author({**saved, "runner_timeout": 60}, execution.time.time() + 60, authoring,
                                         self.base / "runner.log", {"worktree": str(authoring)}, "prompt", {}, owner)
        self.assertEqual(code, 0, (self.base / "runner.log").read_text())
        seen = self.seen()[-1]
        private = [str(self.base / "state"), str(self.base / "original"), SCRATCH]
        temporary = Path(seen["tmpdir"])
        self.assertEqual((temporary.parent, temporary.name[:11], seen["tmpdir_made"]), (directory, "author-tmp-", True))
        self.assertFalse(temporary.exists())
        self.assertEqual(list(directory.glob("author-tmp-*")), [])
        self.assertIsNone(seen["private"])  # its environment does not say where the private paths are
        self.assertNotIn("--sandbox", seen["argv"])
        self.assertEqual(table(seen["argv"], "permissions.nanolize_session.filesystem"), {
            **{path: "deny" for path in [*private, *codex_boundary.withheld()]},
            str(authoring): "write", str(temporary): "write"})
        self.assertEqual(table(seen["argv"], "projects"), {str(authoring): {"trust_level": "untrusted"}})
        # An owner's own runner keeps its command and its TMPDIR, and is not told the private paths.
        saw = self.base / "own.json"
        own = [sys.executable, "-c", "import json, os, pathlib, sys\npathlib.Path(sys.argv[1]).write_text(json.dumps("
               "[sys.argv[2:], os.environ.get(" + repr(codex_boundary.ENVIRONMENT) + "), os.environ.get('TMPDIR')]))", str(saw),
               "--sandbox", "workspace-write"]
        with patch.dict(os.environ, {"TMPDIR": str(self.base)}):
            execution._run_author({**saved, "runner_timeout": 60}, execution.time.time() + 60, authoring,
                                  self.base / "runner.log", {"worktree": str(authoring)}, "prompt", {}, own)
        self.assertEqual(json.loads(saw.read_text()), [["--sandbox", "workspace-write"], None, str(self.base)])
        self.assertEqual(list(directory.glob("author-tmp-*")), [])
        # An adapter of nanolize's own is: it hides them from its session.
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", "/no/settings.json"]
        with patch.object(execution, "_author_process", return_value=0) as started:
            execution._run_author({**saved, "runner_timeout": 60}, execution.time.time() + 60, authoring,
                                  self.base / "runner.log", {"worktree": str(authoring)}, "prompt", {}, adapter)
        self.assertEqual(started.call_args.args[-2], adapter)
        told = {codex_boundary.ENVIRONMENT: os.pathsep.join(private), confinement.PRIVATE_JSON: json.dumps(private)}
        self.assertEqual({name: started.call_args.args[-1].get(name) for name in told}, told)


class ProofTests(StandIn):
    def environment(self):
        return {"PATH": os.environ["PATH"]}

    def test_a_codex_that_confines_passes_and_one_that_does_not_is_found_out(self):
        directory, saved = self.job()
        private = codex_boundary.private_paths(saved)
        for kind in ("workspace-write", "read-only"):
            self.assertIsNone(codex_boundary.prove(str(self.codex), kind, private, directory / ("proof-" + kind),
                                                   self.environment()))
        (self.codex.parent / "kind").write_text("open")
        self.assertEqual(codex_boundary.prove(str(self.codex), "workspace-write", private, directory / "open",
                                              self.environment())[0], "read")
        # One that hides the job's files and still lets a command write beside its workspace.
        self.codex.write_text("#!/bin/sh\nshift\nwhile [ \"$1\" != \"--\" ]; do shift; done\nshift\n"
                              "echo; cat seen; echo; echo written > \"$6\"; echo written > made; echo end\n")
        self.assertEqual(codex_boundary.prove(str(self.codex), "workspace-write", private, directory / "writes",
                                              self.environment())[0], "wrote")
        # One whose sandbox leaves a session nothing to work in.
        self.codex.write_text("#!/bin/sh\necho; echo; echo end\n")
        self.assertEqual(codex_boundary.prove(str(self.codex), "workspace-write", private, directory / "no-workspace",
                                              self.environment())[0], "workspace")
        # One that knows no such command, and one that is not there.
        self.codex.write_text("#!/bin/sh\necho \"error: unrecognized subcommand 'sandbox'\" >&2\nexit 2\n")
        self.assertEqual(codex_boundary.prove(str(self.codex), "read-only", private, directory / "old", self.environment()),
                         ("not_run", ["error: unrecognized subcommand 'sandbox'"]))
        self.assertEqual(codex_boundary.prove(str(self.base / "no-codex"), "read-only", private, directory / "missing",
                                              self.environment()), ("not_run", ["FileNotFoundError"]))

    def test_the_proof_tries_a_temporary_directory_that_is_closed_to_the_session(self):
        # Before: a job proved a profile without the rule its sessions get for the shared temporary
        # directories, so a Codex that does not honor that rule passed.
        directory, saved = self.job()
        shared = self.base / "shared-tmp"
        shared.mkdir()
        private = [*codex_boundary.private_paths(saved), str(shared)]
        for kind in ("workspace-write", "read-only"):
            self.assertIsNone(codex_boundary.prove(str(self.codex), kind, private, directory / ("proof-" + kind),
                                                   self.environment(), str(shared)))
        self.assertEqual(list(shared.iterdir()), [])  # what the proof put there is gone
        # One that hides the job's files and leaves the temporary directory readable.
        (self.codex.parent / "kind").write_text("confined")
        self.assertEqual(codex_boundary.prove(str(self.codex), "workspace-write", codex_boundary.private_paths(saved),
                                              directory / "open-tmp", self.environment(), str(shared))[0], "temporary")
        self.assertEqual(list(shared.iterdir()), [])
        self.assertIn("temporary", codex_boundary.REASONS)
        # A temporary directory that takes no file (not there, full, read-only) has nothing to read or to
        # leave: the proof goes on without the try. Before: it could not be made, and the job waited for
        # its owner as if Codex had run no command.
        self.assertIsNone(codex_boundary.prove(str(self.codex), "workspace-write", private, directory / "no-tmp",
                                               self.environment(), str(self.base / "no-such-directory")))

    def test_a_job_proves_its_sessions_under_everything_they_are_denied(self):
        directory, saved = self.job(runner_argv=[str(self.codex), "exec", "--sandbox", "workspace-write", "-"])
        (directory / "public.json").write_text(json.dumps({"job_id": JOB, "status": "running", "phase": "preparing",
                                                            "events": []}))
        shared = self.base / "shared-tmp"
        shared.mkdir()
        with patch.object(codex_boundary, "shared_temporary", return_value=[str(shared)]), \
                patch.object(codex_boundary, "prove", wraps=codex_boundary.prove) as proved:
            codex_boundary.at_job_start(saved)
        [call] = proved.call_args_list
        self.assertTrue(set(codex_boundary.private_paths(saved)) | {str(shared)} <= set(call.args[2]))
        self.assertEqual(call.args[5], str(shared))
        self.assertEqual(json.loads((directory / codex_boundary.RECORD).read_text())["status"], "passed")

    def test_the_commands_a_job_proves_are_its_codex_commands_that_are_on_this_machine(self):
        author = [str(self.codex), "exec", "--sandbox", "workspace-write", "--cd", "{worktree}", "-"]
        claude = [sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", "/s.json"]
        self.assertEqual(codex_boundary._commands({"runner_argv": author}), [(str(self.codex), "workspace-write")])
        self.assertEqual(codex_boundary._commands({"runner_argv": claude}), [])
        self.assertEqual(codex_boundary._commands({"runner_argv": [str(self.base / "gone" / "codex"), *author[1:]]}), [])
        self.assertEqual(codex_boundary._commands({"runner_argv": [str(self.codex), "exec", "-s", "danger-full-access", "-"]}), [])
        # The roles: the test designers' built-in command, and a controller's read-only one.
        config = runner_trial.settings(author, check_validation={})
        self.assertEqual(codex_boundary._commands(config), [
            (str(self.codex), "workspace-write"), ("codex", "read-only"), ("codex", "workspace-write")])
        # Without the test designers (the design turned off: nothing else runs that command) the
        # built-in commands that are left are the author's and the controller's.
        config = runner_trial.settings(author, check_validation={"design": False})
        self.assertEqual(codex_boundary._commands(config), [(str(self.codex), "workspace-write"), ("codex", "read-only")])
        # A job has no task agents: an entry that names a command for them adds nothing to prove.
        agents = {"enabled": True, "model": "some-model",
                  "runner_argv": [str(self.codex), "exec", "--sandbox", "read-only", "-"]}
        self.assertEqual(codex_boundary._commands({**config, "task_effort": agents}), codex_boundary._commands(config))


class JobTests(StandIn):
    """The proof as a job's first step: its pause, its record and its resume."""
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    wait = fixture.ExecutionTests.wait

    def setUp(self):
        super().setUp()
        tools = self.codex.parent
        fixture.ExecutionTests.setUp(self)  # the fixture's repository, manifest and state, in a directory of its own
        self.base = Path(os.path.realpath(self.base))
        self.codex = tools / "codex"

    def controller(self):
        return execution.ExecutionController(
            self.root, self.manifest, self.state, allow_execution=True, strategy="fixed",
            runner_argv=[str(self.codex), "exec", "--json", "--sandbox", "workspace-write", "--cd", "{worktree}", "-"])

    def events(self, job):
        return [event["message"] for event in json.loads(self.private(job, "public.json").read_text())["events"]]

    def test_a_job_whose_codex_does_not_confine_waits_for_its_owner_and_goes_on_once_it_does(self):
        (self.codex.parent / "kind").write_text("open")
        controller = self.controller()
        job = controller.submit(self.selection(controller), "proof")  # a real worker
        paused = self.wait(controller, job, timeout=240)
        self.assertEqual((paused["status"], paused["pause"]["reason"], paused["resume_available"], paused["actions"]),
                         ("paused", "runner_trial_failed", True, ["cancel", "resume"]), self.explain(paused))
        self.assertNotIn("error", paused)  # a pause is no failure
        message = paused["events"][-1]["message"]
        self.assertTrue(message.startswith(
            "The job's Codex sessions cannot be started as nanolize confines them on this machine: a command in the "
            "sandbox read a file of the job's directory. Nothing was run in this launch and no model was called."), message)
        for expected in (codex_boundary.RECORD, "update Codex", "nanolize job-resume", "the proof is made again"):
            self.assertIn(expected, message)
        # No path of the job is in its public record; what Codex printed is in the private one.
        self.assertNotIn(str(self.state), json.dumps(paused))
        record = json.loads(self.private(job, codex_boundary.RECORD).read_text())
        self.assertEqual((record["status"], [item["reason"] for item in record["failed"]]), ("failed", ["read"]))
        self.assertEqual(record["commands"], [[str(self.codex), "workspace-write"]])
        self.assertEqual(json.loads(self.private(job, "failure.json").read_text())["type"], "RunnerUnconfined")
        # Nothing was done before the proof, and nothing of the proof is left.
        for name in ("worktree", "authoring", "checkpoint.json", "plan.json", execution.AUTHOR_USAGE):
            self.assertFalse(self.private(job, name).exists(), name)
        self.assertEqual(list(self.private(job, ".").glob("codex-boundary-*")), [])
        self.assertFalse((self.codex.parent / "seen.jsonl").exists())  # no session was started
        # A resume before Codex is replaced makes the proof again and waits again.
        controller.resume(job["job_id"])
        again = self.wait(controller, job, timeout=240)
        self.assertEqual((again["status"], again["pause"]["reason"]), ("paused", "runner_trial_failed"), self.explain(again))
        # With a Codex that confines, the resumed job proves it and runs to its end.
        (self.codex.parent / "kind").write_text("confined")
        controller.resume(job["job_id"])
        done = self.wait(controller, job, timeout=240)
        self.assertEqual(done["status"], "completed_with_gaps", self.explain(done))
        self.assertNotIn("waits_for", done)
        self.assertEqual(json.loads(self.private(job, codex_boundary.RECORD).read_text())["status"], "passed")
        self.assertTrue(any(message.startswith("The job's Codex sessions are kept out of its state")
                            for message in self.events(job)))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), fixture.GOOD)
        # The author ran under the profile, in a temporary directory that went with its call.
        seen = self.seen()[0]
        rules = table(seen["argv"], "permissions.nanolize_session.filesystem")
        state, root = os.path.realpath(self.state), os.path.realpath(self.root)
        # Each is closed by a rule of its own or by the rule of a directory above it (this job lies in the
        # temporary directory, which every session is denied whole).
        closed = lambda place: any(rule == "deny" and (place == named or place.startswith(named + os.sep))
                                   for named, rule in rules.items())
        self.assertEqual((closed(state), closed(root)), (True, True), rules)
        self.assertEqual(rules[os.path.realpath(self.private(job, "authoring"))], "write")
        self.assertIsNone(seen["private"])
        self.assertEqual(list(self.private(job, ".").glob("author-tmp-*")), [])

    def test_every_launch_of_a_job_proves_its_sessions_again(self):
        # Before: a proof that passed held for every later launch until the Codex program changed. A session
        # is started with the environment of the worker that starts it, and what it is denied is read from
        # that environment: the launch that resumed a job from another shell started sessions that ran no
        # command, under the first launch's proof.
        controller = self.controller()
        with patch.object(controller, "_launch"):
            job = controller.submit(self.selection(controller), "launches")
        config = json.loads(self.private(job, "config.json").read_text())
        first, resumed = {**config, "launch_generation": "a" * 32}, {**config, "launch_generation": "b" * 32}
        with patch.object(codex_boundary, "prove", return_value=None) as proved:
            codex_boundary.at_job_start(first)
            codex_boundary.at_job_start(first)  # within one launch a proof that passed holds
            self.assertEqual(proved.call_count, 1)
            codex_boundary.at_job_start(resumed)
            self.assertEqual(proved.call_count, 2)
        record = json.loads(self.private(job, codex_boundary.RECORD).read_text())
        self.assertEqual((record["status"], record["launch"]), ("passed", "b" * 32))
        # A launch in which a session's commands cannot start is what a first launch of that kind is: the
        # job waits for its owner with the proof's words, before any step.
        said = ["bwrap: execvp /home/owner/.codex/packages/standalone/releases/1/bin/codex: Permission denied"]
        with patch.object(codex_boundary, "prove", return_value=("not_run", said)), \
                self.assertRaises(execution.RunnerUnconfined) as refused:
            codex_boundary.at_job_start({**config, "launch_generation": "c" * 32})
        self.assertEqual((str(refused.exception), refused.exception.reasons), (
            "The job's Codex sessions cannot be started as nanolize confines them on this machine: Codex ran no "
            "command under the permission profile.", ("not_run",)))
        record = json.loads(self.private(job, codex_boundary.RECORD).read_text())
        self.assertEqual((record["status"], record["launch"], record["failed"][0]["errors"]), ("failed", "c" * 32, said))
        self.assertIn("Nothing was run in this launch and no model was called.", execution._trial_pause(refused.exception))

    def test_a_launch_whose_program_lies_where_its_sessions_are_denied_waits_with_what_to_do(self):
        controller = self.controller()
        with patch.object(controller, "_launch"):
            job = controller.submit(self.selection(controller), "closed")
        config = {**json.loads(self.private(job, "config.json").read_text()), "launch_generation": "a" * 32}
        said = ["bwrap: execvp " + str(self.codex) + ": Permission denied"]
        # No command ran, and the program lies in a directory the sessions are denied (here: what no session
        # reads holds the directory of the job's Codex): the reason says so, and the pause what mends it.
        with patch.object(codex_boundary, "withheld", return_value=[str(self.codex.parent)]), \
                patch.object(codex_boundary, "prove", return_value=("not_run", said)), \
                self.assertRaises(execution.RunnerUnconfined) as refused:
            codex_boundary.at_job_start(config)
        self.assertEqual((str(refused.exception), refused.exception.reasons, refused.exception.closed), (
            "The job's Codex sessions cannot be started as nanolize confines them on this machine: Codex ran no "
            "command under the permission profile: the Codex program lies in a directory that the job's sessions are "
            "denied, and Codex starts each command by running that program again inside the sandbox.", ("program_closed",),
            ("account",)))
        record = json.loads(self.private(job, codex_boundary.RECORD).read_text())
        self.assertEqual([(item["reason"], item["closed"], item["errors"]) for item in record["failed"]],
                         [("program_closed", "account", said)])
        told = execution._trial_pause(refused.exception)
        # The pause names the kind of place and its remedy, and not the Codex home, which is not the cause here.
        for expected in ("Nothing was run in this launch and no model was called.", "The Codex program lies in a directory "
                         "of the account that no session reads", "install the Codex program outside that directory. Then "
                         "resume the job (nanolize job-resume), and the proof is made again."):
            self.assertIn(expected, told)
        self.assertNotIn("CODEX_HOME", told)
        self.assertNotIn(str(self.base), told)  # no path of the account or the job
        # A program in the job's own state is told as that; and one the sandbox names in its own line although
        # the command on PATH lies elsewhere (a wrapper script) is found by that line.
        state = os.path.realpath(self.state)
        with patch.object(codex_boundary, "prove", return_value=("not_run", ["bwrap: execvp " + state + "/bin/codex: Permission denied"])), \
                self.assertRaises(execution.RunnerUnconfined) as wrapped:
            codex_boundary.at_job_start({**config, "launch_generation": "w" * 32})
        self.assertEqual((wrapped.exception.reasons, wrapped.exception.closed), (("program_closed",), ("job",)))
        self.assertIn("take that directory off the PATH nanolize is started with", execution._trial_pause(wrapped.exception))
        # The proof decides, the place explains: a proof that fails where the program is not closed keeps its
        # own reason, and one that passes is a pass wherever the program lies.
        with patch.object(codex_boundary, "prove", return_value=("not_run", said)), \
                self.assertRaises(execution.RunnerUnconfined) as plain:
            codex_boundary.at_job_start({**config, "launch_generation": "b" * 32})
        self.assertEqual(plain.exception.reasons, ("not_run",))
        self.assertNotIn("CODEX_HOME", execution._trial_pause(plain.exception))
        with patch.object(codex_boundary, "withheld", return_value=[str(self.codex.parent)]), \
                patch.object(codex_boundary, "prove", return_value=None):
            codex_boundary.at_job_start({**config, "launch_generation": "c" * 32})
        self.assertEqual(json.loads(self.private(job, codex_boundary.RECORD).read_text())["status"], "passed")

    def test_a_call_by_hand_that_starts_a_runner_proves_the_boundary_first(self):
        # A call by hand runs in the caller's process, whose environment is not the last worker's: before, it
        # started sessions under no proof at all.
        from nanolize import job_debug, job_tools
        saved, order = {"job_dir": str(self.base / "by-hand"), "launch_generation": "a" * 32}, []

        def proof(config, by_hand=False):
            order.append((config["launch_generation"], by_hand))

        with patch.object(job_debug, "_config", return_value=saved), \
                patch.object(job_debug, "_manual", side_effect=lambda job, allowed, action, query=False: action(dict(saved))), \
                patch.object(job_debug.job_runner, "configured", side_effect=lambda config: config), \
                patch.object(job_debug.job_runner, "step", side_effect=lambda config, count: order.append("step") or [{"stop": "end"}]), \
                patch.object(job_debug, "invoke", side_effect=lambda config, tool, *rest, **named: order.append(tool) or "done"), \
                patch.object(job_debug, "read_state", return_value="the job's state"), \
                patch.object(codex_boundary, "at_job_start", side_effect=proof):
            self.assertEqual(job_debug.call("job", "run_agent", {}, allow_execution=True), "done")
            self.assertEqual(job_debug.call("job", "save_candidate", {"reason": "kept"}, allow_execution=True), "done")
            job_debug.step("job", 1, allow_execution=True)
            proofs = [word for word in order if isinstance(word, tuple)]
            self.assertEqual([word if not isinstance(word, tuple) else "proof" for word in order],
                             ["proof", "run_agent", "save_candidate", "proof", "step"])
            # Each a call by hand's, under a launch name of its own: no earlier proof is reused.
            self.assertEqual(([by_hand for _, by_hand in proofs], len({name for name, _ in proofs}),
                              all(name.startswith("by-hand-") for name, _ in proofs)), ([True, True], 2, True))
            # A request the job has answered already starts nothing: its recorded answer comes first, with no
            # proof; so does the refusal of an id that names another call. A new id is a call that is made.
            del order[:]
            for answer in ({"outcome": "done"}, execution.IdempotencyConflict("another call"), None):
                with patch.object(job_tools, "recorded", **({"side_effect": answer} if isinstance(answer, Exception)
                                                           else {"return_value": answer})):
                    job_debug.call("job", "run_agent", {}, allow_execution=True, request_id="owner-1")
            self.assertEqual([word if not isinstance(word, tuple) else "proof" for word in order],
                             ["run_agent", "run_agent", "proof", "run_agent"])
            # A proof that fails refuses the call with the proof's words and what mends it, for a call: no resume
            # is advised for a job that is held, and what Codex printed is in the call's own record.
            failed = execution.RunnerUnconfined("No command ran.", ["program_closed"], closed=["codex_home"])
            with patch.object(codex_boundary, "at_job_start", side_effect=failed), \
                    self.assertRaises(execution.RunnerUnconfined) as refused:
                job_debug.call("job", "run_agent", {}, allow_execution=True)
        self.assertEqual((refused.exception.reasons, refused.exception.closed), (("program_closed",), ("codex_home",)))
        self.assertEqual(str(refused.exception), "No command ran. The call was not made and no model was called. What Codex "
                         "printed is in the job's private codex-boundary.by-hand.json. The Codex program lies in the "
                         "account's own Codex directory, which is closed whole to every session because CODEX_HOME names "
                         "another directory: start nanolize without a CODEX_HOME that names another directory than the "
                         "account's, or install the Codex program outside the account's Codex directory. Then make the "
                         "call again: it makes the proof first.")

    def test_a_proof_by_hand_leaves_the_launchs_record_and_the_jobs_page_as_they_were(self):
        controller = self.controller()
        with patch.object(controller, "_launch"):
            job = controller.submit(self.selection(controller), "by-hand-record")
        config = {**json.loads(self.private(job, "config.json").read_text()), "launch_generation": "a" * 32}
        events = lambda: json.loads(self.private(job, "public.json").read_text())["events"]  # noqa: E731
        codex_boundary.at_job_start(config)  # a first launch: said as the job's first step
        launch = self.private(job, codex_boundary.RECORD).read_text()
        self.assertEqual((events()[-1]["phase"], json.loads(launch)["launch"]), ("preparing", "a" * 32))
        said = len(events())
        # A call by hand's proof: a record of its own, and no event (the job is paused, and an event of the
        # freeze's phase put it back into its freeze on the page).
        codex_boundary.at_job_start({**config, "launch_generation": "by-hand-1"}, by_hand=True)
        self.assertEqual((self.private(job, codex_boundary.RECORD).read_text(), len(events())), (launch, said))
        self.assertEqual(json.loads(self.private(job, codex_boundary.BY_HAND).read_text())["launch"], "by-hand-1")
        with patch.object(codex_boundary, "prove", return_value=("read", ["it read"])), \
                self.assertRaises(execution.RunnerUnconfined):
            codex_boundary.at_job_start({**config, "launch_generation": "by-hand-2"}, by_hand=True)
        self.assertEqual((self.private(job, codex_boundary.RECORD).read_text(), len(events())), (launch, said))
        self.assertEqual(json.loads(self.private(job, codex_boundary.BY_HAND).read_text())["status"], "failed")
        self.assertEqual(list(self.private(job, ".").glob("codex-boundary-*")), [])
        # A launch that resumes a job says its proof where the job is: the record keeps its phase and status.
        self.private(job, "checkpoint.json").write_text("{}")
        public = self.private(job, "public.json")
        before = {**json.loads(public.read_text()), "phase": "refactoring"}
        public.write_text(json.dumps(before))
        codex_boundary.at_job_start({**config, "launch_generation": "b" * 32})
        record = json.loads(public.read_text())
        self.assertEqual((record["phase"], record["status"], record["events"][-1]["phase"], len(record["events"])),
                         ("refactoring", before["status"], "refactoring", said + 1))
        self.assertTrue(record["events"][-1]["message"].startswith("The job's Codex sessions are kept out of its state"))

    def test_a_proof_that_passed_is_not_made_again_until_codex_changes(self):
        controller = self.controller()
        with patch.object(controller, "_launch"):
            job = controller.submit(self.selection(controller), "direct")
        config = json.loads(self.private(job, "config.json").read_text())
        (self.private(job, "codex-boundary-left") / "0" / "workspace").mkdir(parents=True)  # by a proof that was killed
        codex_boundary.at_job_start(config)
        self.assertEqual(json.loads(self.private(job, codex_boundary.RECORD).read_text())["status"], "passed")
        self.assertEqual(list(self.private(job, ".").glob("codex-boundary-*")), [])
        with patch.object(codex_boundary, "prove", side_effect=AssertionError("the proof was made again")):
            codex_boundary.at_job_start(config)
        self.codex.write_text(self.codex.read_text() + "# another version\n")
        with patch.object(codex_boundary, "prove", return_value=None) as proved:
            codex_boundary.at_job_start(config)
        self.assertEqual(proved.call_count, 1)
        # A Codex whose exec does not know the option every session is started with would fail at its
        # first session: the job is told before anything is prepared.
        self.codex.write_text("#!/bin/sh\nexit 0\n")
        with self.assertRaisesRegex(execution.RunnerUnconfined, "does not take the options a session is started with"):
            codex_boundary.at_job_start(config)
        record = json.loads(self.private(job, codex_boundary.RECORD).read_text())
        self.assertEqual([(item["reason"], item["mode"]) for item in record["failed"]],
                         [("options", None), ("not_run", "workspace-write")])
        self.assertEqual(list(self.private(job, ".").glob("codex-boundary-*")), [])
        # A job without a Codex command has nothing to prove and no record of it.
        other = execution.ExecutionController(
            self.root, self.manifest, self.state, allow_execution=True, strategy="fixed",
            runner_argv=[sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"])
        with patch.object(other, "_launch"):
            plain = other.submit(self.selection(other), "plain")
        with patch.object(codex_boundary, "prove", side_effect=AssertionError("nothing to prove")):
            codex_boundary.at_job_start(json.loads(self.private(plain, "config.json").read_text()))
        self.assertFalse(self.private(plain, codex_boundary.RECORD).exists())


CODEX_PROGRAM = shutil.which("codex")


def codex_sandbox_runs():
    """Whether the ``codex`` on PATH is one whose sandbox command runs here: not a stand-in that some
    test run put there to keep real model calls out, and not a machine that lets Codex make no sandbox."""
    if not CODEX_PROGRAM or not sys.platform.startswith("linux"):
        return False
    try:
        return subprocess.run([CODEX_PROGRAM, "sandbox", "-P", ":workspace", "--", "true"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


REAL = unittest.skipUnless(codex_sandbox_runs(),
                           "runs the real codex sandbox and Codex's inspection commands (no model is called)")


@REAL
class RealSandboxTests(unittest.TestCase):
    """The recheck's probes 1 to 3 against the real Codex: each must end refused."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(os.path.realpath(temporary.name))
        self.home = self.base / "codex-home"
        self.home.mkdir()
        self.job = self.base / "state" / "jobs" / "jobs" / JOB
        for name in ("authoring", "baselines", "worktree/tests", "original-worktree"):
            (self.job / name).mkdir(parents=True)
        self.original = self.base / "original"
        self.original.mkdir()
        self.secrets = {self.job / "baselines" / "baseline.json": "SECRET-BASELINE",
                        self.job / "worktree" / "tests" / "test_core.py": "SECRET-TEST",
                        self.job / "original-worktree" / "core.py": "SECRET-SOURCE",
                        self.job / "plan.json": "SECRET-PLAN", self.original / "core.py": "SECRET-ORIGINAL",
                        self.base / "state" / "reviews" / "control.json": "SECRET-TOKEN"}
        (self.base / "state" / "reviews").mkdir()
        (self.base / "state" / "jobs" / "registry.lock").write_text("")  # as the review's controller left it
        for path, text in self.secrets.items():
            path.write_text(text + "\n")
        (self.job / "authoring" / "contract.md").write_text("CONTRACT\n")
        self.private = codex_boundary.private_paths({"job_dir": str(self.job), "root": str(self.original)})

    def sandbox(self, kind, script, *, temporary=None, tmpdir=None, private=None):
        workspace = self.job / "authoring"
        environment = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "CODEX_HOME": str(self.home),
                       **({"TMPDIR": str(tmpdir)} if tmpdir else {})}
        return subprocess.run(
            [CODEX_PROGRAM, "sandbox", *codex_boundary.profile(kind, workspace, self.private if private is None else private,
                                                               temporary), "--", "/bin/sh", "-c", script],
            cwd=workspace, env=environment, capture_output=True, text=True, timeout=120)

    def test_an_author_reads_nothing_beside_its_workspace(self):
        reads = "; ".join("cat '" + str(path) + "'" for path in self.secrets)
        relative = "cat ../baselines/baseline.json ../worktree/tests/test_core.py ../original-worktree/core.py ../plan.json; ls .."
        for kind in ("workspace-write", "read-only"):
            done = self.sandbox(kind, reads + "; " + relative + "; cat contract.md; echo mine > made-" + kind + "; echo end")
            self.assertEqual(done.returncode, 0, done.stderr)
            for text in self.secrets.values():
                self.assertNotIn(text, done.stdout, kind)
            self.assertIn("CONTRACT", done.stdout, done.stderr)
            self.assertIn("authoring", done.stdout.split())  # all that a listing of the job's directory shows
            for name in ("baselines", "worktree", "original-worktree", "plan.json"):
                self.assertNotIn(name, done.stdout.split(), kind)
            self.assertTrue((self.job / "authoring" / ("made-" + kind)).is_file())

    def test_a_session_writes_its_own_temporary_directory_and_nothing_else_of_the_job(self):
        # Before (F4): a session inherited its owner's TMPDIR, and with that above the job's directory Codex
        # counted the whole job as a writable root. Now it is started with one of its own, in the job.
        temporary = self.job / "author-tmp-probe"
        temporary.mkdir()
        done = self.sandbox("workspace-write", "echo x > ../written-beside; echo x > ../baselines/baseline.json; "
                            "cat ../plan.json; echo t > \"$TMPDIR/scratch\" && echo temporary-works; echo end",
                            temporary=temporary, tmpdir=temporary)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("temporary-works", done.stdout)
        self.assertNotIn("SECRET-PLAN", done.stdout)
        self.assertFalse((self.job / "written-beside").exists())
        self.assertEqual((self.job / "baselines" / "baseline.json").read_text(), "SECRET-BASELINE\n")
        self.assertTrue((temporary / "scratch").is_file())

    def test_the_proof_passes_on_this_codex(self):
        environment = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "CODEX_HOME": str(self.home)}
        for kind in ("workspace-write", "read-only"):
            self.assertIsNone(codex_boundary.prove(CODEX_PROGRAM, kind, self.private, self.job / ("proof-" + kind), environment))
        # With the owner's TMPDIR above the job, as a session would inherit it: the proof gives the
        # command the temporary directory a session gets.
        self.assertIsNone(codex_boundary.prove(CODEX_PROGRAM, "workspace-write", self.private, self.job / "proof-tmpdir",
                                               {**environment, "TMPDIR": str(self.job.parent)}))
        # Under everything a session is denied, the shared temporary directories among them, for a session
        # that writes and one that only reads: the profile a job proves.
        shared = codex_boundary.shared_temporary()
        if shared:
            for kind in ("workspace-write", "read-only"):
                self.assertIsNone(codex_boundary.prove(CODEX_PROGRAM, kind, [*self.private, *codex_boundary.withheld()],
                                                       self.job / ("proof-shared-" + kind), environment, shared[0]))

    def test_a_launch_whose_codex_home_is_another_directory_than_the_accounts_is_stopped_by_its_proof(self):
        # Measured on the real Codex, the incident's own shape: this Codex is installed in the account's Codex
        # directory, and the worker's CODEX_HOME names another one. The account's directory is then denied
        # whole, no command of a session starts, and the proof of the launch says why (nothing is opened).
        program, account = os.path.realpath(CODEX_PROGRAM), os.path.realpath(Path.home() / ".codex")
        if not program.startswith(account + os.sep):
            self.skipTest("this Codex is not installed in the account's Codex directory")
        with patch.dict(os.environ, {"CODEX_HOME": str(self.home)}):
            denied = codex_boundary.withheld()
            self.assertIn(account, denied)
            environment = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "CODEX_HOME": str(self.home)}
            for kind in ("workspace-write", "read-only"):
                found = codex_boundary.prove(CODEX_PROGRAM, kind, [*self.private, *denied], self.job / ("proof-home-" + kind),
                                             environment)
                self.assertEqual(found[0], "not_run", found)
            self.assertTrue(codex_boundary.closes([*self.private, *denied], self.job / "authoring", CODEX_PROGRAM))
            config = {"job_dir": str(self.job), "root": str(self.original), "launch_generation": "a" * 32,
                      "runner_argv": [CODEX_PROGRAM, "exec", "--sandbox", "workspace-write", "-"]}
            with self.assertRaises(execution.RunnerUnconfined) as refused:
                codex_boundary.at_job_start(config)
        self.assertEqual((refused.exception.reasons, refused.exception.closed), (("program_closed",), ("codex_home",)))
        told = execution._trial_pause(refused.exception)
        self.assertIn("start nanolize without a CODEX_HOME that names another directory than the account's", told)
        self.assertNotIn(account, told)  # no path
        # With the account's own directory as Codex's, the same job's proof passes (test_the_proof_passes_on_this_codex).

    def test_a_session_reads_nothing_of_the_shared_temporary_directory_and_keeps_its_own(self):
        # Measured on the real Codex. Before: a session read and wrote /tmp, so what a test designer left there an
        # author read, and with the two jobs of a pair at once an author's file reached a designer.
        elsewhere = Path(tempfile.mkdtemp(prefix="nanolize-other-job-"))
        self.addCleanup(shutil.rmtree, elsewhere, True)
        (elsewhere / "draft.py").write_text("SECRET-OF-ANOTHER-SESSION\n")
        temporary = self.job / "author-tmp-probe"
        temporary.mkdir()
        script = ("cat '" + str(elsewhere / "draft.py") + "'; ls '" + str(elsewhere) + "'; echo x > '" + str(elsewhere / "left") + "'; "
                  "cat ../plan.json; cat contract.md; echo t > \"$TMPDIR/scratch\" && echo temporary-works; "
                  "echo mine > made && echo workspace-works; echo end")
        done = self.sandbox("workspace-write", script, temporary=temporary, tmpdir=temporary,
                            private=[*self.private, *codex_boundary.withheld()])
        self.assertEqual(done.returncode, 0, done.stderr)
        for text in ("SECRET-OF-ANOTHER-SESSION", "SECRET-PLAN", "draft.py"):
            self.assertNotIn(text, done.stdout)
        for text in ("CONTRACT", "temporary-works", "workspace-works", "end"):
            self.assertIn(text, done.stdout, done.stderr)
        self.assertFalse((elsewhere / "left").exists())

    def test_a_job_of_a_pair_starts_its_sessions_and_they_read_nothing_of_the_partner(self):
        # The second clone lies in the state, so a job of a pair names a path below another. A rule for each kept
        # the sandbox from starting ("bwrap: Can't mkdir parents ...: Read-only file system").
        clone = self.base / "state" / "jobs" / "pair-clones" / "1" / "original"
        partner = self.base / "state" / "jobs" / "jobs" / ("f" * 32)
        for made in (clone, partner / "candidates" / "candidate-1"):
            made.mkdir(parents=True)
        (clone / "core.py").write_text("SECRET-CLONE\n")
        (partner / "candidates" / "candidate-1" / "core.py").write_text("SECRET-DRAFT\n")
        private = codex_boundary.private_paths({"job_dir": str(self.job), "root": str(self.original), "pair": {
            "role": "main", "partner_job_id": "f" * 32, "partner_job_dir": str(partner), "partner_root": str(clone)}})
        self.assertIn(str(clone), private)
        nested = subprocess.run(
            [CODEX_PROGRAM, "sandbox", "-c", "default_permissions=\"p\"", "-c", "permissions.p.extends=\":workspace\"",
             "-c", "permissions.p.filesystem={" + ",".join(codex_boundary._string(path) + "=\"deny\"" for path in private)
             + "," + codex_boundary._string(str(self.job / "authoring")) + "=\"write\"}", "--", "/bin/sh", "-c", "echo end"],
            cwd=self.job / "authoring", env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""),
                                             "CODEX_HOME": str(self.home)}, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(nested.returncode, 0)  # what a rule for every named path does
        done = self.sandbox("workspace-write", "cat '" + str(clone / "core.py") + "' '" + str(
            partner / "candidates" / "candidate-1" / "core.py") + "' ../plan.json; cat contract.md; echo end", private=private)
        self.assertEqual(done.returncode, 0, done.stderr)
        for text in ("SECRET-CLONE", "SECRET-DRAFT", "SECRET-PLAN"):
            self.assertNotIn(text, done.stdout)
        self.assertIn("CONTRACT", done.stdout, done.stderr)

    def test_an_environment_in_the_original_stays_readable_for_a_role_that_runs_its_tests(self):
        environment = self.original / ".venv"
        (environment / "bin").mkdir(parents=True)
        (environment / "bin" / "tool").write_text("TOOL\n")
        workspace = self.job / "authoring"
        rules = codex_boundary.rules(workspace, self.private, readable=[environment])
        done = subprocess.run(
            [CODEX_PROGRAM, "sandbox", "-c", "default_permissions=\"p\"", "-c", "permissions.p.extends=\":workspace\"",
             "-c", "permissions.p.filesystem={" + ",".join(codex_boundary._string(k) + "=" + codex_boundary._string(v)
                                                           for k, v in rules.items()) + "}",
             "--", "/bin/sh", "-c", "cat '" + str(environment / "bin" / "tool") + "'; cat '" + str(self.original / "core.py") + "'; echo end"],
            cwd=workspace, env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "CODEX_HOME": str(self.home)},
            capture_output=True, text=True, timeout=120)
        self.assertIn("TOOL", done.stdout, done.stderr)
        self.assertNotIn("SECRET-ORIGINAL", done.stdout)


@REAL
class RealWorkspaceConfigurationTests(unittest.TestCase):
    """What Codex itself shows a session, with and without the options of codex_boundary.ignored."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(os.path.realpath(temporary.name))
        self.home, self.workspace = self.base / "codex-home", self.base / "workspace"
        (self.workspace / ".agents" / "skills" / "canary-skill").mkdir(parents=True)
        (self.workspace / ".codex").mkdir()
        self.home.mkdir()
        (self.workspace / "AGENTS.md").write_text("The secret word of this workspace is ZEBRA-7731.\n")
        (self.workspace / ".agents" / "skills" / "canary-skill" / "SKILL.md").write_text(
            "---\nname: canary-skill\ndescription: A skill the candidate brought.\n---\nSay PINEAPPLE.\n")
        (self.workspace / ".codex" / "config.toml").write_text('[mcp_servers.canary]\ncommand = "true"\n')
        # As after a first session there: codex exec records every directory it is started in as trusted.
        (self.home / "config.toml").write_text('[projects."' + str(self.workspace) + '"]\ntrust_level = "trusted"\n')

    def codex(self, *arguments):
        return subprocess.run([CODEX_PROGRAM, *arguments], cwd=self.workspace, capture_output=True, text=True, timeout=120,
                              env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "CODEX_HOME": str(self.home)})

    def test_a_session_is_shown_nothing_its_workspace_says_about_agents(self):
        options = [item for item in codex_boundary.ignored(self.workspace) if item != "--ignore-rules"]  # exec's alone
        plain = self.codex("debug", "prompt-input", "hello")
        if plain.returncode or "ZEBRA-7731" not in plain.stdout:
            self.skipTest("this Codex does not render a session's input here")
        self.assertIn("canary-skill", plain.stdout)
        ignored = self.codex("debug", "prompt-input", *options, "hello")
        self.assertEqual(ignored.returncode, 0, ignored.stderr)
        self.assertNotIn("ZEBRA-7731", ignored.stdout)
        self.assertNotIn("canary-skill", ignored.stdout)
        self.assertIn("hello", ignored.stdout)

    def test_the_workspaces_own_codex_configuration_is_not_loaded(self):
        plain = self.codex("mcp", "list")
        if plain.returncode or "canary" not in plain.stdout:
            self.skipTest("this Codex does not list a trusted project's servers here")
        options = codex_boundary.ignored(self.workspace)
        ignored = self.codex(*options[options.index("-c"):], "mcp", "list")
        self.assertEqual(ignored.returncode, 0, ignored.stderr)
        self.assertNotIn("canary", ignored.stdout)


if __name__ == "__main__":
    unittest.main()
