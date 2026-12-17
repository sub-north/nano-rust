# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scheduler's commands of a job worker find the controller its owner's shell finds.

Field report (detectron2, checks on Slurm): a job paused a second after it was submitted,
``check_executor slurm cannot be used: Scheduler command failed: sinfo: error:
resolve_ctls_from_dns_srv ... fatal: Could not establish a configuration source``. A job worker
keeps an allowlist of its owner's environment; the cluster's client finds its controller through
SLURM_CONF, which was not on it, and the same command worked in the owner's shell, so starting
the review showed nothing. The scheduler here is a script on PATH that behaves as that client did.
"""
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import test_check_executor as fixture
from nanolize import check_executor, cli, execution, execution_server, runtime_guard
from nanolize.check_executor import CheckExecutorUnavailable
from check_scenes import beside_the_tree

CLIENT = """#!/bin/sh
# A scheduler client that finds its controller through SLURM_CONF or SLURM_CONF_SERVER only.
if [ -z "${SLURM_CONF:-}${SLURM_CONF_SERVER:-}" ]; then
  echo "$(basename "$0"): error: resolve_ctls_from_dns_srv: res_nsearch error: Unknown host" >&2
  echo "$(basename "$0"): fatal: Could not establish a configuration source" >&2
  exit 1
fi
echo "$(basename "$0") ${SLURM_CONF:-} ${SLURM_CONF_SERVER:-} ${SLURM_JOB_NAME:-none}" >> "$(dirname "$0")/calls"
echo "batch* up 4:00:00"
"""
OWNER = {"SLURM_CONF": "/cluster/etc/slurm.conf", "SLURM_JOB_NAME": "enclosing", "SLURM_SUBMIT_DIR": "/somewhere",
         "SLURM_JOB_ID": "9", "API_TOKEN": "secret"}


class Cluster(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.bin = self.base / "bin"
        self.bin.mkdir()
        for name in check_executor.SLURM_COMMANDS:
            (self.bin / name).write_text(CLIENT)
            (self.bin / name).chmod(0o700)
        patcher = patch.dict(os.environ, {**OWNER, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"]})
        patcher.start()  # the owner's shell
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.CARRIED, None)

    def worker(self):
        """This process as a job's worker: its environment is what its launcher kept of the owner's."""
        return patch.dict(os.environ, execution._worker_environment(), clear=True)

    def calls(self):
        return (self.bin / "calls").read_text().splitlines()


class ClientEnvironmentTests(Cluster):

    def test_a_workers_scheduler_command_finds_the_controller_its_owners_shell_finds(self):
        self.assertIn("up", check_executor._command(["sinfo"]))  # the owner's shell
        with self.worker():
            # Before: RuntimeError "Scheduler command failed: sinfo: ... Could not establish a configuration source".
            self.assertIn("up", check_executor._command(["sinfo"]))
            self.assertEqual(check_executor._spawn(["scancel", "4711"]), 0)  # a cancel is started another way
        self.assertEqual(self.calls()[1:], ["sinfo /cluster/etc/slurm.conf  none", "scancel /cluster/etc/slurm.conf  none"])

    def test_only_what_finds_the_controller_is_carried_never_an_enclosing_allocations_variables(self):
        with patch.dict(os.environ, {"SLURM_CONF_SERVER": "controller:6817"}):
            kept = execution._worker_environment()
        self.assertEqual(json.loads(kept[check_executor.CARRIED]),
                         {"SLURM_CONF": "/cluster/etc/slurm.conf", "SLURM_CONF_SERVER": "controller:6817"})
        client = check_executor.client_environment(kept)
        self.assertEqual((client["SLURM_CONF"], client["SLURM_CONF_SERVER"]), ("/cluster/etc/slurm.conf", "controller:6817"))
        for name in ("SLURM_JOB_NAME", "SLURM_SUBMIT_DIR", "API_TOKEN", check_executor.CARRIED):
            self.assertNotIn(name, client)
        self.assertEqual(client["SLURM_JOB_ID"], "9")  # as before: what a worker already kept of its own allocation

    def test_a_check_and_an_author_see_what_they_saw_before(self):
        author = execution._worker_environment(scheduler=False)
        self.assertEqual([name for name in author if name.startswith("SLURM") or name == check_executor.CARRIED],
                         ["SLURM_JOB_ID"])
        with self.worker():
            seen = runtime_guard.check_environment({})  # a check that limits nothing inherits the worker's
            self.assertEqual([name for name in seen if name.startswith("SLURM") or name == check_executor.CARRIED],
                             ["SLURM_JOB_ID"])
            self.assertEqual(seen, {key: value for key, value in author.items() if key != "PYTHONPATH"})

    def test_a_worker_keeps_what_it_carries_for_what_it_starts(self):
        with self.worker():
            again = execution._worker_environment()  # a worker's own launch (a by-hand tool, a resume from it)
        self.assertEqual(json.loads(again[check_executor.CARRIED]), {"SLURM_CONF": "/cluster/etc/slurm.conf"})

    def test_what_this_process_has_itself_wins_over_what_was_carried(self):
        carried = {check_executor.CARRIED: json.dumps({"SLURM_CONF": "/login/slurm.conf"})}
        self.assertEqual(check_executor.client_environment({**carried, "SLURM_CONF": "/node/slurm.conf"})["SLURM_CONF"],
                         "/node/slurm.conf")  # inside an allocation, the scheduler's own word for this node
        self.assertEqual(check_executor.client_environment(carried)["SLURM_CONF"], "/login/slurm.conf")
        for broken in ("not json", json.dumps(["SLURM_CONF"]), json.dumps({"SLURM_CONF": 7, "PATH": "/evil"})):
            self.assertEqual(check_executor.client_environment({check_executor.CARRIED: broken, "PATH": "/bin"}),
                             {"PATH": "/bin"})

    def test_the_request_a_node_gets_holds_nothing_of_it(self):
        job, root = self.base / "job", self.base / "tree"
        job.mkdir()
        root.mkdir()
        config = {"job_dir": str(job), "root": str(root), "check_executor": {"kind": "slurm", "keep_alive": 0}}
        (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "confirmed": True, "node": fixture.HERE}))
        sent = []

        class Seen(fixture.Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    sent.append(json.loads((Path(argv[-1]).parent / "request.json").read_text())["environment"])
                return super().__call__(argv)
        os.environ.pop(check_executor.ENVIRONMENT, None)
        with self.worker():
            clock = fixture.Clock()
            check_executor.SlurmExecutor(config, command=Seen(), sleep=clock.sleep, clock=clock).call(
                "run_each", 10, root=str(root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual([name for name in sent[0] if name.startswith("SLURM") or name == check_executor.CARRIED],
                         ["SLURM_JOB_ID"])


class ByHandTests(Cluster):
    """A tool its owner calls by hand runs in the owner's process, and its checks in a job worker's
    environment (job_debug._as_worker): what the checks inherit is set for the call, not the process's own."""

    def sent(self, by_hand):
        """What a node is sent, and what a check started there and one started here see, for one batch."""
        job, root, seen = self.base / "job", self.base / "tree", self.base / "seen.json"
        for directory in (job, root):
            directory.mkdir(exist_ok=True)
        config = {"job_dir": str(job), "root": str(root), "check_executor": {"kind": "slurm", "keep_alive": 0}}
        (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "confirmed": True, "node": fixture.HERE}))
        requests = []

        class Seen(fixture.Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    requests.append(json.loads((Path(argv[-1]).parent / "request.json").read_text())["environment"])
                return super().__call__(argv)
        show = fixture.passing("show", "import json, os, pathlib\n"
                               f"pathlib.Path({str(seen)!r}).write_text(json.dumps(dict(os.environ)))")
        os.environ.pop(check_executor.ENVIRONMENT, None)

        def run():
            clock = fixture.Clock()
            check_executor.SlurmExecutor(config, command=Seen(), sleep=clock.sleep, clock=clock).call(
                "run_each", 10, root=str(root), checks=[show], stop=None)
            return runtime_guard.check_environment({})
        if by_hand:  # the owner's shell is this process's environment (Cluster: SLURM_CONF, API_TOKEN, ...)
            with runtime_guard.inheriting_environment(execution._worker_environment()):
                here = run()
        else:
            with self.worker():
                here = run()
        return requests[0], json.loads(seen.read_text()), here

    def test_a_tool_called_by_hand_sends_a_node_what_a_worker_sends_it(self):
        beside_the_tree(self)
        # Review: the request was made of the process's environment, which by hand is the owner's whole
        # shell. A check on the node then saw the owner's tokens, which a check started here does not, and
        # no fingerprint taken here described what ran there.
        request, on_node, here = self.sent(by_hand=True)
        for name in ("API_TOKEN", "SLURM_CONF", "SLURM_JOB_NAME", "SLURM_SUBMIT_DIR", check_executor.CARRIED):
            self.assertNotIn(name, request)  # before: API_TOKEN, SLURM_CONF and the rest of the shell were in it
            self.assertNotIn(name, on_node)
        self.assertEqual(request, {name: value for name, value in execution._worker_environment().items()
                                   if name != check_executor.CARRIED})
        self.assertEqual({name for name in set(here) ^ set(on_node) if not name.startswith("SLURM")} - {"PYTHONHASHSEED"}, set())

    def test_a_worker_sends_a_node_its_own_environment_as_before(self):
        beside_the_tree(self)
        with self.worker():
            own = {name: value for name, value in os.environ.items() if name != check_executor.CARRIED}
        request, on_node, here = self.sent(by_hand=False)
        self.assertEqual(request, own)
        self.assertNotIn("API_TOKEN", on_node)


class PreflightTests(Cluster):
    """Starting a review asks the scheduler what a job's worker will ask, as that worker will ask it."""

    def preflight(self, settings, environment=None):
        mounts = self.base / "mounts"
        here = [os.path.realpath(Path(check_executor.__file__).parent), os.path.realpath(os.sys.executable),
                os.path.realpath(self.base)]
        mounts.write_text("rootfs / overlay rw 0 0\n" + "".join("server:/x %s nfs4 rw 0 0\n" % path for path in here))
        os.environ.pop(check_executor.ENVIRONMENT, None)
        return check_executor.preflight(settings, [self.base / "state"], environment or execution._worker_environment(),
                                        mounts=mounts)

    def test_an_owner_who_asked_for_a_node_learns_at_the_start_what_a_worker_cannot_reach(self):
        self.preflight({"kind": "slurm"})  # the worker's commands reach the controller: nothing to say
        # A client that needs something a worker does not keep (here: nothing was exported at all).
        with self.assertRaisesRegex(CheckExecutorUnavailable, "(?s)cannot be used: Scheduler command failed: sinfo: .*"
                                    "as a job's worker will run it"):
            self.preflight({"kind": "slurm"}, {"PATH": os.environ["PATH"]})

    def test_nothing_is_asked_for_a_job_that_did_not_ask_for_a_node(self):
        for settings in (None, {"kind": "auto"}, {"kind": "local"}):
            self.preflight(settings, {"PATH": os.environ["PATH"]})
        self.assertEqual(self.calls() if (self.bin / "calls").exists() else [], [])
        with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            check_executor.preflight({"kind": "slurm"}, [self.base / "state"], {"PATH": os.environ["PATH"]})

    def test_a_reason_that_is_not_the_schedulers_answer_does_not_speak_of_the_workers_environment(self):
        # Review: "(asked as a job's worker will run it ...)" was added to every reason, also to one no
        # environment changes: where the jobs' state is kept.
        os.environ.pop(check_executor.ENVIRONMENT, None)
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            check_executor.preflight({"kind": "slurm"}, [self.base / "state"], execution._worker_environment())
        self.assertIn("not on a filesystem a compute node can see", str(raised.exception))
        self.assertNotIn("worker", str(raised.exception))

    def start(self, worker_environment):
        """Start a review of a job that asks for nodes, on shared storage, whose worker would have
        ``worker_environment``; the first thing after the scheduler's answer stands for "it started"."""
        controller = Mock(root=self.base / "tree", _config={
            "check_executor": {"kind": "slurm"}, "active_lock": str(self.base / "tree/.git/nanolize-execution.lock")})
        os.environ.pop(check_executor.ENVIRONMENT, None)
        with patch.object(execution_server, "ExecutionController", return_value=controller), \
                patch.object(execution, "_worker_environment", return_value=worker_environment), \
                patch.object(check_executor, "filesystem", return_value="nfs4"), \
                patch.object(execution_server, "require_file_locks", side_effect=AssertionError("it started")):
            execution_server.start_execution_review(self.base / "tree", "manifest.json", self.base / "state",
                                                    allow_execution=True, api_only=True, auth_token="t" * 32)

    def test_a_review_is_not_started_for_a_scheduler_its_jobs_could_not_use(self):
        # This shell reaches the scheduler (SLURM_CONF); a worker that kept nothing of it would not.
        # Before: the review started, and each job paused a second after it was submitted.
        with self.assertRaisesRegex(CheckExecutorUnavailable, "(?s)Scheduler command failed: sinfo: .*as a job's worker"):
            self.start({"PATH": os.environ["PATH"]})
        self.assertFalse((self.base / "state").exists())

    def test_a_review_starts_when_its_jobs_worker_reaches_the_scheduler(self):
        # Review: the test above passed whatever the worker could reach, on the reason that its state is
        # not on shared storage. Here it is, and what decides is the scheduler's answer to a worker.
        with self.assertRaisesRegex(AssertionError, "it started"):
            self.start(execution._worker_environment())
        self.assertEqual(self.calls(), ["sinfo /cluster/etc/slurm.conf  none"])

    def test_the_scheduler_is_asked_with_the_workers_environment_and_not_with_this_shells(self):
        worker = execution._worker_environment()  # carries what this shell's client needs
        with patch.dict(os.environ):
            for name in check_executor.CLIENT_ENVIRONMENT:
                os.environ.pop(name, None)  # a shell that could not reach the scheduler itself
            with self.assertRaisesRegex(AssertionError, "it started"):
                self.start(worker)


class ReachTests(Cluster):
    """Before a review: whether the server that will start the jobs reaches the scheduler, which a host cannot
    learn from its own shell. Field report: under Codex the session's shell reached it and the plugin's server,
    started with a reduced environment, did not; pair on was refused and the reason was the client's own error."""

    def setUp(self):
        super().setUp()
        os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every check local, which asks nothing

    def test_a_server_that_was_given_the_clients_configuration_reaches_the_scheduler(self):
        found = check_executor.reach(execution._worker_environment())
        self.assertEqual(found["commands"], {name: True for name in check_executor.SLURM_COMMANDS})
        self.assertEqual(found["configuration"], {"SLURM_CONF": True, "SLURM_CONF_SERVER": False})  # present or not: no value
        self.assertEqual((found["reachable"], found["query"]), (True, {"command": "sinfo", "answered": True, "partitions_up": 1}))
        self.assertEqual(self.calls(), ["sinfo /cluster/etc/slurm.conf  none"])  # one question, as a worker asks it
        self.assertNotIn("/cluster/etc", json.dumps(found))

    def test_a_server_without_it_says_so_with_the_clients_answer(self):
        with patch.dict(os.environ):
            del os.environ["SLURM_CONF"]  # as Codex started the server: the shell's variable did not come along
            found = check_executor.reach(execution._worker_environment())
        self.assertEqual(found["configuration"], {"SLURM_CONF": False, "SLURM_CONF_SERVER": False})
        self.assertEqual((found["reachable"], found["query"]["answered"]), (False, False))
        self.assertIn("Could not establish a configuration source", found["query"]["error"])
        self.assertIn("SLURM_CONF", found["reason"])
        self.assertFalse((self.bin / "calls").exists())  # the client never reached a controller

    def test_nothing_is_asked_where_there_is_no_client_or_checks_are_kept_here(self):
        with patch.object(check_executor.shutil, "which", return_value=None):
            found = check_executor.reach(execution._worker_environment())
        self.assertEqual((found["reachable"], found["query"], set(found["commands"].values())), (None, None, {False}))
        self.assertIn("no scheduler client", found["reason"])
        with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            kept = check_executor.reach(execution._worker_environment())
        self.assertEqual((kept["reachable"], kept["query"]), (None, None))
        self.assertIn(check_executor.ENVIRONMENT + "=local", kept["reason"])
        self.assertFalse((self.bin / "calls").exists())
        # A client of which a command is missing cannot run a batch, and no partition up is no node.
        with patch.object(check_executor.shutil, "which", side_effect=lambda name: None if name == "sbatch" else "/bin/" + name):
            self.assertEqual(check_executor.reach()["reachable"], False)
        down = check_executor.reach(command=lambda argv: "batch* down 4:00:00\n")
        self.assertEqual((down["reachable"], down["query"]["partitions_up"]), (False, 0))

    def test_a_client_that_prints_what_is_no_utf_8_is_read_all_the_same(self):
        # A client in another locale writes its messages in that locale's bytes. Read as UTF-8 and nothing else,
        # they raised UnicodeDecodeError out of the doctor, where the doctor had run no command before.
        (self.bin / "sinfo").write_text("#!/bin/sh\nprintf 'batch\\377* up 4:00:00\\n'\n")
        found = check_executor.reach(execution._worker_environment())  # before: UnicodeDecodeError
        self.assertEqual((found["reachable"], found["query"]), (True, {"command": "sinfo", "answered": True, "partitions_up": 1}))
        (self.bin / "sinfo").write_text("#!/bin/sh\nprintf 'sinfo: erreur: fichier introuvable \\351\\n' >&2\nexit 1\n")
        found = check_executor.reach(execution._worker_environment())
        self.assertEqual((found["reachable"], found["query"]["answered"]), (False, False))
        self.assertIn("fichier introuvable \ufffd", found["query"]["error"])

    def test_the_doctor_reports_it_before_a_review_is_started(self):
        from nanolize.doctor import task_doctor
        tree = self.base / "tree"
        tree.mkdir()
        (tree / "core.py").write_text("def answer(): return 42\n")
        result = task_doctor(tree, runner_argv=[os.sys.executable])
        item = next(item for item in result["items"] if item["id"] == "check_scheduler")  # before: no such item
        self.assertEqual((item["status"], item["detail"]["reachable"], result["status"]),
                         ("ready", True, "ready_for_authorized_execution"))
        self.assertEqual(result["executed_commands"], [["sinfo", "--noheader", "--format=%P %a %l"]])
        self.assertEqual(self.calls(), ["sinfo /cluster/etc/slurm.conf  none"])  # the one question, which only reads
        # A server that cannot reach the scheduler its machine has: the item says so, with the reason and what to
        # do about it. The machine is as ready as it was: a job runs there all the same, its checks on this
        # machine and as one job. So the item's status is one that the result's status does not count, and the
        # command ends as it does on a machine without a scheduler. (For one commit the item was "incomplete",
        # which made the result "incomplete" and the command's exit status 1 on every such machine.)
        runner = self.base / "runner.json"
        runner.write_text(json.dumps([os.sys.executable]))
        with patch.dict(os.environ):
            del os.environ["SLURM_CONF"]
            result = task_doctor(tree, runner_argv=[os.sys.executable])
            printed = io.StringIO()
            with redirect_stdout(printed):
                status = cli.main(["doctor", str(tree), "--runner", str(runner), "--json"])
        item = next(item for item in result["items"] if item["id"] == "check_scheduler")
        self.assertEqual((item["status"], item["detail"]["reachable"], result["status"]),
                         ("unavailable", False, "ready_for_authorized_execution"))
        self.assertIn("Could not establish a configuration source", item["detail"]["query"]["error"])
        self.assertIn("SLURM_CONF", item["detail"]["reason"])
        self.assertIn("SLURM_CONF", item["action"])
        self.assertEqual((status, json.loads(printed.getvalue())["status"]), (0, "ready_for_authorized_execution"))
        # What an item of the other kinds says still decides: a missing input blocks, whatever the scheduler.
        with patch.dict(os.environ):
            del os.environ["SLURM_CONF"]
            blocked = task_doctor(tree, requirements={"files": ["missing-weights.bin"]}, runner_argv=[os.sys.executable])
        self.assertEqual(blocked["status"], "blocked")
        # No scheduler at all, or a process that keeps checks here: nothing to reach, nothing asked, nothing missing.
        with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            result = task_doctor(tree, runner_argv=[os.sys.executable])
        item = next(item for item in result["items"] if item["id"] == "check_scheduler")
        self.assertEqual((item["status"], result["status"], result["executed_commands"]),
                         ("ready", "ready_for_authorized_execution", []))


# A client that needs one more variable of its site to run at all, as one whose libraries are found
# through LD_LIBRARY_PATH does: without it the program does not start, whatever names its controller.
NEEDY = CLIENT.replace("#!/bin/sh\n", """#!/bin/sh
if [ -z "${SITE_LIBRARIES:-}" ]; then
  echo "$(basename "$0"): error while loading shared libraries: libslurm.so: cannot open shared object file" >&2
  exit 127
fi
""", 1)


class ClientSettingTests(Cluster):
    """The owner names what else the scheduler's client needs (check_executor client_environment).

    Field report (LongLive): the first Slurm client on PATH needed LD_LIBRARY_PATH, a worker keeps an
    allowlist of its owner's environment, and the two names that find the controller were all the
    scheduler's commands were given beside it: no check could be submitted."""
    SETTING = {"kind": "slurm", "client_environment": ["SITE_LIBRARIES"]}

    def setUp(self):
        super().setUp()
        for name in check_executor.SLURM_COMMANDS:
            (self.bin / name).write_text(NEEDY)
        patcher = patch.dict(os.environ, {"SITE_LIBRARIES": "/cluster/lib"})
        patcher.start()  # the owner's shell has it; no allowlist of a worker does
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)

    def test_a_workers_scheduler_commands_get_what_the_setting_names_and_nothing_else_does(self):
        self.assertIn("up", check_executor._command(["sinfo"]))  # the owner's shell
        with self.worker():  # a worker of a job whose setting does not name it, as every worker was
            with self.assertRaisesRegex(RuntimeError, "error while loading shared libraries"):
                check_executor._command(["sinfo"])
        kept = execution._worker_environment(settings=self.SETTING)
        self.assertEqual(json.loads(kept[check_executor.CARRIED]),
                         {"SLURM_CONF": "/cluster/etc/slurm.conf", "SITE_LIBRARIES": "/cluster/lib"})
        self.assertNotIn("SITE_LIBRARIES", kept)  # carried apart: the worker's own environment is its checks'
        with patch.dict(os.environ, kept, clear=True):
            self.assertIn("up", check_executor._command(["sinfo"]))
            self.assertEqual(check_executor._spawn(["scancel", "4711"]), 0)
            seen = runtime_guard.check_environment({})
            again = execution._worker_environment()  # a worker's own launch names no setting and keeps what it carries
        self.assertEqual([name for name in seen if name in ("SITE_LIBRARIES", check_executor.CARRIED)], [])
        self.assertEqual(json.loads(again[check_executor.CARRIED]), json.loads(kept[check_executor.CARRIED]))
        self.assertNotIn("SITE_LIBRARIES", execution._worker_environment(scheduler=False, settings=self.SETTING))

    def test_the_setting_holds_names_and_never_a_variable_the_client_reads_as_its_own(self):
        both = check_executor.normalize({"client_environment": ["LD_LIBRARY_PATH", "SLURM_CONF"]})
        self.assertEqual(check_executor.client_names(both), ("SLURM_CONF", "SLURM_CONF_SERVER", "LD_LIBRARY_PATH"))
        self.assertEqual(check_executor.client_names(None), check_executor.CLIENT_ENVIRONMENT)
        many = ["NAME_%d" % index for index in range(check_executor.MAX_CLIENT_NAMES + 1)]
        for wrong in ("LD_LIBRARY_PATH", ["LD_LIBRARY_PATH=/cluster/lib"], ["SLURM_JOB_NAME"], ["SBATCH_PARTITION"],
                      ["SQUEUE_FORMAT"], ["NANOLIZE_CHECK_EXECUTOR"], [7], ["A", "A"], [""], many,
                      # Review: a credential's name was taken, and its value written in clear into the launch
                      # script of a worker that a scheduler starts. So were the scheduler's own names in another
                      # case, and names a worker has itself, whose value was then silently not the one named.
                      ["ANTHROPIC_API_KEY"], ["AWS_SECRET_ACCESS_KEY"], ["HF_TOKEN"], ["DB_PASSWORD"], ["SSH_AUTH_SOCK"],
                      ["slurm_conf"], ["Slurm_JWT"], ["PATH"], ["HOME"]):
            with self.assertRaisesRegex(ValueError, "client_environment is a list of at most 16 distinct names"):
                check_executor.normalize({"client_environment": wrong})
        # What a worker carries is read by the same rule: a name no setting may hold is given to no command.
        carried = {check_executor.CARRIED: json.dumps({"SBATCH_PARTITION": "elsewhere", "SITE_LIBRARIES": "/cluster/lib",
                                                       "SITE_API_KEY": "secret"})}
        self.assertEqual(check_executor.client_environment(carried), {"SITE_LIBRARIES": "/cluster/lib"})
        # A name that only holds such a word inside another is a library path's or a module directory's.
        kept = check_executor.normalize({"client_environment": ["LD_LIBRARY_PATH", "MODULEPATH", "KRB5CCNAME", "MONKEYPATCH_DIR"]})
        self.assertEqual(len(kept["client_environment"]), 4)

    def test_a_review_asks_the_scheduler_with_what_its_setting_gives_a_worker(self):
        mounts = self.base / "mounts"
        here = [os.path.realpath(Path(check_executor.__file__).parent), os.path.realpath(os.sys.executable),
                os.path.realpath(self.base)]
        mounts.write_text("rootfs / overlay rw 0 0\n" + "".join("server:/x %s nfs4 rw 0 0\n" % path for path in here))
        with self.assertRaisesRegex(CheckExecutorUnavailable, "(?s)error while loading shared libraries.*as a job's worker"):
            check_executor.preflight(self.SETTING, [self.base / "state"], execution._worker_environment(), mounts=mounts)
        check_executor.preflight(self.SETTING, [self.base / "state"],
                                 execution._worker_environment(settings=self.SETTING), mounts=mounts)
        # The start of a review makes the worker's environment of the review's own setting.
        controller = Mock(root=self.base / "tree", _config={
            "check_executor": self.SETTING, "active_lock": str(self.base / "tree/.git/nanolize-execution.lock")})
        with patch.object(execution_server, "ExecutionController", return_value=controller), \
                patch.object(check_executor, "filesystem", return_value="nfs4"), \
                patch.object(execution_server, "require_file_locks", side_effect=AssertionError("it started")):
            with self.assertRaisesRegex(AssertionError, "it started"):  # before: refused, the client did not start
                execution_server.start_execution_review(self.base / "tree", "manifest.json", self.base / "state",
                                                        allow_execution=True, api_only=True, auth_token="t" * 32)

    def test_a_jobs_worker_is_launched_with_what_its_setting_names(self):
        job = self.base / "job"
        job.mkdir()
        config = {"job_dir": str(job), "job_id": "j", "job_timeout": 60, "check_executor": self.SETTING,
                  "execution_backend": {"kind": "slurm", "shared_root": "/"}}
        controller = execution.ExecutionController.__new__(execution.ExecutionController)
        controller._backend = Mock(**{"probe.return_value": {"available": True, "supported": True},
                                      "submit.return_value": {"job_id": "1"}})
        with patch.object(execution, "_require_unified_config"):
            controller._launch(config)
        given = controller._backend.submit.call_args.kwargs["env"]
        self.assertEqual(json.loads(given[check_executor.CARRIED])["SITE_LIBRARIES"], "/cluster/lib")  # before: not carried

    def test_the_doctor_asks_with_exactly_that_environment_and_names_what_is_missing(self):
        from nanolize.doctor import task_doctor
        tree = self.base / "tree"
        tree.mkdir()
        (tree / "core.py").write_text("def answer(): return 42\n")

        def item(**options):
            result = task_doctor(tree, runner_argv=[os.sys.executable], **options)
            return next(item for item in result["items"] if item["id"] == "check_scheduler")
        plain = item()  # asked as a worker of a job without the setting asks: the client does not start
        self.assertEqual((plain["status"], plain["detail"]["reachable"], plain["detail"]["missing"]), ("unavailable", False, []))
        self.assertIn("client_environment", plain["action"])
        named = item(check_executor={"client_environment": ["SITE_LIBRARIES", "SITE_MODULES"]})
        self.assertEqual((named["status"], named["detail"]["reachable"]), ("ready", True))
        self.assertEqual(named["detail"]["configuration"], {"SLURM_CONF": True, "SLURM_CONF_SERVER": False,
                                                            "SITE_LIBRARIES": True, "SITE_MODULES": False})
        self.assertEqual(named["detail"]["missing"], ["SITE_MODULES"])  # named for the client, and not in the server's environment
        self.assertIn("SITE_MODULES", named["detail"]["reason"])
        self.assertIn("names SITE_MODULES for the scheduler's commands", named["action"])
        self.assertNotIn("/cluster/lib", json.dumps(named))  # present or not: never a value
        with self.assertRaisesRegex(ValueError, "client_environment"):
            item(check_executor={"client_environment": ["SLURM_JOB_ID"]})
        setting = self.base / "executor.json"
        setting.write_text(json.dumps({"client_environment": ["SITE_LIBRARIES"]}))
        runner = self.base / "runner.json"
        runner.write_text(json.dumps([os.sys.executable]))
        printed = io.StringIO()
        with redirect_stdout(printed):
            cli.main(["doctor", str(tree), "--runner", str(runner), "--check-executor", str(setting), "--json"])
        found = next(item for item in json.loads(printed.getvalue())["items"] if item["id"] == "check_scheduler")
        self.assertEqual((found["detail"]["reachable"], found["detail"]["missing"]), (True, []))


class SideOnNodeTests(Cluster):
    """What a block says of its checks' side and of the job's cache directories reaches a compute node
    with the batch: it is in the environment the checks are started from, which a request carries."""

    def test_a_batch_on_a_node_writes_the_cache_of_the_side_its_block_names(self):
        from nanolize import check_sandbox
        os.environ.pop(check_executor.ENVIRONMENT, None)
        os.environ.pop(check_sandbox.SWITCH, None)
        if check_sandbox.program() is None:
            self.skipTest("no usable bubblewrap on this machine")
        job, root, kernels = (self.base / name for name in ("job", "tree", "kernels"))
        for directory in (job, root, kernels):
            directory.mkdir()
        (kernels / "left-by-the-account").write_text("x")
        config = {"job_dir": str(job), "root": str(root), "check_executor": {"kind": "slurm", "keep_alive": 0}}
        (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "confirmed": True, "node": fixture.HERE}))
        sent = []

        class Seen(fixture.Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    sent.append(json.loads((Path(argv[-1]).parent / "request.json").read_text())["environment"])
                return super().__call__(argv)

        def run(wrote):
            # A check that is no check of the manifest (a delivery check, a benchmark file's): it carries no
            # cache directory and no side.
            look = ("import pathlib; cache = pathlib.Path(%r); print(' '.join(sorted(path.name for path in cache.iterdir()))); "
                    "(cache / %r).write_text('x')" % (str(kernels), wrote))
            clock = fixture.Clock()
            (result,) = check_executor.SlurmExecutor(config, command=Seen(), sleep=clock.sleep, clock=clock).call(
                "run_each", 10, root=str(root), checks=[fixture.passing("plain", look)], stop=None)
            self.assertEqual(result["status"], "passed", result)
            return result["stdout"].split()
        with self.worker():
            with check_sandbox.sided("candidate", {"cache_directories": [str(kernels)]}, key="abc123") as side:
                self.assertEqual(run("first.so"), [])  # before: left-by-the-account, and the write failed
                self.assertEqual(run("second.so"), ["first.so"])
                with check_sandbox.sided("original"):
                    self.assertEqual(run("original.so"), [])
        told = json.loads(sent[0][check_sandbox.TOLD])
        self.assertEqual((told["scope"] + "/" + told["side"], told["caches"]), (side, [str(kernels)]))
        self.assertEqual(json.loads(sent[2][check_sandbox.TOLD])["side"], "original")
        # The block was its own scope here (no job): what its checks wrote went with it.
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), ["left-by-the-account"])


class InterpreterTests(Cluster):
    """Before a job is submitted: the interpreter of the checks, resolved through its links, is held to the
    rule the job's state and nanolize's own interpreter are held to (a filesystem a compute node sees).

    Field report (LongLive): a test environment on shared storage was a link to an interpreter on the login
    machine's own disk, and its job failed nine seconds after it started on a node."""

    def setUp(self):
        super().setUp()
        os.environ.pop(check_executor.ENVIRONMENT, None)
        self.shared, own = self.base / "shared", self.base / "own"
        for directory in (self.shared / "venv/bin", self.shared / "base/bin", own / "bin"):
            directory.mkdir(parents=True)
        for program in (own / "bin/python3.11", self.shared / "base/bin/python3.11"):
            program.write_text("")
        self.linked, self.whole = self.shared / "venv/bin/python", self.shared / "base/bin/python"
        self.linked.symlink_to(own / "bin/python3.11")  # an environment made from this machine's own interpreter
        self.whole.symlink_to("python3.11")             # and one whose interpreter is on shared storage too
        self.resolved = os.path.realpath(own / "bin/python3.11")
        self.mounts = self.base / "mounts"
        here = [os.path.realpath(Path(check_executor.__file__).parent), os.path.realpath(os.sys.executable),
                os.path.realpath(self.shared)]
        self.mounts.write_text("rootfs / overlay rw 0 0\n" + "".join("server:/x %s nfs4 rw 0 0\n" % path for path in here))

    def config(self, kind="slurm", **more):
        return {"check_executor": {"kind": kind}, "manifest": {"checks": [
            {"name": "unit", "argv": [str(self.linked), "-m", "pytest", "tests"]},
            {"name": "cli", "argv": [str(self.whole), "-m", "tool"]},
            {"name": "found-on-path", "argv": ["python", "-m", "tool"]},
            {"name": "shell", "argv": ["/bin/sh", "-c", "true"]}]}, **more}

    def notes(self, config):
        return check_executor.interpreter_notes(config, [self.shared / "state"], execution._worker_environment(),
                                                mounts=self.mounts)

    def test_an_interpreter_that_links_to_this_machines_own_disk_is_named_with_what_it_resolves_to(self):
        config = self.config(candidate_checks=[{"name": "deliver", "argv": [str(self.linked), "-c", "pass"]}],
                             check_validation={"test_template": {"argv": [str(self.linked), "-m", "pytest", "{test_file}"]}})
        self.assertEqual(check_executor.unseen_interpreters(config, self.mounts), [
            {"interpreter": str(self.linked), "resolved": self.resolved, "checks": ["unit", "deliver", "test_template"]}])
        notes = self.notes(config)  # before: nothing was said, and the job's checks were sent to a node
        self.assertEqual([(note["code"], note["checks"], note["paths"]) for note in notes], [
            ("check_interpreter_not_on_shared_storage", ["unit", "deliver", "test_template"], [str(self.linked), self.resolved])])
        self.assertIn("The interpreter of 3 checks of this review (unit, deliver, test_template), " + str(self.linked)
                      + ", resolves through its links to " + self.resolved + ", which is on this machine's own disk",
                      notes[0]["detail"])
        self.assertIn("nothing is refused", notes[0]["detail"])
        self.assertEqual(self.calls(), ["sinfo /cluster/etc/slurm.conf  none"])  # asked once, as a worker asks; nothing submitted

    def test_nothing_is_told_of_what_a_node_sees_or_where_the_checks_stay_here(self):
        seen = self.config()
        seen["manifest"]["checks"] = seen["manifest"]["checks"][1:]  # the interpreter on shared storage, PATH, a shell
        self.assertEqual((check_executor.unseen_interpreters(seen, self.mounts), self.notes(seen)), ([], []))
        self.assertFalse((self.bin / "calls").exists())  # nothing to say: the scheduler is not asked
        self.assertEqual(self.notes(self.config("local")), [])
        self.assertEqual(self.notes(self.config("auto")), [])  # kept under the temporary directory: its checks run here
        with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            self.assertEqual(self.notes(self.config()), [])
        self.assertFalse((self.bin / "calls").exists())
        # An owner's slurm that cannot be used is the refusal of the review's start, not a note.
        (self.bin / "sinfo").write_text("#!/bin/sh\necho 'batch* down 4:00:00'\n")
        self.assertEqual(self.notes(self.config()), [])
        # Under auto, where a node can be used, the note is the same.
        (self.bin / "sinfo").write_text(CLIENT)
        with patch.object(check_executor.tempfile, "gettempdir", return_value=str(self.base / "elsewhere")):
            self.assertEqual([note["checks"] for note in self.notes(self.config("auto"))], [["unit"]])


class NodeChoiceTests(unittest.TestCase):
    """The owner names the nodes a job's batches go to, or stay off.

    Field report: a partition held nodes of two CPU models with the same feature labels, so
    ``constraint`` could not keep a job's batches on one kind, and there was no other setting; the
    owner wrapped sbatch to add --exclude."""
    setUp, resolve, executor = fixture.NodeTests.setUp, fixture.NodeTests.resolve, fixture.NodeTests.executor

    def test_the_owner_keeps_batches_off_or_on_named_nodes(self):
        self.resolve()
        self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "exclude": "cpu-[017-032],cpu-040",
                                         "nodelist": "cpu-007", "keep_alive": 0}
        scheduler = fixture.Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        submitted = scheduler.ran("sbatch")[0]
        # Before: ValueError "check_executor has kind auto, local or slurm and options ..." (no such option).
        self.assertIn("--exclude=cpu-[017-032],cpu-040", submitted)
        self.assertIn("--nodelist=cpu-007", submitted)
        self.assertIn("--nodes=1", submitted)

    def test_the_probe_goes_where_the_batches_will_go(self):
        self.config["check_executor"] = {"kind": "slurm", "exclude": "cpu-b[1-9]", "keep_alive": 0}
        scheduler = fixture.Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe", "run_each"])
        self.assertTrue(all("--exclude=cpu-b[1-9]" in argv for argv in scheduler.ran("sbatch")))

    def test_a_list_of_nodes_is_a_list_of_nodes_and_nothing_else(self):
        for value in ("cpu-01", "cpu-[01-04,07],gpu-a1", "node1.cluster.example,node2"):
            self.assertEqual(check_executor.normalize({"exclude": value})["exclude"], value)
        for option in ("exclude", "nodelist"):
            for value in ("", 7, ["cpu-01"], "cpu-01 --wrap=x", "cpu-01;reboot", "-w", "cpu 01", "$(hostname)", "n" * 2000,
                          "nodes/list.txt"):  # sbatch reads a value with a slash as a file of names
                with self.subTest(option=option, value=value), self.assertRaisesRegex(ValueError, "check_executor " + option):
                    check_executor.normalize({option: value})

    def test_nodelist_names_one_node(self):
        # Review: the scheduler puts a job on every node of a node list (sbatch --nodelist: "The job will
        # contain all of these hosts"), and a batch is one node (--nodes=1). A list of several, which the
        # setting took and the documentation showed, is a request the scheduler refuses: the probe fails,
        # a slurm job pauses a second after it was submitted and an auto job moves its checks here.
        for value in ("cpu-007", "node1.cluster.example"):
            self.assertEqual(check_executor.normalize({"nodelist": value})["nodelist"], value)
        for value in ("cpu-[001-016]", "cpu-001,cpu-002", "cpu-[007]"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "check_executor nodelist names one node"):
                check_executor.normalize({"nodelist": value})

    def test_the_setting_is_the_jobs_like_its_neighbours(self):
        owner = {"kind": "slurm", "partition": "cpu", "constraint": "skylake", "exclude": "cpu-b[1-9]"}
        self.assertEqual(check_executor.normalize(owner), owner)  # what a job's configuration keeps and binds


class Narrowed(fixture.Scheduler):
    """A scheduler that cannot start a batch which leaves nodes out beyond the owner's own (``own``):
    it stays in the queue (``how`` "pending"), sbatch refuses it ("refuse"), or it starts and its
    result is lost ("lost"). Every other batch runs at once."""

    def __init__(self, how, own=None, **options):
        super().__init__(**options)
        self.how, self.own, self.stuck = how, own, set()

    def __call__(self, argv):
        if argv[0] == "sbatch":
            left_out = next((option.split("=", 1)[1] for option in argv if option.startswith("--exclude=")), None)
            narrowed = left_out != self.own
            self.pending, self.refuse, self.lose_result = (narrowed and self.how == name for name in ("pending", "refuse", "lost"))
            answer = super().__call__(argv)
            if narrowed and self.how == "pending":
                self.stuck.add(answer.split(";")[0])
            self.pending = self.refuse = self.lose_result = False
            return answer
        if argv[0] == "squeue":
            job = next((part.split("=", 1)[1] for part in argv if part.startswith("--jobs=")), None)
            return "PENDING\n" if job in self.stuck else super().__call__(argv)
        return super().__call__(argv)

    def left_out(self):
        return [next((option for option in argv if option.startswith("--exclude")), None) for argv in self.ran("sbatch")]


class SameKindOfNodeTests(unittest.TestCase):
    """A batch runs nothing on a node of another kind than the job's probe ran on while another
    submission can still reach one of that kind.

    Field report: the probe landed on a node of one CPU model and the baseline's batch on one of
    another; the batch ran for 24 minutes there, and only then was the baseline discarded as
    observed in a changed environment. The scheduler here runs every batch on this machine, so a
    job whose probe is on record as another kind of node meets "another kind" with every batch."""
    resolve, executor, state = fixture.NodeTests.resolve, fixture.NodeTests.executor, fixture.NodeTests.state

    def setUp(self):
        fixture.NodeTests.setUp(self)
        beside_the_tree(self)  # the checks here count their runs in a file beside the tree
    OTHER = {**fixture.HERE, "cpu": "the probe's CPU model"}

    def counting(self):
        """A check that leaves a line each time it runs, and how often it ran."""
        ran = self.base / "ran"
        check = fixture.passing("count", "open(%r, 'a').write('x\\n')" % str(ran))
        return check, lambda: len(ran.read_text().splitlines()) if ran.exists() else 0

    def test_a_node_of_another_kind_runs_nothing_and_the_batch_is_sent_again(self):
        self.resolve(node=self.OTHER)
        check, ran = self.counting()
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07"})
        self.config["check_executor"] = {"kind": "slurm", "exclude": "cpu-x1", "keep_alive": 0}
        value = self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
        submitted = scheduler.ran("sbatch")
        # Before: one submission, whose checks ran on the other kind of node at once.
        self.assertEqual(len(submitted), check_executor.OTHER_NODE_TRIES + 1)
        self.assertIn("--exclude=cpu-x1", submitted[0])
        for later in submitted[1:-1]:  # the node that answered is left out, beside the owner's
            self.assertIn("--exclude=cpu-x1,cpu-b07", later)
        # No node of the probe's kind was reached: the batch goes out as the job's own request and runs
        # where it lands, once, as it did before, and the job's next observation says that the node changed.
        self.assertIn("--exclude=cpu-x1", submitted[-1])
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(self.state()["node"], fixture.HERE)

    def test_the_nodes_of_another_kind_are_left_out_of_the_jobs_later_batches(self):
        # While the job stays on the probe's kind: a later batch's first submission leaves them out at once.
        self.resolve()
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-a01"})
        (self.job / check_executor.STATE).write_text(json.dumps({**self.state(), "avoid": ["cpu-b07", "not a name"]}))
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual([option for option in scheduler.ran("sbatch")[0] if option.startswith("--exclude")],
                         ["--exclude=cpu-b07"])
        self.assertEqual(self.state()["avoid"], ["cpu-b07", "not a name"])  # kept as it was saved

    def test_a_job_that_moved_to_another_kind_of_node_forgets_which_nodes_it_left_out(self):
        # Review: after the batch ran on the other kind, the job expects that kind, and the nodes it had
        # left out are nodes of exactly that kind. They stayed left out, each node of the old kind was
        # then refused and added, and the nodes a batch could go to only became fewer.
        self.resolve(node=self.OTHER)
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07"})
        run = lambda: self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")],
                                                    stop=None)
        run()
        self.assertEqual(self.state()["node"], fixture.HERE)
        self.assertNotIn("avoid", self.state())  # before: ["cpu-b07"], a node of the kind the job is on now
        sent = len(scheduler.ran("sbatch"))
        run()
        later = scheduler.ran("sbatch")[sent:]
        self.assertEqual(len(later), 1)
        self.assertFalse(any(option.startswith("--exclude") for option in later[0]))

    def test_a_resubmission_that_cannot_start_gives_way_to_the_jobs_own_request(self):
        # Review: each resubmission leaves a node out and has a queue limit of its own. One that stayed in
        # the queue, or that sbatch refused, stopped the job ("the batch did not start within 1200 s in the
        # queue", "the batch could not be submitted"), finally so in its first freeze, where the batch that
        # ran on the other kind of node before paused the job with a resume.
        for how in ("pending", "refuse"):
            with self.subTest(how=how):
                self.resolve(node=self.OTHER)
                check, ran = self.counting()
                before, clock = ran(), fixture.Clock()
                scheduler = Narrowed(how, node={"SLURMD_NODENAME": "b1"})
                value = self.executor(scheduler, clock).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
                self.assertEqual(([item["status"] for item in value], ran() - before), (["passed"], 1))
                # The job's own request, the same without the node that answered, and the job's own again.
                self.assertEqual(scheduler.left_out(), [None, "--exclude=b1", None])
                if how == "pending":  # it waited as long as the probe may, not ten times that, and was cancelled
                    self.assertLess(clock.now, 10 * 120)
                    self.assertEqual(len(scheduler.ran("scancel")), 1)

    def test_the_last_submission_leaves_out_only_what_the_owner_left_out(self):
        self.resolve(node=self.OTHER)
        self.config["check_executor"] = {"kind": "slurm", "exclude": "cpu-x1", "keep_alive": 0}
        scheduler = Narrowed("pending", own="cpu-x1", node={"SLURMD_NODENAME": "b1"})
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual(scheduler.left_out(), ["--exclude=cpu-x1", "--exclude=cpu-x1,b1", "--exclude=cpu-x1"])

    def test_a_later_batch_whose_narrowed_request_cannot_start_runs_on_the_jobs_own(self):
        self.resolve(avoid=["b1", "b2"])  # nodes of another kind that earlier batches of the job met
        check, ran = self.counting()
        scheduler = Narrowed("refuse")
        value = self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(scheduler.left_out(), ["--exclude=b1,b2", None])

    def test_the_jobs_own_request_that_cannot_start_stops_the_job_as_it_did(self):
        self.resolve(node=self.OTHER)
        scheduler = fixture.Scheduler(pending=True)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual(len(scheduler.ran("sbatch")), 1)

    def test_a_resubmission_that_started_and_left_no_result_is_not_sent_again(self):
        # What ran on a node and ended without a result says something of that batch: as before, the job stops.
        self.resolve(node=self.OTHER)
        scheduler = Narrowed("lost", node={"SLURMD_NODENAME": "b1"})
        with self.assertRaisesRegex(CheckExecutorUnavailable, "wrote no result"):
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual(scheduler.left_out(), [None, "--exclude=b1"])

    def serving(self, scheduler, **settings):
        """An executor whose allocations stay for the job's next batch (keep_alive), on the real clock."""
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 60, "queue_timeout": 1, **settings}
        self.addCleanup(scheduler.stop)
        patcher = patch.object(check_executor, "POLL_SECONDS", 0.05)
        patcher.start()
        self.addCleanup(patcher.stop)
        return check_executor.SlurmExecutor(self.config, command=scheduler)

    def test_the_allocation_that_landed_on_another_kind_waits_and_takes_the_batch_when_nothing_else_starts(self):
        # The reviewer's case: after the batch landed on another kind of node, the scheduler starts nothing
        # more. Before this job avoided such nodes, the batch ran where it had landed. So it does now: the
        # allocation it got stays (keep_alive) while a node of the probe's kind is asked for, and takes the
        # batch when none came. Before: CheckExecutorUnavailable "the batch did not start within ...".
        for fault in ({"pending": True}, {"refuse": True}):
            with self.subTest(fault=fault):
                self.resolve(node=self.OTHER)
                check, ran = self.counting()
                before = ran()
                scheduler = fixture.Scheduler(after_probe=True, node={"SLURMD_NODENAME": "b1"}, **fault)
                value = self.serving(scheduler).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
                self.assertEqual(([item["status"] for item in value], ran() - before), (["passed"], 1))
                self.assertEqual(len(scheduler.ran("sbatch")), 2)  # its own request, and one attempt without that node
                first = scheduler.ran("sbatch")[0][-1]
                # Asked three times: for the probe's kind, again as the attempt began, then as the job's own request.
                self.assertEqual(scheduler.served(Path(first).parent), ["run_each"] * 3)
                self.assertEqual(self.state()["node"], fixture.HERE)  # the next observation says where it ran
                scheduler.stop()

    def test_the_waiting_allocation_is_ended_once_a_node_of_the_probes_kind_took_the_batch(self):
        self.resolve()  # the job's probe ran on a node like this machine
        other = self.OTHER

        class Mixed(fixture.Scheduler):
            """The first batch lands on a node of another kind; the next on one of the probe's kind."""
            def __call__(inner, argv):
                if argv[0] == "sbatch":
                    first = not inner.ran("sbatch")
                    if first:  # this machine, asked for another kind: as a node of another kind is asked for this one's
                        request = Path(argv[-1]).parent / "request.json"
                        request.write_text(json.dumps({**json.loads(request.read_text()), "node": other}))
                    inner.node = {"SLURMD_NODENAME": "b1" if first else "a1"}
                return super().__call__(argv)
        scheduler = Mixed()
        check, ran = self.counting()
        executor = self.serving(scheduler)
        send = executor._send  # what the first allocation is asked while it waits: the same, of "another kind" still
        executor._send = lambda server, request, *more: send(
            server, {**request, "node": other} if "node" in request else request, *more)
        value = executor.call("run_each", 10, root=str(self.root), checks=[check], stop=None)
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(len(scheduler.ran("sbatch")), 2)
        self.assertEqual([argv[-1] for argv in scheduler.ran("scancel")], ["4711"])  # the one that waited on b1
        self.assertEqual(self.state()["avoid"], ["b1"])
        self.assertEqual(self.state()["node"], fixture.HERE)  # still the probe's kind: nothing was observed elsewhere

    def test_without_an_allocation_that_stays_the_jobs_own_request_must_start_again(self):
        # keep_alive 0: the batch's own scheduler job ended when its node said it was of another kind,
        # so nothing waits. The job's own request goes out again, and stops the job when it cannot start.
        self.resolve(node=self.OTHER)
        scheduler = fixture.Scheduler(after_probe=True, pending=True, node={"SLURMD_NODENAME": "b1"})
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual([next((option for option in argv if option.startswith("--exclude")), None)
                          for argv in scheduler.ran("sbatch")], [None, "--exclude=b1", None])

    def test_a_node_of_the_probes_kind_takes_the_batch_at_once(self):
        self.resolve()
        check, ran = self.counting()
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-a01"})
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
        self.assertEqual((len(scheduler.ran("sbatch")), ran()), (1, 1))
        self.assertNotIn("avoid", self.state())
        self.assertFalse(any(option.startswith("--exclude") for option in scheduler.ran("sbatch")[0]))

    def test_a_batch_that_was_given_no_gpu_is_on_the_same_kind_of_node(self):
        self.resolve(node={**fixture.HERE, "gpu": ["NVIDIA A100"]})  # the probe's node had one; this batch asks for none
        scheduler = fixture.Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual(len(scheduler.ran("sbatch")), 1)
        same = check_executor.same_kind
        self.assertTrue(same({"cpu": "x", "gpu": ["A100"]}, {"cpu": "x", "gpu": []}))
        self.assertFalse(same({"cpu": "x", "gpu": ["A100"]}, {"cpu": "x", "gpu": ["T4"]}))
        self.assertFalse(same({"cpu": "x", "machine": "x86_64"}, {"cpu": "x", "machine": "aarch64"}))

    def test_a_name_the_scheduler_would_not_take_is_never_put_into_a_submission(self):
        self.resolve(node=self.OTHER)
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07 --wrap=reboot"})
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertFalse(any(option.startswith("--exclude") for argv in scheduler.ran("sbatch") for option in argv))
        self.assertNotIn("avoid", self.state())

    def test_only_the_first_allocation_on_another_kind_of_node_waits_for_the_batch(self):
        self.resolve(node=self.OTHER)
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 60}
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07"})
        self.addCleanup(scheduler.stop)
        check, ran = self.counting()
        with patch.object(check_executor, "POLL_SECONDS", 0.05):
            check_executor.SlurmExecutor(self.config, command=scheduler).call(
                "run_each", 10, root=str(self.root), checks=[check], stop=None)
        ended = [argv[-1] for argv in scheduler.ran("scancel")]
        # Every attempt landed on another kind. The first allocation waits and takes the batch in the
        # end (no further submission); each later one is ended as it answers.
        self.assertEqual(len(scheduler.ran("sbatch")), check_executor.OTHER_NODE_TRIES)
        self.assertEqual(ended, ["4712", "4713"])
        self.assertEqual(ran(), 1)

    def test_the_probe_runs_wherever_it_lands(self):
        scheduler = fixture.Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[fixture.passing("a")], stop=None)
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe", "run_each"])
        self.assertEqual(self.state()["node"], fixture.HERE)


class Elsewhere(fixture.Scheduler):
    """A scheduler none of whose nodes is of the kind a batch asks for: every batch that names a
    kind is answered "another kind" by a node that says its CPU model is the next of ``kinds``
    (the last one for good). A batch that names no kind (the job's own request) runs."""

    def __init__(self, *kinds, **options):
        super().__init__(**options)
        self.kinds, self.answered = list(kinds), []

    def __call__(self, argv):
        if argv[0] != "sbatch":
            return super().__call__(argv)
        batch = Path(argv[-1]).parent
        request = json.loads((batch / "request.json").read_text())
        if "node" in request:  # this machine, asked for a kind it is not
            (batch / "request.json").write_text(json.dumps({**request, "node": {**fixture.HERE, "cpu": "none has it"}}))
        answer = super().__call__(argv)
        if "node" in request:
            kind = self.kinds[min(len(self.answered), len(self.kinds) - 1)]
            self.answered.append(kind)
            result = json.loads((batch / "result.json").read_text())
            (batch / "result.json").write_text(json.dumps({**result, "node": {**result["node"], "cpu": kind}}))
        return answer


class BeforeTheFirstBaselineTests(unittest.TestCase):
    """Until a job has a baseline, the kind of node its probe ran on does not bind it.

    Field report (an 11 hour job; a partition of two CPU models that no node feature tells apart,
    the second in far more nodes): the probe landed on a node of the first model. The first
    batch of the baseline then landed on the second model three times and ran nothing there, as
    designed, and went out a fourth time as the job's own request: it ran the whole baseline and
    knockout matrix on the second model, 17.5 minutes, only for the capture to be dropped
    (OriginalChanged, environment) and the job to wait, unattended, for a resume that was all it
    needed. As in SameKindOfNodeTests the scheduler runs every batch on this machine, and the
    job's probe is on record as a node of another kind."""
    resolve, executor, state = fixture.NodeTests.resolve, fixture.NodeTests.executor, fixture.NodeTests.state

    def setUp(self):
        fixture.NodeTests.setUp(self)
        beside_the_tree(self)  # the checks here count their runs in a file beside the tree
    counting, serving, OTHER = SameKindOfNodeTests.counting, SameKindOfNodeTests.serving, SameKindOfNodeTests.OTHER

    def capture(self, executor, check):
        """What a baseline capture is to an executor: batches of checks. Here one."""
        return lambda: executor.call("run_each", 10, root=str(self.root), checks=[check], stop=None)

    def test_the_job_settles_on_the_kind_its_batch_landed_on_and_runs_it_there_once(self):
        self.resolve(node=self.OTHER)
        check, ran = self.counting()
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07"})
        moves, seen = [], []

        def moved(move):  # told before anything ran, with the job's state already on the new kind
            moves.append(move)
            seen.append((ran(), self.state()["node"]))
        value = check_executor.first_baseline(self.config, self.capture(self.executor(scheduler), check), moved)
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(seen, [(0, fixture.HERE)])
        # Three submissions that ran nothing, and one that ran the batch on the kind the job is on now.
        # Before: the fourth ran it as "the job's own request" while the job still expected the probe's kind.
        self.assertEqual(len(scheduler.ran("sbatch")), check_executor.OTHER_NODE_TRIES + 1)
        state = self.state()
        self.assertEqual(state["node"], fixture.HERE)
        self.assertEqual(state["node_moves"], moves)
        [move] = moves
        self.assertEqual((move["from"], move["to"], move["batch"], move["submissions"], move["nodes"]),
                         (self.OTHER, fixture.HERE, "run_each", 3, ["cpu-b07"] * 3))
        self.assertIn("no baseline yet", move["reason"])
        # The nodes it had left out are nodes of the kind it is on now: forgotten, and not left out again.
        self.assertNotIn("avoid", state)
        self.assertFalse(any(option.startswith("--exclude") for option in scheduler.ran("sbatch")[-1]))
        self.assertEqual(check_executor._UNBOUND, {})

    def test_the_allocation_that_waited_on_that_kind_takes_the_batch_without_another_wait_in_the_queue(self):
        self.resolve(node=self.OTHER)
        check, ran = self.counting()
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07"})
        moves = []
        value = check_executor.first_baseline(self.config, self.capture(self.serving(scheduler), check), moves.append)
        self.assertEqual(([item["status"] for item in value], ran(), len(moves)), (["passed"], 1, 1))
        # keep_alive: the first allocation waited through the attempts, each later one was ended as it
        # answered. The job is on the first one's kind now, and it takes the batch: no fourth submission.
        self.assertEqual(len(scheduler.ran("sbatch")), check_executor.OTHER_NODE_TRIES)
        self.assertEqual([argv[-1] for argv in scheduler.ran("scancel")], ["4712", "4713"])
        first = Path(scheduler.ran("sbatch")[0][-1]).parent
        self.assertEqual(scheduler.served(first), ["run_each"] * 4)  # asked with each attempt; the fourth ran
        self.assertEqual(self.state()["node"], fixture.HERE)

    def test_outside_a_first_capture_the_batch_runs_where_it_landed_as_before(self):
        # A job that has a baseline: what it observed is bound to the kind it was observed on.
        self.resolve(node=self.OTHER)
        check, ran = self.counting()
        scheduler = fixture.Scheduler(node={"SLURMD_NODENAME": "cpu-b07"})
        value = self.capture(self.executor(scheduler), check)()
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(len(scheduler.ran("sbatch")), check_executor.OTHER_NODE_TRIES + 1)
        self.assertEqual(self.state()["node"], fixture.HERE)  # the job's next observation says so
        self.assertNotIn("node_moves", self.state())

    def test_a_job_moves_twice_at_most_and_then_its_batch_runs_where_it_landed(self):
        # Three kinds of node, and never the one the job expects: the probe's, then B, then C.
        self.resolve(node=self.OTHER)
        check, ran = self.counting()
        scheduler = Elsewhere("B", "B", "B", "C", "C", "C", "D", node={"SLURMD_NODENAME": "n1"})
        moves, seen = [], []
        value = check_executor.first_baseline(self.config, self.capture(self.executor(scheduler), check),
                                              lambda move: (moves.append(move), seen.append(ran())))
        self.assertEqual(check_executor.KIND_MOVES, 2)
        self.assertEqual([(move["from"]["cpu"], move["to"]["cpu"]) for move in moves],
                         [(self.OTHER["cpu"], "B"), ("B", "C")])
        self.assertEqual(seen, [0, 0])  # neither move ran anything
        # The third capture is every later batch's: three attempts for C, then the job's own request,
        # which runs where it lands, once; the job's next observation says where that was.
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(len(scheduler.ran("sbatch")), 3 * check_executor.OTHER_NODE_TRIES + 1)
        self.assertEqual(self.state()["node"], fixture.HERE)
        self.assertEqual(self.state()["node_moves"], moves)
        # The bound is the job's, not the launch's: a resumed job that captures again moves no more.
        self.resolve(node=self.OTHER, node_moves=moves)
        again = []
        check_executor.first_baseline(self.config, self.capture(self.executor(scheduler), check), again.append)
        self.assertEqual((again, ran(), self.state()["node_moves"]), ([], 2, moves))

    def test_the_job_takes_the_kind_most_of_the_nodes_named_and_the_first_on_a_tie(self):
        for kinds, chosen in ((("B", "C", "C"), "C"), (("B", "C", "B"), "B"), (("B", "C", "D"), "B")):
            with self.subTest(kinds=kinds):
                self.resolve(node=self.OTHER)
                scheduler = Elsewhere(*kinds, chosen, node={"SLURMD_NODENAME": "n1"})
                executor = self.executor(scheduler)
                with self.assertRaises(check_executor.NodeKindMoved) as raised, \
                        patch.dict(check_executor._UNBOUND, {str(self.job): 1}):
                    self.capture(executor, fixture.passing("a"))()
                self.assertEqual((raised.exception.record["to"]["cpu"], self.state()["node"]["cpu"]), (chosen, chosen))

    def test_an_allocation_that_waits_on_a_kind_the_job_did_not_take_is_ended(self):
        # The choice alone, without a scheduler: three answers, the first from an allocation that waits.
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 60}
        for kinds, ended in ((("B", "C", "C"), ["11"]), (("B", "C", "B"), [])):
            with self.subTest(kinds=kinds):
                self.resolve(node=self.OTHER, avoid=["old"])
                executor, cancelled = self.executor(fixture.unreachable), []
                waiting = self.job / check_executor.BATCHES / "first"
                answers = [{"value": None, "other_node": True, "host": "n" + str(index),
                            "node": {**fixture.HERE, "cpu": kind}, **({"held": (waiting, "11")} if not index else {})}
                           for index, kind in enumerate(kinds)]
                executor._submit_once = lambda *arguments, **options: answers.pop(0)
                executor._cancel = lambda job, name=None: cancelled.append(job) or True
                with self.assertRaises(check_executor.NodeKindMoved), \
                        patch.dict(check_executor._UNBOUND, {str(self.job): 1}):
                    executor._submit({"function": "_run_checks", "arguments": {}}, 10)
                self.assertEqual((cancelled, answers), (ended, []))
                self.assertNotIn("avoid", self.state())

    def test_a_node_that_says_nothing_of_its_gpus_is_taken_to_have_the_jobs(self):
        # As a batch that ran: one that was given no GPU says nothing about the node's.
        self.resolve(node={**self.OTHER, "gpu": ["NVIDIA A100"]})
        scheduler = Elsewhere("B", node={"SLURMD_NODENAME": "n1"})
        with self.assertRaises(check_executor.NodeKindMoved), patch.dict(check_executor._UNBOUND, {str(self.job): 1}):
            self.capture(self.executor(scheduler), fixture.passing("a"))()
        self.assertEqual(self.state()["node"], {**fixture.HERE, "cpu": "B", "gpu": ["NVIDIA A100"]})

    def test_a_batch_that_no_node_answered_moves_nothing(self):
        # Only a node says what kind it is. A job whose own request cannot start stops as it did.
        self.resolve(node=self.OTHER)
        scheduler = fixture.Scheduler(pending=True)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
            check_executor.first_baseline(self.config, self.capture(self.executor(scheduler), fixture.passing("a")))
        self.assertEqual((self.state()["node"], "node_moves" in self.state()), (self.OTHER, False))
        self.assertEqual(check_executor._UNBOUND, {})

    def test_a_narrowed_request_that_cannot_start_ends_the_attempts_and_the_job_settles_on_what_answered(self):
        # One node answered, of another kind, and the scheduler starts nothing that leaves it out. Before:
        # the job's own request went out again and ran where it landed, under the probe's kind.
        self.resolve(node=self.OTHER)
        check, ran = self.counting()
        scheduler = Narrowed("pending", node={"SLURMD_NODENAME": "b1"})
        moves = []
        value = check_executor.first_baseline(self.config, self.capture(self.executor(scheduler), check), moves.append)
        self.assertEqual(([item["status"] for item in value], ran()), (["passed"], 1))
        self.assertEqual(scheduler.left_out(), [None, "--exclude=b1", None])
        self.assertEqual([(move["submissions"], move["nodes"]) for move in moves], [(1, ["b1"])])
        self.assertEqual(self.state()["node"], fixture.HERE)

    def test_what_differs_between_two_kinds_of_node_is_said_in_words(self):
        said = check_executor.kind_difference
        self.assertEqual(said(self.OTHER, fixture.HERE),
                         "cpu " + str(fixture.HERE["cpu"]) + " instead of the probe's CPU model")
        self.assertEqual(said({"cpu": "x", "gpu": ["A100"], "machine": "x86_64"}, {"cpu": "x", "gpu": ["T4", "L4"],
                                                                                 "machine": "aarch64"}),
                         "machine aarch64 instead of x86_64; gpu T4, L4 instead of A100")


if __name__ == "__main__":
    unittest.main()
