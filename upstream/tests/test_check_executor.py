# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks run on a compute node when one can be used, else here; beside others only in private copies."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from nanolize import check_executor, execution, leaf_test_validity, verification
from nanolize.check_executor import CheckExecutorUnavailable, SlurmExecutor, detect, normalize
from check_scenes import beside_the_tree

HERE = {"machine": os.uname().machine, "system": os.uname().sysname, "python": ".".join(map(str, sys.version_info[:3])),
        "cpu": check_executor.cpu_model(), "gpu": check_executor.gpu_models()}
MOUNTS = "rootfs / overlay rw 0 0\nserver:/export /shared nfs4 rw 0 0\nmgs@tcp:/fs /shared/deep/lustre lustre rw 0 0\n"


def passing(name, body="pass", **fields):
    return verification._checks([{"name": name, "argv": [sys.executable, "-B", "-c", body], "timeout": 30, **fields}])[0]


def ordered(name):
    """A check whose exit follows the order in which a set of strings is iterated: it passes under the
    hash seed a first run has (nanolize's default) and fails where another seed gives another order."""
    values = "list({str(number) for number in range(40)})"
    shown = subprocess.run([sys.executable, "-c", "print(" + values + ")"], check=True, capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": verification.HASH_SEED}).stdout.strip()
    return passing(name, "import sys; sys.exit(0 if " + values + " == " + shown + " else 7)")


class Scheduler:
    """A scheduler whose node is this machine: sbatch runs the batch script at once, in an environment
    that holds nothing but what a scheduler sets (``node``). ``pending``: batches stay in the queue;
    ``lose_result``: a batch ends without a result; ``refuse``: sbatch fails; ``silent``: squeue fails
    without saying that the job is unknown; ``after_probe``: the faults start with the second batch.

    A batch that stays for the job's next ones (check_worker serve) runs in the background, as a
    scheduler's job does: squeue says RUNNING while it lives, scancel ends it, ``stop`` ends them all."""

    def __init__(self, pending=False, lose_result=False, refuse=False, silent=False, after_probe=False, node=None, ended=""):
        self.pending, self.lose_result, self.refuse, self.silent = pending, lose_result, refuse, silent
        self.after_probe, self.node, self.ended, self.calls, self.requests = after_probe, node or {}, ended, [], []
        self.serving = {}  # job id -> the process of an allocation that stays

    def stop(self):
        for process in self.serving.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, 9)
                except OSError:
                    pass
            process.wait()

    def served(self, batch):
        """The functions the allocation in ``batch`` ran, in order."""
        log = Path(batch) / "served.log"
        return log.read_text().split("\n")[:-1] if log.is_file() else []

    def faulty(self):
        return not self.after_probe or len(self.ran("sbatch")) > 1

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[0] == "sinfo":
            return "batch* up\n"
        if argv[0] == "sbatch":
            if self.refuse and self.faulty():
                raise RuntimeError("Scheduler command failed: sbatch: invalid account")
            batch = Path(argv[-1]).parent
            request = batch / "request.json"
            self.requests.append({"mode": stat.S_IMODE(request.stat().st_mode), "path": request,
                                  "function": json.loads(request.read_text())["function"]})
            job = str(4710 + len(self.ran("sbatch")))
            environment = {"PATH": os.environ.get("PATH", ""), **self.node}
            if not (self.pending and self.faulty()):
                if "; serve(sys.argv[1:])" in Path(argv[-1]).read_text():
                    self.serving[job] = subprocess.Popen(["/bin/sh", argv[-1]], env=environment, start_new_session=True,
                                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.run(["/bin/sh", argv[-1]], env=environment, check=False, capture_output=True)
                    if self.lose_result and self.faulty():
                        (batch / "result.json").unlink(missing_ok=True)
            return job + ";cluster\n"
        if argv[0] == "squeue":
            if self.silent and self.faulty():
                raise RuntimeError("Scheduler command timed out: squeue")
            job = next((part.split("=", 1)[1] for part in argv if part.startswith("--jobs=")), None)
            if job in self.serving:
                return "RUNNING\n" if self.serving[job].poll() is None else ""
            return "PENDING\n" if self.pending and self.faulty() else self.ended
        if argv[0] == "scancel" and argv[-1] in self.serving and self.serving[argv[-1]].poll() is None:
            os.killpg(self.serving[argv[-1]].pid, 9)
            self.serving[argv[-1]].wait()
        return ""

    def ran(self, command):
        return [argv for argv in self.calls if argv[0] == command]


class EndedForMemory(Scheduler):
    """A scheduler whose first batches end without a result, each in the state ``ends`` names for it
    (OUT_OF_MEMORY: the scheduler ended it because its processes held more than it had asked for), and that
    runs every batch after them. It keeps what each batch's request said (``sent``)."""

    def __init__(self, *ends, **faults):
        super().__init__(**faults)
        self.ends, self.sent, self.states = ends, [], {}

    def __call__(self, argv):
        if argv[0] == "sbatch":
            self.sent.append(json.loads((Path(argv[-1]).parent / "request.json").read_text()))
        value = super().__call__(argv)
        if argv[0] == "sbatch" and len(self.ran("sbatch")) <= len(self.ends):
            (Path(argv[-1]).parent / "result.json").unlink(missing_ok=True)
            self.states[value.split(";")[0]] = self.ends[len(self.ran("sbatch")) - 1] + "\n"
        if argv[0] == "squeue":
            return next((state for job, state in self.states.items() if "--jobs=" + job in argv), value)
        return value

    def asked(self, option):
        return [next(part for part in argv if part.startswith(option + "=")).split("=", 1)[1] for argv in self.ran("sbatch")]


class NoGpus(Scheduler):
    """A scheduler that has no GPU to give: a batch that asks for some stays in the queue (``refusing``:
    is refused, in the words of a scheduler none of whose nodes has that many), and every other batch
    runs as on any Scheduler. ``most``: its nodes have that many GPUs, and a batch that asks for no more
    runs like one that asks for none."""

    def __init__(self, refusing=False, most=0, **options):
        super().__init__(**options)
        self.refusing, self.most, self.starved = refusing, most, set()

    def __call__(self, argv):
        if argv[0] == "sbatch" and any(part.startswith("--gpus=") and int(part.split("=")[1]) > self.most for part in argv):
            self.calls.append(argv)
            if self.refusing:
                raise RuntimeError("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: "
                                   "Requested node configuration is not available")
            self.starved.add(str(9000 + len(self.starved)))
            return str(9000 + len(self.starved) - 1) + ";cluster\n"
        job = next((part.split("=", 1)[1] for part in argv if part.startswith("--jobs=")), None)
        if argv[0] == "squeue" and job in self.starved:
            self.calls.append(argv)
            return "PENDING\n"
        return super().__call__(argv)


class WholeNodes(Scheduler):
    """A scheduler as the first site with GPU checks has it. Its client's filter refuses the job-scoped
    request ``--gpus=N`` in its own words (FORM; ``trailer``: with the client's line that only says that
    something failed behind it), and takes ``--gpus-per-node=N`` and ``--gres=gpu:N``. Every QOS of its
    partition gives a job whole nodes of four GPUs: a request for fewer is refused as against policy
    (POLICY, the scheduler's QOSMinGRES), one for more than four because no node has so many, and
    every other batch runs as on any Scheduler."""

    FORM = ("sbatch: error: --gpus/-G creates a job-scoped GPU request, which is temporarily disabled on this cluster. "
            "Use a per-node GPU request instead: set N to the GPUs needed on each node with --gpus-per-node=N (or "
            "--gres=gpu[:TYPE]:N)")
    POLICY = ("sbatch: error: QOSMinGRES\nsbatch: error: Batch job submission failed: Job violates accounting/QOS policy "
              "(job submit limit, user's size and/or time limits)")

    def __init__(self, trailer=False, **options):
        super().__init__(**options)
        self.trailer = trailer

    def __call__(self, argv):
        if argv[0] == "sbatch":
            asked = [part for part in argv if part.startswith(("--gpus", "--gres"))]
            number = int(asked[0].replace(":", "=").rsplit("=", 1)[1]) if asked else None
            said = (self.FORM + ("\nsbatch: error: cli_filter plugin terminated with error" if self.trailer else "")
                    if asked and asked[0].startswith("--gpus=")
                    else self.POLICY if asked and number < 4
                    else "sbatch: error: Batch job submission failed: Requested node configuration is not available"
                    if asked and number > 4 else None)
            if said is not None:
                self.calls.append(argv)
                raise RuntimeError("Scheduler command failed: sbatch: " + said)
        return super().__call__(argv)


def unreachable(argv):
    """In the scheduler's place wherever a test hands its own to an executor: no test reaches the real one."""
    raise AssertionError("A test reached the real scheduler: " + " ".join(argv))


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += 60


class Steady(Clock):
    """A clock on which a sleep takes what it asks for."""

    def sleep(self, seconds):
        self.now += seconds


class Remembered:
    """A stand-in for this machine as a client of a network filesystem, reading a folder that a node
    writes. Asked for a name (is_file, exists, read_text) that is not there, it remembers the answer
    and repeats it, whatever the node has written since, until it lists the folder again: what NFS
    does with a lookup that failed, until it reads the folder's attributes anew, which opening the
    folder does. With ``stale`` (seconds on ``clock``) it stands for a mount that reads nothing anew
    when a folder is opened: a name of ``names`` is then not there for it, asked for or listed,
    until that long after its first look at the folder. ``asked`` counts the questions by name."""

    def __init__(self, clock=None, stale=None, names=("result.json", "closed")):
        self.clock, self.stale, self.names = clock, stale, names
        self.absent, self.looked, self.asked = set(), {}, 0

    def _hidden(self, path):
        if self.stale is None:
            return str(path) in self.absent
        return self.clock() - self.looked.setdefault(str(path.parent), self.clock()) < self.stale

    def _named(self, real, missing):
        def look(path, *arguments, **options):
            if path.name not in self.names:
                return real(path, *arguments, **options)
            self.asked += 1
            if self._hidden(path):
                return missing(path)
            if not os.path.lexists(path):
                self.absent.add(str(path))
                return missing(path)
            return real(path, *arguments, **options)
        return look

    def _listed(self, real):
        def look(folder="."):
            if not isinstance(folder, (str, os.PathLike)):
                return real(folder)
            folder = os.fspath(folder)
            self.absent -= {name for name in self.absent if os.path.dirname(name) == folder}
            if self.stale is None:
                return real(folder)
            with real(folder) as entries:
                return Listing([entry for entry in entries
                                if entry.name not in self.names or not self._hidden(Path(entry.path))])
        return look

    def __enter__(self):
        def no_file(path):
            raise FileNotFoundError(str(path))
        self.patchers = [patch.object(Path, "is_file", self._named(Path.is_file, lambda path: False)),
                         patch.object(Path, "exists", self._named(Path.exists, lambda path: False)),
                         patch.object(Path, "read_text", self._named(Path.read_text, no_file)),
                         patch.object(os, "scandir", self._listed(os.scandir))]
        for patcher in self.patchers:
            patcher.start()
        return self

    def __exit__(self, *error):
        for patcher in reversed(self.patchers):
            patcher.stop()


class Listing(list):
    """What os.scandir returns, for a list of entries."""

    def __enter__(self):
        return iter(self)

    def __exit__(self, *error):
        return False

    def close(self):
        pass


class Late(Scheduler):
    """A scheduler whose node runs a batch a moment after it was sent: the batch is RUNNING at the
    first question and has ended, its result written, at the second."""

    def __call__(self, argv):
        if argv[0] == "sbatch":
            self.calls.append(argv)
            self.script, self.asked = argv[-1], 0
            self.requests.append({"function": json.loads((Path(argv[-1]).parent / "request.json").read_text())["function"]})
            return "4711;cluster\n"
        if argv[0] == "squeue":
            self.calls.append(argv)
            self.asked += 1
            if self.asked == 1:
                return "RUNNING\n"
            if self.asked == 2:
                subprocess.run(["/bin/sh", self.script], env={"PATH": os.environ.get("PATH", ""), **self.node},
                               check=False, capture_output=True)
            return ""
        return super().__call__(argv)


class SettingTests(unittest.TestCase):
    def test_the_setting_defaults_to_auto_and_refuses_what_it_does_not_know(self):
        self.assertEqual(normalize(None), {"kind": "auto"})
        self.assertEqual(normalize({"kind": "slurm", "partition": "batch", "workers": 8, "queue_timeout": 30})["workers"], 8)
        for value in ({"kind": "cloud"}, {"kind": "local", "nodes": 2}, {"workers": 0}, {"workers": 2.5}, {"gpus": -1},
                      {"partition": "a b"}, {"queue_timeout": 0}, {"queue_timeout": True}, {"python": "python3"},
                      {"constraint": "a100 --wrap=x"}, {"constraint": ""}, {"constraint": 7}):
            with self.assertRaises(ValueError, msg=value):
                normalize(value)
        self.assertEqual(normalize({"constraint": "a100&ib|[zen3*2]"})["constraint"], "a100&ib|[zen3*2]")

    def test_a_machine_names_its_cpu_model_and_the_gpus_it_was_given(self):
        # Change 4.5: both are part of what a node is, so of the environment a baseline was observed in.
        with tempfile.TemporaryDirectory() as directory:
            info = Path(directory) / "cpuinfo"
            info.write_text("processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7763 64-Core Processor\n\n"
                            "processor\t: 1\nmodel name\t: another\n")
            self.assertEqual(check_executor.cpu_model(info), "AMD EPYC 7763 64-Core Processor")
            info.write_text("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd4f\n\nprocessor\t: 1\n")
            self.assertEqual(check_executor.cpu_model(info), "0x41 0xd4f")  # ARM names no model: who made it, and the part
            self.assertIsNone(check_executor.cpu_model(Path(directory) / "missing"))
        with patch.object(check_executor, "gpu_here", return_value=False):
            self.assertEqual(check_executor.gpu_models(lambda: "never asked\n"), [])
        with patch.object(check_executor, "gpu_here", return_value=True):
            # Models, not devices: one GPU of a kind and two of it are the same kind of node.
            self.assertEqual(check_executor.gpu_models(lambda: "NVIDIA A100-SXM4-80GB\n NVIDIA A100-SXM4-80GB \n\n"),
                             ["NVIDIA A100-SXM4-80GB"])
            self.assertEqual(check_executor.gpu_models(lambda: "Tesla T4\nNVIDIA A100\nTesla T4\n"), ["NVIDIA A100", "Tesla T4"])
            def broken():
                raise OSError("no driver")
            self.assertIsNone(check_executor.gpu_models(broken))  # devices that cannot be asked: not "none"

    def test_whether_a_check_here_finds_a_gpu_is_asked_of_the_devices_and_of_its_environment(self):
        # G2: what a test designer is told where the job's checks run on this machine. Before: whether a
        # device file exists, which says nothing of a driver that is gone or of an owner who hid the devices.
        with patch.object(check_executor, "gpu_here", return_value=False):
            self.assertFalse(check_executor.gpu_visible({}, lambda: "NVIDIA A100\n"))  # no device node: nothing to ask
        with patch.object(check_executor, "gpu_here", return_value=True):
            self.assertTrue(check_executor.gpu_visible({}, lambda: "NVIDIA A100\n"))
            self.assertTrue(check_executor.gpu_visible({"CUDA_VISIBLE_DEVICES": "0,1"}, lambda: "NVIDIA A100\n"))
            # A node that names no device is none.
            self.assertFalse(check_executor.gpu_visible({}, lambda: "\n"))
            # The owner hid every device from what the worker starts: a check inherits that, and finds none.
            for hidden in ("", " ", "-1", "NoDevFiles"):
                self.assertFalse(check_executor.gpu_visible({"CUDA_VISIBLE_DEVICES": hidden}, lambda: "NVIDIA A100\n"), hidden)
            # A driver that is gone: the tool that asks fails, or does not answer in its time. (Review F-10:
            # that read as "devices that cannot be asked", which counted as there.)
            def broken():
                raise OSError("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver")
            self.assertFalse(check_executor.gpu_visible({}, broken))
            import shutil
            import subprocess
            with patch.object(shutil, "which", return_value="/usr/bin/nvidia-smi"):
                with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 9, "", "driver")):
                    self.assertFalse(check_executor.gpu_visible({}))
                with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 30)):
                    self.assertFalse(check_executor.gpu_visible({}))
                with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "NVIDIA A100\n", "")):
                    self.assertTrue(check_executor.gpu_visible({}))
            # Only devices that there is no tool to ask count as there: nothing shows that a check cannot use them.
            with patch.object(shutil, "which", return_value=None):
                self.assertTrue(check_executor.gpu_visible({}))
            # Without an environment it is the one this context's checks inherit.
            from nanolize import runtime_guard
            with runtime_guard.inheriting_environment({"CUDA_VISIBLE_DEVICES": ""}):
                self.assertFalse(check_executor.gpu_visible(models=lambda: "NVIDIA A100\n"))
            with runtime_guard.inheriting_environment({}):
                self.assertTrue(check_executor.gpu_visible(models=lambda: "NVIDIA A100\n"))

    def test_the_cpu_quota_is_what_this_process_may_use(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(os, "sched_getaffinity", return_value=set(range(64)), create=True):
            os.environ.pop("SLURM_CPUS_PER_TASK", None)
            quota = Path(directory) / "cpu.max"
            self.assertEqual(check_executor.cpu_quota(quota), 64)  # no quota file: what the process may run on
            for text, expected in (("max 100000", 64), ("400000 100000", 4), ("150000 100000", 2), ("50000 100000", 1),
                                   ("garbage", 64), ("400000 0", 64)):
                quota.write_text(text + "\n")
                self.assertEqual(check_executor.cpu_quota(quota), expected, text)
            quota.write_text("400000 100000\n")
            os.environ["SLURM_CPUS_PER_TASK"] = "2"  # a scheduler's allocation is a limit too
            self.assertEqual(check_executor.cpu_quota(quota), 2)
            os.environ["SLURM_CPUS_PER_TASK"] = "16"
            self.assertEqual(check_executor.cpu_quota(quota), 4)

    def test_a_path_is_on_the_filesystem_of_its_longest_mount_point(self):
        with tempfile.TemporaryDirectory() as directory:
            mounts = Path(directory) / "mounts"
            mounts.write_text(MOUNTS)
            self.assertEqual([check_executor.filesystem(path, mounts) for path in
                              ("/tmp/x", "/shared/jobs", "/shared/deep/lustre/a", "/sharedother")],
                             ["overlay", "nfs4", "lustre", "overlay"])
            self.assertIsNone(check_executor.filesystem("/x", Path(directory) / "missing"))


class DetectTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.mounts = Path(temporary.name) / "mounts"
        here = [os.path.realpath(Path(check_executor.__file__).parent), os.path.realpath(sys.executable)]
        # A machine where this package and the interpreter are on shared storage, like the job's state.
        self.mounts.write_text(MOUNTS + "".join("server:/x %s nfs4 rw 0 0\n" % path for path in here))
        self.found = lambda name: "/usr/bin/" + name
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)

    def decide(self, settings=None, paths=("/shared/jobs/1",), **changes):
        options = {"which": self.found, "command": Scheduler(), "mounts": self.mounts, **changes}
        return detect(normalize(settings), [Path(path) for path in paths], **options)

    def test_auto_takes_a_node_only_when_every_condition_holds(self):
        self.assertEqual(self.decide()["kind"], "slurm")
        self.assertEqual(self.decide({"kind": "local"}), {"kind": "local", "reason": "configured"})
        missing = self.decide(which=lambda name: None if name == "sbatch" else "/usr/bin/" + name)
        self.assertEqual((missing["kind"], missing["reason"]), ("local", "no scheduler: sbatch not found"))
        self.assertEqual(self.decide(command=lambda argv: "batch* down\n"), {"kind": "local", "reason": "no partition is up"})
        unseen = self.decide(paths=("/shared/jobs/1", "/var/local/original"))
        self.assertEqual((unseen["kind"], unseen["reason"]),
                         ("local", "not on a filesystem a compute node can see: /var/local/original"))

        def broken(argv):
            raise RuntimeError("Scheduler command timed out: sinfo")
        self.assertEqual(self.decide(command=broken), {"kind": "local", "reason": "Scheduler command timed out: sinfo"})
        # The partition's time limit comes with the same answer: the default partition's, or the named one's.
        listed = lambda argv: "debug up 30:00\nbatch* up 2-00:00:00\nlong up infinite\n"
        self.assertEqual(self.decide(command=listed)["time_limit_minutes"], 2880)
        self.assertEqual(self.decide({"kind": "auto", "partition": "debug"}, command=lambda argv: "debug up 30:00\n")["time_limit_minutes"], 30)
        self.assertNotIn("time_limit_minutes", self.decide(command=lambda argv: "long* up infinite\n"))
        self.assertNotIn("time_limit_minutes", self.decide())  # a scheduler that names none

    def test_a_job_kept_under_the_temporary_directory_runs_its_checks_here(self):
        # A cluster may keep its temporary directory on shared storage. Before: the reference test
        # command (python -m unittest discover) would then have sent every test job's batches to
        # the real scheduler; only scripts/run_tests.py set the variable that prevents it.
        with tempfile.TemporaryDirectory() as directory:
            shared = self.mounts.read_text() + "server:/scratch %s nfs4 rw 0 0\n" % os.path.realpath(tempfile.gettempdir())
            self.mounts.write_text(shared)
            job = Path(directory) / "state" / "jobs" / "1"
            asked = Scheduler()
            found = self.decide(paths=(str(job), "/shared/original"), command=asked)
            self.assertEqual((found["kind"], found["reason"]), ("local", "kept under the temporary directory: " + str(job)))
            self.assertEqual(asked.calls, [])  # decided before any scheduler command: a test run asks the scheduler nothing
            self.assertEqual(self.decide(paths=("/shared/jobs/1", str(Path(directory) / "original")))["kind"], "local")
            self.assertEqual(self.decide({"kind": "slurm"}, paths=(str(job),))["kind"], "slurm")  # the owner said so
            self.assertEqual(self.decide(paths=("/shared/jobs/1", "/shared/original"))["kind"], "slurm")

    def test_the_environment_keeps_every_job_local(self):
        os.environ[check_executor.ENVIRONMENT] = "local"
        for settings in (None, {"kind": "slurm"}):
            self.assertEqual(self.decide(settings), {"kind": "local", "reason": "NANOLIZE_CHECK_EXECUTOR=local"})

    def test_an_owner_who_asked_for_a_node_is_told_when_there_is_none(self):
        with self.assertRaisesRegex(CheckExecutorUnavailable, "sinfo not found"):
            self.decide({"kind": "slurm"}, which=lambda name: None if name == "sinfo" else "/usr/bin/" + name)
        self.assertEqual(self.decide({"kind": "slurm", "partition": "batch"})["kind"], "slurm")


class PlaceTests(unittest.TestCase):
    def test_the_run_page_is_told_where_the_checks_run_and_why_without_a_path(self):
        said = execution.checks_place
        self.assertEqual(said({"kind": "slurm"}, {"kind": "auto", "partition": "batch"}),
                         "The job's checks run on a compute node (Slurm, partition batch). Installation checks and "
                         "preparation recipes run on this machine.")
        # The one kind of batch that goes to another partition is named with the partition the owner gave it.
        self.assertEqual(said({"kind": "slurm"}, {"kind": "auto", "partition": "batch", "gpu_partition": "gpu-a100",
                                                  "gpu_qos": "gpu-short"}),
                         "The job's checks run on a compute node (Slurm, partition batch). A performance measurement of "
                         "benchmark files of device gpu goes to partition gpu-a100. Installation checks and preparation "
                         "recipes run on this machine.")
        self.assertEqual(said({"kind": "slurm"}, {"kind": "slurm", "gpu_partition": "gpu"}),
                         "The job's checks run on a compute node (Slurm). A performance measurement of benchmark files of "
                         "device gpu goes to partition gpu. Installation checks and preparation recipes run on this machine.")
        self.assertEqual(said({"kind": "slurm"}), "The job's checks run on a compute node (Slurm). Installation checks and "
                                                  "preparation recipes run on this machine.")
        # A job whose checks run on this machine after all says nothing of a partition it does not use.
        self.assertEqual(said({"kind": "local", "reason": "no partition is up"}, {"kind": "auto", "gpu_partition": "gpu"}),
                         "The job's checks run on this machine: no partition is up.")
        self.assertEqual(said({"kind": "local", "reason": "no scheduler: sbatch, squeue not found"}),
                         "The job's checks run on this machine: no scheduler: sbatch, squeue not found.")
        self.assertEqual(said({"kind": "local", "reason": "not on a filesystem a compute node can see: /home/someone/state"}),
                         "The job's checks run on this machine: not on a filesystem a compute node can see: <path>.")
        self.assertEqual(said({"kind": "local", "reason": "fell back: the batch did not start within 120 s in the queue"}),
                         "The job's checks run on this machine: fell back: the batch did not start within 120 s in the queue.")
        # A job whose owner set this machine says so as well. Before, a single job whose checks run here by its
        # owner's setting said nowhere in its events where they run.
        for configured in ({"kind": "local"}, {"kind": "local", "reason": "configured"}):
            self.assertEqual(said(configured, {"kind": "local"}),
                             "The job's checks run on this machine: the check executor is set to this machine (kind local).")
        # Nothing is said of a job that a rule about how it was started keeps here: its record is the same
        # however it was started.
        for quiet in ({"kind": "local", "reason": "NANOLIZE_CHECK_EXECUTOR=local"},
                      {"kind": "local", "reason": "kept under the temporary directory: /tmp/a job/state"}):
            self.assertIsNone(said(quiet), quiet)
        # A path with a space leaves nothing of itself.
        self.assertEqual(execution.public_reason("kept under the temporary directory: /tmp/a job/state"),
                         "kept under the temporary directory: <path>")
        # Where a path ends cannot be told (spaces, brackets, commas), so the rest of its line goes with
        # it (before: "/proj/Client (Acme)/repo" left "(Acme)" behind), and so does what it is glued to.
        # A slash between two words is no path, and the scheduler's next line is read on its own.
        for reason, public in (
                ("the batch could not be submitted: see /shared/x y/batch.log (full)", "the batch could not be submitted: see <path>"),
                ("could not open /proj/Client (Acme)/repo, then /other: gone", "could not open <path>"),
                ("I/O error reading /etc/slurm/slurm.conf line 3", "I/O error reading <path>"),
                ("sbatch: -D/home/someone/secret project/run", "sbatch: <path>"),
                ("file.py/home/someone/x", "<path>"), ("dir_/home/someone/x", "<path>"),
                ("\u65e0\u6cd5\u6253\u5f00/home/someone/x", "<path>"), ("\u6253\u5f00/secret", "<path>"),
                ("read $HOME/private/x", "read <path>"), ("read ~someone/private", "read <path>"),
                ("the node failed (see batches/0123/batch.log)", "the node failed (see <path>"),
                ("see https://cluster.example/doc", "see <path>"),
                ("couldn't chdir to '/x y': going to /tmp instead\nsbatch: error: Invalid account or account/partition combination",
                 "couldn't chdir to <path>\nsbatch: error: Invalid account or account/partition combination"),
                ("read/write and account/partition, a / b, +/-5 minutes", "read/write and account/partition, a / b, +/-5 minutes"),
                ("no scheduler: sbatch not found", "no scheduler: sbatch not found"),
                ("x" * 290 + " /home/someone/secret", "x" * 290 + " <path>")):  # cut to length before, never inside the mark
            self.assertEqual(execution.public_reason(reason), public)
        # Also behind the words a job that asked for a node puts in front of the reason.
        self.assertEqual(execution.public_reason("check_executor slurm cannot be used: not on a filesystem a compute node "
                                                 "can see: /proj/Client Acme/secret repo/state"),
                         "check_executor slurm cannot be used: not on a filesystem a compute node can see: <path>")


class GpuTests(unittest.TestCase):
    def test_a_check_declares_the_gpus_it_needs(self):
        self.assertEqual(passing("gpu", gpus=2)["gpus"], 2)
        self.assertNotIn("gpus", passing("cpu", gpus=0))
        for value in (-1, 65, 1.5, True, "1"):
            with self.assertRaisesRegex(ValueError, "gpus"):
                passing("bad", gpus=value)

    def test_checks_that_need_a_gpu_cannot_run_where_the_checks_run_here_without_one(self):
        # Change 4.7. Before: such a job was refused when submitted, and the owner could only edit
        # the manifest. Now the job's freeze names them (execution._unrunnable_gate asks the owner).
        with tempfile.TemporaryDirectory() as directory:
            config = {"job_dir": directory, "root": directory, "check_executor": {"kind": "local"},
                      "manifest": {"checks": [{"name": "cpu"}, {"name": "render", "gpus": 1}, {"name": "train", "gpus": 4}]}}
            with patch.object(check_executor, "gpu_here", return_value=False):
                self.assertEqual(check_executor.unrunnable(config), ["render", "train"])
                self.assertEqual(check_executor.unrunnable({**config, "manifest": {"checks": [{"name": "cpu"}]}}), [])
                # On a node they run: the scheduler is asked for the GPUs.
                (Path(directory) / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "node": HERE}))
                with patch.dict(os.environ):
                    os.environ.pop(check_executor.ENVIRONMENT, None)
                    self.assertEqual(check_executor.unrunnable(config), [])
            with patch.object(check_executor, "gpu_here", return_value=True):
                self.assertEqual(check_executor.unrunnable(config), [])
            # Only the owner's exclusion keeps one from running, and only in that job's tool calls.
            render = {"name": "render", "gpus": 1}
            self.assertFalse(check_executor.excluded(render))
            with check_executor.active({**config, "exclude_unrunnable_checks": True}):
                self.assertTrue(check_executor.excluded(render))
                self.assertFalse(check_executor.excluded({"name": "cpu"}))
                self.assertEqual(verification._run_check(Path(directory), passing("render", gpus=1)),
                                 {"name": "render", "status": "not_run", "exit_code": None,
                                  "reason": check_executor.EXCLUDED})
            with check_executor.active(config):
                self.assertFalse(check_executor.excluded(render))

    def test_checks_are_sent_by_need_and_each_batch_asks_for_the_gpus_its_own_checks_declare(self):
        # G4. Before: a batch asked for the most any of its checks declares, so one check that declares four
        # GPUs made the whole baseline, and every comparison, a batch of four: the checks that need none
        # waited for them, and a job with a 12-GPU evaluation needed a 12-GPU node for everything.
        class Seen(Scheduler):
            """Which checks each batch was sent with, in the order of the submissions."""
            sent = []

            def __call__(self, argv):
                if argv[0] == "sbatch":
                    request = json.loads((Path(argv[-1]).parent / "request.json").read_text())
                    self.sent.append(([check["name"] for check in request["arguments"]["checks"]],
                                      request["arguments"].get("stop")))
                return super().__call__(argv)

        def asked(argv, name):
            return [part.split("=", 1)[1] for part in argv if part.startswith("--" + name + "=")]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            job = Path(directory)
            (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "slurm", "confirmed": True,
                                                                "node": HERE}))
            scheduler = Seen()
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0}}
            marks = Path(directory) / "marks"
            # Each check says when it ran; the last one needs what the first left in the tree.
            def marking(name, **fields):
                return passing(name, "open(%r, 'a').write(%r)" % (str(marks), name + " "), **fields)
            checks = [marking("a"), marking("g", gpus=2), marking("h", gpus=4), marking("b"), marking("c"),
                      passing("r", "import sys; sys.exit(0 if open(%r).read().split()[0] == 'a' else 9)" % str(marks), gpus=1)]
            results = SlurmExecutor(config, command=scheduler).call("run_each", 6000, root=directory, checks=checks, stop=None)
            # One result for each check, in the order the checks were given.
            self.assertEqual([(item["name"], item["status"]) for item in results],
                             [(check["name"], "passed") for check in checks])
            # A batch for each run of checks that declare the same number of GPUs, in order: the checks ran in
            # the order they were given, and each batch asked for what its own checks declare. (Review F-2: by
            # whether a check declares any, the check that declares four made a batch of four of its neighbour.)
            self.assertEqual(scheduler.sent, [(["a"], None), (["g"], None), (["h"], None), (["b", "c"], None), (["r"], None)])
            self.assertEqual(marks.read_text().split(), ["a", "g", "h", "b", "c"])
            sent = scheduler.ran("sbatch")
            self.assertEqual([asked(argv, "gpus") for argv in sent], [[], ["2"], ["4"], [], ["1"]])
            # Of the time the whole run may take, each batch asks for the share its checks have (30 s each here).
            self.assertEqual([asked(argv, "time") for argv in sent], [["22"], ["22"], ["22"], ["39"], ["22"]])
            # Checks that are all alike are one batch, as they were.
            del scheduler.sent[:]
            SlurmExecutor(config, command=scheduler).call("run_each", 10, root=directory, checks=[passing("a"), passing("b")], stop=None)
            SlurmExecutor(config, command=scheduler).call("run_each", 10, root=directory,
                                                          checks=[passing("g", gpus=2), passing("h", gpus=2)], stop=None)
            self.assertEqual((scheduler.sent, [asked(argv, "gpus") for argv in scheduler.ran("sbatch")[5:]]),
                             ([(["a", "b"], None), (["g", "h"], None)], [[], ["2"]]))
            # The checks of a baseline or a comparison go the same way, with what the caller said of each by name.
            del scheduler.sent[:]
            results = SlurmExecutor(config, command=scheduler).call(
                "_run_checks", 600, root=directory, checks=[passing("a"), passing("g", gpus=2), passing("b")], inputs={},
                blocked=["b"], parallel=[], timeouts={"g": 5})
            self.assertEqual([(item["name"], item["status"]) for item in results],
                             [("a", "passed"), ("g", "passed"), ("b", "not_run")])
            self.assertEqual([names for names, _ in scheduler.sent], [["a"], ["g"], ["b"]])
            # A run of the owner's checks that ends at the first one that does not pass ends there: its
            # positions are counted in each batch, and the batches after it are not sent.
            del scheduler.sent[:]
            failing = passing("f", "raise SystemExit(3)", gpus=1)
            results = SlurmExecutor(config, command=scheduler).call(
                "run_each", 60, root=directory, checks=[passing("a"), passing("b"), passing("g", gpus=1), failing,
                                                        passing("h", gpus=1), passing("c")], stop=[1, 3, 5])
            self.assertEqual([(item["name"], item["status"]) for item in results],
                             [("a", "passed"), ("b", "passed"), ("g", "passed"), ("f", "failed")])
            self.assertEqual(scheduler.sent, [(["a", "b"], [1]), (["g", "f", "h"], [1])])
            # A knockout matrix is one batch, which asks for what the checks it knocks out declare: those that
            # passed when the baseline observed them. One that did not run there is not run by the matrix.
            matrix = {"function": "knockouts", "arguments": {"checks": {check["name"]: check for check in checks}}}
            executor = SlurmExecutor(config, command=unreachable)
            self.assertEqual((executor._gpus(matrix), executor._needs(matrix)), (4, 4))
            matrix["arguments"]["results"] = {"g": {"status": "passed", "exit_code": 0}, "h": {"status": "not_run"},
                                              "r": {"status": "failed", "exit_code": 1}}
            self.assertEqual((executor._gpus(matrix), executor._needs(matrix), executor._most(matrix)), (2, 2, ("g", 2)))
            # Nor is one that took longer than the policy's light limit there (usual for a test that loads a
            # model): the matrix leaves it out, and asks for no GPU on its account. (Review F-12: it asked for
            # the GPUs of such checks, went to the GPU partition and held them for its whole budget.)
            matrix["arguments"].update(policy={"light_seconds": 60},
                                       results={"g": {"status": "passed", "exit_code": 0, "duration_seconds": 600.0},
                                                "h": {"status": "passed", "exit_code": 0, "duration_seconds": 61.0},
                                                "r": {"status": "passed", "exit_code": 0, "duration_seconds": 2.0}})
            self.assertEqual((executor._gpus(matrix), executor._needs(matrix), executor._most(matrix)), (1, 1, ("r", 1)))
            matrix["arguments"]["results"]["r"]["duration_seconds"] = 90.0
            self.assertEqual((executor._gpus(matrix), executor._needs(matrix)), (0, 0))


    def test_a_batch_of_checks_that_gets_no_gpus_leaves_them_not_run_and_the_rest_goes_on(self):
        # G4. Before: a batch that asked for GPUs and was refused, or did not start within its time in the
        # queue, was a compute node that cannot be used: a job failed in its freeze or paused, and with
        # one batch for all checks nothing ran, also what needs no GPU.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            job, told = Path(directory), []
            state = {"kind": "slurm", "requested": "slurm", "confirmed": True, "node": HERE}
            (job / check_executor.STATE).write_text(json.dumps(state))
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0}}
            checks = [passing("a"), passing("g", gpus=2), passing("h", gpus=2), passing("b")]

            def run(scheduler, checks=checks, function="_run_checks", **settings):
                clock = Clock()
                executor = SlurmExecutor({**config, "check_executor": {**config["check_executor"], **settings}},
                                         command=scheduler, sleep=clock.sleep, clock=clock)
                # A run of the owner's checks ends at any of them that does not pass (the fixed pipeline's way).
                arguments = ({"stop": list(range(len(checks)))} if function == "run_each"
                             else {"inputs": {}, "blocked": [], "parallel": []})
                with check_executor.told(config, lambda state, **facts: told.append((state, facts))):
                    return executor.call(function, 60, root=directory, checks=checks, **arguments)

            def saved():
                return json.loads((job / check_executor.STATE).read_text())
            not_run = lambda name, cause=None: {"name": name, "status": "not_run", "exit_code": None,
                                                "reason": "no_gpu_within_wait_limit", **({"cause": cause} if cause else {})}
            # The checks of a baseline, a comparison or a trial, and a run of the owner's checks (the delivery
            # checks, the replay of an original test) alike.
            for function in ("_run_checks", "run_each"):
                del told[:]
                scheduler = NoGpus()
                results = run(scheduler, function=function)
                # The checks that declare GPUs did not run, and say why; those before and after them ran. In a
                # run of the owner's checks such a result neither passes nor ends the run, though the run ends
                # at any check that does not pass: the check behind them still ran.
                self.assertEqual([item["status"] for item in results], ["passed", "not_run", "not_run", "passed"])
                # Each says which it was, a queue that did not start the batch in time here: what decides
                # whether a capability is the machine's to leave out or the moment's to keep (untested.causes).
                self.assertEqual(results[1:3], [not_run("g", check_executor.QUEUE_LIMIT), not_run("h", check_executor.QUEUE_LIMIT)])
                self.assertEqual(check_executor.no_gpu(checks[1]), not_run("g"))
                self.assertEqual(check_executor.no_gpu(checks[1], "anything else"), not_run("g"))
                self.assertEqual(len(scheduler.ran("sbatch")), 3)
                self.assertEqual(scheduler.ran("scancel"), [["scancel", "9000"]])  # what waited is cancelled, as ever
                # The job is told once what the batch had asked for and which check declares the most.
                [(_, facts)] = [item for item in told if item[0] == "gpus_not_had"]
                self.assertEqual({key: facts[key] for key in ("function", "checks", "of", "gpus", "check", "declared", "cause",
                                                              "queue_timeout")},
                                 {"function": function, "checks": 2, "of": 2, "gpus": 2, "check": "g", "declared": 2,
                                  "cause": check_executor.QUEUE_LIMIT, "queue_timeout": 120})
                self.assertIn("did not start within 1200 s", facts["said"])
                # It waited ten times queue_timeout, as any batch after the probe, and that is what the job's
                # batches that need GPUs wait in vain together in one launch: the next one is given up as soon
                # as the queue does not start it at once. The job keeps how many GPUs were not had.
                self.assertEqual((facts["allowance"], facts["next"], facts["waited"] >= 1200), (1200, 60, True))
                self.assertEqual(saved()["gpus_not_had"], 2)
                del told[:]
                self.assertEqual([item["status"] for item in run(NoGpus(), function=function)],
                                 ["passed", "not_run", "not_run", "passed"])
                self.assertIn("did not start within 60 s", [facts for name, facts in told if name == "gpus_not_had"][0]["said"])
                # Only those: a batch of checks that declare none waits as it did, and stops the job when it
                # does not start (nothing says that its node will come).
                with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):
                    run(Scheduler(pending=True), [passing("a")], function=function)
                # The first batch that needs GPUs and runs gives them their whole time again, and the job no
                # longer holds that so many cannot be had.
                self.assertEqual([item["status"] for item in run(Scheduler(), function=function)], ["passed"] * 4)
                self.assertEqual(saved(), {**state, "gpu_node": check_executor._node_identity(HERE)})
                self.assertNotIn(str(job), check_executor._GPU_WAITED)
            # A request the scheduler refuses for want of the resource is the same for the checks, at once: no
            # time was waited, and the job keeps how many were not had (a design is offered fewer).
            del told[:]
            scheduler = NoGpus(refusing=True)
            self.assertEqual([(item.get("reason"), item.get("cause")) for item in run(scheduler)],
                             [(None, None), ("no_gpu_within_wait_limit", check_executor.REFUSED),
                              ("no_gpu_within_wait_limit", check_executor.REFUSED), (None, None)])
            [(_, facts)] = [item for item in told if item[0] == "gpus_not_had"]
            self.assertEqual((facts["cause"], facts["waited"], facts["next"], saved()["gpus_not_had"]),
                             (check_executor.REFUSED, 0.0, 1200, 2))
            self.assertIn("Requested node configuration is not available", facts["said"])
            self.assertEqual(check_executor.check_gpus(config), 0)  # no check declares any, and no partition is named for them
            self.assertEqual(check_executor.check_gpus({**config, "check_executor": {"kind": "slurm", "gpus": 4}}), 1)
            (job / check_executor.STATE).write_text(json.dumps(state))
            # One reason names both kinds of check that did not run for where the job's checks run: what reads
            # the owner's checks treats a check whose batch got no GPU as it treats one its owner excluded.
            self.assertEqual(check_executor.NOT_RUN_HERE, (check_executor.EXCLUDED, check_executor.NO_GPU))
            # A check of the owner's that really fails still ends the run, behind checks that got no GPU too.
            del told[:]
            ended = run(NoGpus(refusing=True), [passing("g", gpus=1), passing("f", "raise SystemExit(3)"), passing("b")],
                        function="run_each")
            self.assertEqual([(item["name"], item["status"]) for item in ended], [("g", "not_run"), ("f", "failed")])
            # Only a refusal for want of the resource is "no GPU". Whatever else the scheduler refuses such a
            # batch for says something of the job's settings or of the site, which nothing has asked the
            # partition for GPUs about before (the probe goes to the job's own): the job stops for its
            # owner with the scheduler's words, as it did. Before: each of these left the checks "not run"
            # and the job went on to a delivery that could not succeed.
            class Says(Scheduler):
                def __init__(self, said):
                    super().__init__()
                    self.said = said

                def __call__(self, argv):
                    if argv[0] == "sbatch" and any(part.startswith("--gpus=") for part in argv):
                        self.calls.append(argv)
                        raise RuntimeError("Scheduler command failed: sbatch: " + self.said)
                    return super().__call__(argv)
            failed = "sbatch: error: Batch job submission failed: "
            for said in (failed + "Invalid partition name specified",
                         failed + "Invalid account or account/partition combination specified",
                         failed + "Invalid qos specification",
                         "sbatch: error: QOSMaxSubmitJobPerUserLimit\n" + failed + "Job violates accounting/QOS policy "
                         "(job submit limit, user's size and/or time limits)",
                         failed + "Requested time limit is invalid (missing or exceeds some limit)",
                         "sbatch: error: Memory specification can not be satisfied\n" + failed
                         + "Requested node configuration is not available",
                         "sbatch: error: Unable to open file /lustre/job/batches/x/batch.sh",
                         failed + "Access/permission denied",
                         failed + "Job submission is disabled (maintenance)"):
                del told[:]
                with self.assertRaises(CheckExecutorUnavailable, msg=said) as stopped:
                    run(Says(said))
                self.assertEqual((stopped.exception.cause, [name for name, _ in told]), (check_executor.REFUSED, []), said)
                self.assertEqual(stopped.exception.asked, {"gpus": 2, "check": "g", "declared": 2})
            for said in (failed + "Requested node configuration is not available",
                         failed + "Invalid generic resource (gres) specification",
                         failed + "Invalid Trackable RESource (TRES) specification"):
                del told[:]
                self.assertEqual([item["status"] for item in run(Says(said))], ["passed", "not_run", "not_run", "passed"], said)
                self.assertEqual([name for name, _ in told], ["gpus_not_had"], said)
            # With a partition of their own, the event names it.
            del told[:]
            run(NoGpus(refusing=True), partition="cpu", gpu_partition="gpu")
            self.assertEqual([facts["partition"] for name, facts in told if name == "gpus_not_had"], ["gpu"])
            # Whatever else keeps such a batch from its answer is the scheduler's or the node's trouble, which
            # a batch without GPUs would have met too: the job stops for its owner, as it did.
            for scheduler, cause in ((Scheduler(lose_result=True), check_executor.NO_RESULT),
                                     (Scheduler(silent=True, pending=True), check_executor.SCHEDULER_SILENT)):
                with self.assertRaises(CheckExecutorUnavailable) as stopped:
                    run(scheduler, [passing("g", gpus=2)])
                self.assertEqual(stopped.exception.cause, cause)
            # A batch that asks for GPUs because its owner asks for them for every batch, whose checks declare
            # none, did not ask for a check's sake: nothing says which checks to leave out, and the job stops.
            with self.assertRaises(CheckExecutorUnavailable) as stopped:
                run(NoGpus(), [passing("a")], gpus=1)
            self.assertEqual((stopped.exception.cause, stopped.exception.asked), (check_executor.QUEUE_LIMIT, {"gpus": 1}))
            # A knockout matrix that got no GPUs is sent again with the checks that declare them as not run:
            # it then asks for none, and their pairs say why they were not assessed (leaf_test_validity).
            named = {check["name"]: check for check in checks}
            passed = {name: {"name": name, "status": "passed", "exit_code": 0} for name in named}
            executor = SlurmExecutor(config, command=unreachable)
            waited = check_executor._NotStarted("the batch did not start within 1200 s in the queue",
                                                cause=check_executor.QUEUE_LIMIT)
            del told[:]
            with check_executor.told(config, lambda state, **facts: told.append((state, facts))):
                without = executor.without_gpus(waited, named, passed)
            self.assertEqual(without, {"a": passed["a"], "g": not_run("g"), "h": not_run("h"), "b": passed["b"]})
            self.assertEqual(executor._gpus({"function": "knockouts", "arguments": {"checks": named, "results": without}}), 0)
            self.assertEqual([(name, facts["function"], facts["checks"], facts["of"]) for name, facts in told],
                             [("gpus_not_had", "knockouts", 2, 4)])
            # Only the checks that asked for the most: one that declares fewer keeps its knockouts, and the
            # matrix asks for what it declares when it is sent again (review F-2). The last time a matrix is
            # sent again it leaves out every check that declares GPUs.
            several = {**named, "one": passing("one", gpus=1), "twelve": passing("twelve", gpus=12)}
            ran = {name: {"name": name, "status": "passed", "exit_code": 0} for name in several}
            first = executor.without_gpus(waited, several, ran)
            self.assertEqual(sorted(name for name, row in first.items() if row["status"] == "not_run"), ["twelve"])
            self.assertEqual(executor._gpus({"function": "knockouts", "arguments": {"checks": several, "results": first}}), 2)
            second = executor.without_gpus(waited, several, first)
            self.assertEqual(sorted(name for name, row in second.items() if row["status"] == "not_run"), ["g", "h", "twelve"])
            self.assertEqual(executor._gpus({"function": "knockouts", "arguments": {"checks": several, "results": second}}), 1)
            every = executor.without_gpus(waited, several, ran, every=True)
            self.assertEqual(sorted(name for name, row in every.items() if row["status"] == "not_run"), ["g", "h", "one", "twelve"])
            # Any other error is the caller's to raise, and so is one of a matrix that asked for none.
            lost = CheckExecutorUnavailable("the node wrote no result", cause=check_executor.NO_RESULT)
            self.assertIsNone(executor.without_gpus(lost, named, passed))
            self.assertIsNone(executor.without_gpus(waited, {"a": named["a"]}, passed))

    def test_what_a_jobs_gpu_batches_wait_in_vain_adds_up_to_what_one_batch_waited_before(self):
        # Review F-3. Five checks that declare a GPU alternate with checks that declare none, queue_timeout is
        # the 1800 s the skill sets, and no GPU is free. Before checks went by need the job's one batch waited
        # five hours and the job stopped. By need, the baseline waited seven hours (ten times queue_timeout
        # for the first run of GPU checks, once for each run after it) and every later capture two and a
        # half, each time for five results that were known after the first.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            job = Path(directory)
            (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "slurm", "confirmed": True,
                                                                "node": HERE}))
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0, "queue_timeout": 1800,
                                                              "partition": "cpu", "gpu_partition": "gpu"}}
            checks = [item for index in range(5) for item in (passing("c%d" % index), passing("g%d" % index, gpus=1))]
            clock = Steady()

            def capture(scheduler):
                """One capture's checks: how long it took on the clock, and what became of them."""
                started = clock.now
                results = SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock).call(
                    "_run_checks", 60 * len(checks), root=directory, checks=checks, inputs={}, blocked=[], parallel=[])
                return clock.now - started, [item["status"] for item in results]
            took, ended = capture(NoGpus())
            self.assertEqual(ended, ["passed", "not_run"] * 5)
            # The first run of GPU checks waits what a batch after the probe may wait, and each of the other
            # four is a question: given up within the minute in which a queue that has a GPU starts a batch.
            self.assertTrue(18000 <= took <= 18000 + 5 * 70, took)
            # Every later capture and comparison of the launch asks the same five questions.
            took, ended = capture(NoGpus())
            self.assertEqual(ended, ["passed", "not_run"] * 5)
            self.assertTrue(took <= 5 * 70, took)
            # A batch that gets its GPU gives the others their whole time again: the next miss waits it once more.
            took, ended = capture(Scheduler())
            self.assertEqual((ended, took < 60), (["passed"] * 10, True))
            took, ended = capture(NoGpus())
            self.assertTrue(18000 <= took <= 18000 + 5 * 70, took)
            # And so does a resume, which is another worker: what was waited is kept in the process alone.
            # Before: the mark was in the job's state, and a resumed job gave up after queue_timeout for good.
            self.assertNotIn("gpus_waited_out", json.loads((job / check_executor.STATE).read_text()))
            check_executor._GPU_WAITED.clear()
            took, ended = capture(NoGpus())
            self.assertTrue(18000 <= took <= 18000 + 5 * 70, took)

    def test_a_check_that_asks_for_more_gpus_than_a_node_has_costs_its_neighbours_nothing(self):
        # Review F-2, the G4 case itself: nodes with four GPUs, and a manifest in which one check declares
        # twelve between two that declare one. Before: the three were one batch that asked for twelve, it was
        # refused, and all three were recorded as having got no GPU, though no request for one was ever made.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            job = Path(directory)
            (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "slurm", "confirmed": True,
                                                                "node": HERE}))
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0, "partition": "cpu",
                                                              "gpu_partition": "gpu"}}
            checks = [passing("cpu"), passing("one-gpu-a", gpus=1), passing("twelve-gpus", gpus=12), passing("one-gpu-b", gpus=1)]
            scheduler, clock = NoGpus(refusing=True, most=4), Clock()
            results = SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock).call(
                "_run_checks", 120, root=directory, checks=checks, inputs={}, blocked=[], parallel=[])
            self.assertEqual([(item["name"], item["status"], item.get("reason")) for item in results],
                             [("cpu", "passed", None), ("one-gpu-a", "passed", None),
                              ("twelve-gpus", "not_run", "no_gpu_within_wait_limit"), ("one-gpu-b", "passed", None)])
            self.assertEqual([[part for part in argv if part.startswith(("--partition", "--gpus"))] for argv in scheduler.ran("sbatch")],
                             [["--partition=cpu"], ["--partition=gpu", "--gpus=1"], ["--partition=gpu", "--gpus=12"],
                              ["--partition=gpu", "--gpus=1"]])

    def test_a_matrix_that_got_no_gpus_is_sent_again_without_the_checks_that_asked_for_the_most(self):
        # The knockout matrix is one batch. Where it got no GPUs, the checks that declared the most are left
        # out and it goes out again, so a check that declares one keeps its knockouts beside one that declares
        # four (review F-2); a few times at most, and the last time without any check that declares GPUs.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            job = Path(directory)
            (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "slurm", "confirmed": True,
                                                                "node": HERE}))
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0}}
            checks = {check["name"]: check for check in (passing("cpu"), passing("one", gpus=1), passing("two", gpus=2),
                                                         passing("four", gpus=4), passing("eight", gpus=8))}
            results = {name: {"name": name, "status": "passed", "exit_code": 0, "duration_seconds": 1.0} for name in checks}

            def remote(has):
                asked = []

                class Remote(SlurmExecutor):
                    """A node executor whose scheduler starts a matrix that asks for ``has`` GPUs at most."""

                    def batch_seconds(self, seconds, measured=None):
                        return 3600

                    def call(self, function, seconds, **arguments):
                        wanted = self._gpus({"function": function, "arguments": arguments})
                        asked.append(wanted)
                        if wanted > has:
                            raise check_executor._NotStarted("the batch did not start within 1200 s in the queue",
                                                             cause=check_executor.QUEUE_LIMIT)
                        return {"ran": sorted(name for name, row in arguments["results"].items() if row["status"] == "passed")}
                return Remote(config, command=unreachable), asked
            plan = {"selection": {"kept": []}, "capabilities": [], "checks": {"retained": []}}
            policy = {"knockout_scope": "all", "max_workers": 1, "light_seconds": 60}

            def matrix(has):
                executor, asked = remote(has)
                with patch.object(check_executor, "remote", return_value=executor):
                    return leaf_test_validity._knockouts(Path("/nowhere"), plan, checks, results, {}, {}, policy,
                                                         time.monotonic() + 3600), asked
            # Nodes with two GPUs: the checks that declare eight and then four are left out, the rest is knocked out.
            self.assertEqual(matrix(2), ({"ran": ["cpu", "one", "two"]}, [8, 4, 2]))
            # No GPU at all: three times at most; the third leaves out every check that declares GPUs.
            self.assertEqual(leaf_test_validity.WITHOUT_GPU_TRIES, 3)
            self.assertEqual(matrix(0), ({"ran": ["cpu"]}, [8, 4, 2, 0]))
            self.assertEqual(matrix(8), ({"ran": ["cpu", "eight", "four", "one", "two"]}, [8]))
            # Where every batch that needs GPUs asks for four at least (gpu_minimum), the checks that declare one,
            # two and four all make the matrix ask for four: leaving out the one that declares the most would
            # send the same request again, so they are left out together.
            config["check_executor"]["gpu_minimum"] = 4
            self.assertEqual(matrix(0), ({"ran": ["cpu"]}, [8, 4, 0]))
            self.assertEqual(matrix(4), ({"ran": ["cpu", "four", "one", "two"]}, [8, 4]))

    def test_the_form_of_a_request_for_gpus_and_the_fewest_a_batch_asks_for_are_the_owners_to_say(self):
        # The first real run with GPU checks, on a site whose client refuses the job-scoped --gpus=N (its filter
        # names --gpus-per-node=N and --gres=gpu:N) and whose GPU partition gives a job whole nodes of four
        # (fewer are refused as QOSMinGRES). Before: a batch could only write --gpus=N, for the number its
        # checks declare, so no batch of GPU checks could start there. And the filter's refusal, which says
        # "temporarily disabled" and names --gres, read as a submission the scheduler left open (looked for by
        # the batch's name for minutes, sent three times), and as "no GPU" where it was taken for an answer.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            job, told = Path(directory), []
            state = {"kind": "slurm", "requested": "slurm", "confirmed": True, "node": HERE}
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0}}
            checks = [passing("a"), passing("g", gpus=1), passing("h", gpus=2), passing("b"), passing("k", gpus=8)]

            def executor(scheduler, **settings):
                (job / check_executor.STATE).write_text(json.dumps(state))
                clock = Clock()
                return SlurmExecutor({**config, "check_executor": normalize({**config["check_executor"], **settings})},
                                     command=scheduler, sleep=clock.sleep, clock=clock)

            def run(scheduler, checks=checks, **settings):
                del told[:]
                with check_executor.told(config, lambda state, **facts: told.append((state, facts))):
                    return executor(scheduler, **settings).call("_run_checks", 60, root=directory, checks=checks,
                                                                 inputs={}, blocked=[], parallel=[])

            def requests(scheduler):
                return [[part for part in argv if part.startswith(("--gpus", "--gres"))] for argv in scheduler.ran("sbatch")]

            # The settings: one of three forms, and a number of GPUs.
            self.assertLessEqual({"gpu_request", "gpu_minimum"}, check_executor.OPTIONS)
            self.assertEqual([check_executor.gpu_option(found, 2) for found in (
                {}, {"gpu_request": "gpus"}, {"gpu_request": "gpus-per-node"}, {"gpu_request": "gres"})],
                ["--gpus=2", "--gpus=2", "--gpus-per-node=2", "--gres=gpu:2"])
            for wrong in ({"gpu_request": "per-node"}, {"gpu_request": 1}, {"gpu_minimum": 0}, {"gpu_minimum": 65},
                          {"gpu_minimum": "4"}, {"gpu_minimum": True}):
                with self.assertRaises(ValueError, msg=wrong):
                    normalize({"kind": "slurm", **wrong})
            # 1. The form. As a batch writes it without the setting, the site's filter refuses it. That is the
            # scheduler's answer: the job stops for its owner with those words at the first batch that asks for
            # GPUs, which was sent once; nothing is "not run for want of a GPU", and nothing is looked for.
            for site in (WholeNodes(), WholeNodes(trailer=True)):
                with self.assertRaises(CheckExecutorUnavailable) as stopped:
                    run(site)
                self.assertEqual((stopped.exception.cause, stopped.exception.asked, [name for name, _ in told]),
                                 (check_executor.REFUSED, {"gpus": 1, "check": "g", "declared": 1}, []))
                self.assertIn("set N to the GPUs needed on each node with --gpus-per-node=N (or --gres=gpu[:TYPE]:N)",
                              str(stopped.exception))
                self.assertEqual((requests(site), site.ran("squeue")), ([[], ["--gpus=1"]], []))
            # The other two forms are written where the owner names one, by every kind of batch: a run of the
            # owner's checks, a trial's, a measurement on a GPU, the probe of a job whose every batch asks for one.
            refusing = Scheduler(refuse=True)
            for form, written in (("gpus-per-node", "--gpus-per-node="), ("gres", "--gres=gpu:")):
                sender = executor(refusing, gpu_request=form, gpus=1)
                for send in (lambda: sender.call("run_each", 60, root=directory, checks=[passing("h", gpus=2)], stop=[0]),
                             lambda: sender.call("trial_items", 60, root=directory, checks=[passing("h", gpus=2)], limit=60),
                             lambda: sender._submit({"function": "measure", "arguments": {"files": [{"device": "gpu"}]}}, 60),
                             lambda: sender._submit({"function": "probe", "arguments": {}}, 60, probe=True)):
                    with self.assertRaises(CheckExecutorUnavailable):
                        send()
                self.assertEqual(requests(refusing)[-4:], [[written + "2"], [written + "2"], [written + "1"], [written + "1"]])
            # 2. The fewest. In a form the site takes, a batch that asks for the one GPU its check declares is
            # refused as against the site's policy: also the scheduler's answer, and no want of GPUs.
            site = WholeNodes()
            with self.assertRaises(CheckExecutorUnavailable) as stopped:
                run(site, gpu_request="gres")
            self.assertEqual((stopped.exception.cause, stopped.exception.asked, [name for name, _ in told]),
                             (check_executor.REFUSED, {"gpus": 1, "check": "g", "declared": 1}, []))
            self.assertIn("QOSMinGRES", str(stopped.exception))
            self.assertEqual(requests(site), [[], ["--gres=gpu:1"]])
            # With the least a batch that needs GPUs asks for, the checks that declare one and two ask for four,
            # in one batch (each would ask for the same); the batches without GPUs ask for none; the check that
            # declares eight asks for eight, which no node has, and is the only one that did not run.
            for form, written in (("gpus-per-node", "--gpus-per-node="), ("gres", "--gres=gpu:")):
                site = WholeNodes()
                results = run(site, gpu_request=form, gpu_minimum=4)
                self.assertEqual([(item["name"], item["status"], item.get("reason")) for item in results],
                                 [("a", "passed", None), ("g", "passed", None), ("h", "passed", None), ("b", "passed", None),
                                  ("k", "not_run", "no_gpu_within_wait_limit")])
                self.assertEqual(requests(site), [[], [written + "4"], [], [written + "8"]])
                [(_, facts)] = [item for item in told if item[0] == "gpus_not_had"]
                self.assertEqual((facts["gpus"], facts["check"], facts["declared"]), (8, "k", 8))
            self.assertEqual(SlurmExecutor._by_need("_run_checks", {"checks": checks}, 4), [[0], [1, 2], [3], [4]])
            self.assertEqual(SlurmExecutor._by_need("_run_checks", {"checks": checks}), [[0], [1], [2], [3], [4]])
            # What each kind of batch asks for with it: nothing where it asks for nothing (checks without GPUs,
            # the probe), four where it asks for fewer, its own number where that is more; and four for every
            # batch, the probe too, where the owner's gpus asks every batch for one.
            batch = lambda *checks: {"function": "_run_checks", "arguments": {"checks": list(checks)}}
            measure = {"function": "measure", "arguments": {"files": [{"device": "gpu"}]}}
            least = executor(Scheduler(), gpu_minimum=4)
            self.assertEqual([least._gpus(batch(passing("a"))), least._gpus(batch(passing("g", gpus=1))),
                              least._gpus(batch(passing("k", gpus=8))), least._gpus({}, probe=True), least._gpus(measure)],
                             [0, 4, 8, 0, 4])
            every = executor(Scheduler(), gpu_minimum=4, gpus=1)
            self.assertEqual((every._gpus(batch(passing("a"))), every._gpus({}, probe=True)), (4, 4))
            # What a designed file may ask for stays what a check may declare, not the least a batch asks for.
            declared = {**config, "manifest": {"checks": [passing("h", gpus=2)]}}
            self.assertEqual(check_executor.check_gpus({**declared, "check_executor": {"kind": "slurm", "gpu_minimum": 4}}), 2)
            self.assertEqual(check_executor.check_gpus(
                {**config, "check_executor": {"kind": "slurm", "gpu_partition": "gpu", "gpu_minimum": 4}}), 1)
            # A batch that asked for that least and got none: a check that declares one would ask for as many,
            # so one is what the job could not have, and a designed file is offered none.
            starved = run(NoGpus(), [passing("g", gpus=1), passing("h", gpus=2)], gpu_minimum=4)
            self.assertEqual([item.get("reason") for item in starved], ["no_gpu_within_wait_limit"] * 2)
            [(_, facts)] = [item for item in told if item[0] == "gpus_not_had"]
            self.assertEqual((facts["gpus"], facts["check"], facts["declared"]), (4, "h", 2))
            self.assertEqual(json.loads((job / check_executor.STATE).read_text())["gpus_not_had"], 1)
            self.assertEqual(check_executor.check_gpus({**declared, "check_executor": {"kind": "slurm", "gpu_minimum": 4}}), 0)

            # 3. A setting that is wrong for the site (review H-2). A refusal in the words of a want of GPUs is the
            # setting's where the setting made the request what it is: a minimum of eight on nodes of four made
            # every batch that needs a GPU ask for eight, the scheduler said that no node has that, and each
            # GPU check was "not run for want of a GPU" in a job that went on, though it runs with four. The
            # job stops with the scheduler's words, and nothing is kept as not had.
            def kept():
                return "gpus_not_had" in json.loads((job / check_executor.STATE).read_text())
            few = [passing("a"), passing("g", gpus=1), passing("b")]
            for settings, wrote in (({"gpu_request": "gres", "gpu_minimum": 8}, "--gres=gpu:8"),
                                    ({"gpu_request": "gpus-per-node", "gpu_minimum": 8}, "--gpus-per-node=8")):
                site = WholeNodes()
                with self.assertRaises(CheckExecutorUnavailable) as stopped:
                    run(site, few, **settings)
                self.assertEqual((stopped.exception.cause, stopped.exception.asked, [name for name, _ in told], kept()),
                                 (check_executor.REFUSED, {"gpus": 8, "check": "g", "declared": 1}, [], False))
                self.assertIn("Requested node configuration is not available", str(stopped.exception))
                self.assertEqual(requests(site), [[], [wrote]])
            # The owner's gpus is such a setting too: it made a batch of a check that declares one ask for eight.
            with self.assertRaises(CheckExecutorUnavailable) as stopped:
                run(NoGpus(refusing=True, most=4), [passing("g", gpus=1)], gpus=8)
            self.assertEqual((stopped.exception.cause, stopped.exception.asked, [name for name, _ in told], kept()),
                             (check_executor.REFUSED, {"gpus": 8, "check": "g", "declared": 1}, [], False))
            # A batch that asks for what its checks declare keeps its rule (the check that declares eight above,
            # and here one that declares as many as the minimum): not run, and the job goes on.
            site = WholeNodes()
            self.assertEqual([item["status"] for item in run(site, [passing("a"), passing("k", gpus=8)],
                                                             gpu_request="gres", gpu_minimum=8)], ["passed", "not_run"])
            self.assertEqual(([name for name, _ in told], kept()), (["gpus_not_had"], True))

            class Says(Scheduler):
                """Refuses every batch that asks for GPUs, in the words it is given."""

                def __init__(self, said):
                    super().__init__()
                    self.said = said

                def __call__(self, argv):
                    if argv[0] == "sbatch" and any(part.startswith(("--gpus", "--gres")) for part in argv):
                        self.calls.append(argv)
                        raise RuntimeError("Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: "
                                           + self.said)
                    return super().__call__(argv)
            # The form: a request the scheduler calls no valid specification is the form's where the owner named
            # one, and a partition without such a resource where the batch wrote the request as it always did.
            invalid = "Invalid generic resource (gres) specification"
            with self.assertRaises(CheckExecutorUnavailable) as stopped:
                run(Says(invalid), few, gpu_request="gres")
            self.assertEqual((stopped.exception.cause, [name for name, _ in told], kept()), (check_executor.REFUSED, [], False))
            self.assertEqual([item["status"] for item in run(Says(invalid), few)], ["passed", "not_run", "passed"])
            # The scheduler's own refusal of the job-scoped request, which gpu_request answers (review H-4): a
            # refusal, as the scheduler's library words it. Before: a failure of no cause, whose stop said
            # nothing of the setting.
            with self.assertRaises(CheckExecutorUnavailable) as stopped:
                run(Says("Requested GRES option unsupported by configured SelectType plugin"), few)
            self.assertEqual((stopped.exception.cause, stopped.exception.asked, [name for name, _ in told]),
                             (check_executor.REFUSED, {"gpus": 1, "check": "g", "declared": 1}, []))

    def test_a_batch_that_did_not_get_to_run_says_how_many_gpus_it_asked_for_and_which_check_declares_the_most(self):
        # A batch asks for as many GPUs as its most demanding check declares, so one check decides what
        # the whole batch waits for. Before: the error said that a batch did not start, and nothing of
        # what it had asked for; the owner of a job with dozens of checks could not tell which to change.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "_command", unreachable):
            os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; this test's scheduler is its own
            job, clock = Path(directory), Clock()
            (job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "slurm", "confirmed": True,
                                                                "node": HERE}))
            config = {"job_dir": str(job), "check_executor": {"kind": "slurm", "keep_alive": 0}}
            checks = {check["name"]: check for check in (passing("a"), passing("g", gpus=2), passing("h", gpus=8),
                                                         passing("i", gpus=8))}
            passed = {name: {"name": name, "status": "passed", "exit_code": 0} for name in checks}

            def matrix(scheduler, checks=checks, **settings):
                executor = SlurmExecutor({**config, "check_executor": {**config["check_executor"], **settings}},
                                         command=scheduler, sleep=clock.sleep, clock=clock)
                with self.assertRaises(CheckExecutorUnavailable) as stopped:
                    executor.call("knockouts", 10, root=directory, plan={}, checks=checks, results=passed, inputs={},
                                  snapshot={}, policy={}, budget=5.0)
                return stopped.exception
            for scheduler, cause in ((Scheduler(pending=True), check_executor.QUEUE_LIMIT),
                                     (Scheduler(refuse=True), check_executor.REFUSED),
                                     (Scheduler(lose_result=True), check_executor.NO_RESULT)):
                stopped = matrix(scheduler)
                self.assertIn("--gpus=8", scheduler.ran("sbatch")[0])
                # The first of those that declare as many, in the batch's order.
                self.assertEqual((stopped.cause, stopped.asked), (cause, {"gpus": 8, "check": "h", "declared": 8}))
            # The owner's setting asks for more than any check declares: both numbers are said.
            self.assertEqual(matrix(Scheduler(pending=True), gpus=16).asked, {"gpus": 16, "check": "h", "declared": 8})
            # No check of the batch declares any: the GPUs are the owner's, for every batch.
            self.assertEqual(matrix(Scheduler(pending=True), {"a": checks["a"]}, gpus=4).asked, {"gpus": 4})
            # A batch that asked for none says nothing of GPUs.
            self.assertIsNone(matrix(Scheduler(pending=True), {"a": checks["a"]}).asked)
            self.assertIsNone(CheckExecutorUnavailable("no scheduler").asked)


class NodeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.job, self.root = self.base / "job", self.base / "tree"
        self.job.mkdir()
        self.root.mkdir()
        # keep_alive 0: every batch a scheduler job of its own, whose mechanics these tests are about (ServingTests: the rest).
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "auto", "keep_alive": 0}}
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)  # the suite keeps every job local; these tests decide themselves
        found = patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"})
        found.start()
        self.addCleanup(found.stop)
        guard = patch.object(check_executor, "_command", unreachable)  # a test that needs one puts its scheduler here
        guard.start()
        self.addCleanup(guard.stop)

    def resolve(self, kind="slurm", requested="auto", **state):
        """The job has settled where its checks run (its probe ran on a node like this machine)."""
        (self.job / check_executor.STATE).write_text(json.dumps({"kind": kind, "requested": requested, "confirmed": kind == "slurm",
                                                                 "reason": "test", "node": HERE, **state}))

    def state(self):
        return json.loads((self.job / check_executor.STATE).read_text())

    def executor(self, scheduler, clock=None):
        clock = clock or Clock()
        return SlurmExecutor(self.config, command=scheduler, sleep=clock.sleep, clock=clock)

    def batches(self):
        return sorted((self.job / check_executor.BATCHES).iterdir())

    def test_a_batch_runs_on_the_node_with_the_workers_environment_and_returns_its_results(self):
        self.resolve()
        scheduler = Scheduler()
        checks = [passing("env", "import os, sys; sys.exit(0 if os.environ.get('NANOLIZE_TEST_MARK') == 'kept' else 3)"),
                  passing("fail", "raise SystemExit(5)")]
        with patch.dict(os.environ, {"NANOLIZE_TEST_MARK": "kept"}):
            node = self.executor(scheduler).call(
                "_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[])
            here = verification._run_checks(self.root, checks, {})
        self.assertEqual([(item["name"], item["status"], item["exit_code"]) for item in node],
                         [("env", "passed", 0), ("fail", "failed", 5)])
        self.assertEqual([(item["status"], item["exit_code"]) for item in node], [(item["status"], item["exit_code"]) for item in here])
        submitted = scheduler.ran("sbatch")[0]
        self.assertIn("--export=NIL", submitted)  # the node gets no login environment: the request carries the job's
        self.assertTrue(any(option.startswith("--time=") for option in submitted))
        self.assertEqual(self.state()["node"], HERE)

    def test_a_request_for_other_seeds_reaches_the_repeated_runs_on_the_node(self):
        # The trial of designed files asks that its repeated runs take other hash seeds (verification._run_checks'
        # ``vary``); the batch runs on a node, so the request has to arrive there with it.
        self.resolve()
        shown = passing("seed", "import os; print(os.environ['PYTHONHASHSEED'])", compare="output")

        def batch(**asked):
            result, = self.executor(Scheduler()).call(
                "_run_checks", 60, root=str(self.root), checks=[shown], inputs={}, blocked=[], parallel=[],
                repeat_output=True, **asked)
            return result["stdout"], result["stability"]

        with patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            plain, varied = batch(), batch(vary=True)
        self.assertEqual((plain[0], varied[0]), ("0\n", "0\n"))  # the first run is the result, under the default seed
        self.assertTrue(plain[1]["output_stable"])
        self.assertNotIn("hash_seeds", plain[1])
        self.assertEqual((varied[1]["hash_seeds"], varied[1]["output_stable"]), (["1"], False))

    def test_a_request_for_other_seeds_holds_on_a_node_that_runs_checks_beside_each_other(self):
        # A node with more than one worker settles a baseline's exit-compared checks in private copies, each
        # repeated there under the seed of its first run. Before: the batch of a trial of designed files went
        # that way too, so its request for other seeds reached no repeated run of a designed test file.
        self.resolve()
        self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, "workers": 3}
        checks = [ordered("first"), ordered("second")]

        def batch(**asked):
            results = self.executor(Scheduler()).call(
                "_run_checks", 60, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[],
                repeat_light=[3, 60], probe_copies=True, **asked)
            return [(item["status"], item.get("ran_in"), item["stability"]["exit_stable"], item["stability"].get("hash_seeds"))
                    for item in results]

        with patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            plain, varied = batch(), batch(vary=True)
        self.assertEqual(plain, [("passed", "copy", True, None)] * 2)  # the node runs three at once: a baseline's batch
        self.assertEqual(varied, [("passed", None, False, ["1", "2"])] * 2)  # the trial's: in the tree, under other seeds

    def test_a_check_has_the_same_environment_on_the_node_as_here(self):
        beside_the_tree(self)
        # Before: the batch script's PYTHONPATH replaced the worker's (a check that needed /deps/a
        # here found nothing on the node), the node's marker reached the checks, and the device the
        # scheduler assigned was dropped in favour of whatever the login machine had set.
        self.resolve()
        report = self.base / "seen.json"
        show = passing("show", "import json, os, pathlib\n"
                       f"pathlib.Path({str(report)!r}).write_text(json.dumps(dict(os.environ)))")
        scheduler = Scheduler(node={"CUDA_VISIBLE_DEVICES": "3", "SLURM_JOB_ID": "4711", "SLURM_CPUS_PER_TASK": "2"})
        with patch.dict(os.environ, {"PYTHONPATH": "/deps/a" + os.pathsep + "/deps/b", "CUDA_VISIBLE_DEVICES": "0,1",
                                     "SLURM_JOB_ID": "1", "SLURM_SUBMIT_HOST": "login", "NANOLIZE_TEST_MARK": "kept"}):
            verification._run_checks(self.root, [show], {})
            here = json.loads(report.read_text())
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[show], stop=None)
        node = json.loads(report.read_text())
        self.assertEqual((node["PYTHONPATH"], node["NANOLIZE_TEST_MARK"]), (here["PYTHONPATH"], "kept"))
        self.assertEqual(here["PYTHONPATH"], "/deps/a" + os.pathsep + "/deps/b")
        self.assertEqual((node["CUDA_VISIBLE_DEVICES"], node["SLURM_JOB_ID"]), ("3", "4711"))  # this allocation's, not the login's
        self.assertNotIn("SLURM_SUBMIT_HOST", node)
        self.assertEqual([name for name in node if name.startswith("NANOLIZE_CHECK")], [])
        # Nothing else differs: only what a scheduler sets for an allocation is the node's own.
        different = {name for name in set(here) | set(node) if here.get(name) != node.get(name)}
        self.assertEqual({name for name in different if not name.startswith("SLURM")} - {"PYTHONHASHSEED"}, {"CUDA_VISIBLE_DEVICES"})

    def test_the_owners_options_reach_the_scheduler(self):
        self.resolve()
        self.config["check_executor"] = {"kind": "slurm", "partition": "batch", "account": "team", "qos": "short", "cpus": 16,
                                         "memory_mb": 2048, "gpus": 1, "time_minutes": 45, "workers": 8,
                                         "constraint": "a100&ib", "keep_alive": 0}
        scheduler = Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        submitted = scheduler.ran("sbatch")[0]
        for option in ("--partition=batch", "--account=team", "--qos=short", "--cpus-per-task=16", "--mem=2048M", "--gpus=1",
                       "--time=45", "--nodes=1", "--constraint=a100&ib"):
            self.assertIn(option, submitted)
        self.assertEqual([option for option in submitted if option.startswith("--mem")], ["--mem=2048M"])  # the owner's alone

    def test_a_batch_names_its_memory_whatever_the_partition_gives_a_request_that_names_none(self):
        # Before: without the owner's memory_mb a request named no memory and was given the partition's
        # default (184 GB for four CPUs where this was met). It waited 42 minutes behind other jobs in a
        # queue that started the same batch within a second once it asked for 16 GB.
        self.assertEqual(check_executor.DEFAULT_MEMORY_MB, 32 * 1024)
        scheduler = Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        probe, batch = scheduler.ran("sbatch")
        for submitted in (probe, batch):  # the probe goes where the batches will go
            self.assertEqual([option for option in submitted if option.startswith("--mem")], ["--mem=32768M"])

    def test_the_probe_asks_for_what_a_batch_of_checks_without_gpus_asks_for(self):
        # It goes where those batches go, and the node it reports is the kind of node they run on. Before: it
        # asked for the most any check of the manifest declares, so a job one of whose checks declares more
        # GPUs than a node can give now never got past its probe.
        def asked(**settings):
            (self.job / check_executor.STATE).unlink(missing_ok=True)
            self.config["check_executor"] = {"kind": "auto", "keep_alive": 0, **settings}
            scheduler = Scheduler()
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("cpu")], stop=None)
            return [[option for option in argv if option.startswith(("--gpus", "--partition"))] for argv in scheduler.ran("sbatch")]
        # No check of the job declares a GPU: neither asks for one.
        self.assertEqual(asked(), [[], []])
        self.config["manifest"] = {"checks": [passing("cpu"), passing("gpu", gpus=12)]}
        # A check of the job declares GPUs: neither asks for one on its account, on one partition either.
        # That a check declares GPUs does not say that the partition refuses a job without one. (Review
        # F-8: for some hours both asked for one GPU there, queued for the GPU nodes of a partition that
        # has nodes without, and held a device.)
        self.assertEqual(asked(), [[], []])
        self.assertEqual(asked(partition="gpuq"), [["--partition=gpuq"]] * 2)
        self.config["manifest"] = {"checks": [passing("cpu")]}
        self.config["candidate_checks"] = [passing("deliver", gpus=2)]
        self.assertEqual(asked(), [[], []])
        # The owner's ``gpus`` is what says that every batch asks for some, with the number.
        self.assertEqual(asked(gpus=4), [["--gpus=4"], ["--gpus=4"]])
        # Two partitions: the probe and the checks that declare no GPU go to the job's own, and ask it for none.
        self.config["manifest"] = {"checks": [passing("cpu"), passing("gpu", gpus=12)]}
        self.assertEqual(asked(partition="cpu", gpu_partition="gpu"), [["--partition=cpu"], ["--partition=cpu"]])
        self.assertEqual(asked(partition="cpu", gpu_partition="gpu", gpus=1), [["--partition=cpu", "--gpus=1"]] * 2)

    def test_a_probe_that_did_not_get_to_run_says_the_gpus_it_asked_for_too(self):
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 0, "gpus": 2}
        self.config["manifest"] = {"checks": [passing("cpu"), passing("gpu", gpus=12)]}
        with self.assertRaises(CheckExecutorUnavailable) as stopped:
            self.executor(Scheduler(pending=True)).call("run_each", 10, root=str(self.root), checks=[passing("cpu")], stop=None)
        self.assertEqual(stopped.exception.asked, {"gpus": 2})  # the owner's, for every batch: no check's
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 0}
        with self.assertRaises(CheckExecutorUnavailable) as stopped:
            self.executor(Scheduler(pending=True)).call("run_each", 10, root=str(self.root), checks=[passing("cpu")], stop=None)
        self.assertIsNone(stopped.exception.asked)  # a probe that asked for none says nothing of GPUs

    def test_a_probe_that_did_not_start_is_no_batch_of_gpu_checks_that_got_none(self):
        # The probe is sent from inside the job's first batch where nothing settled the place before. It asks
        # for no GPU of a check's, so that it did not start says nothing of the GPUs of the checks behind it:
        # the job stops for its owner, as for any probe, and none of those checks is recorded as not run.
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 0}
        told = []
        for scheduler, words in ((Scheduler(pending=True), "did not start within 120 s"), (Scheduler(refuse=True), "invalid account")):
            with check_executor.told(self.config, lambda state, **facts: told.append(state)), \
                    self.assertRaisesRegex(CheckExecutorUnavailable, words) as stopped:
                self.executor(scheduler).call("_run_checks", 10, root=str(self.root), checks=[passing("g", gpus=2)],
                                              inputs={}, blocked=[], parallel=[])
            self.assertIs(stopped.exception.probe, True)
            self.assertEqual(([request["function"] for request in scheduler.requests], "gpus_not_had" in told),
                             (["probe"] if scheduler.pending else [], False))
            self.assertFalse((self.job / check_executor.STATE).exists())  # nothing decided: the next start asks again

    def test_a_batch_without_a_gpu_says_nothing_about_the_nodes_gpus(self):
        # The probe's node had two A100s; a later batch of CPU checks is given none. Before, that
        # alone would have read as another kind of node, and so as a changed environment.
        self.resolve(node={**HERE, "gpu": ["NVIDIA A100", "NVIDIA A100"]})
        check = passing("a")
        with check_executor.active(self.config):
            before = verification._environment(self.root, [check])
            self.executor(Scheduler()).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
            self.assertEqual(verification._environment(self.root, [check]), before)
        self.assertEqual(self.state()["node"]["gpu"], ["NVIDIA A100", "NVIDIA A100"])
        # Another CPU is another kind of node: the next observation says so.
        self.resolve(node={**HERE, "cpu": "some other model"})
        with check_executor.active(self.config):
            before = verification._environment(self.root, [check])
            self.executor(Scheduler()).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
            self.assertNotEqual(verification._environment(self.root, [check]), before)
        self.assertEqual(self.state()["node"], HERE)

    def test_only_the_owner_moves_a_jobs_checks_here_and_what_was_queued_is_cancelled(self):
        self.resolve()
        with self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted"):
            self.executor(Scheduler(refuse=True)).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual(self.state()["kind"], "slurm")  # the job itself never moves
        self.assertEqual(check_executor.saved_identity(self.config), {"kind": "slurm", "node": HERE})
        check_executor.move_local(self.config)
        state = self.state()
        self.assertEqual((state["kind"], state["moved_from"]), ("local", {"kind": "slurm", "node": HERE}))
        self.assertIn("moved here by the owner", state["reason"])
        self.assertIsNone(check_executor.saved_identity(self.config))
        self.assertIsNone(self.executor(Scheduler()).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None))
        with self.assertRaisesRegex(ValueError, "nothing to move"):
            check_executor.move_local(self.config)  # its checks already run here
        # Checks that need a GPU do not move to a machine without one.
        self.resolve()
        self.config["manifest"] = {"checks": [passing("gpu", gpus=1)]}
        with patch.object(check_executor, "gpu_here", return_value=False), self.assertRaisesRegex(ValueError, "need a GPU"):
            check_executor.move_local(self.config)
        self.assertEqual(self.state()["kind"], "slurm")

    def test_a_batch_asks_for_at_most_four_hours_unless_the_owner_says_more(self):
        # Before: 160 checks of 300 s, run four times, asked for 53 hours, which a partition refuses.
        self.resolve()
        scheduler = Scheduler()
        self.executor(scheduler).call("run_each", 4 * 160 * 300, root=str(self.root), checks=[passing("a")], stop=None)
        self.executor(scheduler).call("run_each", 600, root=str(self.root), checks=[passing("a")], stop=None)
        self.config["check_executor"] = {"kind": "auto", "time_minutes": 900, "keep_alive": 0}
        self.executor(scheduler).call("run_each", 600, root=str(self.root), checks=[passing("a")], stop=None)
        asked = [next(option for option in argv if option.startswith("--time=")) for argv in scheduler.ran("sbatch")]
        self.assertEqual(asked, ["--time=240", "--time=15", "--time=900"])
        # A batch the scheduler ended for its time says so, and what to set.
        with self.assertRaisesRegex(CheckExecutorUnavailable, r"ran out of the 900 minutes it asked for \(set check_executor time_minutes"):
            self.executor(Scheduler(lose_result=True, ended="TIMEOUT\n")).call(
                "run_each", 600, root=str(self.root), checks=[passing("a")], stop=None)

    def test_the_probe_settles_where_the_checks_run_before_any_check(self):
        scheduler = Scheduler()
        value = self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual([item["status"] for item in value], ["passed"])
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe", "run_each"])
        self.assertEqual((self.state()["kind"], self.state()["confirmed"], self.state()["node"]), ("slurm", True, HERE))
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe", "run_each", "run_each"])  # one probe a job

    def test_the_environment_is_the_same_before_and_after_the_first_batch(self):
        # Before: the node was written into the job's state after its first batch, so the baseline's
        # environment differed before and after its own checks and every such job ended unverified.
        check = passing("a")
        with check_executor.active(self.config), patch.object(check_executor, "_command", Scheduler()):
            before = verification._environment(self.root, [check])
            results = verification._run_checks(self.root, [check], {})
            after = verification._environment(self.root, [check])
        self.assertEqual(results[0]["status"], "passed")
        self.assertEqual(before, after)
        self.assertEqual(before["check_executor"], {"kind": "slurm", "node": HERE})

    def test_an_auto_job_whose_probe_fails_runs_its_checks_here_and_says_why(self):
        for scheduler, why in ((Scheduler(pending=True), "did not start within 120 s"), (Scheduler(refuse=True), "invalid account"),
                               (Scheduler(lose_result=True), "wrote no result"),
                               (Scheduler(pending=True, silent=True), "stopped answering")):
            with self.subTest(why=why):
                (self.job / check_executor.STATE).unlink(missing_ok=True)
                value = self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
                self.assertIsNone(value)  # the caller runs the batch here
                self.assertEqual((self.state()["kind"], self.state()["requested"]), ("local", "auto"))
                self.assertIn(why, self.state()["reason"])
                self.assertEqual([request["function"] for request in scheduler.requests], ["probe"] if not scheduler.refuse else [])
                # Whatever ended the wait, nothing is left in the queue: by its id, or by its name
                # when the submission itself failed (what the scheduler took of it is not assumed).
                [asked] = scheduler.ran("sbatch")
                name = next(part.split("=", 1)[1] for part in asked if part.startswith("--job-name="))
                self.assertEqual(scheduler.ran("scancel"), [["scancel", "--name=" + name] if scheduler.refuse else ["scancel", "4711"]])
        # With the job's tool running, the environment is this machine's from the start.
        check = passing("a")
        (self.job / check_executor.STATE).unlink()
        with check_executor.active(self.config), patch.object(check_executor, "_command", Scheduler(refuse=True)):
            before = verification._environment(self.root, [check])
            self.assertEqual(verification._run_checks(self.root, [check], {})[0]["status"], "passed")
            self.assertEqual(verification._environment(self.root, [check]), before)
        self.assertNotIn("check_executor", before)

    def test_a_job_on_nodes_or_one_that_asked_for_them_stops_instead_of_moving_its_checks(self):
        self.resolve()
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s"):  # ten times the probe's wait
            self.executor(Scheduler(pending=True)).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual(self.state()["kind"], "slurm")
        # An owner who asked for a node: the probe's failure stops the job, and nothing is recorded,
        # so the next start asks the scheduler again.
        (self.job / check_executor.STATE).unlink()
        self.config["check_executor"] = {"kind": "slurm", "keep_alive": 0}
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 120 s"):
            self.executor(Scheduler(pending=True)).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertFalse((self.job / check_executor.STATE).exists())

    def test_a_scheduler_that_does_not_answer_is_not_a_batch_that_ended(self):
        # Before: any failed squeue was read as "the job left the queue", the missing result raised
        # without a cancel, and the batch stayed queued for a tree the job had moved on from.
        self.resolve()
        scheduler = Scheduler(pending=True, silent=True)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "stopped answering"):
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        # Tolerated by time (before: five polls in a row, ten seconds of a scheduler that fails at once).
        # On this clock a poll takes a minute: the one after UNANSWERED_SECONDS of silence ends the wait.
        self.assertEqual(len(scheduler.ran("squeue")), int(check_executor.UNANSWERED_SECONDS // 60) + 2)
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "4711"]])
        # A job the scheduler says it no longer knows has ended: its result is read.
        class Forgotten(Scheduler):
            def __call__(self, argv):
                if argv[0] == "squeue":
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: squeue: slurm_load_jobs error: Invalid job id specified")
                return super().__call__(argv)
        value = self.executor(Forgotten()).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual([item["status"] for item in value], ["passed"])
        # A batch that ended without a result is cancelled all the same.
        lost = Scheduler(lose_result=True)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "wrote no result"):
            self.executor(lost).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual(lost.ran("scancel"), [["scancel", "4711"]])

    def test_a_result_the_node_wrote_is_read_though_this_machine_was_told_it_is_not_there(self):
        # A job's folder is on a network filesystem, and the node is another client of it. This
        # machine asked for result.json by its name every two seconds while the batch ran, and a
        # client that was once told "no such file" says so again until it reads the folder anew.
        # Before: after the scheduler said the batch had ended, five more questions by name within
        # ten seconds, then "the node wrote no result" for a result that had been there all along
        # (a real run: written at 20:26:18, given up at 20:26:32); an auto job then ran every
        # check of its whole life on the login machine, and a slurm job stopped for its owner.
        self.resolve()
        scheduler, clock = Late(), Steady()
        with Remembered() as client:
            value = self.executor(scheduler, clock).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual([item["status"] for item in value], ["passed"])
        self.assertEqual(len(scheduler.ran("squeue")), 2)  # running, then gone: the result was looked for after that
        self.assertLess(clock.now, 10)  # and seen at once, not after a wait
        self.assertEqual(scheduler.ran("scancel"), [])
        # A mount that reads nothing anew when a folder is opened shows the result once its view of
        # the folder is a minute old: the wait after the batch's end is longer than that.
        scheduler, clock = Late(), Steady()
        with Remembered(clock, stale=60):
            value = self.executor(scheduler, clock).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual([item["status"] for item in value], ["passed"])
        self.assertGreaterEqual(clock.now, 60)
        self.assertLessEqual(clock.now, 60 + 3 * check_executor.POLL_SECONDS)
        # The probe is a batch like any other: an auto job whose probe's result is hidden so stays on nodes.
        (self.job / check_executor.STATE).unlink()
        scheduler = Late()
        with Remembered():
            executor = self.executor(scheduler, Steady())
            self.assertEqual(check_executor.resolved(self.config, executor=executor)["kind"], "slurm")
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe"])

    def test_a_node_that_wrote_nothing_is_still_reported_after_the_longer_wait(self):
        self.resolve()
        lost, clock = Scheduler(lose_result=True), Steady()
        with self.assertRaisesRegex(CheckExecutorUnavailable, r"^the node wrote no result \(see check-batches/[0-9a-f]+/batch\.log\)$"):
            self.executor(lost, clock).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        # As long as a network filesystem may hide a result, and no longer than the constant says.
        self.assertGreaterEqual(clock.now, check_executor.RESULT_SECONDS)
        self.assertLess(clock.now, check_executor.RESULT_SECONDS + 2 * check_executor.POLL_SECONDS)
        self.assertGreater(check_executor.RESULT_SECONDS, 60)  # NFS shows a new file after 60 s at the latest (acdirmax)
        self.assertEqual(lost.ran("scancel"), [["scancel", "4711"]])

    def test_the_request_is_its_owners_alone_and_gone_when_the_batch_has_ended(self):
        # Before: the worker's whole environment, tokens included, stayed in every batch folder, readable by others.
        self.resolve()
        for scheduler in (Scheduler(), Scheduler(pending=True), Scheduler(lose_result=True)):
            try:
                with patch.dict(os.environ, {"NANOLIZE_TEST_TOKEN": "secret-value"}):
                    self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
            except CheckExecutorUnavailable:
                pass
            self.assertEqual([request["mode"] for request in scheduler.requests], [0o600])
            self.assertFalse(scheduler.requests[0]["path"].exists())
        kept = [path for path in self.job.rglob("*") if path.is_file() and b"secret-value" in path.read_bytes()]
        self.assertEqual(kept, [])
        # The batch whose result was read left no folder (a long job sends hundreds); the two that
        # failed keep their record and their log, and no one waits for them.
        self.assertEqual(len(self.batches()), 2)
        self.assertTrue(all(json.loads((batch / "job.json").read_text())["ended"] for batch in self.batches()))

    def test_a_batch_that_cannot_be_written_stops_the_job_and_leaves_no_request(self):
        # Before: an error while the batch's files were written (a quota) surfaced as a bare OSError
        # and left the request, with the worker's whole environment, where nothing ever removed it.
        self.resolve()
        scheduler, opened = Scheduler(), os.open

        def full(path, flags, mode=0o777, **options):
            if str(path).endswith("request.json"):
                opened(path, flags, mode, **options)  # the file is there, as after a write that ran out of room
                raise OSError(122, "Disk quota exceeded")
            return opened(path, flags, mode, **options)
        with patch.object(check_executor.os, "open", full), self.assertRaisesRegex(CheckExecutorUnavailable, "could not be written"):
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual(scheduler.ran("sbatch"), [])
        self.assertEqual([path.name for path in self.job.rglob("request.json")], [])

    def test_a_submission_that_was_interrupted_is_cancelled_by_its_name(self):
        # The operation is cancelled while sbatch runs: the scheduler may have taken the batch, and
        # its id never became known. Before: nothing cancelled it.
        self.resolve()

        class Interrupted(Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    self.calls.append(argv)
                    raise KeyboardInterrupt
                return super().__call__(argv)
        scheduler = Interrupted()
        with self.assertRaises(KeyboardInterrupt):
            self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        batch = self.batches()[-1]
        name = "nanolize-checks-" + batch.name
        self.assertIn("--job-name=" + name, scheduler.ran("sbatch")[0])
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "--name=" + name]])
        record = json.loads((batch / "job.json").read_text())
        self.assertEqual((record["name"], record.get("job_id"), record["ended"]), (name, None, True))
        self.assertFalse((batch / "request.json").exists())
        # A worker killed at that point leaves the same record without "ended": the job's next batch cancels by name.
        (batch / "job.json").write_text(json.dumps({"name": name, "pid": 2 ** 22 + 12345, "host": "another-login-node"}))
        later = Scheduler()
        self.executor(later).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual(later.ran("scancel"), [["scancel", "--name=" + name]])
        self.assertTrue(json.loads((batch / "job.json").read_text())["ended"])

    def test_an_owner_who_asked_for_gpus_for_every_batch_gets_no_checks_moved_to_a_machine_without_one(self):
        # check_executor gpus says every batch needs them, and no check says which: a probe that
        # fails does not move the job here, where its checks would fail on the original and be set
        # aside. (Checks that declare their own GPUs are the freeze's question instead: the next test.)
        self.config["check_executor"] = {"kind": "auto", "gpus": 1, "keep_alive": 0}
        with patch.object(check_executor, "gpu_here", return_value=False):
            with self.assertRaisesRegex(CheckExecutorUnavailable, "asks for GPUs.*did not start within 120 s"):
                self.executor(Scheduler(pending=True)).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertFalse((self.job / check_executor.STATE).exists())  # nothing decided: the next start asks again
        # Whatever else keeps the checks from a node leads to the same stop: no scheduler, no partition
        # that is up, the variable that keeps checks local. Before: only a failed probe did, and a
        # controller that was restarting when the job began settled it on this machine for good.
        ways = ({"detect": {"kind": "local", "reason": "no scheduler: sbatch not found"}},
                {"detect": {"kind": "local", "reason": "no partition is up"}},
                {"environment": "local"})
        for way in ways:
            with self.subTest(way=way), patch.object(check_executor, "gpu_here", return_value=False), \
                    patch.object(check_executor, "detect", return_value=way.get("detect", {"kind": "slurm", "reason": "test"})), \
                    patch.dict(os.environ, {check_executor.ENVIRONMENT: way["environment"]} if "environment" in way else {}):
                with self.assertRaisesRegex(CheckExecutorUnavailable, "asks for GPUs, which this machine has not"):
                    check_executor.resolved(self.config)
                self.assertFalse((self.job / check_executor.STATE).exists())
        with patch.object(check_executor, "gpu_here", return_value=True):
            self.assertIsNone(self.executor(Scheduler(pending=True)).call(
                "run_each", 10, root=str(self.root), checks=[passing("a")], stop=None))
        self.assertEqual(self.state()["kind"], "local")
        # A decision made before is held to the same. Before: a job that had settled here on a machine
        # with a GPU, and one that had settled on a node and is kept here by the variable, ran their
        # checks on a machine without one.
        with patch.object(check_executor, "gpu_here", return_value=False):
            with self.assertRaises(check_executor.NoGpuHere) as stopped:
                check_executor.resolved(self.config)
            # For the owner's message: why its checks would run here, and that the job had settled it.
            self.assertIn("fell back", stopped.exception.why)
            self.assertEqual(stopped.exception.settled, "local")
            with self.assertRaises(check_executor.NoGpuHere):  # asked as a job resumes, before it pays an author
                check_executor.held(self.config)
            self.resolve()  # settled on a node
            with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}), self.assertRaises(check_executor.NoGpuHere) as stopped:
                check_executor.resolved(self.config)
            self.assertEqual(stopped.exception.settled, "slurm")
            check_executor.held(self.config)  # without the variable: its node, and nothing to stop
            self.assertEqual(check_executor.resolved(self.config)["kind"], "slurm")
            self.assertEqual(self.state()["kind"], "slurm")  # and the job's own decision was not rewritten
            # A job that asks for no GPUs for every batch is not held to it.
            self.config["check_executor"] = {"kind": "auto", "keep_alive": 0}
            self.resolve(kind="local")
            self.assertEqual(check_executor.resolved(self.config)["kind"], "local")
            # A job that has settled nothing is not decided by the question a resume asks.
            self.config["check_executor"] = {"kind": "auto", "gpus": 1, "keep_alive": 0}
            (self.job / check_executor.STATE).unlink()
            with patch.object(check_executor, "detect", side_effect=AssertionError("a resume's question decides nothing")):
                check_executor.held(self.config)
            self.assertFalse((self.job / check_executor.STATE).exists())

    def test_checks_that_need_a_gpu_are_never_run_on_a_machine_without_one(self):
        # Before the executor: an auto job whose probe did not start in time ran every check here,
        # GPU checks included, where they could only fail. The probe's failure settles that the
        # checks run here; the job's freeze then names the checks that cannot (unrunnable) and
        # asks its owner, instead of running them or refusing the job for good.
        self.config["manifest"] = {"checks": [{"name": "cpu"}, {"name": "render", "gpus": 1}]}
        with patch.object(check_executor, "gpu_here", return_value=False):
            self.assertIsNone(self.executor(Scheduler(pending=True)).call(
                "run_each", 10, root=str(self.root), checks=[passing("a")], stop=None))
            self.assertEqual((self.state()["kind"], self.state()["requested"]), ("local", "auto"))
            self.assertIn("did not start within 120 s", self.state()["reason"])
            self.assertEqual(check_executor.unrunnable(self.config), ["render"])
        with patch.object(check_executor, "gpu_here", return_value=True):
            self.assertEqual(check_executor.unrunnable(self.config), [])

    def test_batches_a_killed_worker_left_are_cancelled(self):
        # Before: job.json was written and never read, so after a kill nothing took the batch out of the queue.
        self.resolve()
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        import socket
        def left(name, **record):
            folder = self.job / check_executor.BATCHES / name
            folder.mkdir(parents=True)
            (folder / "request.json").write_text("{}")
            (folder / "job.json").write_text(json.dumps({"host": socket.gethostname(), **record}))
            return folder
        orphan = left("orphan", job_id="900", pid=gone.pid)
        elsewhere = left("elsewhere", job_id="901", pid=1, host="another-login-node")
        waited = left("waited", job_id="902", pid=os.getppid())       # another live process waits for it
        ended = left("ended", job_id="903", pid=gone.pid, ended=True)
        broken = left("broken", job_id="rm -rf", pid=gone.pid)        # never a job id: nothing is run for it
        queued = Scheduler(pending=True)  # the scheduler still holds them
        with patch.object(check_executor, "_command", queued):
            check_executor.reap(self.config)
        self.assertEqual(sorted(queued.ran("scancel")), [["scancel", "900"], ["scancel", "901"]])
        self.assertTrue(json.loads((orphan / "job.json").read_text())["ended"])
        self.assertFalse((orphan / "request.json").exists())
        self.assertNotIn("ended", json.loads((waited / "job.json").read_text()))
        self.assertTrue((waited / "request.json").exists())
        self.assertNotIn("ended", json.loads((broken / "job.json").read_text()))

        def reopen():
            (orphan / "job.json").write_text(json.dumps({"host": socket.gethostname(), "job_id": "900", "pid": gone.pid}))
            (orphan / "request.json").write_text("{}")

        class Deaf(Scheduler):  # it lists the batch and does not take the cancel
            def __call__(self, argv):
                if argv[0] == "scancel":
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: scancel: Unable to contact slurm controller")
                return super().__call__(argv)
        # A cancel the scheduler did not take leaves the record open, so the batch is asked about again;
        # its request is gone all the same, and without it a batch that still starts runs nothing.
        reopen()
        deaf = Deaf(pending=True)
        with patch.object(check_executor, "_command", deaf):
            check_executor.reap(self.config)
        self.assertEqual(deaf.ran("scancel"), [["scancel", "900"]])
        self.assertNotIn("ended", json.loads((orphan / "job.json").read_text()))
        self.assertFalse((orphan / "request.json").exists())
        # A scheduler that does not answer says nothing about the batch: it stays open too.
        silent = Scheduler(pending=True, silent=True)
        with patch.object(check_executor, "_command", silent):
            check_executor.reap(self.config)
        self.assertEqual((silent.ran("scancel"), "ended" in json.loads((orphan / "job.json").read_text())), ([], False))
        # The next batch of the job asks again before it is sent. The scheduler no longer lists the
        # old batch: it has ended by itself, and nothing needs cancelling.
        scheduler = Scheduler()
        self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        self.assertEqual(scheduler.ran("scancel"), [])
        self.assertTrue(json.loads((orphan / "job.json").read_text())["ended"])

    def test_a_batch_whose_cancel_was_not_taken_stays_on_record(self):
        # A wait that ends while the scheduler is unreachable: before, the record said the batch had
        # ended, so nothing ever asked about it again and it stayed in the queue.
        self.resolve()

        class Unreachable(Scheduler):
            def __call__(self, argv):
                if argv[0] == "scancel":
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: scancel")
                return super().__call__(argv)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start"):
            self.executor(Unreachable(pending=True)).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None)
        left = self.batches()[-1]
        self.assertNotIn("ended", json.loads((left / "job.json").read_text()))
        self.assertFalse((left / "request.json").exists())
        later = Scheduler(pending=True)
        with patch.object(check_executor, "_command", later):
            check_executor.reap(self.config)
        self.assertEqual(later.ran("scancel"), [["scancel", json.loads((left / "job.json").read_text())["job_id"]]])
        self.assertTrue(json.loads((left / "job.json").read_text())["ended"])

    def test_a_cancel_runs_even_where_no_process_may_be_started_through_popen(self):
        # Before: a cancelled background operation refuses every Popen of its thread, scancel among
        # them, so the batch of the operation that was just cancelled stayed in the queue.
        tools = self.base / "bin"
        tools.mkdir()
        marker = self.base / "cancelled"
        (tools / "scancel").write_text("#!/bin/sh\necho \"$1\" > " + str(marker) + "\n")
        (tools / "scancel").chmod(0o755)

        class Refused(subprocess.Popen):
            def __init__(self, *args, **kwargs):
                raise execution.OperationCancelled("The operation was cancelled; it starts and waits for no process")

        # The scheduler's own command path, with no real scancel in reach: PATH holds the stand-in alone.
        with patch.dict(os.environ, {"PATH": str(tools)}), patch.object(subprocess, "Popen", Refused), \
                patch.object(check_executor, "_command", check_executor._REAL_COMMAND):
            SlurmExecutor(self.config)._cancel("4242")
        self.assertEqual(marker.read_text().strip(), "4242")

    def test_this_process_keeps_every_check_local_whatever_the_job_resolved(self):
        # Before: the variable was read when a job first decided, and ignored for a job whose state said slurm.
        self.resolve()
        saved = self.state()
        scheduler = Scheduler()
        os.environ[check_executor.ENVIRONMENT] = "local"
        with check_executor.active(self.config), patch.object(check_executor, "_command", scheduler):
            self.assertIsNone(check_executor.remote())
            self.assertIsNone(check_executor.identity())
            self.assertEqual(verification._run_checks(self.root, [passing("a")], {})[0]["status"], "passed")
            self.assertIsNone(self.executor(scheduler).call("run_each", 10, root=str(self.root), checks=[passing("a")], stop=None))
        self.assertEqual(scheduler.calls, [])
        self.assertEqual(self.state(), saved)  # the job's own decision is not rewritten
        # Nor is the variable written as the decision of a job that has not decided: before, a job
        # first touched under it stayed local in every later process, a slurm job included.
        for kind in ("auto", "slurm"):
            (self.job / check_executor.STATE).unlink(missing_ok=True)
            self.config["check_executor"] = {"kind": kind, "keep_alive": 0}
            with check_executor.active(self.config), patch.object(check_executor, "_command", scheduler):
                found = check_executor.resolved(self.config)
                self.assertIsNone(check_executor.remote())
            self.assertEqual((found["kind"], found["requested"], found["reason"]), ("local", kind, "NANOLIZE_CHECK_EXECUTOR=local"))
            self.assertFalse((self.job / check_executor.STATE).exists())
        self.assertEqual(scheduler.calls, [])

    def test_nothing_to_run_sends_nothing(self):
        self.resolve()
        scheduler = Scheduler()
        with check_executor.active(self.config), patch.object(check_executor, "_command", scheduler):
            self.assertEqual(verification.run_each(self.root, []), [])
            self.assertEqual(verification._run_checks(self.root, [], {}), [])
        self.assertEqual(scheduler.ran("sbatch"), [])

    def test_the_node_is_part_of_the_observed_environment_and_here_is_not(self):
        check = passing("a")
        with check_executor.active(self.config):
            self.resolve(kind="local")
            self.assertNotIn("check_executor", verification._environment(self.root, [check]))
            self.resolve(node={"machine": "aarch64", "system": "Linux", "python": "3.12.1"})
            self.assertEqual(verification._environment(self.root, [check])["check_executor"],
                             {"kind": "slurm", "node": {"machine": "aarch64", "system": "Linux", "python": "3.12.1"}})
            # A batch that ran on another kind of node than the probe's changes it: the next observation says so.
            SlurmExecutor(self.config, command=Scheduler()).call("run_each", 10, root=str(self.root), checks=[check], stop=None)
            self.assertEqual(verification._environment(self.root, [check])["check_executor"]["node"], HERE)
        self.assertNotIn("check_executor", verification._environment(self.root, [check]))  # no job's tool runs


class ServingTests(unittest.TestCase):
    """Change 4.3: consecutive batches share an allocation, which ends by itself when idle."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.job, self.root = self.base / "job", self.base / "tree"
        self.job.mkdir()
        self.root.mkdir()
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "auto", "keep_alive": 60}}
        self.scheduler = Scheduler()
        self.addCleanup(self.scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "POLL_SECONDS", 0.05),
                        patch.object(check_executor, "_command", self.scheduler),  # also for reap and move_local
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)
        (self.job / check_executor.STATE).write_text(json.dumps({"kind": "slurm", "requested": "auto", "confirmed": True,
                                                                 "reason": "test", "node": HERE}))

    def run_checks(self, *checks, seconds=10, **settings):
        self.config["check_executor"] = {**self.config["check_executor"], **settings}
        return SlurmExecutor(self.config, command=self.scheduler).call(
            "run_each", seconds, root=str(self.root), checks=list(checks) or [passing("a")], stop=None)

    def folders(self):
        return sorted((self.job / check_executor.BATCHES).iterdir())

    def test_consecutive_batches_wait_in_the_queue_once_and_each_runs_in_its_own_environment(self):
        script = "import os, sys; sys.exit(0 if os.environ.get('NANOLIZE_TEST_MARK') == sys.argv[1] else 3)"
        for mark in ("first", "second", "third"):
            check = {**passing("env"), "argv": [sys.executable, "-c", script, mark]}
            with patch.dict(os.environ, {"NANOLIZE_TEST_MARK": mark}):
                self.assertEqual([item["status"] for item in self.run_checks(check)], ["passed"], mark)
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1)  # before: three jobs, three waits
        [allocation] = self.folders()
        self.assertEqual(self.scheduler.served(allocation), ["run_each"] * 3)
        # No request stays, and what was sent was its owner's alone.
        self.assertEqual([path for path in allocation.rglob("request.json")], [])
        self.assertEqual(list((allocation / "next").iterdir()), [])
        self.assertEqual(self.scheduler.ran("scancel"), [])
        self.assertTrue(json.loads((allocation / "job.json").read_text())["serving"])

    def test_the_answer_of_a_served_batch_is_read_though_this_machine_was_told_it_is_not_there(self):
        # An allocation answers each of the job's next batches in a folder of its own, on the same
        # network filesystem, and this machine asks for the answer while the node runs the batch.
        # Before: by its name, so a client that remembers "no such file" did not see the answer
        # while the allocation lived; the batch waited until the allocation had idled out, and
        # then it was "the allocation ended while the batch ran" or one more wait in the queue.
        slow = {**passing("slow"), "argv": [sys.executable, "-B", "-c", "import time; time.sleep(0.6)"]}
        self.assertEqual([item["status"] for item in self.run_checks(keep_alive=3)], ["passed"])
        with Remembered():
            self.assertEqual([item["status"] for item in self.run_checks(slow)], ["passed"])
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1)
        [allocation] = self.folders()
        self.assertEqual(self.scheduler.served(allocation), ["run_each"] * 2)

    def test_an_allocation_that_closed_is_seen_closed_though_this_machine_was_told_it_had_not(self):
        # The word that an allocation closed is a file the node writes, and this machine had asked
        # for it while the allocation lived.
        self.run_checks(keep_alive=1)
        [first] = self.folders()
        job, process = next(iter(self.scheduler.serving.items()))
        executor = SlurmExecutor(self.config, command=self.scheduler)
        with Remembered():
            self.assertEqual(executor._servers(0), [(first, job)])  # it lives: it has not closed
            process.wait(timeout=30)  # idle for a second, a word that it closed, then gone
            # A request that was on its way when it closed: nothing of it ran, and the batch gets an
            # allocation of its own. Before: "the allocation ended while the batch ran", which stops the job.
            self.assertIsNone(executor._send((first, job), {"function": "probe"}, 10))
            self.assertEqual([item["status"] for item in self.run_checks(keep_alive=1)], ["passed"])
        self.assertEqual(len(self.scheduler.ran("sbatch")), 2)
        self.assertEqual(self.scheduler.ran("scancel"), [])

    def test_an_allocation_that_closed_idle_is_no_batch_ended_for_its_memory_whatever_the_scheduler_says_of_it(self):
        # An allocation that closed before it saw the request ran nothing of it, and the batch gets an
        # allocation of its own. A scheduler that shows that allocation as OUT_OF_MEMORY (it ended one
        # process of an earlier batch in it) says nothing of this batch: taken for its end, the batch
        # would be sent with half its checks at once, or stop the job, for memory it never held.
        self.run_checks(keep_alive=1)
        [first] = self.folders()
        job, process = next(iter(self.scheduler.serving.items()))

        def scheduler(argv):
            """The suite's scheduler, which says of an allocation it no longer runs that memory ended it."""
            said = self.scheduler(argv)
            return "OUT_OF_MEMORY\n" if argv[0] == "squeue" and said == "" else said
        executor = SlurmExecutor(self.config, command=scheduler)
        process.wait(timeout=30)  # idle for a second, a word that it closed, then gone
        self.assertEqual((executor._state(job), (first / "closed").is_file()), ("OUT_OF_MEMORY", True))
        self.assertIsNone(executor._send((first, job), {"function": "probe"}, 10))
        self.assertEqual(self.scheduler.ran("scancel"), [])

    def test_an_allocation_never_asks_for_more_time_than_its_partition_allows(self):
        # Twice the first batch's time may be more than a partition lets a job run, where the batch
        # alone fits: such a request is refused, or waits in the queue for good. The limit is read
        # once, with the partitions.
        state = self.job / check_executor.STATE
        state.write_text(json.dumps({**json.loads(state.read_text()), "time_limit_minutes": 10}))
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        [submitted] = self.scheduler.ran("sbatch")
        self.assertIn("--time=10", submitted)  # not 13: twice the batch's 6 minutes and a minute to stay
        [allocation] = self.folders()
        self.assertTrue((allocation / "batch.sh").read_text().rstrip().endswith(" 60 600"))  # its life is what it was given
        # A partition that allows less than the batch itself needs: the batch asks for its own time, as before.
        state.write_text(json.dumps({**json.loads(state.read_text()), "time_limit_minutes": 3}))
        self.scheduler.stop()
        self.run_checks(keep_alive=59)
        self.assertIn("--time=6", self.scheduler.ran("sbatch")[-1])

    def test_a_submission_whose_outcome_is_not_known_is_never_alive_twice(self):
        # sbatch ran into its limit every time: whether the scheduler took a batch is not known. Before:
        # one submission, one cancel by its name, sent at once (which a scheduler that registers the job a
        # moment later does not apply to it), and the job paused. Now the scheduler is asked for a job of
        # the batch's name first, the name is cancelled when it shows none, and only then the request goes
        # out again, as another batch: SUBMISSIONS in all, and then the job stops as it did.
        class Refusing(Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command timed out: sbatch")
                return super().__call__(argv)
        self.scheduler.stop()
        self.scheduler = Refusing()
        with patch.object(check_executor, "RECONCILE_SECONDS", 0.2), patch.object(check_executor, "RESUBMIT_SECONDS", 0.01), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted") as raised:
            self.run_checks(keep_alive=58)
        self.assertEqual(raised.exception.cause, check_executor.UNANSWERED)
        names = [next(part.split("=", 1)[1] for part in asked if part.startswith("--job-name="))
                 for asked in self.scheduler.ran("sbatch")]
        self.assertEqual((len(names), len(set(names))), (check_executor.SUBMISSIONS, check_executor.SUBMISSIONS))
        # Each name was asked for, then cancelled, before the next submission: in that order.
        order = [(argv[0], next((part.split("=", 1)[1] for part in argv if part.startswith(("--job-name=", "--name="))), None))
                 for argv in self.scheduler.calls if argv[0] in ("sbatch", "scancel")]
        self.assertEqual(order, [step for name in names for step in (("sbatch", name), ("scancel", name))])
        for name in names:
            self.assertIn(["squeue", "--noheader", "--name=" + name, "--states=all", "--format=%i"], self.scheduler.calls)
        # Nothing of the three batches is left: no request, and each record is closed.
        self.assertEqual(list((self.job / check_executor.BATCHES).rglob("request.json")), [])
        self.assertTrue(all(json.loads((folder / "job.json").read_text())["ended"] for folder in self.folders()))

    def failing(self, message, above=8):
        """A scheduler whose sbatch fails with ``message`` whenever more than ``above`` minutes are asked for."""
        class Capped(Scheduler):
            def __call__(self, argv):
                minutes = next((int(part.split("=", 1)[1]) for part in argv if part.startswith("--time=")), 0)
                if argv[0] == "sbatch" and minutes > above:
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: sbatch: " + message)
                return super().__call__(argv)
        self.scheduler.stop()
        self.scheduler = Capped()
        return self.scheduler

    def test_a_failed_submission_is_sent_again_only_when_the_scheduler_says_the_time_is_not_allowed(self):
        # sbatch also fails when its answer was lost ("Socket timed out on send/recv operation") while
        # the scheduler took the job: a second submission of the same batch then means two allocations
        # on one folder. (For one commit every failure of the command was read as "the scheduler took
        # nothing".) So the same batch is asked for again only after the scheduler said the time is not
        # allowed. A refusal it states for anything else is raised at once, with one cancel by the name.
        # What leaves the outcome open is another matter: the batch is looked for by its name, and its
        # request goes out again only as another batch, after that name was cancelled.
        for index, (message, cause) in enumerate((
                ("error: Batch job submission failed: Socket timed out on send/recv operation", check_executor.UNANSWERED),
                ("error: Batch job submission failed: Invalid account or account/partition combination specified",
                 check_executor.REFUSED),
                ("error: Batch job submission failed: Invalid partition name specified", check_executor.REFUSED),
                ("error: Batch job submission failed: Requested node configuration is not available", check_executor.REFUSED),
                ("error: Unable to contact slurm controller (connect failure)", check_executor.UNANSWERED))):
            with self.subTest(message=message):
                scheduler = self.failing(message)
                with patch.object(check_executor, "RECONCILE_SECONDS", 0.2), \
                        patch.object(check_executor, "RESUBMIT_SECONDS", 0.01), \
                        self.assertRaisesRegex(CheckExecutorUnavailable, "could not be submitted") as raised:
                    self.run_checks(keep_alive=50 + index)
                self.assertEqual(raised.exception.cause, cause)
                names = [next(part.split("=", 1)[1] for part in asked if part.startswith("--job-name="))
                         for asked in scheduler.ran("sbatch")]
                refused = cause == check_executor.REFUSED
                self.assertEqual(len(names), 1 if refused else check_executor.SUBMISSIONS)
                self.assertEqual(len(set(names)), len(names))  # never the same batch twice
                # Whatever it took goes. (A batch an earlier scheduler here left without an answer is
                # cancelled by its name once more, as the job's next submission asks: those are not this one's.)
                self.assertEqual([argv for argv in scheduler.ran("scancel") if argv[-1].split("=", 1)[-1] in names],
                                 [["scancel", "--name=" + name] for name in names])
                # A refusal is an answer: the scheduler is not asked whether it took the batch after all.
                self.assertEqual(any("--states=all" in argv for argv in scheduler.ran("squeue")), not refused)

    def test_an_allocation_the_scheduler_refuses_for_its_longer_time_asks_once_for_its_batchs_own(self):
        # A limit the partition does not show (an account's, a QOS's) refuses the allocation's longer
        # request where the batch alone fits. The scheduler answered that the time is not allowed, so
        # nothing of the first request exists: the batch asks once more, for its own time (before:
        # every such batch stopped the job).
        for index, message in enumerate((
                "error: Batch job submission failed: Requested time limit is invalid (missing or too long)",
                "error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, "
                "user's size and/or time limits)")):
            with self.subTest(message=message):
                self.failing(message)
                self.assertEqual([item["status"] for item in self.run_checks(keep_alive=60 - index)], ["passed"])
                first, second = self.scheduler.ran("sbatch")
                self.assertIn("--time=13", first)  # twice the batch's 6 minutes and a minute to stay
                self.assertIn("--time=6", second)
                self.assertEqual(first[-1], second[-1])  # the same batch, under the same name
                allocation = max(self.folders(), key=lambda folder: (folder / "batch.sh").stat().st_mtime)
                self.assertTrue((allocation / "batch.sh").read_text().rstrip().endswith(" %d 360" % (60 - index)))  # its life is what it was given
                self.assertEqual(self.scheduler.ran("scancel"), [])
        # The batch's own time refused as well: the job stops, nothing is asked a third time, and the
        # batch is cancelled by its name like every submission that failed.
        scheduler = self.failing("error: Batch job submission failed: Requested time limit is invalid (missing or too long)", above=0)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "time limit is invalid"):
            self.run_checks(keep_alive=57)
        first, second = scheduler.ran("sbatch")
        name = next(part.split("=", 1)[1] for part in second if part.startswith("--job-name="))
        self.assertEqual(scheduler.ran("scancel"), [["scancel", "--name=" + name]])

    def test_the_end_of_a_launch_ends_what_it_kept_with_one_cancel_each_and_no_question(self):
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])
        [allocation] = self.folders()
        job = json.loads((allocation / "job.json").read_text())["job_id"]
        # Another process's allocation is not this launch's to end.
        other = self.job / check_executor.BATCHES / "another-process"
        other.mkdir()
        (other / "job.json").write_text(json.dumps({"name": "x", "serving": True, "pid": os.getpid() + 1, "job_id": "9001",
                                                    "host": check_executor.socket.gethostname()}))
        asked = len(self.scheduler.calls)
        check_executor.release(self.config)
        self.assertEqual(self.scheduler.calls[asked:], [["scancel", job]])  # no squeue, and nothing for the other
        self.assertTrue(json.loads((allocation / "job.json").read_text())["ended"])
        self.assertNotIn("ended", json.loads((other / "job.json").read_text()))
        check_executor.release(self.config)  # nothing of this launch is left to end
        self.assertEqual(self.scheduler.calls[asked:], [["scancel", job]])

    def test_a_request_whose_process_ends_without_an_answer_is_answered_whatever_its_exit_status(self):
        # Before: only a process that failed was answered for; one that ended with status 0 and no
        # result left the job waiting until the allocation's time was up.
        from nanolize import check_worker

        class Done:
            returncode = 0

        folder = self.base / "unanswered"
        folder.mkdir()
        (folder / "request.json").write_text(json.dumps({"function": "probe", "arguments": {}}))
        with patch.object(check_worker.subprocess, "run", return_value=Done()):
            check_worker._serve_one(folder, 600)
        self.assertEqual(json.loads((folder / "result.json").read_text()),
                         {"failed": "the batch's process on the node ended without a result (exit 0)"})
        # A request the job has collected meanwhile (it removes the request with the answer) gets none.
        collected = self.base / "collected"
        collected.mkdir()
        (collected / "request.json").write_text(json.dumps({"function": "probe", "arguments": {}}))

        def gone(*arguments, **options):
            (collected / "request.json").unlink()
            return Done()
        with patch.object(check_worker.subprocess, "run", side_effect=gone):
            check_worker._serve_one(collected, 600)
        self.assertEqual(list(collected.iterdir()), [])

    def test_the_partitions_time_limit_is_read_with_the_partitions(self):
        self.assertEqual([check_executor._minutes_of(text) for text in ("30:00", "4:00:00", "1-00:00:00", "2-12:30:00",
                                                                        "infinite", "UNLIMITED", "n/a", "0:00")],
                         [30, 240, 1440, 3630, None, None, None, None])

    @unittest.skipIf(os.geteuid() == 0, "root writes into a read-only directory")
    def test_an_allocation_that_cannot_write_an_answer_ends_instead_of_serving_on(self):
        # Before: an answer that could not be written (a quota, a full disk) was dropped without a
        # word, the request counted as not yet served, and the node ran it again and again.
        from nanolize import check_worker
        folder = self.base / "request"
        folder.mkdir()
        check_worker._answer(folder, {"value": 1})
        self.assertEqual(json.loads((folder / "result.json").read_text()), {"value": 1})
        check_worker._answer(self.base / "collected-and-gone", {"value": 1})  # the job has it already: nothing to say
        locked = self.base / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        try:
            with self.assertRaises(check_worker.CannotAnswer):
                check_worker._answer(locked, {"value": 1})
            # The allocation that meets this ends, without saying that it closed.
            batch = self.base / "batch"
            (batch / "next").mkdir(parents=True)
            (batch / "request.json").write_text(json.dumps({"function": "probe", "arguments": {}, "environment": {}, "workers": 1}))
            batch.chmod(0o500)
            with self.assertRaises(SystemExit) as ended:
                check_worker.serve([str(batch), "60", "600"])
            self.assertEqual(ended.exception.code, 75)
            self.assertFalse((batch / "closed").exists())
        finally:
            locked.chmod(0o700)
            (self.base / "batch").chmod(0o700)

    def test_an_idle_allocation_ends_by_itself_and_the_next_batch_gets_a_new_one(self):
        self.run_checks(keep_alive=1)
        [first] = self.folders()
        process = next(iter(self.scheduler.serving.values()))
        process.wait(timeout=30)  # idle for a second, a word that it closed, then gone
        self.assertTrue((first / "closed").is_file())
        self.assertEqual([item["status"] for item in self.run_checks(keep_alive=1)], ["passed"])
        self.assertEqual(len(self.scheduler.ran("sbatch")), 2)
        self.assertEqual(self.scheduler.ran("scancel"), [])  # it ended by itself: nothing to cancel
        self.assertNotIn(first, self.folders())  # and its folder went once the job saw that

    def test_a_batch_that_needs_more_than_the_allocation_has_goes_to_one_of_its_own(self):
        # The first batch may take 10 s, so its allocation asked for 13 minutes: an hour's batch does not fit.
        self.run_checks()
        self.assertIn("--time=13", self.scheduler.ran("sbatch")[0])
        self.assertEqual([item["status"] for item in self.run_checks(seconds=3600)], ["passed"])
        self.assertEqual(len(self.scheduler.ran("sbatch")), 2)
        first, second = sorted(self.folders(), key=lambda path: path.stat().st_mtime)
        self.assertEqual((self.scheduler.served(first), self.scheduler.served(second)),
                         (["run_each", "run_each refused"], ["run_each"]))
        self.assertEqual(list((first / "next").iterdir()), [])  # the refused request did not stay either
        # More GPUs than it was given: not asked at all.
        before = len(self.scheduler.ran("sbatch"))
        self.run_checks(passing("render", gpus=2))
        self.assertEqual(len(self.scheduler.ran("sbatch")), before + 1)
        self.assertIn("--gpus=2", self.scheduler.ran("sbatch")[-1])
        self.run_checks(passing("cpu"))  # the one with GPUs takes a batch that needs none
        self.assertEqual(len(self.scheduler.ran("sbatch")), before + 1)

    def test_an_allocation_that_dies_or_a_batch_that_fails_there_stops_the_job_and_an_interrupt_ends_the_allocation(self):
        self.run_checks()
        [allocation] = self.folders()
        job, process = next(iter(self.scheduler.serving.items()))
        # The batch's process ends without a result: the node says so, and the allocation lives on.
        with patch.dict(os.environ, {"PYTHONPATH": "/nonexistent"}), \
                self.assertRaisesRegex(CheckExecutorUnavailable, "ended without a result|allocation ended"):
            SlurmExecutor(self.config, command=self.scheduler).call("no_such_function", 10, root=str(self.root))
        # An interrupt while a batch runs there ends the allocation: nothing of the job stays with the scheduler.
        self.run_checks()
        slow = {**passing("slow"), "argv": [sys.executable, "-c", "import time; time.sleep(60)"], "timeout": 120}
        executor = SlurmExecutor(self.config, command=self.scheduler)
        ticks = []

        def interrupt(seconds):
            ticks.append(seconds)
            if len(ticks) > 20:
                raise KeyboardInterrupt
            time.sleep(0.05)
        executor.sleep = interrupt
        with self.assertRaises(KeyboardInterrupt):
            executor.call("run_each", 120, root=str(self.root), checks=[slow], stop=None)
        self.assertIn(["scancel", sorted(self.scheduler.serving)[-1]], self.scheduler.ran("scancel"))
        self.assertTrue(all(process.poll() is not None for process in self.scheduler.serving.values()))
        self.assertEqual([path for path in (self.job / check_executor.BATCHES).rglob("request.json")], [])
        self.assertTrue(all(json.loads((folder / "job.json").read_text()).get("ended") for folder in self.folders()))

    def test_an_allocation_the_scheduler_ended_is_not_asked_and_one_that_ends_under_a_batch_stops_the_job(self):
        self.run_checks()
        job, process = next(iter(self.scheduler.serving.items()))
        os.killpg(process.pid, 9)  # the scheduler ended it (a preemption), without a word from it
        process.wait()
        self.assertEqual([item["status"] for item in self.run_checks()], ["passed"])  # a new allocation, no error
        self.assertEqual(len(self.scheduler.ran("sbatch")), 2)
        # One that ends while a batch runs there: no result, and nothing says the batch never started.
        slow = {**passing("slow"), "argv": [sys.executable, "-c", "import time; time.sleep(60)"], "timeout": 120}
        executor = SlurmExecutor(self.config, command=self.scheduler)
        ticks = []

        def kill(seconds):
            ticks.append(seconds)
            if len(ticks) == 10:
                for running in self.scheduler.serving.values():
                    if running.poll() is None:
                        os.killpg(running.pid, 9)
                        running.wait()
            time.sleep(0.05)
        executor.sleep = kill
        with self.assertRaisesRegex(CheckExecutorUnavailable, "the allocation ended while the batch ran"):
            executor.call("run_each", 120, root=str(self.root), checks=[slow], stop=None)

    def test_an_allocation_that_the_scheduler_ends_for_its_memory_under_a_batch_says_so(self):
        # Before: "the allocation ended while the batch ran (the batch ended out_of_memory; ...)", told as a
        # scheduler job that ended, with "Resume the job: the batch is sent again" as the advice.
        self.run_checks()  # an allocation that stays: 32768 MB, by its record
        slow = {**passing("slow"), "argv": [sys.executable, "-c", "import time; time.sleep(60)"], "timeout": 120}

        def scheduler(argv):
            """The suite's scheduler, which says of an allocation it no longer runs that memory ended it."""
            said = self.scheduler(argv)
            return "OUT_OF_MEMORY\n" if argv[0] == "squeue" and said == "" else said
        executor = SlurmExecutor(self.config, command=scheduler)
        ticks = []

        def kill(seconds):
            ticks.append(seconds)
            if len(ticks) == 10:
                for running in self.scheduler.serving.values():
                    if running.poll() is None:
                        os.killpg(running.pid, 9)
                        running.wait()
            time.sleep(0.05)
        executor.sleep = kill
        with self.assertRaises(CheckExecutorUnavailable) as raised:
            executor.call("run_each", 120, root=str(self.root), checks=[slow], stop=None)
        self.assertEqual(raised.exception.cause, check_executor.OUT_OF_MEMORY)
        # The owner's checks run one after another: nothing to halve, so no second request is made.
        self.assertRegex(str(raised.exception), r"^the scheduler ended the batch for its memory: its processes held more than the "
                                                r"32768 MB it had asked for, with its checks one at a time "
                                                r"\(see check-batches/[0-9a-f]+/batch\.log\)$")
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1)  # the batch got no allocation of its own after that

    def test_a_batch_whose_allocation_was_ended_for_its_memory_gets_one_of_its_own_with_half_the_checks_at_once(self):
        # The allocation that stayed took the batch and was ended for its memory under it. The batch is sent
        # once more, with half the checks at once and the memory that allocation had, which is more than the
        # batch would ask for itself: nothing waits for it any more, so the second request is a scheduler job
        # of its own.
        beside_the_tree(self)  # its checks keep a note beside the tree, for each other and for this test
        self.run_checks(workers=16)  # an allocation that stays: sixteen CPUs, 65536 MB by its record
        self.config["check_executor"] = {**self.config["check_executor"], "workers": 2}  # the batch's own: 32768 MB
        marker, over = self.base / "ran-before", self.base / "allocation-ended"
        # A check that does not end the first time it runs, wherever that is, until the allocation was ended.
        body = ("import pathlib, time\nmarker, over = pathlib.Path(%r), pathlib.Path(%r)\nfirst = not marker.exists()\n"
                "marker.write_text('x')\nwhile first and not over.exists():\n    time.sleep(0.05)\n" % (str(marker), str(over)))
        checks = [{**passing(name, body), "timeout": 120} for name in ("a", "b")]

        def scheduler(argv):
            """The suite's scheduler, which says of an allocation it no longer runs that memory ended it."""
            said = self.scheduler(argv)
            return "OUT_OF_MEMORY\n" if argv[0] == "squeue" and said == "" else said
        executor, told = SlurmExecutor(self.config, command=scheduler), []

        def kill(seconds):
            if marker.exists() and not over.exists():  # the batch runs in the allocation: the scheduler ends it
                for running in self.scheduler.serving.values():
                    if running.poll() is None:
                        os.killpg(running.pid, 9)
                        running.wait()
                over.write_text("x")
            time.sleep(0.05)
        executor.sleep = kill
        with check_executor.told(self.config, lambda state, **facts: told.append((state, facts))):
            value = executor.call("_run_checks", 240, root=str(self.root), checks=checks, inputs={}, blocked=[], parallel=[],
                                  repeat_light=[2, 60], probe_copies=True)
        self.assertEqual([item["status"] for item in value], ["passed", "passed"])
        self.assertEqual(told, [("halved", {"function": "_run_checks", "checks": 2, "memory_mb": 65536, "at_once": 2, "fewer": 1})])
        first, second = self.scheduler.ran("sbatch")  # the allocation that was ended, and the batch's own
        self.assertEqual([next(part for part in argv if part.startswith("--mem=")) for argv in (first, second)],
                         ["--mem=65536M", "--mem=65536M"])
        # One check at a time there: no copy, so the tree's own run is each check's result.
        self.assertEqual([item.get("ran_in") for item in value], [None, None])

    def test_a_job_that_leaves_the_scheduler_ends_its_allocation(self):
        self.run_checks()
        [process] = self.scheduler.serving.values()
        check_executor.reap(self.config)  # a recovery leaves what this process keeps for its next batch
        self.assertIsNone(process.poll())
        check_executor.move_local(self.config)  # the owner moves the checks here: the allocation goes
        process.wait(timeout=10)
        self.assertEqual(len(self.scheduler.ran("scancel")), 1)
        self.assertEqual(json.loads((self.job / check_executor.STATE).read_text())["kind"], "local")


# What a trial's fixture checks run: a script that passes, one whose import fails for a module that is not
# there, and a JUnit writer of which two cases are skipped with a reason (pytest's report of a test that wants a GPU).
CASES = ("import sys\nopen(sys.argv[-1], 'w').write('<testsuite><testcase classname=\"t\" name=\"cpu\"/>'"
         " + ''.join('<testcase classname=\"t\" name=\"gpu%d\"><skipped message=\"CUDA is not available\"/></testcase>' % n"
         " for n in (1, 2)) + '</testsuite>')\n")


class GpuOnly(Scheduler):
    """A scheduler whose partition takes no batch that asks for no GPU, in words no client knows."""

    def __call__(self, argv):
        if argv[0] == "sbatch" and not any(part.startswith("--gpus=") for part in argv):
            self.calls.append(argv)
            raise RuntimeError("Scheduler command failed: sbatch: error: this partition takes jobs that ask for GPUs only")
        return super().__call__(argv)


class GpuPolicy(Scheduler):
    """A scheduler that takes no request for GPUs as it is made, by its site's policy, and says so."""

    def __call__(self, argv):
        if argv[0] == "sbatch" and any(part.startswith("--gpus") for part in argv):
            self.calls.append(argv)
            raise RuntimeError("Scheduler command failed: sbatch: error: Batch job submission failed: Job violates "
                               "accounting/QOS policy (job submit limit, user's size and/or time limits)")
        return super().__call__(argv)


class GpuBusy(Scheduler):
    """A scheduler that takes a batch that asks for GPUs and does not start it: the nodes with GPUs are busy."""

    def __init__(self, **more):
        super().__init__(**more)
        self.waiting = set()

    def __call__(self, argv):
        if argv[0] == "sbatch" and any(part.startswith("--gpus") for part in argv):
            self.calls.append(argv)
            self.waiting.add(str(4710 + len(self.ran("sbatch"))))
            return max(self.waiting, key=int) + ";cluster\n"
        if argv[0] == "squeue" and next((part.split("=", 1)[1] for part in argv if part.startswith("--jobs=")), None) in self.waiting:
            self.calls.append(argv)
            return "PENDING\n"
        return super().__call__(argv)


class TrialTests(unittest.TestCase):
    """The trial of a plan's checks before a review is submitted (check_trial)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state = self.base / "repo", self.base / "state"
        for name, text in (("src/pkg/__init__.py", ""), ("src/pkg/core.py", "def run(value):\n    return value * 2\n"),
                           ("src/pkg/extra.py", "import nanolize_absent_dependency\n"),
                           ("src/pkg/devices.py", "DEVICES = 0\n"), ("scripts/run-tool.py", "print('tool')\n"),
                           ("tests/check_core.py", "from pkg.core import run\nassert run(2) == 4\nprint('core ok')\n"),
                           ("tests/check_extra.py", "import pkg.extra\n"), ("tests/check_devices.py", CASES)):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

        def check(name, script, capabilities, *more, **fields):
            return {"name": name, "argv": [sys.executable, "-B", "tests/" + script, *more], "env": {"PYTHONPATH": "src"},
                    "capabilities": capabilities, "timeout": 60, **fields}
        self.manifest = {
            "schema_version": 1, "name": "Trial fixture", "goal": "Keep everything",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "required": True,
                              "paths": ["src/pkg/__init__.py", "src/pkg/core.py"]},
                             {"id": "extra", "label": "Extra", "parent": "app", "paths": ["src/pkg/extra.py"]},
                             {"id": "devices", "label": "Devices", "parent": "app", "paths": ["src/pkg/devices.py"]},
                             {"id": "tool", "label": "Tool", "parent": "app", "paths": ["scripts/run-tool.py"]}],
            "checks": [check("core-test", "check_core.py", ["core"]), check("core-again", "check_core.py", ["core"]),
                       check("extra-test", "check_extra.py", ["extra"]),
                       check("devices-cases", "check_devices.py", ["devices", "tool"], "{junit_path}", gpus=1)]}
        from nanolize.capabilities import plan_capabilities
        self.plan = plan_capabilities(self.root, self.manifest, excluded=[])
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)  # these tests decide where a trial's checks run
        guard = patch.object(check_executor, "_command", unreachable)  # a test that needs a scheduler puts its own in
        guard.start()
        self.addCleanup(guard.stop)

    def trial(self, plan=None, **settings):
        from nanolize import check_trial
        return check_trial.run(self.root, plan or self.plan, allow_execution=True,
                               settings={"state_root": str(self.state), "run_seconds": 300, **settings})

    def planned(self, files, **manifest):
        """A plan of the fixture's repository with ``files`` committed beside its own and its manifest changed by ``manifest``."""
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "more"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        from nanolize.capabilities import plan_capabilities
        return plan_capabilities(self.root, {**self.manifest, **manifest}, excluded=[])

    def on_nodes(self, scheduler, clock=None):
        """The scheduler is found, and the trial's batches go to ``scheduler``; returns the job settings they had."""
        from nanolize import check_trial
        clock, configs = clock or Clock(), []

        def executor(config):
            configs.append(config)
            return SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock)
        for patcher in (patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}),
                        patch.object(check_trial, "_executor", executor)):
            patcher.start()
            self.addCleanup(patcher.stop)
        return configs

    def items(self, record):
        return {item["name"]: item for item in record["items"]}

    def test_a_trial_samples_one_import_probe_and_one_check_for_each_selected_capability(self):
        from nanolize import check_trial
        module = lambda name, roots=("src", ""): check_trial.module_of(name, roots, self.root)
        self.assertEqual([module(name) for name in ("src/pkg/core.py", "src/pkg/__init__.py", "scripts/run-tool.py",
                                                    "src/pkg/data.json", "setup.py", "src/pkg/__main__.py")],
                         ["pkg.core", "pkg", None, None, None, None])
        self.assertIsNone(module("src/pkg/core.py", ("",)))  # src is no package: nothing imports src.pkg.core
        (self.root / "top.py").write_text("")
        self.assertEqual((module("top.py"), module("tests/check_core.py")), ("top", None))  # a file in a root; no package
        checks, untried = check_trial.sample(self.plan, self.root)
        # A probe for each capability with a module, and its first check unless one sampled before covers it
        # (core-again never runs; devices-cases counts for tool as well). The probes run first.
        self.assertEqual([(item["kind"], item["name"]) for item in checks], [
            ("import_probe", "trial-import-core"), ("import_probe", "trial-import-extra"),
            ("import_probe", "trial-import-devices"), ("check", "core-test"), ("check", "extra-test"),
            ("check", "devices-cases")])
        self.assertEqual(untried, [{"kind": "import_probe", "name": "trial-import-tool", "capabilities": ["tool"],
                                    "outcome": "not_tried", "reason": "no_importable_module"}])
        probe = checks[0]
        # As the capability's own check imports, and audited: a module of the tree's namespace must come from the tree.
        self.assertEqual((probe["argv"][0], probe["argv"][1], probe["argv"][3:], probe["env"], probe["runtime"]["modules"]),
                         (sys.executable, "-c", ["pkg", "pkg.core"], {"PYTHONPATH": "src"}, ["pkg"]))
        self.assertEqual((probe["timeout"], probe["capabilities"]), (check_trial.PROBE_TIMEOUT, ["core"]))
        self.assertIn("{junit_path}", checks[-1]["argv"])
        with patch.object(check_trial, "MAX_SAMPLED", 2):
            few, left = check_trial.sample(self.plan, self.root)
        # The one check that declares a GPU is sampled beside what the limit allows: a job sends a batch for it.
        self.assertEqual(([item["name"] for item in few], sorted((item["name"], item["reason"]) for item in left)),
                         (["trial-import-core", "core-test", "devices-cases"], [
                             ("extra-test", "not_sampled"),
                             ("trial-import-devices", "not_sampled"), ("trial-import-extra", "not_sampled"),
                             ("trial-import-tool", "no_importable_module")]))
        without = json.loads(json.dumps(self.plan))
        for item in without["manifest"]["checks"]:
            item.pop("gpus", None)
        with patch.object(check_trial, "MAX_SAMPLED", 2):
            few, left = check_trial.sample(without, self.root)
        self.assertEqual([item["name"] for item in few], ["trial-import-core", "core-test"])
        self.assertEqual(next(item["capabilities"] for item in left if item["name"] == "devices-cases"), ["devices", "tool"])
        # A capability whose checks start no interpreter is probed by the one the caller names, or not at all.
        plan = json.loads(json.dumps(self.plan))
        for item in plan["manifest"]["checks"]:  # a check is sampled as a capture runs it: as the manifest declares it
            item["argv"][0] = "pytest"
        self.assertEqual({item["reason"] for item in check_trial.sample(plan, self.root)[1] if item["kind"] == "import_probe"},
                         {"no_interpreter", "no_importable_module"})
        named = check_trial.sample(plan, self.root, sys.executable)[0][0]
        self.assertEqual((named["name"], named["argv"][0], named["argv"][3:], named["env"]),
                         ("trial-import-core", sys.executable, ["pkg", "pkg.core"], {"PYTHONPATH": "src"}))
        # A probe runs where the capability's check runs, not only with its environment: outside the sandbox when the
        # check is, with the network when it has it, and with no more of the inherited environment than it keeps.
        plan = json.loads(json.dumps(self.plan))
        plan["manifest"]["checks"][0].update(sandbox="none", network=True, env_allowlist=["HOME", "PATH"])
        outside = check_trial.sample(plan, self.root)[0][0]
        self.assertEqual((outside["name"], outside["sandbox"], outside["network"], outside["env_allowlist"]),
                         ("trial-import-core", "none", True, ["HOME", "PATH"]))
        self.assertNotIn("sandbox", probe)
        # A capability without a check of its own imports as the plan's other checks do. Before: no probe at all under
        # a src layout ("no_importable_module"), for the very capabilities whose tests are still to be designed.
        plan = json.loads(json.dumps(self.plan))
        plan["checks"]["retained"] = [item for item in plan["checks"]["retained"] if item["name"] != "extra-test"]
        alone, left = check_trial.sample(plan, self.root)
        borrowed = next(item for item in alone if item["name"] == "trial-import-extra")
        self.assertEqual((borrowed["argv"][0], borrowed["argv"][3:], borrowed["env"], [item["name"] for item in left]),
                         (sys.executable, ["pkg.extra"], {"PYTHONPATH": "src"}, ["trial-import-tool"]))
        self.assertNotIn("extra-test", [item["name"] for item in alone])
        self.assertNotIn("gpus", next(item for item in checks if item["name"] == "trial-import-devices"))  # an import needs no device

    def test_a_trial_on_this_machine_says_what_does_not_import_what_was_skipped_and_what_each_item_took(self):
        from nanolize import check_trial
        record = self.trial()
        items = self.items(record)
        self.assertEqual({name: item["outcome"] for name, item in items.items()}, {
            "trial-import-core": "passed", "trial-import-extra": "failed", "trial-import-devices": "passed",
            "trial-import-tool": "not_tried", "core-test": "passed", "extra-test": "failed", "devices-cases": "not_tried"})
        self.assertEqual((record["status"], record["where"]["kind"], record["operation"]), ("partial", "local", "check_trial"))
        # A check that declares a GPU does not run on a machine without one, as in a job: not tried, no failure.
        self.assertEqual(items["devices-cases"]["reason"], "needs_gpu_here" if not check_executor.gpu_here() else None)
        if not check_executor.gpu_here():
            # Its two capabilities have no other check, so the trial tried every check of each: both are named as
            # beyond this machine's GPUs (the run tells the summary which checks each capability has).
            self.assertEqual((record["summary"]["capabilities_gpus_beyond"], record["summary"]["capabilities_not_known"]),
                             (["devices", "tool"], []))
        self.assertEqual(items["trial-import-extra"]["not_imported"], [
            {"module": "pkg.extra", "error": "ModuleNotFoundError", "missing": "nanolize_absent_dependency",
             "message": "No module named 'nanolize_absent_dependency'"}])
        self.assertEqual((items["trial-import-core"]["runtime_audit"], items["core-test"]["output_tail"]), ("passed", ["core ok"]))
        self.assertEqual((items["extra-test"]["status"], items["extra-test"]["missing_modules"], items["extra-test"]["import_errors"]),
                         ("failed", ["nanolize_absent_dependency"], 1))
        self.assertTrue(any("ModuleNotFoundError" in line for line in items["extra-test"]["output_tail"]))
        for name in ("trial-import-core", "core-test", "extra-test"):  # each measured in a process of its own
            self.assertGreater(items[name]["peak_rss_mb"], 1, name)
            self.assertGreater(items[name]["duration_seconds"], 0, name)
        summary = record["summary"]
        self.assertEqual({key: summary[key] for key in ("items", "passed", "failed", "not_tried", "missing_modules",
                                                         "checks_failed_for_missing_module", "modules_not_imported_count")},
                         {"items": 7, "passed": 3, "failed": 2, "not_tried": 2, "missing_modules": ["nanolize_absent_dependency"],
                          "checks_failed_for_missing_module": ["extra-test"], "modules_not_imported_count": 1})
        self.assertEqual(summary["modules_not_imported"][0]["capability"], "extra")
        self.assertEqual(summary["checks_without_runtime_audit"], 2)  # core-test and extra-test declare none
        self.assertEqual(summary["largest_peak_rss_mb"], max(item["peak_rss_mb"] for item in items.values() if "peak_rss_mb" in item))
        self.assertEqual(summary["batch_memory_mb"], 1024)  # twice the largest process, in whole gigabytes
        self.assertIn(summary["longest_item"], items)
        self.assertNotIn("gpu_less_batch", record)  # no scheduler: nothing to ask
        # The record is kept in the review's state, where no session of a job reads; the original was not touched.
        kept = self.state / "jobs" / "trials" / record["trial_id"]
        self.assertEqual(json.loads((kept / "trial.json").read_text()), record)
        self.assertEqual(record["record_path"], str(kept / "trial.json"))
        self.assertFalse((kept / "source").exists())  # the copy the items ran in is gone
        self.assertEqual(subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=self.root, capture_output=True,
                                        text=True, check=True).stdout, "")
        told = check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"])
        self.assertEqual((told["trial_id"], told["status"], told["where"], told["summary"], told["record_path"]),
                         (record["trial_id"], "partial", "local", summary, record["record_path"]))
        self.assertIsNone(check_trial.latest(self.state / "jobs", self.root, "0" * 40))  # another commit: no trial of it
        # Nor is it the trial of another manifest (other checks, other capabilities) of the same commit.
        self.assertEqual(check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"], self.plan["manifest_sha256"]), told)
        self.assertIsNone(check_trial.latest(self.state / "jobs", self.root, self.plan["git_head"], "0" * 64))
        # Where the job's checks run is asked of what a job asks about: the checkout too. Before: of the trial's
        # folder and its copy alone, so a checkout on this machine's own disk still sent the trial to a node.
        with patch.object(check_executor, "detect", return_value={"kind": "local", "reason": "asked"}) as asked, \
                patch.object(check_trial, "sample", return_value=([], [])):
            self.trial()
        self.assertIn(self.root, asked.call_args.args[1])
        self.assertIsNone(check_trial.latest(self.base / "nowhere", self.root, self.plan["git_head"]))

    def test_recipes_run_first_where_a_worker_runs_them_and_delivery_and_installation_checks_are_tried(self):
        python = [sys.executable, "-B", "-c"]
        record = self.trial(
            prepare_checks=[{"name": "build", "argv": [*python, "open('built.txt', 'w').write('x')"]},
                            {"name": "reads-job", "argv": [*python, "pass", "{job_dir}/plan.json"]},
                            {"name": "breaks", "argv": [*python, "import sys; print('no compiler'); sys.exit(3)"]},
                            {"name": "later", "argv": [*python, "pass"]}],
            candidate_checks=[{"name": "built", "argv": [*python, "import pathlib, sys; sys.exit(0 if pathlib.Path("
                                                                  "'built.txt').is_file() else 4)"]}],
            installation_checks=[{"name": "smoke", "argv": ["{python}", "-c", "print('installed')"], "timeout": 120},
                                 {"name": "broken", "argv": ["{python}", "-c", "raise SystemExit(2)"], "timeout": 120},
                                 {"name": "after", "argv": ["{python}", "-c", "pass"], "timeout": 120}])
        items = self.items(record)
        self.assertEqual([(item["kind"], item["name"], item["outcome"], item.get("reason")) for item in record["items"]
                          if item["kind"] in ("preparation", "delivery", "installation")], [
            ("preparation", "build", "passed", None), ("preparation", "reads-job", "not_tried", "names_job_file"),
            ("preparation", "breaks", "failed", None), ("preparation", "later", "not_tried", "earlier_step_failed"),
            # It passes only where the recipe ran: in the copy the trial's checks run in, never in the checkout.
            ("delivery", "built", "passed", None),
            ("installation", "smoke", "passed", None), ("installation", "broken", "failed", None),
            ("installation", "after", "not_tried", "earlier_step_failed")])
        self.assertEqual((items["breaks"]["exit_code"], items["breaks"]["output_tail"], items["smoke"]["output_tail"]),
                         (3, ["no compiler"], ["installed"]))
        self.assertFalse((self.root / "built.txt").exists())
        self.assertEqual([item["kind"] for item in record["items"]][1:3], ["preparation", "preparation"])  # before the checks

    def test_a_trial_sends_its_items_by_need_and_asks_once_whether_a_batch_without_gpus_is_taken(self):
        from nanolize import check_trial
        scheduler = GpuOnly(node={"NANOLIZE_TRIAL_NODE": "1"})
        configs = self.on_nodes(scheduler)
        setting = {"kind": "slurm", "partition": "gpu", "time_minutes": 240, "queue_timeout": 1800}
        record = self.trial(check_executor=setting)
        items = self.items(record)
        # As the job will send them: the items that declare no GPU are a batch that asks for none, which this
        # partition does not take, and the check that declares one is a batch of its own, which it takes. Before:
        # one batch for all of them that asked for the one GPU, so the trial ran what the job's batches could not.
        self.assertEqual({name: (item["outcome"], item.get("reason")) for name, item in items.items()}, {
            "trial-import-core": ("not_tried", "no_node"), "trial-import-extra": ("not_tried", "no_node"),
            "trial-import-devices": ("not_tried", "no_node"), "trial-import-tool": ("not_tried", "no_importable_module"),
            "core-test": ("not_tried", "no_node"), "extra-test": ("not_tried", "no_node"), "devices-cases": ("passed", None)})
        self.assertIn("GPUs only", items["core-test"]["message"])
        self.assertEqual((record["where"]["kind"], "node" in record["where"]), ("slurm", False))
        self.assertIn("GPUs only", record["where"]["unavailable"]["message"])
        # The cases that were skipped, with the reason their report states (what a baseline keeps as case_skips).
        self.assertEqual((items["devices-cases"]["cases"]["skipped"], items["devices-cases"]["gpus"], items["devices-cases"]["route"],
                          record["summary"]["skipped_cases"]),
                         (2, 1, "gpu", {"cases": 2, "checks": 1, "reasons": [{"reason": "CUDA is not available", "cases": 2}]}))
        self.assertGreater(items["devices-cases"]["peak_rss_mb"], 1)
        self.assertNotIn("route", items["core-test"])
        # The partition refused the empty batch that asked for no GPU, and the trial says so with its words.
        self.assertEqual((record["gpu_less_batch"]["status"], record["summary"]["gpu_less_batch"]), ("refused", "refused"))
        self.assertIn("this partition takes jobs that ask for GPUs only", record["gpu_less_batch"]["message"])
        empty, plain, batch = scheduler.ran("sbatch")
        self.assertFalse(any(part.startswith("--gpus") for part in [*empty, *plain]))
        self.assertIn("--gpus=1", batch)  # what the checks of that batch declare
        self.assertIn("--partition=gpu", batch)
        self.assertIn("--time=10", batch)  # the trial's own run time and five minutes, not the owner's time_minutes
        self.assertEqual([request["function"] for request in scheduler.requests], ["trial_items"])
        self.assertEqual(record["summary"]["gpu_route"], {"status": "accepted", "gpus": 1, "partition": "gpu", "batches": [
            {"gpus": 1, "items": 1, "status": "accepted", "asked": 1, "partition": "gpu", "node": HERE}]})
        # Each batch waits what is left of the trial's time in the queue: a job's later batch waits ten times its queue_timeout.
        self.assertEqual([(config["check_executor"]["queue_timeout"], config["check_executor"]["keep_alive"],
                           "time_minutes" in config["check_executor"]) for config in configs],
                         [(60, 0, False), *((config["check_executor"]["queue_timeout"], 0, False) for config in configs[1:])])
        self.assertEqual(len(configs), 3)
        self.assertLessEqual(max(config["check_executor"]["queue_timeout"] for config in configs), 60)
        # With the owner's word that every batch asks for a GPU, which the refusal asks for, all of them run.
        again, clock = GpuOnly(), Clock()
        with patch.object(check_trial, "_executor", lambda config: SlurmExecutor(config, command=again, sleep=clock.sleep, clock=clock)):
            record = self.trial(check_executor={**setting, "gpus": 1})
        self.assertEqual({name: item["outcome"] for name, item in self.items(record).items()}, {
            "trial-import-core": "passed", "trial-import-extra": "failed", "trial-import-devices": "passed",
            "trial-import-tool": "not_tried", "core-test": "passed", "extra-test": "failed", "devices-cases": "passed"})
        self.assertEqual((record["where"]["node"], record["gpu_less_batch"]["status"], record["summary"]["gpu_route"]["status"],
                          [any(part == "--gpus=1" for part in argv) for argv in again.ran("sbatch")]),
                         (HERE, "not_needed", "accepted", [True, True]))

    def with_gpu_checks(self):
        """A plan whose capability core has a check without GPUs first and checks that declare one GPU after it,
        and whose capability extra has one that declares two: the first check of neither declares any."""
        def check(name, script, capabilities, **fields):
            return {"name": name, "argv": [sys.executable, "-B", "tests/" + script], "env": {"PYTHONPATH": "src"},
                    "capabilities": capabilities, "timeout": 60, **fields}
        return self.planned({"tests/check_gpu.py": "print('on a node with GPUs')\n"}, checks=[
            check("core-test", "check_core.py", ["core"]), check("core-on-gpu-long", "check_gpu.py", ["core"], gpus=1, timeout=300),
            check("core-on-gpu", "check_gpu.py", ["core"], gpus=1), check("extra-test", "check_extra.py", ["extra"]),
            check("extra-on-two", "check_gpu.py", ["extra"], gpus=2)])

    def test_the_sample_holds_a_check_for_each_number_of_gpus_that_checks_declare(self):
        from nanolize import check_trial
        plan = self.with_gpu_checks()
        checks, untried = check_trial.sample(plan, self.root)
        # Before: core-test and extra-test alone, so no batch of the trial asked the scheduler for a GPU, and the
        # job's first batch that did was refused by its site. Of two checks that declare one GPU, the cheaper.
        self.assertEqual([(item["name"], item.get("gpus")) for item in checks if item["kind"] == "check"],
                         [("core-test", None), ("extra-test", None), ("core-on-gpu", 1), ("extra-on-two", 2)])
        self.assertEqual([item["name"] for item in untried if item["kind"] == "check"], [])
        # A number a sampled check declares already is not asked for twice, and no more than three are added.
        many = json.loads(json.dumps(plan))
        for place in (many["manifest"]["checks"], many["checks"]["retained"]):
            place[0]["gpus"] = 2  # core-test, the first check of its capability
            place.extend({**place[2], "name": "on-%d" % number, "gpus": number} for number in (4, 8, 16))
        checks, untried = check_trial.sample(many, self.root)
        self.assertEqual([(item["name"], item.get("gpus")) for item in checks if item["kind"] == "check"],
                         [("core-test", 2), ("extra-test", None), ("core-on-gpu", 1), ("on-4", 4), ("on-8", 8)])
        self.assertEqual([item for item in untried if item["kind"] == "check"], [
            {"kind": "check", "name": "on-16", "capabilities": ["core"], "gpus": 16, "outcome": "not_tried", "reason": "not_sampled"}])

    def test_the_route_of_a_gpu_batch_is_tried_as_the_job_sends_it_and_says_accepted_refused_or_timed_out(self):
        plan = self.with_gpu_checks()
        setting = {"kind": "slurm", "partition": "cpu", "gpu_partition": "a100", "gpu_qos": "short"}

        def tried(scheduler):
            from nanolize import check_trial
            clock = Clock()
            with patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}), \
                    patch.object(check_trial, "_executor", lambda config: SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock)):
                record = self.trial(plan, check_executor=setting)
            return record, self.items(record), record["summary"]["gpu_route"]
        # Accepted: the items that declare no GPU went to the job's partition and asked for none; each number of
        # GPUs was a batch of its own on the partition for such batches, sent as the executor sends a job's.
        scheduler = Scheduler()
        record, items, route = tried(scheduler)
        sent = [[part for part in argv if part.startswith(("--partition", "--gpus", "--qos"))] for argv in scheduler.ran("sbatch")]
        self.assertEqual(sent, [["--partition=cpu"], ["--partition=cpu"], ["--partition=a100", "--qos=short", "--gpus=1"],
                                ["--partition=a100", "--qos=short", "--gpus=2"]])
        self.assertEqual({name: (items[name]["outcome"], items[name].get("route"), items[name]["output_tail"])
                          for name in ("core-test", "core-on-gpu", "extra-on-two")},
                         {"core-test": ("passed", None, ["core ok"]), "core-on-gpu": ("passed", "gpu", ["on a node with GPUs"]),
                          "extra-on-two": ("passed", "gpu", ["on a node with GPUs"])})
        self.assertEqual(route, {"status": "accepted", "gpus": 1, "partition": "a100", "batches": [
            {"gpus": number, "items": 1, "status": "accepted", "asked": number, "partition": "a100", "node": HERE} for number in (1, 2)]})
        self.assertEqual((record["where"]["node"], record["gpu_less_batch"]["status"]), (HERE, "accepted"))
        # Refused by the site's policy: the items of those batches are not tried, never failed, each with the
        # scheduler's own words and the word that it went the GPU route; the rest of the trial ran.
        scheduler = GpuPolicy()
        record, items, route = tried(scheduler)
        for name in ("core-on-gpu", "extra-on-two"):
            self.assertEqual((items[name]["outcome"], items[name]["reason"], items[name]["cause"], items[name]["route"]),
                             ("not_tried", "no_node", check_executor.REFUSED, "gpu"), name)
            self.assertIn("violates accounting/QOS policy", items[name]["message"])
            self.assertNotIn(name, record["summary"]["failed_items"])
        self.assertEqual((items["core-test"]["outcome"], record["status"], route["status"], route["partition"], route["cause"],
                          [batch["status"] for batch in route["batches"]], len(scheduler.ran("sbatch"))),
                         ("passed", "partial", "refused", "a100", check_executor.REFUSED, ["refused", "refused"], 4))
        self.assertIn("violates accounting/QOS policy", route["message"])
        self.assertEqual(record["gpu_less_batch"]["status"], "accepted")  # the job's own partition takes a batch without GPUs
        # Busy: taken and not started within what the trial may wait. Not tried either, and told from a refusal.
        scheduler = GpuBusy()
        record, items, route = tried(scheduler)
        for name in ("core-on-gpu", "extra-on-two"):
            self.assertEqual((items[name]["outcome"], items[name]["reason"], items[name]["cause"], items[name]["route"]),
                             ("not_tried", "no_node", check_executor.QUEUE_LIMIT, "gpu"), name)
        self.assertEqual((items["core-test"]["outcome"], route["status"], route["cause"], [batch["status"] for batch in route["batches"]]),
                         ("passed", "timed_out", check_executor.QUEUE_LIMIT, ["timed_out", "timed_out"]))
        self.assertIn("did not start within", route["message"])
        self.assertEqual(len(scheduler.ran("scancel")), 2)  # nothing of the trial stays in the queue
        self.assertEqual(record["summary"]["failed_items"], ["trial-import-extra", "extra-test"])  # the fixture's own

    def test_the_question_about_a_batch_without_gpus_is_answered_accepted_refused_or_not_at_all(self):
        from nanolize import check_trial

        def asked(scheduler, **settings):
            configs = []

            def executor(config):
                configs.append(config)
                clock = Clock()
                return SlurmExecutor(config, command=scheduler, sleep=clock.sleep, clock=clock)
            with patch.object(check_trial, "_executor", executor):
                answer = check_trial._gpu_less(check_executor.normalize({"kind": "auto", "gpus": 0, **settings}),
                                               self.base, self.root, 60)
            return answer, configs[0]
        answer, config = asked(Scheduler(), partition="gpu", time_minutes=30)
        self.assertEqual(answer, {"status": "accepted", "started": True})
        self.assertEqual((config["manifest"], config["check_executor"]["kind"], "time_minutes" in config["check_executor"]),
                         ({"checks": []}, "slurm", False))
        waiting, _ = asked(Scheduler(pending=True))  # taken, and not started within the short wait: accepted all the same
        self.assertEqual((waiting["status"], waiting["started"]), ("accepted", False))
        refused, _ = asked(Scheduler(refuse=True))
        self.assertEqual((refused["status"], refused["cause"]), ("refused", check_executor.REFUSED))
        self.assertIn("invalid account", refused["message"])
        silent, _ = asked(Scheduler(lose_result=True))  # it ran and left no answer: nothing can be said
        self.assertEqual(silent["status"], "not_tried")
        # Every batch of the job asks for GPUs (the owner's gpus): none without one will be sent, so none is asked about.
        scheduler = Scheduler()
        self.on_nodes(scheduler)
        with patch.object(check_trial, "sample", return_value=([], [])):
            record = self.trial(check_executor={"kind": "slurm", "gpus": 2})
        self.assertEqual((record["gpu_less_batch"]["status"], scheduler.ran("sbatch"), record["status"]),
                         ("not_needed", [], "skipped"))

    def test_a_trial_tells_what_it_has_done_so_far_and_what_became_of_each_batch(self):
        # What a call that reads on answers while the trial runs (check_trial.call): the worker of the trial is told
        # the stage, the items that have ended, where the checks run, and of each batch that it was sent and what
        # the executor says of its wait in the queue, with the scheduler's job. Before, a trial said nothing until
        # it had ended, and a host whose client gave the call up could not tell a queue from a fault.
        from nanolize import check_trial

        def told_by(scheduler, name):
            told = []
            self.on_nodes(scheduler)
            check_trial.run(self.root, self.plan, allow_execution=True,
                            tell=lambda stage, items, **facts: told.append((stage, len(items), json.loads(json.dumps(facts)))),
                            settings={"state_root": str(self.state / name), "queue_seconds": 600, "run_seconds": 300,
                                      "check_executor": {"kind": "slurm"}})
            return told
        waiting = told_by(Scheduler(pending=True), "waiting")
        self.assertEqual(waiting[0], ("preparation", 1, {"sampled": 7}))  # one item was not sampled; seven in all
        self.assertEqual(waiting[1], ("checks", 1, {"where": {"kind": "slurm", "reason": "test"}}))
        batches = [facts["batch"] for _, _, facts in waiting if "batch" in facts]
        self.assertEqual([(batch["number"], batch["of"], batch["items"], batch["gpus"], batch["state"], batch.get("job"))
                          for batch in batches],
                         [(1, 2, 5, 0, "sent", None), (1, 2, 5, 0, "queued", "4712"), (1, 2, 5, 0, "waits", "4712"),
                          (2, 2, 1, 1, "sent", None), (2, 2, 1, 1, "queued", "4713"), (2, 2, 1, 1, "waits", "4713")])
        self.assertEqual([ended for _, ended, facts in waiting if "where" in facts], [1, 6, 7])  # as each batch ended
        running = told_by(Scheduler(), "running")
        self.assertEqual([facts["batch"]["state"] for _, _, facts in running if "batch" in facts], ["sent", "sent"])
        self.assertEqual([("node" in facts["where"], ended) for _, ended, facts in running if "where" in facts],
                         [(False, 1), (True, 6), (True, 7)])  # the node, once the first batch ran on it
        # What cannot be told changes nothing of the trial.
        def broken(*_, **__):
            raise OSError("the state cannot be written")
        self.on_nodes(Scheduler())
        record = check_trial.run(self.root, self.plan, allow_execution=True, tell=broken,
                                 settings={"state_root": str(self.state / "untold"), "check_executor": {"kind": "slurm"}})
        self.assertEqual(record["summary"]["items"], 7)

    def test_on_nodes_the_sampled_checks_run_in_the_reduced_tree_after_everything_of_the_original(self):
        # Where the selection removes source, each sampled check runs once more in the reduced tree (check_trial's
        # ``scope``). On nodes those runs are batches of their own, by the same need, sent after every batch of
        # the original: nothing of the original waits for them or shares its time with them.
        from nanolize import check_trial
        from nanolize.capabilities import plan_capabilities
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.on_nodes(Scheduler())
        real, sent = check_trial._on_node, []

        def recording(settings, found, directory, tree, checks, *more):
            sent.append((Path(tree).parent.name, [check["name"] for check in checks]))
            return real(settings, found, directory, tree, checks, *more)
        with patch.object(check_trial, "_on_node", recording):
            record = self.trial(plan, check_executor={"kind": "slurm"})
        self.assertEqual(sent, [("source", ["trial-import-core", "trial-import-devices", "core-test"]), ("source", ["devices-cases"]),
                                ("reduced", ["core-test"]), ("reduced", ["devices-cases"])])
        self.assertEqual({(row["name"], row["on_original"], row["in_reduced_tree"]) for row in record["scope"]["checks"]},
                         {("core-test", "passed", "passed"), ("devices-cases", "passed", "passed")})
        self.assertEqual((record["scope"]["status"], record["scope"]["failing"], record["scope"]["tree"]["removed_source"]),
                         ("tried", [], 1))
        self.assertEqual(len(record["items"]), 5)  # the runs in the reduced tree are no items of the trial

    def test_a_trial_that_reaches_no_node_in_time_is_skipped_and_fails_nothing(self):
        from nanolize import check_trial
        scheduler = Scheduler(pending=True)
        self.on_nodes(scheduler)
        record = self.trial(queue_seconds=600, check_executor={"kind": "slurm"})
        batch = [item for item in record["items"] if item["name"] != "trial-import-tool"]
        self.assertEqual({(item["outcome"], item["reason"], item["cause"]) for item in batch},
                         {("not_tried", "no_node", check_executor.QUEUE_LIMIT)})
        self.assertEqual((record["status"], record["summary"]["failed"], record["summary"]["not_tried_reasons"]),
                         ("skipped", 0, {"no_node": 6, "no_importable_module": 1}))
        self.assertEqual(record["where"]["unavailable"]["cause"], check_executor.QUEUE_LIMIT)
        self.assertTrue(scheduler.ran("scancel"))  # nothing of the trial stays in the queue
        # A scheduler that takes nothing, and one that cannot be asked at all: the same, each with what was said.
        refusing = Scheduler(refuse=True)
        with patch.object(check_trial, "_executor", lambda config: SlurmExecutor(config, command=refusing)):
            refused = self.trial(check_executor={"kind": "slurm"})
        self.assertEqual((refused["status"], refused["where"]["unavailable"]["cause"]), ("skipped", check_executor.REFUSED))
        # The trial's batches that ask for GPUs write the request as a job's do: in the form the owner named, and
        # for no fewer than the least such a batch asks for (check_executor gpu_request, gpu_minimum).
        written = lambda: {part for argv in refusing.ran("sbatch") for part in argv if part.startswith(("--gpus", "--gres"))}
        self.assertEqual(written(), {"--gpus=1"})
        del refusing.calls[:]
        with patch.object(check_trial, "_executor", lambda config: SlurmExecutor(config, command=refusing)):
            other = self.trial(check_executor={"kind": "slurm", "gpu_request": "gres", "gpu_minimum": 4})
        self.assertEqual((written(), [batch["asked"] for batch in other["summary"]["gpu_route"]["batches"]]),
                         ({"--gres=gpu:4"}, [4]))
        # It refused the batch that asks for GPUs in the same words as the empty one without: the refusal is not of
        # a batch without GPUs. Before: "refused", which reads as a partition that takes GPU jobs only.
        self.assertEqual((refused["gpu_less_batch"]["status"], refused["summary"]["gpu_less_batch"]), ("not_tried", "not_tried"))
        self.assertIn("invalid account", refused["gpu_less_batch"]["with_gpus"])

        class NoAnswer(Scheduler):
            """sbatch runs into its time limit, and the scheduler then says that it has no job of the batch's name."""

            def __call__(self, argv):
                self.calls.append(argv)
                if argv[0] == "sbatch":
                    raise RuntimeError("Scheduler command timed out: sbatch")
                return ""
        silent, clock = NoAnswer(), Clock()
        with patch.object(check_trial, "_executor", lambda config: SlurmExecutor(config, command=silent, sleep=clock.sleep, clock=clock)):
            unanswered = self.trial(check_executor={"kind": "slurm"})
        # The empty batch's submissions got no answer: the trial's batch is not sent to wait as long again. Before: twice as many.
        self.assertEqual((unanswered["status"], unanswered["gpu_less_batch"]["cause"], unanswered["where"]["unavailable"]["cause"],
                          len(silent.ran("sbatch"))),
                         ("skipped", check_executor.UNANSWERED, check_executor.UNANSWERED, check_executor.SUBMISSIONS))
        with patch.object(check_executor, "detect", side_effect=CheckExecutorUnavailable("check_executor slurm cannot be "
                                                                                     "used: no scheduler: sbatch not found")):
            absent = self.trial(check_executor={"kind": "slurm"})
        self.assertEqual((absent["status"], absent["where"]["kind"]), ("skipped", "unavailable"))
        self.assertIn("sbatch not found", absent["where"]["reason"])
        self.assertTrue(all(item["outcome"] == "not_tried" for item in absent["items"]))
        # Neither does a copy of the original that cannot be made: the trial returns, with the error named.
        from nanolize import workflow
        with patch.object(workflow, "_installation_copy", side_effect=OSError("No space left on device")):
            broken = self.trial()
        self.assertEqual((broken["status"], broken["error"], broken["items"]),
                         ("skipped", "OSError: No space left on device", []))

    def test_what_the_trials_time_ended_is_not_tried_and_what_a_caller_names_wrongly_is_refused(self):
        from nanolize import check_trial
        checks = [passing("one"), passing("two")]
        self.assertEqual(check_trial.trial_items(self.root, checks, 0), [
            {"name": name, "status": "not_run", "exit_code": None, "reason": "trial_time_ended"} for name in ("one", "two")])
        ended = {"name": "slow", "status": "timed_out", "exit_code": None, "duration_seconds": 7.0, "stdout": "", "stderr": ""}
        # Ended by what was left of the trial's time: not tried. Ended by its own limit: the check's own failure.
        cut = check_trial.brief({"name": "slow", "timeout": 7, "_declared_timeout": 60}, dict(ended))
        own = check_trial.brief({"name": "slow", "timeout": 60, "_declared_timeout": 60}, dict(ended))
        self.assertEqual(((cut["status"], cut["reason"]), own["status"]), (("not_run", "trial_time_ended"), "timed_out"))
        self.assertEqual((check_trial._outcome("check", checks[0], cut)["outcome"],
                          check_trial._outcome("check", checks[0], own)["outcome"]), ("not_tried", "failed"))
        # An item's last lines: bounded, one line each, without control characters.
        noisy = check_trial.brief(checks[0], {"name": "one", "status": "failed", "exit_code": 1,
                                              "stdout": "\n".join("line %d" % n for n in range(50)) + "\n" + "x" * 900,
                                              "stderr": "bad \x1b[0m\x07 end"})
        self.assertEqual((len(noisy["output_tail"]), noisy["output_tail"][-2:]),
                         (check_trial.TAIL_LINES, ["x" * (check_trial.TAIL_LINE - 1) + "…", "bad [0m end"]))
        with self.assertRaises(PermissionError):
            check_trial.run(self.root, self.plan, settings={})
        for settings in ({"queue": 5}, {"queue_seconds": 5}, {"run_seconds": 100000}, {"check_executor": {"kind": "cloud"}},
                         {"installation_checks": [{"name": "x", "argv": ["python", "-c", "pass"]}]}, {"state_root": 7}, "yes"):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                check_trial.run(self.root, self.plan, allow_execution=True, settings=settings)
        with self.assertRaisesRegex(ValueError, "made for commit"):
            check_trial.run(self.root, {**self.plan, "git_head": "0" * 40}, allow_execution=True)
        with self.assertRaisesRegex(ValueError, "capability plan"):  # a plan without its manifest: what would a capture run?
            check_trial.run(self.root, {key: value for key, value in self.plan.items() if key != "manifest"}, allow_execution=True)
        # A state root in the repository, or the repository itself, which a review refuses in the same words. Before:
        # the copy, the batches and the record were left in the checkout as untracked files.
        for inside in (self.root / "build-state", self.root):
            with self.subTest(state_root=inside), self.assertRaisesRegex(ValueError, "outside the original repository"):
                check_trial.run(self.root, self.plan, allow_execution=True, settings={"state_root": str(inside)})
        # An output that is there already, a tracked source file included, or is no new .json file: the rule of the
        # tool's other mode. Before: whatever the path named was replaced by the trial's record.
        earlier, source = self.base / "baseline.json", self.root / "src/pkg/core.py"
        earlier.write_text('{"operation": "capability_baseline"}\n')
        for output, words in ((earlier, "already exists"), (source, ".json extension"), (self.base / "notes.txt", ".json extension")):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, words):
                check_trial.run(self.root, self.plan, allow_execution=True, output=str(output), settings={"state_root": str(self.state)})
        self.assertEqual((earlier.read_text(), source.read_text()),
                         ('{"operation": "capability_baseline"}\n', "def run(value):\n    return value * 2\n"))
        self.assertFalse(self.state.exists())  # a refusal makes nothing
        self.assertEqual(subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=self.root, capture_output=True,
                                        text=True, check=True).stdout, "")
        with patch.object(check_trial, "sample", return_value=([], [])):
            record = check_trial.run(self.root, self.plan, allow_execution=True, output=str(self.base / "kept" / "trial.json"),
                                     settings={"state_root": str(self.state)})
        self.assertEqual(json.loads((self.base / "kept" / "trial.json").read_text()), record)  # a new file is written

    def test_the_pre_job_tool_runs_the_trial_and_a_reviews_receipt_names_what_it_found(self):
        from nanolize import check_trial, execution_server, mcp_server
        calls = []
        # The tool asks for the trial's call, which a worker runs and which answers within a bound (check_trial.call).
        with patch.object(check_trial, "call", lambda *args, **more: calls.append((args, more)) or {"operation": "check_trial"}):
            given = {"state_root": str(self.state), "queue_seconds": 30}
            self.assertEqual(mcp_server.capture_capability_baseline(str(self.root), self.plan, allow_execution=True, trial=given),
                             {"operation": "check_trial"})
            mcp_server.capture_capability_baseline(str(self.root), self.plan, allow_execution=True, trial=True)
            # An object of settings with every default is a trial too. Before: it was taken for "no trial", and the
            # call ran the capture itself, in the checkout, with no limit.
            mcp_server.capture_capability_baseline(str(self.root), self.plan, allow_execution=True, trial={})
            for absent in (None, False):
                with self.assertRaises(Exception):  # no trial: the capture itself, which this call is not authorized for
                    mcp_server.capture_capability_baseline(str(self.root), self.plan, trial=absent)
        self.assertEqual([(args[0], more["settings"], more["allow_execution"]) for args, more in calls],
                         [(str(self.root), given, True), (str(self.root), None, True), (str(self.root), {}, True)])
        # A review of the commit a trial was made of says what the trial found, from the trial's record in its state.
        folder = self.state / "jobs" / "trials" / "t1"
        folder.mkdir(parents=True)
        summary = {"items": 3, "passed": 2, "failed": 1, "not_tried": 0, "missing_modules": ["torch"], "batch_memory_mb": 49152}
        (folder / "trial.json").write_text(json.dumps({
            "operation": "check_trial", "trial_id": "t1", "created_at": "2026-11-25T10:00:00+00:00", "status": "completed",
            "repository": str(self.root), "git_head": self.plan["git_head"], "where": {"kind": "slurm"}, "summary": summary,
            "manifest_sha256": self.plan["manifest_sha256"],
            "gpu_less_batch": {"status": "refused", "message": "GPUs only"}, "items": [{"name": "x", "output_tail": ["secret"]}]}))
        # A later trial of the same commit under another manifest: not what this review's checks were tried as.
        (folder.parent / "t2").mkdir()
        (folder.parent / "t2" / "trial.json").write_text(json.dumps({
            "operation": "check_trial", "trial_id": "t2", "created_at": "2026-11-25T11:00:00+00:00", "status": "completed",
            "repository": str(self.root), "git_head": self.plan["git_head"], "where": {"kind": "local"}, "summary": {"items": 1},
            "manifest_sha256": "0" * 64}))
        (self.base / "manifest.json").write_text(json.dumps(self.manifest))
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        receipt = execution_server.start_execution_review(
            self.root, self.base / "manifest.json", self.state, runner_argv=[sys.executable, str(runner), "{worktree}"],
            allow_execution=True, strategy="fixed", public=False, check_validation=False, check_executor={"kind": "local"})
        self.addCleanup(execution_server.stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual(receipt["trial"], {
            "trial_id": "t1", "created_at": "2026-11-25T10:00:00+00:00", "status": "completed", "where": "slurm",
            "summary": summary, "gpu_less_batch": {"status": "refused", "message": "GPUs only"},
            "record_path": str(folder / "trial.json")})

    def test_a_trial_runs_its_items_and_asks_the_scheduler_as_a_jobs_worker_not_as_the_server(self):
        from nanolize import check_trial, confinement, runtime_guard
        # What the shell the server was started from exported. No worker of a job has it (execution._worker_environment),
        # so a check that passes only with it fails in the job: the trial must fail it too, and must not hand it on.
        os.environ.update({"TRIAL_HOST_LIBRARIES": "/opt/host/lib64", "TRIAL_HOST_TOKEN": "hunter2",
                           "TRIAL_CLIENT_LIBRARIES": "/opt/scheduler/lib", "SLURM_CONF": "/etc/site/slurm.conf"})
        shows = [sys.executable, "-B", "-c", "import os, sys; print(sorted(name for name in os.environ if name.startswith("
                                            "'TRIAL_'))); sys.exit(0 if 'TRIAL_HOST_LIBRARIES' in os.environ else 3)"]
        owner = {"prepare_checks": [{"name": "build", "argv": shows}], "candidate_checks": [{"name": "delivered", "argv": shows}]}
        with patch.object(check_trial, "sample", return_value=([], [])):
            here = self.items(self.trial(**owner))
        # Before: the recipe and the check passed here and printed the token's name.
        self.assertEqual([(here[name]["outcome"], here[name]["exit_code"], here[name]["output_tail"]) for name in ("build", "delivered")],
                         [("failed", 3, ["[]"])] * 2)
        requests, contexts = [], []

        class Recording(Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch":
                    requests.append(json.loads((Path(argv[-1]).parent / "request.json").read_text())["environment"])
                contexts.append(dict(runtime_guard.inherited()))
                return super().__call__(argv)
        self.on_nodes(Recording())
        setting = {"kind": "slurm", "client_environment": ["TRIAL_CLIENT_LIBRARIES"]}
        with patch.object(check_trial, "sample", return_value=([], [])):
            record = self.trial(check_executor=setting, **owner)
        node = self.items(record)
        self.assertEqual((record["where"]["kind"], node["delivered"]["outcome"], node["delivered"]["output_tail"]),
                         ("slurm", "failed", ["[]"]))
        # What each request carried to its node (the empty batch without a GPU, then the trial's), and so what lay on
        # disk until the batch ended: a worker's environment, with what a job keeps from its checks named in it.
        # Before: this process's, token and all.
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertEqual([name for name in request if name.startswith("TRIAL_") or name in ("SLURM_CONF", check_executor.CARRIED)], [])
            self.assertLessEqual({str(self.root), str(self.state / "jobs")}, set(confinement.private(request)))
        # The scheduler was asked from that environment too, and its own commands are given it, with what the owner
        # named for the client, as a worker's are (check_executor.client_environment). A stand-in for the real command.
        self.assertTrue(contexts and not any("TRIAL_HOST_TOKEN" in context for context in contexts))
        given = []
        client = lambda argv, environment=None: given.append((argv, check_executor.client_environment(environment))) or ""
        with runtime_guard.inheriting_environment(check_trial._as_job(None, "0" * 32, self.root, normalize(setting))):
            with patch.object(check_executor, "_command", client), patch.object(check_executor, "_REAL_COMMAND", client):
                check_trial._client()(["sinfo"])
            with self.assertRaises(AssertionError):  # a test's scheduler stays in the scheduler's place: this class's guard
                check_trial._client()(["sinfo"])
        ((argv, environment),) = given
        self.assertEqual((argv, environment.get("TRIAL_CLIENT_LIBRARIES"), environment.get("SLURM_CONF"),
                          [name for name in environment if name.startswith("TRIAL_HOST_")]),
                         (["sinfo"], "/opt/scheduler/lib", "/etc/site/slurm.conf", []))

    def test_a_trial_names_what_a_job_keeps_from_its_checks_and_its_copy_has_its_own_history(self):
        from nanolize import check_trial, codex_boundary, confinement
        identifier = "0123456789abcdef" * 2
        named = confinement.private(check_trial._as_job(self.state / "jobs", identifier, self.root, normalize(None)))
        # What a job of the review names for its checks (its state, the original, its temporary trees), and the
        # state as a review registers it, whether or not one was started in it yet.
        job = codex_boundary.private_paths({"job_dir": str(self.state / "jobs" / "jobs" / identifier), "root": str(self.root)})
        self.assertLessEqual({*job, str(self.root), str(self.state / "jobs"), str(self.state / "reviews")}, set(named))
        self.assertEqual(confinement.private(check_trial._as_job(None, identifier, self.root, normalize(None))), [str(self.root)])
        # The copy borrows nothing from the checkout its items do not see: Git answers in it from its own objects.
        history = [sys.executable, "-B", "-c", "import os, subprocess, sys; sys.exit(subprocess.run(['git', 'log', '-1', "
                                              "'--format=%H']).returncode or os.path.exists('.git/objects/info/alternates'))"]
        with patch.object(check_trial, "sample", return_value=([], [])):
            record = self.trial(candidate_checks=[{"name": "history", "argv": history}])
        self.assertEqual([(item["outcome"], item["output_tail"]) for item in record["items"]], [("passed", [self.plan["git_head"]])])
        scratch = confinement.scratch_of(record["trial_id"])
        self.assertFalse(scratch is not None and scratch.exists())  # where the items made their trees: gone with them

    def test_the_summary_names_the_capabilities_that_cannot_be_verified_on_this_machines_hardware(self):
        # For a host that applies the owner's policy before the review: with drop it leaves such a capability out
        # of the selection, with keep it carries it. Before, the summary counted skipped cases and said what
        # became of the GPU batches, and no capability was named for either.
        from nanolize import capabilities, check_trial

        def check(name, capability, status="passed", skips=(), **more):
            names = [capability] if isinstance(capability, str) else capability
            return check_trial._outcome("check", {"name": name, "capabilities": names}, {
                "name": name, "status": status, **more,
                **({"case_skips": [{"reason": reason, "cases": cases} for reason, cases in skips]} if skips else {})})

        def untried(name, capability, reason, **more):
            names = [capability] if isinstance(capability, str) else capability
            return check_trial._untried("check", {"name": name, "capabilities": names}, reason, **more)
        idle = lambda skipped: {"executed": 0, "skipped": skipped, "passed": 0}
        refusal = "sbatch: error: Batch job submission failed: Requested node configuration is not available"
        absent = "could not import 'torchvision': No module named 'torchvision'"
        items = [
            check("cuda-tests", "cuda", cases=idle(9), skips=[("CUDA is not available", 9)]),    # every case, for a device
            check("pkg-tests", "pkg", cases=idle(4), skips=[(absent, 4)]),                       # for a missing package
            check("odd-tests", "odd", cases=idle(3)),                                            # for nothing it states
            check("mixed-tests", "mixed", cases={"executed": 3, "skipped": 9, "passed": 3}),     # some ran: not it
            check("plain", "plain"),                                                             # no case report
            untried("eight-gpus", "big", check_trial.NO_NODE, cause=check_executor.REFUSED, message=refusal),
            untried("busy", "busy", check_trial.NO_NODE, cause=check_executor.QUEUE_LIMIT, message="did not start"),
            untried("memory", "memory", check_trial.NO_NODE, cause=check_executor.REFUSED,
                    message="Requested node configuration is not available: memory specification"),
            untried("here", "local", check_trial.NEEDS_GPU),                                      # this machine has none
            # A capability of which one check says it and another executed cases is not named: its code runs here.
            check("half-a", "half", cases=idle(2), skips=[("CUDA is not available", 2)]),
            check("half-b", "half", cases={"executed": 5, "skipped": 0, "passed": 5}),
            # A trial samples one check of a capability. Of three checks one was tried: not known from this trial.
            check("several-a", "several", cases=idle(6), skips=[("requires a GPU", 6)]),
            # A check sampled for one capability covers another, whose own checks were then not sampled at all.
            untried("shared", ["narrow", "wide"], check_trial.NEEDS_GPU)]
        own = {"cuda": ["cuda-tests"], "pkg": ["pkg-tests"], "odd": ["odd-tests"], "mixed": ["mixed-tests"], "plain": ["plain"],
               "big": ["eight-gpus"], "busy": ["busy"], "memory": ["memory"], "local": ["here"], "half": ["half-a", "half-b"],
               "several": ["several-a", "several-b", "several-c"], "narrow": ["shared"], "wide": ["shared", "wide-own"]}
        summary = check_trial.summarize(items, checks=own)
        # This machine's hardware, which the policy decides: only where EVERY check of the capability was tried
        # and says so. Before: `several` was named from its one sampled check, and `wide` from a check sampled for
        # `narrow`; and `pkg` and `odd` were named as hardware, to be left out under drop.
        self.assertEqual((summary["capabilities_all_cases_skipped"], summary["capabilities_all_cases_skipped_count"]),
                         (["cuda"], 1))
        self.assertEqual((summary["capabilities_gpus_beyond"], summary["capabilities_gpus_beyond_count"]),
                         (["big", "local", "narrow"], 3))
        # The environment's: kept whatever the policy, with the reason the manifest takes.
        self.assertEqual((summary["capabilities_skipped_for_environment"], summary["capabilities_skipped_for_environment_count"]),
                         ([{"capability": "odd", "reason": "cause_not_readable"},
                           {"capability": "pkg", "reason": "skipped_for_missing_package"}], 2))
        # Not known from this trial: nothing is left out on its word.
        self.assertEqual((summary["capabilities_not_known"], summary["capabilities_not_known_count"]),
                         ([{"capability": "several", "checks": 3, "tried": 1}, {"capability": "wide", "checks": 2, "tried": 1}], 2))
        # A caller that does not say which checks a capability has is told nothing of hardware.
        blind = check_trial.summarize(items)
        self.assertEqual((blind["capabilities_all_cases_skipped"], blind["capabilities_gpus_beyond"],
                          blind["capabilities_skipped_for_environment"]), ([], [], []))
        self.assertEqual([entry["capability"] for entry in blind["capabilities_not_known"]],
                         ["big", "cuda", "local", "narrow", "odd", "pkg", "several", "wide"])
        self.assertEqual(blind["capabilities_not_known"][0], {"capability": "big", "checks": None, "tried": 1})
        # A check that was given the GPUs it declares and still skipped every case for a device is no hardware.
        given = check_trial._outcome("check", {"name": "g", "capabilities": ["cuda"], "gpus": 1}, {
            "name": "g", "status": "passed", "cases": idle(2), "case_skips": [{"reason": "CUDA is not available", "cases": 2}]})
        self.assertEqual(check_trial.summarize([given], checks={"cuda": ["g"]})["capabilities_skipped_for_environment"],
                         [{"capability": "cuda", "reason": "cause_not_readable"}])
        # The item of one real run's trial: a whole test file skipped by a module-level importorskip whose reason
        # names the vendor's package and an accelerator. The package's: kept. Before, the trial named the
        # capability as this machine's hardware, which the policy drop leaves out of the edition. The same
        # file with a reason that names a device and no package is hardware.
        def whole_file(reason):
            return check_trial._outcome("check", {"name": "accel-tests", "capabilities": ["accel-backend"]}, {
                "name": "accel-tests", "status": "passed", "exit_code": 0,
                "cases": {"passed": 0, "failed": 0, "errors": 0, "skipped": 1, "executed": 0},
                "case_skips": [{"cases": 1, "modules": 1, "reason": reason}]})
        named = {"accel-backend": ["accel-tests"]}
        package = check_trial.summarize([whole_file("needs the accelerator vendor's package tbx_accel_sdk")], checks=named)
        self.assertEqual((package["capabilities_all_cases_skipped"], package["capabilities_skipped_for_environment"]),
                         ([], [{"capability": "accel-backend", "reason": "skipped_for_missing_package"}]))
        device = check_trial.summarize([whole_file("needs an accelerator")], checks=named)
        self.assertEqual((device["capabilities_all_cases_skipped"], device["capabilities_skipped_for_environment"]),
                         (["accel-backend"], []))
        empty = check_trial.summarize([])
        self.assertEqual((empty["capabilities_all_cases_skipped"], empty["capabilities_gpus_beyond"],
                          empty["capabilities_skipped_for_environment"], empty["capabilities_not_known"]), ([], [], [], []))
        # Each capability's retained checks, as the trial's run gives them to the summary.
        self.assertEqual(check_trial.checks_of(self.plan), {"core": ["core-test", "core-again"], "extra": ["extra-test"],
                                                            "devices": ["devices-cases"], "tool": ["devices-cases"]})
        # The reasons a host writes for them are reasons the manifest takes: the first two of the group the policy
        # decides, the environment's of the group that is always kept.
        self.assertEqual([capabilities.reason_group(reason) for reason in (
            "all_cases_skipped", "gpus_beyond_node", "skipped_for_missing_package", "cause_not_readable")],
            ["hardware", "hardware", "environment", "environment"])
        self.assertLessEqual({"all_cases_skipped", "gpus_beyond_node"}, set(capabilities.DROP_REASONS))
        self.assertFalse({"skipped_for_missing_package", "cause_not_readable", "gpu_not_in_time"} & set(capabilities.DROP_REASONS))

    def test_a_check_that_ran_no_case_is_not_tried_and_what_a_probe_states_is_kept_as_bounded_text(self):
        from nanolize import check_trial
        cases = {"passed": 0, "failed": 0, "errors": 0, "skipped": 3, "executed": 0}
        skipped = {"name": "gpu-cases", "status": "passed", "exit_code": 0, "duration_seconds": 1.0, "peak_rss_mb": 9000.0,
                   "cases": cases, "case_skips": [{"reason": "CUDA is not available", "cases": 3}]}
        check = {"name": "gpu-cases", "capabilities": ["devices"]}
        item = check_trial._outcome("check", check, skipped)
        # Every case was skipped: the check ended as a pass and tried nothing. Before: passed, and the trial completed.
        self.assertEqual((item["outcome"], item["reason"], item["status"]), ("not_tried", "no_case_ran", "passed"))
        summary = check_trial.summarize([item])
        self.assertEqual((summary["passed"], summary["not_tried"], summary["not_tried_reasons"], summary["skipped_cases"]),
                         (0, 1, {"no_case_ran": 1}, {"cases": 3, "checks": 1, "reasons": [{"reason": "CUDA is not available", "cases": 3}]}))
        self.assertNotIn("largest_peak_rss_mb", summary)  # what ran nothing measured nothing
        some = check_trial._outcome("check", check, {**skipped, "cases": {**cases, "passed": 1, "executed": 1}})
        self.assertEqual((some["outcome"], "reason" in some), ("passed", False))
        # What a probe prints of the modules it could not import is the project's to write: an error whose name is a
        # list, a module that is a number, a long message, more entries than an item lists. Before: the list ended the
        # whole trial with a TypeError and no record.
        stated = [{"module": "pkg.odd", "imported": False, "error": "ImportError", "missing": ["cuda", "rocm"], "message": "no back end"},
                  {"module": "pkg.fine", "imported": True}, {"module": 7, "imported": False},
                  *({"module": "pkg.m%02d" % number, "imported": False, "error": "ModuleNotFoundError", "missing": "dep",
                     "message": "x" * 900} for number in range(30))]
        odd = check_trial.brief(passing("probe"), {"name": "probe", "status": "failed", "exit_code": 1,
                                                   "stdout": check_trial.MARK + json.dumps(stated), "stderr": ""})
        self.assertEqual(odd["not_imported"][0], {"module": "pkg.odd", "error": "ImportError", "message": "no back end"})
        self.assertEqual((len(odd["not_imported"]), odd["not_imported_count"], len(odd["not_imported"][1]["message"])),
                         (check_trial.MAX_LISTED, 31, check_trial.TAIL_LINE))
        summary = check_trial.summarize([check_trial._outcome("import_probe", {"name": "probe", "capabilities": ["core"]}, odd)])
        self.assertEqual((summary["missing_modules"], summary["modules_not_imported_count"], len(summary["modules_not_imported"])),
                         (["dep"], 31, check_trial.MAX_LISTED))
        # Taken and never started is said in the summary too: a partition may take such a batch and never run it.
        self.assertIs(check_trial.summarize([], {"status": "accepted", "started": False})["gpu_less_batch_started"], False)

    def test_the_installation_checks_of_a_trial_share_what_is_left_of_its_time(self):
        from nanolize import check_trial, workflow
        steps = [{"name": "step-%d" % number, "argv": ["{python}", "-c", "import time; time.sleep(4)"], "timeout": 120,
                  "network": False} for number in (1, 2, 3)]
        # Six seconds for the environment's creation and three steps of four seconds: however fast this machine is,
        # they do not all run, and what the limit ended says so. Before: no such limit, and each step had its own time.
        report = workflow.check_installation(self.root, steps, allow_execution=True, limit=6)
        rows = [report["environment_creation"], *report["results"]]
        self.assertNotEqual([row["status"] for row in report["results"]], ["passed"] * 3)
        self.assertLess(sum(row.get("duration_seconds") or 0 for row in rows), 6 + 3)  # a step that is ended takes a moment to go
        cut = next(row for row in rows if row.get("reason") == workflow.TIME_LIMIT)
        self.assertIn(cut["status"], ("timed_out", "not_run"))
        self.assertFalse(any(row["status"] == "passed" for row in rows[rows.index(cut):]))
        # A trial gives them what is left of its time in all, counts the creation, and calls the step the time ended,
        # and those after it, not tried. Before: every step was given the whole of what was left.
        asked = []

        def installed(path, checks, **more):
            asked.append(more)
            return {"environment_creation": {"status": "passed", "duration_seconds": 12.0}, "results": [
                {"name": "step-1", "status": "passed", "exit_code": 0, "duration_seconds": 20.0},
                {"name": "step-2", "status": "timed_out", "exit_code": None, "duration_seconds": 8.0, "reason": workflow.TIME_LIMIT},
                {"name": "step-3", "status": "not_run", "exit_code": None, "reason": "previous_installation_step_failed"}]}
        with patch.object(check_trial, "sample", return_value=([], [])), patch.object(workflow, "check_installation", installed):
            record = self.trial(run_seconds=40, installation_checks=steps)
        self.assertEqual((asked[0]["limit"], record["run_duration_seconds"]), (40, 40.0))
        self.assertEqual([(item["name"], item["outcome"], item.get("reason")) for item in record["items"]], [
            ("step-1", "passed", None), ("step-2", "not_tried", "trial_time_ended"), ("step-3", "not_tried", "trial_time_ended")])

    def test_the_steps_of_an_installation_whose_environment_was_not_made_say_what_its_creation_printed(self):
        from nanolize import check_trial
        steps = [{"name": name, "argv": ["{python}", "-c", "pass"], "timeout": 60} for name in ("install", "smoke")]

        def untried(printed):
            """What a trial says of the steps where the interpreter named for the installation makes no environment
            and prints ``printed`` (shell lines) before it fails."""
            interpreter = self.base / "makes-no-environment"
            interpreter.write_text("#!/bin/sh\n" + printed + "exit 3\n")
            interpreter.chmod(0o755)
            with patch.object(check_trial, "sample", return_value=([], [])):
                record = self.trial(installation_python=str(interpreter), installation_checks=steps)
            return [(item["name"], item["outcome"], item["reason"], item.get("message")) for item in record["items"]]
        # Before: trial_runner_failed without a word, for every step. The error is what is shown: the last line of
        # the error stream, also where the output goes on after it (the two streams are not read as one text, whose
        # last line would be the output's); the output's last line where the error stream is empty; and how the
        # creation ended where it printed nothing.
        for label, printed, message in (
                ("both streams", "echo 'Error: no environment can be made here' >&2\necho 'a hint'\necho 'see the manual'\n",
                 "Error: no environment can be made here"),
                ("the output alone", "echo 'starting'\necho 'no environment was made'\n", "no environment was made"),
                ("nothing", "", "create-isolated-environment: failed, exit code 3")):
            with self.subTest(label):
                self.assertEqual(untried(printed), [(name, "not_tried", "trial_runner_failed", message) for name in ("install", "smoke")])

    def test_the_steps_of_an_installation_whose_environment_was_never_begun_say_why(self):
        # A creation that could not be started prints nothing, and its result holds why: an interpreter that is not
        # there (the likeliest wrong setting), a launcher's refusal. Before: the steps said how the creation ended,
        # "create-isolated-environment: execution_failed, exit code None", beside a result that named the reason.
        from nanolize import check_trial, workflow
        steps = [{"name": name, "argv": ["{python}", "-c", "pass"], "timeout": 60} for name in ("install", "smoke")]

        def said(**settings):
            """The one message of the steps, none of which was tried."""
            with patch.object(check_trial, "sample", return_value=([], [])):
                record = self.trial(installation_checks=steps, **settings)
            self.assertEqual([(item["name"], item["outcome"], item["reason"]) for item in record["items"]],
                             [(name, "not_tried", "trial_runner_failed") for name in ("install", "smoke")])
            (message,) = {item.get("message") for item in record["items"]}
            return message
        absent = str(self.base / "no-python-here")
        message = said(installation_python=absent)
        self.assertTrue(message.startswith("FileNotFoundError: ") and absent in message, message)
        # The reason the result holds is said, not what a launcher printed beside it, and as one bounded line.
        refused = {"name": "create-isolated-environment", "status": "execution_failed", "exit_code": None, "stdout": "",
                   "stderr": "a line the launcher printed\n", "error": "the launcher could not make its mounts " + "x" * 400}
        with patch.object(workflow, "check_installation", return_value={"environment_creation": refused, "results": []}):
            message = said()
        self.assertEqual((message[:40], len(message)), ("the launcher could not make its mounts x", check_trial.TAIL_LINE))

    def test_a_trial_gives_the_installation_check_its_plan(self):
        # With the plan, what the original itself could not read or parse of the files the selection does not use
        # is no reason against the installation steps (workflow.check_installation): without it, a trial of such
        # an original called every step failed that had passed.
        from nanolize import check_trial, workflow
        asked = []

        def installed(path, checks, **more):
            asked.append(more)
            return {"environment_creation": {"status": "passed", "duration_seconds": 1.0}, "results": [
                {"name": "step", "status": "passed", "exit_code": 0, "duration_seconds": 1.0}]}
        with patch.object(check_trial, "sample", return_value=([], [])), patch.object(workflow, "check_installation", installed):
            self.trial(installation_checks=[{"name": "step", "argv": ["{python}", "-c", "pass"], "timeout": 60}])
        self.assertEqual((asked[0]["plan"], asked[0]["manifest"]), (self.plan, self.plan["manifest"]))

    def test_an_import_probe_imports_every_module_of_its_capability_and_says_which_it_left_out(self):
        from nanolize import check_trial
        files = {"src/pkg/big/__init__.py": "", **{
            "src/pkg/big/m%02d.py" % number: "import nanolize_absent_dependency\n" if number == 25 else "VALUE = %d\n" % number
            for number in range(30)}}
        plan = self.planned(files, capabilities=[*self.manifest["capabilities"],
                                                 {"id": "big", "label": "Big", "parent": "app", "paths": ["src/pkg/big"]}])
        big = self.items(self.trial(plan))["trial-import-big"]
        # Before: the probe imported the first 20 modules, passed, and nothing said that the 26th was never imported.
        self.assertEqual((big["outcome"], big["modules"], [entry["module"] for entry in big["not_imported"]]),
                         ("failed", 31, ["pkg.big.m25"]))
        # A capability of more modules than one probe takes: what was left out is an item that was not tried.
        with patch.object(check_trial, "PROBE_MODULES", 4):
            checks, untried = check_trial.sample(plan, self.root)
            few = self.trial(plan)
        probe = next(item for item in checks if item["name"] == "trial-import-big")
        self.assertEqual((probe["modules"], probe["argv"][3:]), (4, ["pkg.big", "pkg.big.m00", "pkg.big.m01", "pkg.big.m02"]))
        self.assertIn({"kind": "import_probe", "name": "trial-import-big+rest", "capabilities": ["big"], "outcome": "not_tried",
                       "reason": "not_sampled", "modules": 27}, untried)
        items = self.items(few)
        self.assertEqual((items["trial-import-big"]["outcome"], items["trial-import-big"]["modules"],
                          items["trial-import-big+rest"]["outcome"], few["summary"]["not_tried_reasons"]["not_sampled"]),
                         ("passed", 4, "not_tried", 1))
        self.assertTrue(any("modules" in text and "not tried" in text for text in few["limitations"]))

    def cached(self):
        """A plan whose manifest declares a cache directory and an asset directory, with two checks that say what
        they find in the first, read the second and write a file of their own name into the first."""
        kernels, weights = self.base / "kernels", self.base / "weights"
        for directory in (kernels, weights):
            directory.mkdir()
        (weights / "model.bin").write_text("weights\n")
        uses = ("import pathlib, sys\nkernels, weights = map(pathlib.Path, sys.argv[1:3])\n"
                "print(sorted(path.name for path in kernels.iterdir()), (weights / 'model.bin').read_text().strip())\n"
                "(kernels / sys.argv[3]).write_text('compiled')\n")
        plan = self.planned({"tests/check_cache.py": uses}, cache_directories=[str(kernels)], asset_directories=[str(weights)], checks=[
            {"name": name, "argv": [sys.executable, "-B", "tests/check_cache.py", str(kernels), str(weights), name + ".bin"],
             "env": {"PYTHONPATH": "src"}, "capabilities": [capability], "timeout": 60}
            for name, capability in (("core-kernel", "core"), ("extra-kernel", "extra"))])
        return plan, kernels, weights

    def test_a_sampled_check_runs_as_a_capture_runs_it_with_the_directories_the_manifest_declares(self):
        from nanolize import check_sandbox, check_trial, confinement, runtime_guard
        plan, kernels, weights = self.cached()
        self.assertNotIn("caches", plan["checks"]["retained"][0])  # the plan lists a check without them
        sampled, _ = check_trial.sample(plan, self.root)
        self.assertEqual([item["name"] for item in sampled], [  # devices has no check here: it imports as the others do
            "trial-import-core", "trial-import-extra", "trial-import-devices", "core-kernel", "extra-kernel"])
        for item in sampled:  # the checks as a capture runs them, and the probes that import as they do
            self.assertEqual((item["caches"], item["assets"]), ([str(kernels)], [str(weights)]), item["name"])
        # What the trial starts is told whose side of a declared cache directory it writes (check_sandbox.sided):
        # what runs on the original, in a scope that is this trial's alone, beside the worker's environment.
        told = []

        def items(root, checks, limit):
            told.append(dict(runtime_guard.inherited()))
            return [{"name": check["name"], "status": "passed", "exit_code": 0} for check in checks]
        with patch.object(check_trial, "trial_items", items):
            self.trial(plan)
        (environment,) = told
        word = json.loads(environment[check_sandbox.TOLD])
        self.assertEqual((word["side"], word["caches"], word["assets"]), ("original", [str(kernels)], [str(weights)]))
        self.assertRegex(word["scope"], "^call-[0-9a-f]{32}$")
        self.assertIn(confinement.PRIVATE_JSON, environment)

    def test_the_items_of_a_trial_write_one_side_of_a_declared_cache_directory_which_goes_with_the_trial(self):
        from nanolize import check_sandbox
        if check_sandbox.program() is None:
            self.skipTest("no usable bubblewrap here: a check with a declared cache directory is not started without one")
        plan, kernels, _ = self.cached()
        items = self.items(self.trial(plan))
        # Before: both checks failed in the trial alone, for a cache directory they could not write and an asset
        # directory under the temporary directory, which a sandbox replaces. One side for all the items of a trial:
        # what the first compiled the second finds, as the captures of one job do.
        self.assertEqual([(items[name]["outcome"], items[name]["output_tail"]) for name in ("core-kernel", "extra-kernel")],
                         [("passed", ["[] weights"]), ("passed", ["['core-kernel.bin'] weights"])])
        self.assertEqual(sorted(path.name for path in kernels.iterdir()), [])  # the side went with the trial

    def test_a_check_that_reads_the_original_checkout_fails_in_a_trial_as_it_will_in_the_job(self):
        from nanolize import check_sandbox, check_trial
        beside = Path(__file__).resolve().parent
        if (check_sandbox.program() is None or beside.is_relative_to(os.path.realpath(tempfile.gettempdir()))
                or not os.access(beside, os.W_OK)):
            self.skipTest("no sandbox here, or these tests lie in the temporary directory, which every sandbox replaces")
        # A checkout that a sandbox shows as it shows the machine: beside this file, as the sandbox's own tests keep theirs.
        outside = tempfile.TemporaryDirectory(prefix=".nanolize-test-", dir=beside)
        self.addCleanup(outside.cleanup)
        root = Path(outside.name).resolve() / "repo"
        shutil.copytree(self.root, root)
        # What a project installed into its test environment in development mode does: its code is read from the checkout.
        reads = [sys.executable, "-B", "-c", "import pathlib, sys; print(len(pathlib.Path(sys.argv[1]).read_text()))",
                 str(root / "src/pkg/core.py")]
        with patch.object(check_trial, "sample", return_value=([], [])):
            record = check_trial.run(root, self.plan, allow_execution=True, settings={
                "state_root": str(self.state), "run_seconds": 300, "candidate_checks": [{"name": "reads-original", "argv": reads}]})
        (item,) = record["items"]
        # Before: passed, and the same check failed on the original in the job, whose sandbox hides the checkout.
        self.assertEqual((item["outcome"], item["status"]), ("failed", "failed"))
        self.assertTrue(any("FileNotFoundError" in line for line in item["output_tail"]), item["output_tail"])
        self.assertEqual(subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=root, capture_output=True,
                                        text=True, check=True).stdout, "")


class CopyTests(unittest.TestCase):
    def setUp(self):
        beside_the_tree(self)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root, self.job = self.base / "tree", self.base / "job"
        self.root.mkdir()
        self.job.mkdir()
        (self.root / "data.txt").write_text("frozen\n")
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}
        self.count = self.base / "runs"
        self.count.mkdir()

    def interfering(self, name):
        """A check that keeps scratch data in the tree it runs in and fails when another check's is there."""
        body = ("import pathlib, sys, time, uuid\n"
                f"pathlib.Path({str(self.count)!r}, {name!r} + '-' + uuid.uuid4().hex).write_text(str(pathlib.Path.cwd()))\n"
                f"mine = pathlib.Path('scratch-{name}'); mine.write_text('x'); time.sleep(0.6)\n"
                "others = [p.name for p in pathlib.Path('.').glob('scratch-*') if p != mine]\n"
                "mine.unlink(); sys.exit(1 if others else 0)\n")
        return passing(name, body)

    def runs(self, name):
        return [Path(path.read_text()) for path in self.count.glob(name + "-*")]

    def test_checks_that_disturb_each_other_in_one_tree_pass_in_private_copies(self):
        checks = [self.interfering(name) for name in ("a", "b", "c")]
        with check_executor.active(self.config):
            results = verification._run_checks(self.root, checks, {}, parallel={"a", "b", "c"})
        self.assertEqual([(item["name"], item["status"], item.get("ran_in")) for item in results],
                         [("a", "passed", "copy"), ("b", "passed", "copy"), ("c", "passed", "copy")])
        self.assertTrue(all(tree != self.root for name in "abc" for tree in self.runs(name)))
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["data.txt"])  # the sealed tree saw nothing

    def told(self, checks, **options):
        """What a batch tells whoever asked how far it is (verification.PROGRESS), and its results."""
        said = []
        token = verification.PROGRESS.set(lambda **counts: said.append(counts))
        try:
            with check_executor.active(self.config):
                results = verification._run_checks(self.root, checks, {}, **options)
        finally:
            verification.PROGRESS.reset(token)
        return said, results

    def test_a_batch_tells_how_many_of_its_checks_stand_and_how_many_run_beside_each_other(self):
        """Before, a comparison said nothing between its start and its end: a batch of sixty checks was one step
        of the page for minutes, eight of them at once or one after another alike."""
        checks = [self.interfering("a"), self.interfering("b"), passing("alone", "pass"), passing("broken", "raise SystemExit(4)")]
        said, results = self.told(checks, parallel={"a", "b", "broken"})
        self.assertEqual([(item["name"], item["status"], item.get("ran_in")) for item in results],
                         [("a", "passed", "copy"), ("b", "passed", "copy"), ("alone", "passed", None), ("broken", "failed", None)])
        # It starts with the checks that may run in copies, as many at once as there are workers (3) and such checks.
        self.assertEqual(said[0], {"total": 4, "done": 0, "at_once": 3})
        # A check stands once its result is the batch's: a pass in a copy, or its run in the tree. The one that
        # failed in its copy is not done there: it runs again in the tree, where one check runs at a time.
        beside = [item for item in said if item["at_once"] == 3]
        self.assertEqual(max(item["done"] for item in beside), 2)
        self.assertEqual(said[-1], {"total": 4, "done": 4, "at_once": 1})
        self.assertEqual([item["done"] for item in said], sorted(item["done"] for item in said))  # it never goes back
        self.assertEqual({item["total"] for item in said}, {4})
        # One worker: every check in the tree, one at a time.
        self.config["check_executor"]["workers"] = 1
        said, _ = self.told([passing("x", "pass"), passing("y", "pass")], parallel={"x", "y"})
        self.assertEqual([(item["done"], item["at_once"]) for item in said], [(0, 1), (1, 1), (2, 1)])
        # Nobody asked: nothing is told, and the batch is what it was.
        with check_executor.active(self.config):
            self.assertEqual([item["status"] for item in verification._run_checks(self.root, [passing("x", "pass")], {})], ["passed"])

    def test_a_batch_a_node_runs_tells_its_start_alone(self):
        from types import SimpleNamespace
        sent = []
        node = SimpleNamespace(settings={"cpus": 6}, call=lambda *args, **options: sent.append(args) or [{"name": "x", "status": "passed"}])
        said = []
        token = verification.PROGRESS.set(lambda **counts: said.append(counts))
        try:
            with patch.object(check_executor, "remote", return_value=node):
                results = verification._run_checks(self.root, [passing("x", "pass"), passing("y", "pass")], {})
        finally:
            verification.PROGRESS.reset(token)
        # How far a scheduler's job is cannot be told from here: how many checks it has, and how many its node runs at once.
        self.assertEqual(said, [{"total": 2, "done": 0, "at_once": 6, "place": "compute_node"}])
        self.assertEqual((len(sent), results), (1, [{"name": "x", "status": "passed"}]))

    def test_only_a_pass_counts_what_did_not_pass_runs_again_alone_in_the_tree(self):
        flaky = passing("flaky", "import pathlib, sys, uuid\n"
                        f"pathlib.Path({str(self.count)!r}, 'flaky-' + uuid.uuid4().hex).write_text(str(pathlib.Path.cwd()))\n"
                        f"sys.exit(0 if pathlib.Path.cwd() == pathlib.Path({str(self.root)!r}) else 9)\n")
        broken = passing("broken", "raise SystemExit(4)")
        with check_executor.active(self.config):
            results = verification._run_checks(self.root, [flaky, broken, self.interfering("a")], {},
                                               parallel={"flaky", "broken", "a"})
        by_name = {item["name"]: item for item in results}
        # It failed in its copy and passes in the tree: the tree's run is its result, and no failure is recorded.
        self.assertEqual((by_name["flaky"]["status"], by_name["flaky"].get("ran_in")), ("passed", None))
        self.assertEqual(sorted(tree == self.root for tree in self.runs("flaky")), [False, True])
        self.assertEqual((by_name["broken"]["status"], by_name["broken"]["exit_code"], by_name["broken"].get("ran_in")),
                         ("failed", 4, None))
        self.assertEqual(by_name["a"]["ran_in"], "copy")

    def test_a_copy_counts_only_when_it_observed_what_the_baseline_did(self):
        # Before: a pass in a copy was kept on its exit status alone. An output check whose output
        # differs in a copy compared as a regression, though alone in the tree it passes.
        placed = passing("placed", "import os; print(os.getcwd())", compare="output")  # its output names the tree it ran in
        steady = passing("steady", "print('same')", compare="output")
        with check_executor.active(self.config):
            baseline = {item["name"]: item for item in verification._run_checks(self.root, [placed, steady], {})}
            expected = {name: {key: item.get(key) for key in ("status", "exit_code", "case_status", "stdout_sha256", "stderr_sha256")}
                        for name, item in baseline.items()}
            results = verification._run_checks(self.root, [placed, steady], {}, parallel={"placed", "steady"}, expected=expected)
        by_name = {item["name"]: item for item in results}
        self.assertEqual((by_name["placed"].get("ran_in"), by_name["placed"]["stdout_sha256"]),
                         (None, baseline["placed"]["stdout_sha256"]))  # the tree's run is its result
        self.assertEqual((by_name["steady"]["ran_in"], by_name["steady"]["stdout_sha256"]), ("copy", baseline["steady"]["stdout_sha256"]))
        self.assertEqual([verification.compare_result(check, baseline[check["name"]], by_name[check["name"]])[0]
                          for check in (placed, steady)], ["passed", "passed"])

    def test_checks_run_in_the_tree_when_no_copy_can_be_made(self):
        # Before: a copy that could not be made (no room for it) raised out of the whole run.
        checks = [self.interfering(name) for name in ("a", "b")]
        with check_executor.active(self.config), patch.object(verification, "_copy_tree", side_effect=OSError(28, "No space left")):
            results = verification._run_checks(self.root, checks, {}, parallel={"a", "b"})
            probed = verification._run_checks(self.root, [passing("steady", "print('same')", compare="output")], {},
                                              repeat_output=True, probe_copies=True)
        self.assertEqual([(item["status"], item.get("ran_in")) for item in results], [("passed", None), ("passed", None)])
        self.assertTrue(all(tree == self.root for name in "ab" for tree in self.runs(name)))  # in order, in the tree
        self.assertEqual((probed[0]["status"], probed[0]["parallel_safe"]), ("passed", False))  # never marked on no evidence

    def test_a_copy_that_cannot_be_made_is_done_without(self):
        # Before: the worker whose copy failed answered at once for every queued check, so with one
        # failed copy out of three nearly all checks went back to running one after another.
        made, original = [], verification._copy_tree

        def copy(root, target):
            made.append(target)
            if len(made) == 1:
                raise OSError(28, "No space left on device")
            return original(root, target)

        checks = [self.interfering(name) for name in "abcdefgh"]
        with check_executor.active(self.config), patch.object(verification, "_copy_tree", copy):
            results = verification._run_checks(self.root, checks, {}, parallel=set("abcdefgh"))
        self.assertEqual(len(made), 3)
        self.assertEqual([(item["status"], item.get("ran_in")) for item in results], [("passed", "copy")] * 8)
        self.assertEqual(len({tree for name in "abcdefgh" for tree in self.runs(name)}), 2)  # the two copies there were

    def test_an_interrupt_ends_the_running_checks_at_once(self):
        # Before: an interrupt waited for every check that was running, up to each one's timeout.
        slow = [passing("slow-%d" % index, "import time; time.sleep(25)") for index in range(2)]
        original = verification._run_check

        def run(root, check):
            if check["name"] == "stop":
                time.sleep(0.5)  # the others are running by now
                raise KeyboardInterrupt
            return original(root, check)

        started = time.monotonic()
        with check_executor.active(self.config), patch.object(verification, "_run_check", run):
            with self.assertRaises(KeyboardInterrupt):
                verification._in_copies(self.root, [*slow, passing("stop"), passing("queued", "import time; time.sleep(25)")], 3)
        self.assertLess(time.monotonic() - started, 10)

    def test_one_worker_runs_everything_in_the_tree_as_before(self):
        self.config["check_executor"] = {"kind": "local"}
        with check_executor.active(self.config):
            results = verification._run_checks(self.root, [self.interfering("a"), self.interfering("b")], {}, parallel={"a", "b"})
        self.assertEqual([(item["status"], item.get("ran_in")) for item in results], [("passed", None), ("passed", None)])
        self.assertTrue(all(tree == self.root for name in "ab" for tree in self.runs(name)))

    def test_a_baseline_marks_only_checks_that_observe_the_same_in_a_copy(self):
        steady = passing("steady", "print('same')", compare="output")
        placed = passing("placed", "import os; print(os.getcwd())", compare="output")  # its output names the tree it ran in
        failing = passing("failing", "raise SystemExit(2)")
        with check_executor.active(self.config):
            results = verification._run_checks(self.root, [steady, placed, failing], {}, repeat_output=True, probe_copies=True)
        self.assertEqual([(item["name"], item.get("parallel_safe")) for item in results],
                         [("steady", True), ("placed", False), ("failing", None)])
        self.config["check_executor"] = {"kind": "local"}
        with check_executor.active(self.config):
            alone = verification._run_checks(self.root, [steady], {}, repeat_output=True, probe_copies=True)
        # One worker: no check is marked for copies. (Its one run in a copy asks only whether what an output
        # check prints depends on the tree: test_tree_dependent_output.)
        self.assertNotIn("parallel_safe", alone[0])

    def test_a_baseline_settles_in_copies_the_checks_that_pass_the_same_beside_each_other(self):
        # Before: a baseline ran every check alone in the tree, the light ones several times, and only then
        # once more in a copy. With more than one worker its checks now run beside each other in copies, each
        # with its repeats, and one that passed the same every time is settled there.
        checks = [self.interfering(name) for name in ("a", "b", "c")]
        with check_executor.active(self.config):
            light = verification._run_checks(self.root, checks, {}, repeat_output=True, repeat_light=(3, 60), probe_copies=True)
        self.assertEqual([(item["name"], item["status"], item.get("ran_in"), item.get("parallel_safe")) for item in light],
                         [(name, "passed", "copy", True) for name in "abc"])
        self.assertEqual([(item["stability"]["runs"], item["stability"]["exit_stable"], len(item["stability"]["repeats"]))
                          for item in light], [(3, True, 2)] * 3)
        self.assertEqual([len(self.runs(name)) for name in "abc"], [3, 3, 3])  # nothing ran once more to mark it
        self.assertTrue(all(tree != self.root for name in "abc" for tree in self.runs(name)))
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["data.txt"])  # the tree saw nothing
        # A check that is not light has no repeat in the tree; in a copy it runs twice, or one run beside
        # others would be all that says running beside others does not change it.
        with check_executor.active(self.config):
            heavy = verification._run_checks(self.root, checks, {}, repeat_output=True, probe_copies=True)
        self.assertEqual([(item.get("ran_in"), item["parallel_safe"], item["stability"]["runs"]) for item in heavy],
                         [("copy", True, 2)] * 3)
        # One worker: every check alone in the tree, as before.
        self.config["check_executor"] = {"kind": "local"}
        with check_executor.active(self.config):
            alone = verification._run_checks(self.root, checks[:2], {}, repeat_output=True, repeat_light=(3, 60), probe_copies=True)
        self.assertEqual([(item.get("ran_in"), item.get("parallel_safe")) for item in alone], [(None, None)] * 2)

    def test_what_a_copy_does_not_settle_is_the_trees_to_show(self):
        (self.root / "module.py").write_text("VALUE = 1\n")
        steady = self.interfering("steady")
        failing = passing("failing", "raise SystemExit(2)")
        # Passes, fails once, then passes: its repeat in the copy shows another status, the tree's runs agree.
        flaky = passing("flaky", "import pathlib, sys, time\n"
                        f"seen = pathlib.Path({str(self.count)!r}, 'seen')\n"
                        "count = int(seen.read_text()) if seen.exists() else 0\n"
                        "seen.write_text(str(count + 1)); time.sleep(0.6); sys.exit(1 if count == 1 else 0)\n")
        # Changes a source file of the tree it runs in, which a baseline must find in the job's own tree.
        writer = passing("writer", "import pathlib, time\n"
                         "pathlib.Path('module.py').write_text(pathlib.Path('module.py').read_text() + '# touched\\n')\n"
                         "time.sleep(0.6)\n")
        output = passing("output", "print('same')", compare="output")
        self.config["check_executor"]["workers"] = 4
        with check_executor.active(self.config):
            results = verification._run_checks(self.root, [steady, failing, flaky, writer, output], {}, repeat_output=True,
                                               repeat_light=(2, 60), probe_copies=True)
        by_name = {item["name"]: item for item in results}
        self.assertEqual([item["name"] for item in results], ["steady", "failing", "flaky", "writer", "output"])  # in order
        self.assertEqual((by_name["steady"]["status"], by_name["steady"].get("ran_in"), by_name["steady"]["parallel_safe"]),
                         ("passed", "copy", True))
        # A failure is the tree's: the copy's is never recorded, and nothing is marked.
        self.assertEqual((by_name["failing"]["status"], by_name["failing"]["exit_code"], by_name["failing"].get("ran_in"),
                          by_name["failing"].get("parallel_safe")), ("failed", 2, None, None))
        # What varied in a copy runs in the tree with its repeats, and is not marked safe for copies.
        self.assertEqual((by_name["flaky"]["status"], by_name["flaky"].get("ran_in"), by_name["flaky"]["parallel_safe"],
                          by_name["flaky"]["stability"]["exit_stable"]), ("passed", None, False, True))
        # A check that changed its copy ran in the tree too, where the baseline's snapshot finds what it changed.
        self.assertEqual((by_name["writer"]["status"], by_name["writer"].get("ran_in"), by_name["writer"]["parallel_safe"]),
                         ("passed", None, False))
        self.assertIn("# touched", (self.root / "module.py").read_text())
        # An output check's oracle is the tree's output: it runs there and is probed in a copy, as before.
        self.assertEqual((by_name["output"].get("ran_in"), by_name["output"]["parallel_safe"],
                          by_name["output"]["stability"]["runs"]), (None, True, 2))

    def test_a_scenario_file_settles_in_a_copy_and_a_check_that_is_slow_beside_others_keeps_its_place(self):
        # A scenario's runner records no path of the tree, so a baseline takes what it showed in a copy, as a
        # trial does; any other output check stays the tree's. And a check that took longer than the light limit
        # in every run of its copy is timed once more alone: that time decides whether its knockout is tried,
        # and the copy decided that it may run beside others.
        (self.root / "tests").mkdir()
        (self.root / "tests" / "scenario_one.py").write_text('def scenario_one():\n    """One."""\n    return 1\n')
        scenario = verification._checks([{"name": "scenario", "compare": "output", "scenario": True, "timeout": 60,
                                          "argv": [sys.executable, "-B", "tests/scenario_one.py"]}])[0]
        self.assertIs(scenario.get("scenario"), True)
        output = passing("output", "print('same')", compare="output")
        slow = passing("slow", "import time; time.sleep(1.5)")
        with patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}), check_executor.active(self.config):
            results = verification._run_checks(self.root, [self.interfering("steady"), scenario, output, slow], {},
                                               repeat_output=True, repeat_light=(2, 1.0), probe_copies=True)
        by_name = {item["name"]: item for item in results}
        self.assertEqual([item["status"] for item in results], ["passed"] * 4)
        self.assertEqual((by_name["scenario"].get("ran_in"), by_name["scenario"]["parallel_safe"],
                          by_name["scenario"]["stability"]["output_stable"]), ("copy", True, True))
        self.assertEqual((by_name["output"].get("ran_in"), by_name["output"]["parallel_safe"]), (None, True))
        self.assertEqual((by_name["slow"].get("ran_in"), by_name["slow"]["parallel_safe"], by_name["slow"]["weighed"]["run"]),
                         ("copy", True, verification.ALONE_IN_COPY))
        self.assertEqual(by_name["slow"]["stability"]["runs"], 3)  # twice in its copy, once more alone

    def timed(self, times):
        """verification._run_check, whose results say that each check took what ``times`` names: check name ->
        (seconds in a copy, seconds in the tree; None: the result names no time; a list for the copy: what
        its first run there took, its second, and so on, the last for every run after). The decisions read
        a result's time: a test that waited for them would decide by this machine's load."""
        original, runs = verification._run_check, {}

        def run(root, check):
            result = original(root, check)
            name = check["name"]
            if name in times:
                seconds = times[name][Path(root) == self.root]
                if Path(root) != self.root and isinstance(seconds, list):
                    runs[name] = runs.get(name, 0) + 1
                    seconds = seconds[min(runs[name], len(seconds)) - 1]
                if seconds is None:
                    result.pop("duration_seconds", None)
                else:
                    result["duration_seconds"] = seconds
            return result
        return patch.object(verification, "_run_check", run)

    def counted(self, name, where="0"):
        """A check that only says where it ran (``runs``); ``where``: an expression of its exit status there."""
        return passing(name, "import pathlib, sys, uuid\n"
                             f"pathlib.Path({str(self.count)!r}, {name!r} + '-' + uuid.uuid4().hex)"
                             ".write_text(str(pathlib.Path.cwd()))\n"
                             f"sys.exit({where})\n")

    def capture(self, checks, inputs=None, **options):
        with check_executor.active(self.config):
            results = verification._run_checks(self.root, checks, inputs or {}, **{
                "repeat_output": True, "repeat_light": (2, 1.0), "probe_copies": True, **options})
        return {item["name"]: item for item in results}

    def in_tree(self, name):
        return sum(tree == self.root for tree in self.runs(name))

    def ran(self, name):
        """How often the check ran, wherever: in its copy, alone in a copy of its own, in the tree."""
        return len(self.runs(name))

    def alone(self):
        path = self.job / check_executor.ALONE
        return json.loads(path.read_text()) if path.exists() else None

    PLAN = {"selection": {"kept": ["app", "a", "b", "c", "d"]},
            "capabilities": [{"id": "app", "parent": None, "files": []}, *({"id": leaf, "parent": "app", "files": [leaf + ".py"]}
                                                                         for leaf in "abcd")],
            "checks": {"retained": [{"name": "heavy", "capabilities": ["a"]}, {"name": "crowded", "capabilities": ["b"]},
                                    {"name": "steady", "capabilities": ["c"]}, {"name": "cold", "capabilities": ["d"]}]}}

    def matrix(self, results, light, names=("heavy", "crowded", "steady", "cold")):
        """(What the knockout matrix is expected to take for ``results``, what it would take if it ran exactly
        ``names``): it runs the checks that are light (leaf_test_validity: the others are skipped as heavy), each
        three times (the control, the knockout, the confirming run) for what its first run took."""
        from nanolize import leaf_test_validity
        policy = {"knockout_scope": "declared", "max_workers": 1, "light_seconds": light}
        return (leaf_test_validity.matrix_seconds(self.PLAN, results, policy),
                3 * sum(results[name]["duration_seconds"] + results[name].get("staging_seconds", 0) for name in names))

    def test_a_first_run_that_carried_a_cold_start_does_not_cost_a_check_its_copy(self):
        # Field report (detectron2, sixteen check workers on a node, light limit 60 s): the first sixteen checks,
        # started at once on a node that had not read the project's files, each took 46 s more in their first
        # run than in their repeats. The three that take 4 s stayed under the limit (50.8 s, then 4.3 and 3.8);
        # thirteen that take 8 to 31 s went over it. Before: those were left to the tree, ran there three times
        # one after another, and lost their mark: a third of the capture's checks, for a limit that only decides
        # whether a knockout is tried.
        checks = [self.counted(name) for name in ("steady", "cold", "under")]
        times = {"steady": (9.0, 9.0), "cold": ([70.0, 8.5, 7.9], 8.2), "under": ([50.8, 4.3, 3.8], 4.0)}
        with self.timed(times):
            first = self.capture(checks, repeat_light=(3, 60.0))
        # Settled in its copy, with the repeats a light check gets, and nothing of it in the tree.
        self.assertEqual([(first[name]["status"], first[name].get("ran_in"), first[name]["parallel_safe"], first[name]["stability"]["runs"],
                           self.in_tree(name)) for name in times], [("passed", "copy", True, 3, 0)] * 3)
        # Light, by the fastest of its repeats in the copy, which the result names beside its first run's time.
        self.assertEqual(first["cold"]["weighed"], {"seconds": 7.9, "run": verification.REPEAT_IN_COPY})
        self.assertEqual([verification.weight_seconds(first[name]) for name in times], [9.0, 7.9, 50.8])
        self.assertEqual(["weighed" in first[name] for name in times], [False, True, False])  # one whose first run was within it is as it was
        # The time on record stays the first run's: a batch's time, the matrix's expectation and a candidate's
        # timeout are counted from it, and a candidate's first run on such a node is as slow.
        self.assertEqual([first[name]["duration_seconds"] for name in times], [9.0, 70.0, 50.8])
        self.assertEqual(verification.candidate_timeouts(checks, list(first.values())), {"cold": 220, "under": 163, "steady": 37})
        # The knockout is tried: the matrix runs it, and expects it to take what its first run took.
        retained = {**first, "heavy": first["steady"], "crowded": first["steady"]}
        tried, all_four = self.matrix(retained, 60.0)
        self.assertAlmostEqual(tried, all_four)
        plain = {name: {key: value for key, value in result.items() if key != "weighed"} for name, result in retained.items()}
        self.assertAlmostEqual(*self.matrix(plain, 60.0, names=("heavy", "crowded", "steady")))  # by its first run it was heavy
        self.assertIsNone(self.alone())  # nothing ran alone: the job has no time alone to keep

    def test_a_check_over_the_limit_in_every_run_of_its_copy_keeps_its_place_and_is_timed_alone_once(self):
        # Review of the ported commit, M2. Whether a check may run beside others, and whether it is light, are
        # two questions. Before: a check that passed and repeated the same in a clean copy and was slow there
        # was left to the tree altogether, so it lost its mark for its time: every comparison of a candidate
        # ran it one at a time, in every job with more than one check worker, the heavy checks first of all.
        # (What a check took: in its copy twice, then alone in a copy with nothing beside it.)
        checks = [self.counted(name) for name in ("steady", "heavy", "crowded", "untimed", "cold", "edge")]
        times = {"steady": (0.2, 99.0), "heavy": ([9.0, 9.0, 7.0], 99.0), "crowded": ([9.0, 9.0, 0.2], 99.0),
                 "untimed": ([None, None, 0.3], 99.0), "cold": ([9.0, 0.3], 99.0), "edge": ([9.0, 1.0], 99.0)}
        with self.timed(times):
            first = self.capture(checks, repeat_light=(3, 1.0))
        self.assertEqual([first[name]["status"] for name in times], ["passed"] * 6)
        # The mark after a first capture: the copy's word, for each of them.
        self.assertEqual([(first[name].get("ran_in"), first[name]["parallel_safe"]) for name in times], [("copy", True)] * 6)
        # One run alone for a check that no run of its copy showed to be light (a result that names no time
        # counts as over the limit, as where the repeats are chosen), and none for the others: a repeat within
        # the limit, also one that took exactly the limit, shows a check light.
        self.assertEqual([first[name].get("weighed") for name in times],
                         [None, {"seconds": 7.0, "run": verification.ALONE_IN_COPY}, {"seconds": 0.2, "run": verification.ALONE_IN_COPY},
                          {"seconds": 0.3, "run": verification.ALONE_IN_COPY}, {"seconds": 0.3, "run": verification.REPEAT_IN_COPY},
                          {"seconds": 1.0, "run": verification.REPEAT_IN_COPY}])
        self.assertEqual([self.ran(name) for name in times], [3, 3, 3, 3, 3, 3])  # heavy: two in its copy, one alone
        self.assertEqual([first[name].get("duration_seconds") for name in times], [0.2, 9.0, 9.0, None, 9.0, 9.0])  # the first run's
        self.assertEqual([first[name]["stability"]["runs"] for name in times], [3] * 6)
        self.assertEqual([(first[name]["stability"]["exit_stable"], first[name]["stability"]["output_stable"])
                          for name in times], [(True, True)] * 6)
        # Nothing of any of them ran in the tree (review conc2, M1: the run alone was made there).
        self.assertEqual([self.in_tree(name) for name in times], [0] * 6)
        # The knockout's decision reads that time: the matrix runs the ones that are light alone or in a repeat,
        # and skips the one that is heavy alone (leaf_test_validity: heavy_check).
        self.assertAlmostEqual(*self.matrix(first, 1.0, names=("crowded", "steady", "cold")))
        plain = {name: {key: value for key, value in result.items() if key != "weighed"} for name, result in first.items()}
        self.assertAlmostEqual(*self.matrix(plain, 1.0, names=("steady",)))  # by the first runs: steady alone
        # The job keeps the times of the runs alone, and no time of a run beside others.
        self.assertEqual({name: entry["seconds"] for name, entry in self.alone().items()}, {"heavy": 7.0, "crowded": 0.2, "untimed": 0.3})
        # A candidate's batch runs each of them beside the others: nothing of it in the tree.
        with self.timed(times), check_executor.active(self.config):
            compared = verification._run_checks(self.root, checks, {}, parallel={name for name in times if first[name]["parallel_safe"]},
                                                expected={name: first[name] for name in times})
        self.assertEqual([(item["status"], item.get("ran_in")) for item in compared], [("passed", "copy")] * 6)
        self.assertEqual([self.in_tree(name) for name in times], [0] * 6)

    def test_the_run_alone_is_made_in_a_copy_and_leaves_the_tree_as_a_candidates_is(self):
        # Review conc2, M1. The run alone was made in the original's tree. A candidate runs such a check in a
        # copy and nowhere else, so what the check leaves where it runs (a log: nothing a copy is measured by)
        # lay in the original's tree and in no candidate's, and the run came before the checks the tree runs.
        steady = self.counted("steady")
        late = passing("late", "import pathlib\npathlib.Path('left-by-late.log').write_text('x')\n")
        # In order: a check that is first in the plan, is the tree's (it fails in a copy), and passes only
        # where the later one has not run.
        early = passing("early", "import pathlib, sys\n"
                                 f"here = pathlib.Path.cwd() == pathlib.Path({str(self.root)!r})\n"
                                 "sys.exit(0 if here and not pathlib.Path('left-by-late.log').exists() else 5)\n")
        times = {"late": (9.0, 7.0), "steady": (0.2, 0.2)}
        with self.timed(times):
            results = self.capture([early, late, steady])
        self.assertEqual((results["early"]["status"], results["early"]["exit_code"], results["early"].get("ran_in")), ("passed", 0, None))
        self.assertEqual((results["late"].get("ran_in"), results["late"]["parallel_safe"], results["late"]["weighed"]["run"]),
                         ("copy", True, verification.ALONE_IN_COPY))
        self.assertFalse((self.root / "left-by-late.log").exists())  # the tree is as it was
        # The original's tree and a candidate's that holds the original's files: an output check that reads
        # the tree shows the same in both (before: the candidate regressed on it).
        listing = passing("listing", "import pathlib; print(sorted(p.name for p in pathlib.Path('.').iterdir()))", compare="output")
        checks = [steady, late, listing]
        with self.timed(times):
            baseline = self.capture(checks)
        candidate = self.base / "candidate"
        shutil.copytree(self.root, candidate)
        marked = {name for name, result in baseline.items() if result.get("parallel_safe") is True}
        self.assertIn("late", marked)
        original = verification._run_check

        def run(tree, check):  # the helper's times, for the candidate's tree
            result = original(tree, check)
            if check["name"] in times:
                result["duration_seconds"] = times[check["name"]][Path(tree) == candidate]
            return result
        with patch.object(verification, "_run_check", run), check_executor.active(self.config):
            compared = {item["name"]: item for item in verification._run_checks(
                candidate, checks, {}, parallel=marked, expected={name: baseline[name] for name in marked})}
        self.assertEqual(baseline["listing"]["stdout"].strip(), "['data.txt']")
        self.assertEqual(compared["listing"]["stdout"], baseline["listing"]["stdout"])
        self.assertEqual(verification.compare_result(listing, baseline["listing"], compared["listing"]), ("passed", None))

    def test_a_check_whose_frozen_file_changed_is_not_the_check_that_was_timed(self):
        # Review conc2, W6 (1): a baseline makes a check's mark with the inputs the check is frozen with, so a
        # designed file that was written again is not known to be heavy alone for the file before it.
        def frozen():
            return {"heavy": verification._refresh_inputs(self.root, {"heavy": {"data.txt": {}}})["heavy"]}
        checks = [self.counted("steady"), self.counted("heavy")]
        times = {"heavy": (9.0, 99.0), "steady": (0.2, 0.2)}
        with self.timed(times):
            self.capture(checks, inputs=frozen())
            self.assertEqual(self.ran("heavy"), 3)  # twice in its copy, once alone
            self.capture(checks, inputs=frozen())
            self.assertEqual(self.ran("heavy"), 5)  # known heavy alone: twice in its copy
            (self.root / "data.txt").write_text("another file\n")
            again = self.capture(checks, inputs=frozen())
        self.assertEqual((self.ran("heavy"), again["heavy"]["weighed"]["run"]), (8, verification.ALONE_IN_COPY))  # timed alone anew

    def test_a_baseline_without_a_light_limit_asks_none_of_it(self):
        # A job without a leaf test policy: no knockout, so no limit to hold a check to. As it always was.
        checks = [self.counted(name) for name in ("steady", "heavy", "cold")]
        times = {"steady": (0.2, 0.2), "heavy": (900.0, 700.0), "cold": ([900.0, 0.3], 0.3)}
        with self.timed(times):
            results = self.capture(checks, repeat_light=None)
        self.assertEqual([(results[name].get("ran_in"), results[name]["parallel_safe"], results[name]["stability"]["runs"],
                           results[name]["duration_seconds"], "weighed" in results[name], self.in_tree(name)) for name in times],
                         [("copy", True, 2, 0.2, False, 0), ("copy", True, 2, 900.0, False, 0), ("copy", True, 2, 900.0, False, 0)])
        self.assertIsNone(self.alone())

    def test_a_baselines_check_that_is_over_the_limit_in_the_tree_is_heavy_after_one_run(self):
        # A trial's file whose first run was over the limit is run once more where it ran. A baseline's check
        # in the tree is not: there a first run over the limit means heavy, as it always did, and a second run
        # of every heavy check would cost every capture of every job.
        self.config["check_executor"] = {"kind": "local"}  # one check worker: nothing goes into a copy
        with self.timed({"heavy": (0.2, 70.0), "steady": (0.2, 8.0)}):
            results = self.capture([self.counted("steady"), self.counted("heavy")], repeat_light=(3, 60.0))
        self.assertEqual((results["heavy"]["status"], results["heavy"]["duration_seconds"], self.in_tree("heavy")), ("passed", 70.0, 1))
        self.assertNotIn("stability", results["heavy"])
        self.assertNotIn("weighed", results["heavy"])
        self.assertEqual((results["steady"]["stability"]["runs"], self.in_tree("steady")), (3, 3))
        # The same batch as a trial's (other seeds for its repeats): the heavy file is asked once more.
        with self.timed({"heavy": (0.2, 70.0), "steady": (0.2, 8.0)}):
            tried = self.capture([self.counted("steady"), self.counted("heavy")], repeat_light=(3, 60.0), vary=True)
        self.assertEqual((tried["heavy"]["stability"]["runs"], "weighed" in tried["heavy"], self.in_tree("heavy")), (2, False, 3))

    def test_where_the_run_alone_does_not_show_what_the_first_copy_showed_the_tree_is_asked(self):
        # Review conc2, W1. The run alone is a copy's run. Where it fails, or shows something else than the first
        # copy showed, the copies settle nothing and the tree is asked, in order, as of any check that failed
        # or varied in its copy: that run is its result, and it has no mark. (Before, the run alone was the
        # tree's own first run of the check, and where it failed there it was dropped: two passes in a copy, a
        # failure in the tree and a pass in the tree were recorded as one pass.)
        third = passing("third", "import pathlib, sys, uuid\n"
                                 f"notes = pathlib.Path({str(self.count)!r})\n"
                                 "before = len(list(notes.glob('third-*')))\n"
                                 "(notes / ('third-' + uuid.uuid4().hex)).write_text(str(pathlib.Path.cwd()))\n"
                                 "sys.exit(3 if before == 2 else 0)\n")  # its third run fails: the one alone
        with self.timed({"third": (9.0, 0.2), "steady": (0.2, 0.2)}):
            results = self.capture([self.counted("steady"), third])
        self.assertEqual((results["third"]["status"], results["third"].get("ran_in"), results["third"].get("parallel_safe"),
                          results["third"].get("weighed")), ("passed", None, False, None))
        self.assertEqual((self.ran("third"), self.in_tree("third")), (5, 2))  # two in its copy, one alone, the tree's two
        self.assertEqual((results["third"]["stability"]["runs"], results["third"]["stability"]["exit_stable"]), (2, True))  # the tree's
        self.assertEqual((results["steady"]["status"], results["steady"].get("ran_in")), ("passed", "copy"))
        # A pass that shows something else alone than it showed in its first copy: a scenario whose case
        # returns whether it has run twice before.
        (self.root / "tests").mkdir()
        (self.root / "tests" / "scenario_where.py").write_text(
            "import pathlib\nimport uuid\n\n\ndef scenario_where():\n"
            "    notes = pathlib.Path(%r)\n    before = len(list(notes.glob('where-*')))\n"
            "    (notes / ('where-' + uuid.uuid4().hex)).write_text(str(pathlib.Path.cwd()))\n"
            "    return before >= 2\n" % str(self.count))
        where = verification._checks([{"name": "where", "compare": "output", "scenario": True, "timeout": 60,
                                       "argv": [sys.executable, "-B", "tests/scenario_where.py"]}])[0]
        with self.timed({"where": (9.0, 0.2), "steady": (0.2, 0.2)}):
            results = self.capture([self.counted("steady"), where])
        self.assertEqual((results["where"]["status"], results["where"].get("ran_in"), results["where"]["parallel_safe"],
                          results["where"].get("weighed")), ("passed", None, False, None))
        [case] = results["where"]["scenario"]["cases"].values()
        self.assertEqual(case["observed"]["returned"], "True")  # what the tree showed, after the two copies
        self.assertEqual(self.in_tree("where"), 2)
        # A run alone that changed a source file of its copy: what a copy observed counts only where the copy
        # stayed as it was.
        (self.root / "module.py").write_text("VALUE = 1\n")
        writes = passing("writes", "import pathlib, uuid\n"
                                   f"notes = pathlib.Path({str(self.count)!r})\n"
                                   "before = len(list(notes.glob('writes-*')))\n"
                                   "(notes / ('writes-' + uuid.uuid4().hex)).write_text(str(pathlib.Path.cwd()))\n"
                                   "if before == 2:\n    pathlib.Path('module.py').write_text('VALUE = 2\\n')\n")
        with self.timed({"writes": (9.0, 0.2), "steady": (0.2, 0.2)}):
            results = self.capture([self.counted("steady"), writes])
        self.assertEqual((results["writes"]["status"], results["writes"].get("ran_in"), results["writes"]["parallel_safe"],
                          results["writes"].get("weighed")), ("passed", None, False, None))
        self.assertEqual(((self.root / "module.py").read_text(), self.in_tree("writes")), ("VALUE = 1\n", 2))

    def test_the_checks_that_are_timed_alone_run_one_after_another(self):
        # Alone is what the time is for: two checks that are over the limit in every run of their copies do not
        # run their one more run beside each other. Each says, in that run, whether the other was running.
        def lone(name, other):
            return passing(name, "import pathlib, sys, time, uuid\n"
                                 f"notes = pathlib.Path({str(self.count)!r})\n"
                                 f"before = len(list(notes.glob({name!r} + '-*')))\n"
                                 f"(notes / ({name!r} + '-' + uuid.uuid4().hex)).write_text(str(pathlib.Path.cwd()))\n"
                                 "if before != 2:\n    sys.exit(0)\n"
                                 f"mine, theirs = notes / ('running.' + {name!r}), notes / ('running.' + {other!r})\n"
                                 "mine.write_text('x')\n"
                                 "time.sleep(0.5)\n"
                                 "beside = theirs.exists()\n"
                                 "mine.unlink()\n"
                                 "sys.exit(7 if beside else 0)\n")
        checks = [self.counted("steady"), lone("one", "two"), lone("two", "one")]
        with self.timed({"one": (9.0, 99.0), "two": (9.0, 99.0), "steady": (0.2, 0.2)}):
            results = self.capture(checks)
        self.assertEqual([(results[name]["status"], results[name].get("ran_in"), results[name]["weighed"]["run"], self.in_tree(name))
                          for name in ("one", "two")], [("passed", "copy", verification.ALONE_IN_COPY, 0)] * 2)

    def test_a_check_that_a_baseline_of_the_job_saw_heavy_alone_is_not_timed_alone_again(self):
        # A check that is over the limit in every run of its copy runs once more alone for its time. Before: in
        # every baseline of a job, also where the first had found the check heavy alone too: each such check ran
        # once more, one after another, two or three times in a job, to learn again that its leaf's knockout
        # is not tried.
        checks = [self.counted("steady"), self.counted("heavy"), self.counted("crowded")]
        times = {"heavy": ([9.0, 9.0, 7.0, 9.0], 99.0), "crowded": ([9.0, 9.0, 0.2, 9.0, 9.0, 0.2], 99.0), "steady": (0.2, 99.0)}
        with self.timed(times):
            first = self.capture(checks)
        self.assertEqual([(name, first[name].get("ran_in"), first[name]["parallel_safe"], verification.weight_seconds(first[name]))
                          for name in ("steady", "heavy", "crowded")],
                         [("steady", "copy", True, 0.2), ("heavy", "copy", True, 7.0), ("crowded", "copy", True, 0.2)])
        self.assertEqual((self.ran("steady"), self.ran("heavy"), self.ran("crowded")), (2, 3, 3))
        # The job keeps what each took alone, apart from what its batches took (TIMES holds times beside others).
        kept = self.alone()
        self.assertEqual({name: entry["seconds"] for name, entry in kept.items()}, {"heavy": 7.0, "crowded": 0.2})
        self.assertFalse((self.job / check_executor.TIMES).exists())
        with self.timed(times):
            second = self.capture(checks)
        # Heavy alone and beside others: the copy settles it and names no other time than its first run's, which
        # is over the limit as its time alone was (leaf_test_validity: heavy_check either way). It was not
        # timed alone again: its two runs in its copy are all.
        self.assertEqual((second["heavy"].get("ran_in"), second["heavy"]["parallel_safe"], second["heavy"]["duration_seconds"],
                          second["heavy"].get("weighed"), verification.weight_seconds(second["heavy"])), ("copy", True, 9.0, None, 9.0))
        self.assertEqual(self.ran("heavy"), 5)
        # Light alone and slow beside others: its time alone decides, in every baseline.
        self.assertEqual((second["crowded"].get("ran_in"), second["crowded"]["weighed"]),
                         ("copy", {"seconds": 0.2, "run": verification.ALONE_IN_COPY}))
        self.assertEqual(self.ran("crowded"), 6)
        self.assertEqual(self.alone(), kept)  # a time beside others is no time alone: the record is what it was
        self.assertEqual([self.in_tree(name) for name in ("steady", "heavy", "crowded")], [0, 0, 0])

    def test_a_time_alone_is_the_time_of_the_check_that_ran_and_of_a_baseline_of_a_job(self):
        times = {"heavy": ([9.0, 9.0, 7.0, 9.0, 9.0, 7.0], 99.0)}  # twice in its copy and once alone, and so again
        alone = {"seconds": 7.0, "run": verification.ALONE_IN_COPY}
        with self.timed(times):
            self.capture([self.counted("steady"), self.counted("heavy")])
            # Another check under the same name (a designed file that was written again runs other code): not known.
            other = {**self.counted("heavy"), "timeout": 61}
            again = self.capture([self.counted("steady"), other])
        self.assertEqual((again["heavy"].get("weighed"), self.ran("heavy"), self.in_tree("heavy")), (alone, 6, 0))
        marks = {"heavy": verification._alone_mark(self.counted("heavy"), {}), "steady": verification._alone_mark(self.counted("steady"), {})}
        with check_executor.active(self.config):
            # The newest time alone is the one kept, with the mark of the check that ran.
            self.assertEqual(check_executor.heavy_alone(marks, 1.0), [])
            self.assertEqual(check_executor.heavy_alone({"heavy": verification._alone_mark(other, {})}, 1.0), ["heavy"])
            self.assertEqual(check_executor.heavy_alone({"heavy": verification._alone_mark(other, {})}, 7.0), [])  # not longer
            # What the check is frozen with is part of it.
            self.assertNotEqual(verification._alone_mark(other, {}), verification._alone_mark(other, {"tests/a.py": {"sha256": "1"}}))
        # A capture by hand is no job's: it is told nothing, and keeps nothing.
        self.assertEqual(check_executor.heavy_alone({"heavy": verification._alone_mark(other, {})}, 1.0), [])
        (self.job / check_executor.ALONE).unlink()
        check_executor.timed_alone([{"name": "heavy", "status": "passed", "duration_seconds": 7.0}], marks)
        self.assertIsNone(self.alone())
        with self.timed({"heavy": (9.0, 9.0)}):
            # Nor does a batch that is no baseline keep a time: a trial of designed files, a comparison.
            self.capture([self.counted("steady"), self.counted("heavy")], vary=True)
            self.capture([self.counted("steady"), self.counted("heavy")], probe_copies=False)
            self.assertIsNone(self.alone())
            # A check that did not pass alone has no time, and a record that cannot be read counts for nothing.
            failing = passing("heavy", "raise SystemExit(3)")
            self.capture([self.counted("steady"), failing])
            self.assertIsNone(self.alone())
        (self.job / check_executor.ALONE).write_text('{"heavy": {"seconds": "long", "mark": 3}, "x": [1]}')
        before = (self.ran("heavy"), self.in_tree("heavy"))
        with self.timed(times):
            self.assertEqual(self.capture([self.counted("steady"), self.counted("heavy")])["heavy"].get("weighed"), alone)
        # Not known: timed alone once more (twice in its copy, once alone, nothing in the tree).
        self.assertEqual((self.ran("heavy"), self.in_tree("heavy")), (before[0] + 3, before[1]))
        self.assertEqual(sorted(self.alone()), ["heavy"])
        # And only a time alone is kept: of a copy's result, the time of a run alone that it names, and neither
        # its first run's nor the fastest of its repeats there.
        copied = {"name": "steady", "status": "passed", "duration_seconds": 5.0, "ran_in": "copy"}
        with check_executor.active(self.config):
            check_executor.timed_alone([copied], marks)
            check_executor.timed_alone([{**copied, "weighed": {"seconds": 0.4, "run": verification.REPEAT_IN_COPY}}], marks)
            self.assertEqual(sorted(self.alone()), ["heavy"])
            check_executor.timed_alone([{**copied, "weighed": {"seconds": 0.6, "run": verification.ALONE_IN_COPY}}], marks)
            self.assertEqual(self.alone()["steady"]["seconds"], 0.6)

    def test_every_check_of_a_copy_that_was_changed_runs_in_the_tree(self):
        # One copy for two checks: what the first changed there, the second ran on.
        (self.root / "module.py").write_text("VALUE = 1\n")
        writer = passing("writer", "import pathlib\npathlib.Path('module.py').write_text('VALUE = 2\\n')\n")
        reader = passing("reader", "import module")
        made, original = [], verification._copy_tree

        def copy(root, target):
            made.append(target)
            if len(made) > 1:
                raise OSError(28, "No space left on device")
            return original(root, target)

        with check_executor.active(self.config), patch.object(verification, "_copy_tree", copy):
            results = verification._run_checks(self.root, [writer, reader], {}, repeat_output=True, probe_copies=True)
        self.assertEqual([(item["status"], item.get("ran_in"), item["parallel_safe"]) for item in results],
                         [("passed", None, False), ("passed", None, False)])
        self.assertEqual((self.root / "module.py").read_text(), "VALUE = 2\n")

    def test_a_batch_that_asks_for_other_seeds_settles_nothing_in_a_copy_of_a_tree_no_repository_lists(self):
        # The trial of designed files repeats each file under other hash seeds (``vary``) and then looks at
        # what its tree was left with. Before: with more than one worker its checks were settled in copies
        # as a baseline's are, where every repeat took the first run's seed and nothing a check left reached
        # the tree: a file whose result follows the order of a set, and one that leaves a file behind, were
        # accepted as they were before a trial did either. A trial's tree is a worktree of a repository
        # beside it, and there its files now run in copies that are compared whole after each
        # (test_trial_copies). This tree is a plain folder that no repository lists: nothing could list a
        # copy's files safely, so every check of the batch runs in the tree, as it did.
        checks = [ordered("first"), ordered("second"),
                  passing("leaves", "import pathlib; pathlib.Path('left.txt').write_text('x')")]

        def batch(**asked):
            with check_executor.active(self.config), patch.dict(os.environ):
                os.environ.pop("PYTHONHASHSEED", None)  # a first run's seed is nanolize's default, as in a job
                results = verification._run_checks(self.root, checks, {}, repeat_output=True, repeat_light=(3, 60),
                                                   probe_copies=True, **asked)
            return [(item["name"], item["status"], item.get("ran_in"), item["parallel_safe"],
                     item["stability"]["exit_stable"], item["stability"].get("hash_seeds")) for item in results]

        # The trial's batch: every check in the tree, its repeats under other seeds, and what it left is there
        # to find. Each is then run once in a copy, as before copies settled anything, and marked by that.
        self.assertEqual(batch(vary=True), [("first", "passed", None, True, False, ["1", "2"]),
                                            ("second", "passed", None, True, False, ["1", "2"]),
                                            ("leaves", "passed", None, True, True, ["1", "2"])])
        self.assertTrue((self.root / "left.txt").exists())
        (self.root / "left.txt").unlink()
        # A baseline of a job's own checks asks for no other seed: settled in copies, under the one seed.
        # Only the two that leave nothing are held to it. Where the check that leaves a file runs is the
        # documented limit of the copies (they watch monitored kinds alone), not a behaviour this test wants.
        own = batch()
        self.assertEqual(own[:2], [(name, "passed", "copy", True, True, None) for name in ("first", "second")])
        self.assertEqual(own[2][:2], ("leaves", "passed"))
        # One worker: the trial's batch is what it always was, and nothing is marked.
        self.config["check_executor"] = {"kind": "local"}
        with check_executor.active(self.config), patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            alone = verification._run_checks(self.root, checks, {}, repeat_output=True, repeat_light=(3, 60),
                                             probe_copies=True, vary=True)
        self.assertEqual([(item.get("ran_in"), item.get("parallel_safe"), item["stability"]["exit_stable"],
                           item["stability"].get("hash_seeds")) for item in alone],
                         [(None, None, False, ["1", "2"])] * 2 + [(None, None, True, ["1", "2"])])


class JobTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def baseline(self, job):
        """The job's full original baseline: its results and the environment they were observed in."""
        summary = json.loads(self.private(job, "baseline-result.json").read_text())
        return json.loads(Path(summary["original_baseline_path"]).read_text())

    def finish(self, key="direct", **options):
        controller = self.controller(**options)
        job, config = self.direct_job(controller, key)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        return job, config

    def test_a_job_under_a_temporary_directory_runs_its_checks_here(self):
        # By the rule itself, not by the variable that scripts/run_tests.py sets: without the variable,
        # and whatever scheduler this machine has, the test job decides for this machine.
        scheduler = Scheduler()
        with patch.dict(os.environ), patch.object(check_executor, "_command", scheduler):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            job, config = self.finish()
        self.assertEqual(config["check_executor"], {"kind": "auto"})
        state = json.loads(self.private(job, check_executor.STATE).read_text())
        self.assertEqual((state["kind"], state["requested"]), ("local", "auto"))
        self.assertTrue(state["reason"].startswith("kept under the temporary directory: "), state["reason"])
        self.assertEqual(scheduler.calls, [])
        # A job that is kept here by this rule, or by the variable, says nothing about it in its events:
        # its record does not depend on how it was started (a fixed job's record is compared byte for byte).
        events = [event["message"] for event in json.loads(self.private(job, "public.json").read_text())["events"]]
        self.assertFalse([message for message in events if message.startswith("The job's checks run")])
        # Change 4.2: a job that looked for a node and found a reason not to use one says so as it starts.
        with patch.dict(os.environ), patch.object(check_executor, "detect",
                                                  return_value={"kind": "local", "reason": "no partition is up"}):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            told, _ = self.finish("found-no-partition")
        events = [event["message"] for event in json.loads(self.private(told, "public.json").read_text())["events"]]
        self.assertIn("The job's checks run on this machine: no partition is up.", events)
        self.assertLess(events.index("The job's checks run on this machine: no partition is up."),
                        events.index("Creating an isolated branch and worktree."))
        # A single job whose owner set this machine says so as it starts as well. Before, it said nowhere in
        # its events where its checks run, while a job on a node and a pair did.
        set_here, _ = self.finish("set-to-this-machine", check_executor={"kind": "local"})
        events = [event["message"] for event in json.loads(self.private(set_here, "public.json").read_text())["events"]]
        place = "The job's checks run on this machine: the check executor is set to this machine (kind local)."
        self.assertEqual(events.count(place), 1)
        self.assertLess(events.index(place), events.index("Creating an isolated branch and worktree."))
        self.assertFalse(self.private(job, check_executor.BATCHES).exists())
        # Under the variable nothing is decided for the job, and nothing is saved.
        with patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"}):
            other, _ = self.finish("under-the-variable")
        self.assertFalse(self.private(other, check_executor.STATE).exists())

    def report(self, job):
        return json.loads(self.private(job, "verification.json").read_text())

    def delivered(self, job):
        """The delivered tree: every file's text, by path."""
        tree = self.private(job, "worktree")
        return {path.relative_to(tree).as_posix(): path.read_text() for path in sorted(tree.rglob("*"))
                if path.is_file() and not {".git", ".nanolize"} & set(path.relative_to(tree).parts)}

    def on_nodes(self):
        """A scheduler whose node is this machine, for the job the test finishes next."""
        scheduler = Scheduler()
        self.addCleanup(scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "_command", scheduler),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}),
                        patch.object(check_executor, "POLL_SECONDS", 0.05)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)
        return scheduler

    def allocations(self, job, scheduler):
        """What each allocation of the job that stayed ran, in the order they were asked for."""
        folders = sorted(self.private(job, check_executor.BATCHES).iterdir(),
                         key=lambda path: int(json.loads((path / "job.json").read_text())["job_id"]))
        return [scheduler.served(folder) for folder in folders]

    def test_a_whole_job_on_nodes_ends_as_the_same_job_does_here(self):
        here, _ = self.finish()
        scheduler = self.on_nodes()
        job, _ = self.finish("on-nodes")
        state = json.loads(self.private(job, check_executor.STATE).read_text())
        self.assertEqual((state["kind"], state["confirmed"], state["node"]), ("slurm", True, HERE))
        # Change 4.3: the probe, then one allocation that stays for every batch of the job: the
        # baseline and the comparison waited in the queue once (before: once each).
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe", "_run_checks"])
        self.assertEqual(len(scheduler.ran("sbatch")), 2)
        record = json.loads(self.private(job, "public.json").read_text())
        events = [event["message"] for event in record["events"]]
        place = ("The job's checks run on a compute node (Slurm). Installation checks and preparation recipes "
                 "run on this machine.")
        self.assertIn(place, events)
        # A batch that waits for a node says so in the job's events (test_check_executor_requests.QueueEventTests).
        # Here every batch started at once, so none did, and the first thing the job says of itself is where
        # its checks run. (For some commits each submission said that it was queued and that it had started.)
        self.assertEqual([code for event in record["events"] for code in event.get("codes", []) if code.startswith("batch_")], [])
        self.assertEqual(events.index(place), 1)
        [served] = self.allocations(job, scheduler)
        self.assertGreaterEqual(served.count("_run_checks"), 2)
        self.assertEqual(set(served), {"_run_checks"})
        self.assertEqual(self.baseline(job)["environment"]["check_executor"], {"kind": "slurm", "node": HERE})
        # Before: this test never read the report. The node was written into the job's state after
        # the first batch, the baseline's environment changed during its own checks, and the job
        # ended "unverified" where the same job here ends "checks_passed".
        node, local = self.report(job), self.report(here)
        self.assertEqual((node["status"], local["status"]), ("checks_passed", "checks_passed"))
        environment = {"environment_changed", "environment_changed_during_checks"}
        self.assertEqual([issue["code"] for issue in node["issues"] if issue["code"] in environment], [])
        self.assertEqual([issue["code"] for issue in self.baseline(job).get("issues", []) if issue["code"] in environment], [])
        self.assertEqual([(item["name"], item["status"]) for item in node["checks"]],
                         [(item["name"], item["status"]) for item in local["checks"]])
        self.assertEqual(self.delivered(job), self.delivered(here))
        # Nothing of a batch stays behind: every result was read, so only the allocation's own folder
        # is left, without a request (the worker's environment) or an answer, and nothing was cancelled.
        [allocation] = self.private(job, check_executor.BATCHES).iterdir()
        self.assertEqual([path.name for path in allocation.rglob("*") if path.name in {"request.json", "result.json"}], [])
        self.assertEqual(list((allocation / "next").iterdir()), [])
        # The launch ended: the allocation it kept is released at once (before: it idled for five minutes).
        self.assertEqual(scheduler.ran("scancel"), [["scancel", json.loads((allocation / "job.json").read_text())["job_id"]]])
        self.assertTrue(json.loads((allocation / "job.json").read_text())["ended"])
        self.assertTrue(all(process.poll() is not None for process in scheduler.serving.values()))

    def test_the_leaf_knockouts_run_on_the_node_as_one_batch_and_find_what_they_find_here(self):
        # Change 4.1. Before: knockouts always ran on the worker's machine, where a check whose
        # baseline was observed on a node could not reproduce it and so was never assessed.
        validated = {"check_validation": {"design": False}}
        here, _ = self.finish(**validated)
        scheduler = self.on_nodes()
        job, _ = self.finish("on-nodes", **validated)
        # The whole matrix is one batch. It asks for its time by what the checks took when the baseline
        # observed them, which the baseline's allocation has left, and that allocation has the CPUs of the
        # matrix's pool: one allocation serves the baseline's checks, the matrix and the comparison. (Before,
        # the matrix asked for an hour, the policy's budget, and so waited in the queue for an allocation of
        # its own.)
        self.assertEqual([request["function"] for request in scheduler.requests], ["probe", "_run_checks"])
        self.assertEqual(self.allocations(job, scheduler), [["_run_checks", "knockouts", "_run_checks"]])
        matrices = [self.baseline(item)["validity"]["matrix"] for item in (job, here)]
        self.assertEqual(matrices[0], matrices[1])
        self.assertEqual(matrices[0], {"core-contract": {"core": {"kill_kind": "behavior", "outcome": "killed"}}})
        # A node without git cannot export the frozen commit: the matrix then runs where the worker runs.
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(leaf_test_validity.shutil, "which", return_value=None):
                self.assertIsNone(leaf_test_validity.knockouts(directory, {}, {}, {}, {}, {}, {}, 10))

    def test_a_job_whose_gpu_checks_get_no_gpu_goes_on_without_them_and_says_so(self):
        # G4, the whole job. Before: the batch that held a check that declares GPUs was the baseline itself,
        # and a scheduler that refused it, or did not start it in time, ended the job in its freeze.
        self.manifest["checks"].append({"name": "core-on-two-gpus", "argv": [sys.executable, "-B", "-c", "import core"],
                                        "capabilities": ["core"], "gpus": 2})
        scheduler = NoGpus(refusing=True)
        self.addCleanup(scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "_command", scheduler),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}),
                        patch.object(check_executor, "POLL_SECONDS", 0.05)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)
        job, _ = self.finish("no-gpus", check_validation={"design": False},
                             check_executor={"kind": "auto", "partition": "cpu", "gpu_partition": "gpu"})
        # The check that needs no GPU was observed on the original, and its leaf was knocked out; the one that
        # declares GPUs did not run, with the reason, in a baseline that says so of it.
        baseline = self.baseline(job)
        results = {item["name"]: item for item in baseline["results"]}
        self.assertEqual(results["core-contract"]["status"], "passed")
        # The row of a whole job's baseline keeps which it was: here the scheduler refused the request.
        self.assertEqual(results["core-on-two-gpus"], {"name": "core-on-two-gpus", "status": "not_run", "exit_code": None,
                                                       "reason": "no_gpu_within_wait_limit", "cause": check_executor.REFUSED})
        self.assertIn("core-on-two-gpus", [name for issue in baseline["issues"] if issue.get("code") == "preexisting_failure"
                                           for name in issue.get("checks", [])])
        matrix = baseline["validity"]["matrix"]
        self.assertEqual(matrix["core-contract"], {"core": {"kill_kind": "behavior", "outcome": "killed"}})
        self.assertEqual(matrix["core-on-two-gpus"], {"core": {"outcome": "not_assessed", "reason": "no_gpu_within_wait_limit"}})
        # Every batch that asked for GPUs went to the partition for them and was refused; no other asked for any.
        asked = [(part.split("=", 1)[1], any(option.startswith("--gpus=") for option in argv))
                 for argv in scheduler.ran("sbatch") for part in argv if part.startswith("--partition=")]
        self.assertEqual({place for place, gpus in asked if gpus}, {"gpu"})
        self.assertEqual({place for place, gpus in asked if not gpus}, {"cpu"})
        # One such batch in the whole job, the baseline's. A check whose run on the original got no GPU is
        # unverified whatever a candidate's run of it shows, so the comparison does not send it and queues for
        # no GPU (review F-3); its row there says why it did not run, and it is never a pass.
        self.assertEqual(sum(gpus for _, gpus in asked), 1)
        report = json.loads(self.private(job, "attempts/1/verification.json").read_text())
        (compared,) = [check for check in report["checks"] if check["name"] == "core-on-two-gpus"]
        self.assertEqual((compared["status"], compared["current"]["status"], compared["current"]["reason"]),
                         ("unverified", "not_run", "no_gpu_within_wait_limit"))
        # The job says it, with the check by its number in the job's record, and nothing of it is a pause.
        events = json.loads(self.private(job, "public.json").read_text())["events"]
        said = [event["message"] for event in events if "batch_gpus_not_had" in (event.get("codes") or [])]
        self.assertTrue(said)
        self.assertIn("A batch of 1 check that declares GPUs asked the scheduler for 2 GPUs on one node in partition gpu and "
                      "was refused by the scheduler", said[0])
        self.assertIn("That check is recorded as not run (no_gpu_within_wait_limit), and the job goes on", said[0])
        self.assertIn("The check that declares the most is check-2 (\"gpus\": 2).", said[0])
        self.assertNotIn("core-on-two-gpus", " ".join(said))
        self.assertFalse([event for event in events if event.get("status") == "paused"])

    def test_a_job_whose_gpu_delivery_check_gets_no_gpu_delivers_with_that_gap_and_repairs_nothing(self):
        # G4, the delivery. Before: the run of the owner's delivery checks that held a check that declares
        # GPUs was a compute node that cannot be used, and the job waited for its owner with a candidate
        # that every other check had passed.
        scheduler = NoGpus(refusing=True)
        self.addCleanup(scheduler.stop)
        for patcher in (patch.dict(os.environ), patch.object(check_executor, "_command", scheduler),
                        patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "test"}),
                        patch.object(check_executor, "POLL_SECONDS", 0.05)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)
        owners = [{"name": "eval-on-two-gpus", "argv": [sys.executable, "-B", "-c", "import core"], "gpus": 2},
                  {"name": "smoke", "argv": [sys.executable, "-B", "-c", "import core"]}]
        job, _ = self.finish("no-gpus-delivery", check_validation={"design": False}, candidate_checks=owners,
                             check_executor={"kind": "auto", "partition": "cpu", "gpu_partition": "gpu"})
        result = json.loads(self.private(job, "public.json").read_text())["result"]
        # One attempt: the check that did not run is no failure, and no author was asked to repair it.
        self.assertEqual(result["attempts"], 1)
        rows = json.loads(self.private(job, "attempts/1/candidate-checks.json").read_text())
        self.assertEqual(([(row["name"], row["status"], row.get("reason")) for row in rows["results"]], rows["all_passed"]),
                         ([("eval-on-two-gpus", "not_run", "no_gpu_within_wait_limit"), ("smoke", "passed", None)], True))
        # The delivery is no success without it, and says which kind of gap that is.
        self.assertIn("One of the gaps: delivery checks not run: 1 whose batch got no GPU on a compute node "
                      "(candidate-check-1; no_gpu_within_wait_limit).", result["summary"])
        self.assertNotIn("eval-on-two-gpus", json.dumps(result))  # by its id, never by its name
        events = json.loads(self.private(job, "public.json").read_text())["events"]
        said = [event["message"] for event in events if "batch_gpus_not_had" in (event.get("codes") or [])]
        self.assertIn("The check that declares the most is candidate-check-1 (\"gpus\": 2).", said[0])
        self.assertIn("the run of the owner's checks goes on with the others", said[0])
        self.assertNotIn("eval-on-two-gpus", " ".join(said))
        self.assertFalse([event for event in events if event.get("status") == "paused"])

    def test_a_knockout_matrix_gets_what_its_batch_allows_and_nothing_is_sent_without_a_budget(self):
        calls = []

        class Remote:
            def batch_seconds(self, seconds, measured=None):
                return 60 * 240  # four hours, whatever the budget

            def call(self, function, seconds, *, measured=None, **arguments):
                calls.append((function, seconds, arguments["budget"]))
                return {"sent": True}
        plan = {"selection": {"kept": []}, "capabilities": [], "checks": {"retained": []}}
        arguments = (Path("/nowhere"), plan, {}, {}, {}, {}, {"knockout_scope": "all", "max_workers": 4})
        with patch.object(check_executor, "remote", return_value=Remote()):
            self.assertEqual(leaf_test_validity._knockouts(*arguments, time.monotonic() + 10 * 3600), {"sent": True})
            function, seconds, budget = calls[0]
            self.assertEqual(function, "knockouts")
            self.assertAlmostEqual(seconds, 36000, delta=5)
            self.assertEqual(budget, 60 * 240 - 120)  # short of the batch's end: the matrix reports what it left out
            with patch.object(leaf_test_validity, "_knockouts_here", return_value={"here": True}) as here:
                self.assertEqual(leaf_test_validity._knockouts(*arguments, time.monotonic() - 1), {"here": True})
            self.assertEqual((len(calls), here.call_count), (1, 1))  # no budget: no batch

    def test_a_job_with_two_workers_ends_as_the_same_job_with_one(self):
        # Before: this test ran the two-worker job alone and compared it with nothing.
        one, _ = self.finish("one-worker", check_executor={"kind": "local", "workers": 1})
        two, _ = self.finish("two-workers", check_executor={"kind": "local", "workers": 2})
        self.assertEqual([item.get("parallel_safe") for item in self.baseline(two)["results"] if item["status"] == "passed"], [True])
        self.assertEqual([item.get("parallel_safe") for item in self.baseline(one)["results"]], [None])  # one worker marks nothing
        first, second = self.report(one), self.report(two)
        self.assertEqual([(item["current"]["status"], item["current"].get("ran_in")) for item in second["checks"]
                          if item["current"]["status"] != "not_run"], [("passed", "copy")])
        self.assertEqual([(item["current"]["status"], item["current"].get("ran_in")) for item in first["checks"]
                          if item["current"]["status"] != "not_run"], [("passed", None)])
        self.assertEqual((first["status"], second["status"]), ("checks_passed", "checks_passed"))
        self.assertEqual([(item["name"], item["status"]) for item in first["checks"]],
                         [(item["name"], item["status"]) for item in second["checks"]])
        self.assertEqual(self.delivered(one), self.delivered(two))

if __name__ == "__main__":
    unittest.main()
