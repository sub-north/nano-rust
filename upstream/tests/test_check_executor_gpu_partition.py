# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A partition of its own for the batches that need GPUs (check_executor gpu_partition, gpu_qos).

A job had one partition. A check may declare the GPUs it needs and a batch asks for as many as its
most demanding check declares, so a job with one such check was put on a GPU partition as a whole.
Checks are sent by need (tests/test_check_executor.py: GpuTests), and the batches that need GPUs go
to ``gpu_partition`` where the owner named one; every other batch goes to the job's own.

- A measurement (``measure``) of benchmark files that run on a GPU names ``gpu_partition`` and
  ``gpu_qos`` (else the job's QOS), and so does a batch of the job's checks that declare GPUs. The
  probe and every other batch name the job's own partition: the checks that declare no GPU, a
  measurement of processor files.
- An allocation of that partition takes the batches that go there, and no other allocation takes one.
- The kind of node is kept apart for the batches that need GPUs: they are held to the kind the first
  one that ran said it was, never to the probe's.
- The allocation of a measurement on a GPU does not stay for the job's next batch: it is ended when
  the measurement has answered, whatever ``keep_alive`` is.
- ``gpus_available`` says whether a batch that asks for GPUs can run at all.
- Without ``gpu_partition`` every command line is what it was.
- A measurement of files that run on a GPU asks for exactly one GPU, whatever the owner's ``gpus``
  is, and runs in no allocation that was given more. A measurement of processor files asks what
  the job's other batches ask and may run where they run.

Every scheduler here is the fake of tests/test_check_executor.py.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor as fakes
from nanolize import check_executor, performance
from nanolize.check_executor import CheckExecutorUnavailable, SlurmExecutor

OWNER = {"kind": "slurm", "partition": "cpu", "account": "team", "qos": "short", "constraint": "skylake",
         "exclude": "cpu-x1", "keep_alive": 0}
OTHER = {**fakes.HERE, "cpu": "another CPU model"}


def option(argv, name):
    """The values of ``--name=`` in a command line."""
    return [part.split("=", 1)[1] for part in argv if part.startswith("--" + name + "=")]


def bench(name, device=None, **declared):
    """A benchmark file as a measurement is sent it (performance._batches): its path, its check, and
    the device its workload runs on where the job measures what the project declares ("gpu"; a file
    of the processor names none, and neither does any file of a job that measures its leaves)."""
    return {"path": "bench/" + name + ".py", "capability": name, "kind": "time", "functions": [],
            "check": fakes.passing("performance-" + name, **declared), **({"device": device} if device else {})}


def measured(executor, root, *files, seconds=10):
    """A performance measurement of ``files`` sent through ``executor``. It measures nothing: no
    commit can be exported from ``root``, which the node answers at once; what is looked at here
    is where the batch went and what it asked for."""
    return executor.call("measure", seconds, root=str(root), original={"root": str(root), "commit": "0" * 40},
                         third={"slow": 2.0}, files=list(files), sources={}, settings={"repetitions": 3, "tolerance_percent": 20},
                         budget=5.0, checks=[item["check"] for item in files])


# What a node answers such a measurement: no commit could be exported, or, for files that run on a GPU on
# a machine that has none, that. Either way the node took the batch, which is what these tests look at.
ANSWERED = ("export_unavailable", "no_gpu_available")
# A file of the processor and a file that runs on a GPU (its check declares the one it is measured with).
BENCH, GPU_BENCH = bench("a"), bench("b", "gpu", gpus=1)
# What a job that measures what the project declares has in its configuration, and one that measures its leaves.
DECLARED = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2, "scope": "declared", "max_benchmarks": 20,
            "claims": []}
LEAVES = {**DECLARED, "scope": "leaves"}


def made(name, device):
    """A benchmark file with the check a job makes for it (performance.benchmark_check) from the command
    for a designed test file, which is what a job has: an argv, an environment, a timeout, and no GPUs."""
    template = {"argv": [sys.executable, "-B", "-c", "pass"], "env": {}, "timeout": 30}
    check = performance.benchmark_check(template, [sys.executable, "-B"], "performance-" + name, name,
                                        "bench/" + name + ".py", device=device)
    return {"path": "bench/" + name + ".py", "capability": name, "kind": "time", "functions": [], "check": check,
            **({"device": "gpu"} if device == "gpu" else {})}


class SettingTests(unittest.TestCase):
    def test_the_two_settings_are_names_as_partition_and_qos_are(self):
        self.assertLessEqual({"gpu_partition", "gpu_qos"}, check_executor.OPTIONS)
        setting = {"kind": "auto", "partition": "cpu", "gpu_partition": "gpu-a100", "gpu_qos": "gpu.short"}
        self.assertEqual(check_executor.normalize(setting), setting)
        self.assertEqual(check_executor.normalize({"gpu_partition": "gpu"}), {"kind": "auto", "gpu_partition": "gpu"})
        for field in ("gpu_partition", "gpu_qos"):
            for value in ("", "a b", "-x", 7, None, ["gpu"], "gpu;rm"):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "Invalid check_executor " + field):
                    check_executor.normalize({"gpu_partition": "gpu", field: value})
        # A QOS for a partition nobody named would be a setting that does nothing.
        with self.assertRaisesRegex(ValueError, "gpu_qos is the QOS of the batches that go to gpu_partition"):
            check_executor.normalize({"kind": "slurm", "qos": "short", "gpu_qos": "gpu-short"})

    def test_the_gpu_partitions_time_limit_is_read_with_the_partitions(self):
        asked = []

        def command(argv):
            asked.append(argv)
            return "gpu up 1:00:00\n" if "--partition=gpu" in argv else "cpu up 4:00:00\n"
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(check_executor, "filesystem", return_value="nfs4"), \
                patch.object(tempfile, "gettempdir", return_value="/nowhere"):
            os.environ.pop(check_executor.ENVIRONMENT, None)
            found = check_executor.detect(check_executor.normalize({"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu"}),
                                          [directory], which=lambda name: "/usr/bin/" + name, command=command)
            self.assertEqual((found["time_limit_minutes"], found["gpu_time_limit_minutes"]), (240, 60))
            self.assertEqual(asked, [["sinfo", "--noheader", "--format=%P %a %l", "--partition=cpu"],
                                     ["sinfo", "--noheader", "--format=%P %a %l", "--partition=gpu"]])
            # Without the setting the scheduler is asked what it was asked, and the state holds what it held.
            del asked[:]
            found = check_executor.detect(check_executor.normalize({"kind": "slurm", "partition": "cpu"}), [directory],
                                          which=lambda name: "/usr/bin/" + name, command=command)
            self.assertEqual((len(asked), found), (1, {"kind": "slurm", "reason": "configured", "time_limit_minutes": 240}))

            # A GPU partition that is down, or a scheduler that does not answer for it, is no condition of the job.
            def down(argv):
                if "--partition=gpu" in argv:
                    raise RuntimeError("Scheduler command failed: sinfo: invalid partition")
                return "cpu up 4:00:00\n"
            found = check_executor.detect(check_executor.normalize({"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu"}),
                                          [directory], which=lambda name: "/usr/bin/" + name, command=down)
            self.assertEqual(found, {"kind": "slurm", "reason": "configured", "time_limit_minutes": 240})


class CommandLineTests(unittest.TestCase):
    resolve, state, batches = fakes.NodeTests.resolve, fakes.NodeTests.state, fakes.NodeTests.batches

    def setUp(self):
        fakes.NodeTests.setUp(self)
        self.resolve(requested="slurm")
        self.scheduler = fakes.Scheduler()

    def executor(self, scheduler=None, **settings):
        self.config["check_executor"] = {**OWNER, **settings}
        clock = fakes.Clock()
        return SlurmExecutor(self.config, command=scheduler or self.scheduler, sleep=clock.sleep, clock=clock)

    def run_checks(self, *checks, scheduler=None, **settings):
        return self.executor(scheduler, **settings).call("run_each", 10, root=str(self.root),
                                                         checks=list(checks) or [fakes.passing("cpu")], stop=None)

    def measure(self, *checks, scheduler=None, **settings):
        return measured(self.executor(scheduler, **settings), self.root, *checks)

    def shape(self, argv):
        """A command line without what differs from batch to batch (its folder and its name)."""
        return [re.sub(r"[0-9a-f]{32}", "<batch>", part).replace(str(self.job), "<job>") for part in argv]

    def test_a_measurement_that_asks_for_gpus_goes_to_the_gpu_partition_and_every_other_batch_stays(self):
        settings = {"gpu_partition": "gpu", "gpu_qos": "gpu-short"}
        self.run_checks(**settings)
        self.run_checks(fakes.passing("cpu"), fakes.passing("render", gpus=1), **settings)
        self.measure(BENCH, **settings)
        self.assertIn(self.measure(GPU_BENCH, **settings)["reason"], ANSWERED)  # the node answered
        plain, checks, render, cpu, gpu = self.scheduler.ran("sbatch")
        for argv in (plain, checks, cpu):
            self.assertEqual((option(argv, "partition"), option(argv, "qos"), option(argv, "constraint"), option(argv, "gpus")),
                             (["cpu"], ["short"], ["skylake"], []))
        # The job's own checks that declare GPUs are a batch of their own, which goes where GPUs are and asks
        # for them there. Before: they ran on the job's one partition, in one batch with the checks that need
        # none, so that partition had to be a GPU partition for every batch of the job.
        self.assertEqual((option(render, "partition"), option(render, "qos"), option(render, "gpus"), option(render, "constraint")),
                         (["gpu"], ["gpu-short"], ["1"], []))
        # So is the measurement of benchmark files that need a GPU.
        self.assertEqual((option(gpu, "partition"), option(gpu, "qos"), option(gpu, "gpus")), (["gpu"], ["gpu-short"], ["1"]))
        # The account, the memory and the nodes the owner left out are the job's; the features asked
        # of a node are those of the job's own partition, and are not asked of this one.
        self.assertEqual((option(gpu, "account"), option(gpu, "mem"), option(gpu, "exclude"), option(gpu, "constraint")),
                         (["team"], ["32768M"], ["cpu-x1"], []))
        # Without a QOS of its own the batch names the job's.
        self.measure(GPU_BENCH, gpu_partition="gpu")
        alone = self.scheduler.ran("sbatch")[-1]
        self.assertEqual((option(alone, "partition"), option(alone, "qos"), option(alone, "gpus")), (["gpu"], ["short"], ["1"]))
        # A measurement of processor files of a job whose own checks declare GPUs is a batch of the job's
        # partition. Those checks have a partition of their own, so the job's is asked for no GPU; a job
        # with one partition is on GPU nodes for them, and asks it for one.
        self.config.update(manifest={"checks": [fakes.passing("cpu"), fakes.passing("render", gpus=2)]}, performance=DECLARED)
        self.measure(BENCH, gpu_partition="gpu")
        kept = self.scheduler.ran("sbatch")[-1]
        self.assertEqual((option(kept, "partition"), option(kept, "gpus")), (["cpu"], []))
        self.measure(BENCH)
        kept = self.scheduler.ran("sbatch")[-1]
        self.assertEqual((option(kept, "partition"), option(kept, "gpus")), (["cpu"], ["1"]))  # one: a GPU at all
        # The one node every batch runs on is a node of the job's partition too.
        self.measure(GPU_BENCH, gpu_partition="gpu", nodelist="cpu-007")
        self.assertEqual(option(self.scheduler.ran("sbatch")[-1], "nodelist"), [])
        self.measure(BENCH, gpu_partition="gpu", nodelist="cpu-007")
        self.assertEqual(option(self.scheduler.ran("sbatch")[-1], "nodelist"), ["cpu-007"])

    def test_which_batch_goes_to_the_gpu_partition(self):
        executor = self.executor(fakes.unreachable, gpu_partition="gpu")

        def asks(function, *files, **arguments):
            request = {"function": function, "arguments": {"files": list(files), "checks": [item["check"] for item in files],
                                                           **arguments}}
            return executor._gpus(request), executor._apart(request)
        one = self.executor(fakes.unreachable)  # the same job with one partition

        def alone(function, *files, **arguments):
            request = {"function": function, "arguments": {"files": list(files), "checks": [item["check"] for item in files],
                                                           **arguments}}
            return one._gpus(request), one._apart(request)
        self.assertEqual(asks("measure", GPU_BENCH), (1, True))
        self.assertEqual(asks("measure", BENCH), (0, False))
        # What decides for a measurement is the device the files say. One of processor files stays on the
        # job's partition. In a job with one partition whose own checks declare GPUs it asks for one, where
        # the job measures what the project declares; under scope "leaves", and without performance
        # acceptance, it asks as it did. In a job with two partitions the job's own is asked for none.
        self.config["manifest"] = {"checks": [fakes.passing("cpu"), fakes.passing("render", gpus=2)]}
        self.config["candidate_checks"] = [fakes.passing("deliver", gpus=3)]
        self.assertEqual((asks("measure", BENCH), alone("measure", BENCH)), ((0, False), (0, False)))
        self.config["performance"] = LEAVES
        self.assertEqual((asks("measure", BENCH), alone("measure", BENCH)), ((0, False), (0, False)))
        self.config["performance"] = DECLARED
        # One, whatever the most demanding check declares: that is what a partition of GPU nodes needs to be
        # asked for. Final review: asked for the most (eight, for one multi-GPU test), three measurements of
        # half a second held 461 GPU-seconds, waited for eight free devices, and fitted no allocation of the
        # job's other checks.
        self.assertEqual((asks("measure", BENCH), alone("measure", BENCH)), ((0, False), (1, False)))
        del self.config["candidate_checks"]
        self.assertEqual((asks("measure", BENCH), alone("measure", BENCH)), ((0, False), (1, False)))
        self.config["manifest"] = {"checks": [fakes.passing("cpu")]}
        self.config["candidate_checks"] = [fakes.passing("deliver", gpus=8)]  # the owner's delivery checks count too
        self.assertEqual((asks("measure", BENCH), alone("measure", BENCH)), ((0, False), (1, False)))
        del self.config["candidate_checks"]
        self.config["manifest"] = {"checks": [fakes.passing("cpu"), fakes.passing("render", gpus=2)]}
        # A batch of the job's checks that declare none asks its partition for none, with one partition and
        # with two: only a measurement of processor files reads from the job's checks where the job is, as
        # it did before checks went by need (review F-8).
        self.assertEqual((asks("run_each", checks=[{"name": "cpu"}]), alone("run_each", checks=[{"name": "cpu"}])),
                         ((0, False), (0, False)))
        self.assertEqual((asks("_run_checks", checks=[{"name": "cpu"}]), alone("_run_checks", checks=[{"name": "cpu"}])),
                         ((0, False), (0, False)))
        self.assertEqual(asks("measure", GPU_BENCH), (1, True))  # the measurement of GPU files: one, as before
        self.config["manifest"] = {"checks": [fakes.passing("cpu")]}
        self.assertEqual((asks("measure", BENCH), alone("measure", BENCH)), ((0, False), (0, False)))
        # A batch of the job's checks that declare GPUs goes to the partition for those, and so do a knockout
        # matrix and the replay of an original test that hold such a check. Before: they stayed.
        gpu_check = {"name": "render", "gpus": 1}
        for asked in (asks, alone):
            apart = asked is asks
            self.assertEqual(asked("_run_checks", checks=[gpu_check]), (1, apart))
            self.assertEqual(asked("run_each", checks=[gpu_check]), (1, apart))
            self.assertEqual(asked("knockouts", checks={"a": {"name": "a", "gpus": 2}}), (2, apart))  # a matrix names its checks
            self.assertEqual(asked("trial_items", checks=[{"name": "cpu"}, gpu_check]), (1, apart))
        # The tool that takes the setting describes it so. Before, its description still gave gpu_partition to
        # a performance measurement alone and sent "the job's checks and the probe too" to partition: a host
        # that had only the description named the GPU partition as the job's, or none for the checks.
        from nanolize import mcp_server
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        for said in ("gpu_partition (a partition of its own for the batches that need a GPU, with gpu_qos as its QOS, "
                     "else qos: a batch of the job's checks one of which declares gpus goes there",
                     "goes there, and so does a performance measurement of benchmark files of device gpu; every other "
                     "batch goes to partition: the probe, the checks that declare no GPU, a measurement of processor "
                     "files. Where the site has a partition without GPUs and one with, and a check declares gpus or a "
                     "claim is measured on a GPU, name both.",
                     "Without it every batch goes to partition, also one that asks for GPUs)"):
            self.assertIn(said, described)
        for gone in ("for a performance measurement that needs a GPU", "the job's checks and the probe too"):
            self.assertNotIn(gone, described)
        # The probe goes to the job's partition and asks it for what a batch of checks without GPUs asks.
        self.assertEqual(executor._gpus({"function": "probe", "arguments": {}}, probe=True), 0)
        self.assertFalse(executor._apart({"function": "probe", "arguments": {}}))
        # An owner who asks for GPUs for every batch: the measurement of GPU files still asks for one and
        # goes to the partition of its own; the one of processor files asks for the owner's and stays.
        every = self.executor(fakes.unreachable, gpu_partition="gpu", gpus=4)

        def of(function, *files):
            request = {"function": function, "arguments": {"files": list(files), "checks": [item["check"] for item in files]}}
            return every._gpus(request), every._apart(request)
        self.assertEqual((of("measure", GPU_BENCH), of("measure", BENCH)), ((1, True), (4, False)))
        # Without the setting nothing goes anywhere else.
        none = self.executor(fakes.unreachable)
        self.assertFalse(none._apart({"function": "measure", "arguments": {"files": [GPU_BENCH]}}))

    def test_without_a_gpu_partition_every_command_line_is_what_it_was(self):
        self.run_checks()
        self.run_checks(fakes.passing("render", gpus=2))
        self.run_checks(gpus=1, memory_mb=2048, cpus=4, time_minutes=45, nodelist="cpu-007")
        self.measure(BENCH, GPU_BENCH)  # a measurement that needs a GPU asks the job's one partition for it
        common = ["sbatch", "--parsable", "--export=NIL", "--job-name=nanolize-checks-<batch>",
                  "--chdir=<job>/check-batches/<batch>", "--output=<job>/check-batches/<batch>/batch.log",
                  "--error=<job>/check-batches/<batch>/batch.log", "--nodes=1", "--ntasks=1"]
        owner = ["--partition=cpu", "--account=team", "--qos=short", "--constraint=skylake"]
        script = "<job>/check-batches/<batch>/batch.sh"
        self.assertEqual([self.shape(argv) for argv in self.scheduler.ran("sbatch")], [
            [*common, "--cpus-per-task=1", *owner, "--exclude=cpu-x1", "--mem=32768M", "--time=6", script],
            [*common, "--cpus-per-task=1", *owner, "--exclude=cpu-x1", "--mem=32768M", "--gpus=2", "--time=6", script],
            [*common, "--cpus-per-task=4", *owner, "--nodelist=cpu-007", "--exclude=cpu-x1", "--mem=2048M", "--gpus=1",
             "--time=45", script],
            [*common, "--cpus-per-task=1", *owner, "--exclude=cpu-x1", "--mem=32768M", "--gpus=1", "--time=6", script]])
        # And so is the probe's, but for its GPUs: it asks for what a batch of checks that declare none asks
        # for, which is none where the owner's ``gpus`` asks for none (before: for the most a check of the
        # manifest declares).
        (self.job / check_executor.STATE).unlink()
        self.config["manifest"] = {"checks": [fakes.passing("cpu"), fakes.passing("gpu", gpus=2)]}
        self.run_checks(scheduler=(probing := fakes.Scheduler()))
        probe, batch = probing.ran("sbatch")
        self.assertEqual(self.shape(probe), [*common, "--cpus-per-task=1", *owner, "--exclude=cpu-x1", "--mem=32768M",
                                             "--time=7", script])
        self.assertEqual(option(batch, "gpus"), [])

    def test_the_probe_goes_to_the_jobs_partition_and_asks_it_for_no_gpu_of_a_check(self):
        # It goes where the job's checks that declare no GPU go, and asks for what they ask, so the node it
        # reports is the kind those checks run on. Before: it asked the job's partition for the most any
        # check declares, which a partition without GPUs refuses.
        (self.job / check_executor.STATE).unlink()
        self.config["manifest"] = {"checks": [fakes.passing("cpu"), fakes.passing("gpu", gpus=2)]}
        self.run_checks(gpu_partition="gpu")
        probe, batch = self.scheduler.ran("sbatch")
        self.assertEqual((option(probe, "partition"), option(probe, "gpus")), (["cpu"], []))
        self.assertEqual((option(batch, "partition"), option(batch, "gpus")), (["cpu"], []))
        self.assertEqual(self.state()["node"], check_executor._node_identity(fakes.HERE))
        self.assertNotIn("gpu_node", self.state())

    def test_the_event_names_the_partition_the_batch_was_sent_to(self):
        told = []
        with check_executor.told(self.config, lambda state, **facts: told.append((state, facts["partition"], facts["gpus"]))):
            with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within"):
                self.run_checks(scheduler=fakes.Scheduler(pending=True), gpu_partition="gpu")
            with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within"):
                self.measure(GPU_BENCH, scheduler=fakes.Scheduler(pending=True), gpu_partition="gpu")
        self.assertEqual(told, [("queued", "cpu", 0), ("waits", "cpu", 0), ("queued", "gpu", 1), ("waits", "gpu", 1)])

    def test_a_measurement_the_gpu_partition_refuses_or_does_not_start_ends_as_any_batch(self):
        with self.assertRaisesRegex(CheckExecutorUnavailable, "invalid account") as raised:
            self.measure(GPU_BENCH, scheduler=fakes.Scheduler(refuse=True), gpu_partition="gpu")
        self.assertEqual(raised.exception.cause, check_executor.REFUSED)
        with self.assertRaisesRegex(CheckExecutorUnavailable, "did not start within 1200 s") as raised:
            self.measure(GPU_BENCH, scheduler=fakes.Scheduler(pending=True), gpu_partition="gpu")
        self.assertEqual(raised.exception.cause, check_executor.QUEUE_LIMIT)


class MeasurementGpuTests(unittest.TestCase):
    """How many GPUs a performance measurement asks for.

    Review of the measurement package: the executor asked for the larger of the owner's ``gpus`` and
    what a batch's checks declare, so with an owner's ``gpus`` 4 the measurement of GPU files asked
    for four devices, where every performance measurement on a GPU uses one. Second review of this
    package: asking for none for the measurement of processor files is refused on a partition of GPU
    nodes ("you may not submit a job not requesting GPUs in a non-CPU partition"), every time, where
    main ran it: that measurement asks what the job's other batches ask."""
    resolve, state, batches = fakes.NodeTests.resolve, fakes.NodeTests.state, fakes.NodeTests.batches

    def setUp(self):
        fakes.NodeTests.setUp(self)
        self.resolve(requested="slurm")
        self.scheduler = fakes.Scheduler()

    def asked(self, *files, **settings):
        """What the batches of a job ask for under ``settings``: the partition and the GPUs of a
        measurement of each of ``files`` alone, then of a batch of the job's checks."""
        self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "keep_alive": 0, **settings}
        before = len(self.scheduler.ran("sbatch"))

        def executor():
            clock = fakes.Clock()
            return SlurmExecutor(self.config, command=self.scheduler, sleep=clock.sleep, clock=clock)
        for item in files:
            measured(executor(), self.root, item)
        executor().call("run_each", 10, root=str(self.root), checks=[fakes.passing("cpu")], stop=None)
        return [(option(argv, "partition"), option(argv, "gpus")) for argv in self.scheduler.ran("sbatch")[before:]]

    def test_a_measurement_of_gpu_files_asks_for_one_gpu_and_one_of_processor_files_for_what_the_jobs_batches_ask(self):
        for gpus, checks in (({}, []), ({"gpus": 1}, ["1"]), ({"gpus": 4}, ["4"])):
            with self.subTest(**gpus):
                # GPU files: one, whatever the owner asks for. Processor files: what the job's own checks
                # ask for, so that a partition of GPU nodes takes the batch as it takes theirs.
                self.assertEqual(self.asked(GPU_BENCH, BENCH, **gpus), [(["cpu"], ["1"]), (["cpu"], checks), (["cpu"], checks)])
                # With a partition for it, the measurement of GPU files goes there, and only that one.
                self.assertEqual(self.asked(GPU_BENCH, BENCH, gpu_partition="gpu", **gpus),
                                 [(["gpu"], ["1"]), (["cpu"], checks), (["cpu"], checks)])

    def test_a_job_on_gpu_nodes_for_its_checks_asks_for_gpus_for_a_measurement_of_processor_files(self):
        # Third review: a job is on a partition of GPU nodes because its manifest's checks declare GPUs (the
        # run skill puts it there; its check_executor names no ``gpus``). The check of a benchmark file can
        # declare none: it is made from the command for a designed test file, which carries an argv, an
        # environment and a timeout. So the measurement of processor files asked for no GPU, and a
        # scheduler that takes no job without GPUs on such a partition refused it whenever no allocation of
        # the job's checks happened to wait. It asks what the job's checks ask: the probe's rule.
        class GpuNodesOnly(fakes.Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch" and not option(argv, "gpus"):
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: sbatch: sbatch: error: Cannot find GPU specification, you "
                                       "may not submit a job not requesting GPUs in a non-CPU partition, partition: gpuq")
                return super().__call__(argv)
        processor, on_gpu = made("x", "cpu"), made("y", "gpu")
        self.assertEqual((processor["check"].get("gpus"), on_gpu["check"].get("gpus")), (None, 1))  # as a job has them
        render = fakes.passing("render", gpus=2)
        self.config.update(manifest={"checks": [fakes.passing("cpu"), render]}, performance=DECLARED)
        self.config["check_executor"] = {"kind": "slurm", "partition": "gpuq", "keep_alive": 0}
        self.scheduler = GpuNodesOnly()

        def executor():
            clock = fakes.Clock()
            return SlurmExecutor(self.config, command=self.scheduler, sleep=clock.sleep, clock=clock)
        executor().call("run_each", 10, root=str(self.root), checks=[render], stop=None)
        self.assertEqual(measured(executor(), self.root, processor)["reason"], "export_unavailable")  # the node took it
        measured(executor(), self.root, on_gpu)
        self.assertEqual([(option(argv, "partition"), option(argv, "gpus")) for argv in self.scheduler.ran("sbatch")],
                         [(["gpuq"], ["2"]), (["gpuq"], ["1"]), (["gpuq"], ["1"])])
        # A batch of the job's checks that declare none asks such a partition for none, and is refused by it:
        # an owner whose partition takes no job without a GPU says so with ``gpus`` (the trial before a job
        # asks the scheduler, gpu_less_batch), and nothing reads it from the job's checks (review F-8).
        with self.assertRaisesRegex(CheckExecutorUnavailable, "Cannot find GPU specification"):
            executor().call("run_each", 10, root=str(self.root), checks=[fakes.passing("cpu")], stop=None)
        self.config["check_executor"] = {"kind": "slurm", "partition": "gpuq", "keep_alive": 0, "gpus": 1}
        executor().call("run_each", 10, root=str(self.root), checks=[fakes.passing("cpu"), render], stop=None)
        self.assertEqual([option(argv, "gpus") for argv in self.scheduler.ran("sbatch")[-2:]], [["1"], ["2"]])
        self.config["check_executor"] = {"kind": "slurm", "partition": "gpuq", "keep_alive": 0}
        # A job that measures its leaves, and one whose configuration names no scope, ask as they did: for
        # the owner's ``gpus`` alone, which this owner did not set. The scheduler's answer is main's.
        for earlier in (LEAVES, {key: value for key, value in DECLARED.items() if key != "scope"}):
            self.config["performance"] = earlier
            with self.assertRaisesRegex(CheckExecutorUnavailable, "Cannot find GPU specification") as raised:
                measured(executor(), self.root, made("z", None))
            self.assertEqual((raised.exception.cause, option(self.scheduler.ran("sbatch")[-1], "gpus")),
                             (check_executor.REFUSED, []))

    def test_a_job_that_measures_its_leaves_asks_as_it_did(self):
        # No file of such a job names a device, whatever its check declares: its measurements are batches
        # like any other, as on main.
        leaf = bench("leaf", gpus=1)
        self.assertEqual(self.asked(leaf, BENCH), [(["cpu"], ["1"]), (["cpu"], []), (["cpu"], [])])
        self.assertEqual(self.asked(leaf, BENCH, gpus=4), [(["cpu"], ["4"])] * 3)
        self.assertEqual(self.asked(leaf, BENCH, gpus=4, gpu_partition="gpu"), [(["cpu"], ["4"])] * 3)

    def test_a_partition_of_gpu_nodes_takes_every_batch_of_a_job_whose_owner_asks_for_gpus(self):
        # The scheduler of the cluster this was written on refuses a job that asks for no GPU on a
        # partition of GPU nodes. An owner's ``gpus`` puts the job there: every batch has to ask for some.
        class GpuNodesOnly(fakes.Scheduler):
            def __call__(self, argv):
                if argv[0] == "sbatch" and not option(argv, "gpus"):
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: sbatch: sbatch: error: Cannot find GPU specification, you "
                                       "may not submit a job not requesting GPUs in a non-CPU partition, partition: gpuq")
                return super().__call__(argv)
        self.scheduler = GpuNodesOnly()
        self.assertEqual(self.asked(BENCH, GPU_BENCH, BENCH, partition="gpuq", gpus=1), [(["gpuq"], ["1"])] * 4)


class KindTests(unittest.TestCase):
    """The scheduler here runs every batch on this machine, so a job whose state names another kind
    of node for a partition meets "another kind" with every batch of that partition."""
    resolve, state, batches = fakes.NodeTests.resolve, fakes.NodeTests.state, fakes.NodeTests.batches

    def setUp(self):
        fakes.NodeTests.setUp(self)
        self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu", "keep_alive": 0}
        self.scheduler = fakes.Scheduler(node={"SLURMD_NODENAME": "node-07"})
        self.here = check_executor._node_identity(fakes.HERE)

    def executor(self):
        clock = fakes.Clock()
        return SlurmExecutor(self.config, command=self.scheduler, sleep=clock.sleep, clock=clock)

    def run_checks(self, *checks):
        return self.executor().call("run_each", 10, root=str(self.root), checks=list(checks), stop=None)

    def measure(self, *checks):
        return measured(self.executor(), self.root, *checks)

    def test_the_gpu_partitions_kind_is_learned_from_its_first_measurement_and_never_from_the_probe(self):
        self.resolve(requested="slurm", node=OTHER)  # the probe ran on another kind of node than this machine
        value = self.measure(GPU_BENCH)
        # Held to the probe's kind it would have run nothing here, and been sent again three times.
        self.assertIn(value["reason"], ANSWERED)
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1)
        state = self.state()
        self.assertEqual((state["node"], state["gpu_node"]), (OTHER, self.here))  # beside the probe's, which stays
        self.assertNotIn("avoid", state)
        # The job's other batches are held to the probe's kind as they were: its checks, and a measurement without a GPU.
        self.measure(BENCH)
        self.assertEqual(len(self.scheduler.ran("sbatch")), 1 + check_executor.OTHER_NODE_TRIES + 1)
        self.assertEqual(self.state()["gpu_node"], self.here)

    def test_a_later_measurement_there_is_held_to_that_kind_and_no_other_batch_is(self):
        self.resolve(requested="slurm", gpu_node=OTHER)  # the first measurement there ran on another kind than this machine
        for batch in (lambda: self.run_checks(fakes.passing("cpu")), lambda: self.measure(BENCH)):
            before = len(self.scheduler.ran("sbatch"))
            batch()
            self.assertEqual(len(self.scheduler.ran("sbatch")), before + 1)  # the job's kind is this machine's: it ran at once
        self.assertEqual((self.state()["node"], self.state()["gpu_node"]), (self.here, OTHER))
        before = len(self.scheduler.ran("sbatch"))
        value = self.measure(GPU_BENCH)
        submitted = self.scheduler.ran("sbatch")[before:]
        self.assertEqual(len(submitted), check_executor.OTHER_NODE_TRIES + 1)
        self.assertTrue(all(option(argv, "partition") == ["gpu"] for argv in submitted))
        # The node that answered is left out of the later attempts, and the job's own request names none.
        self.assertEqual([option(argv, "exclude") for argv in submitted], [[], ["node-07"], ["node-07"], []])
        self.assertIn(value["reason"], ANSWERED)  # the node of the last one took it
        # It ran where it landed after all: that kind is the partition's from here on, and what was
        # left out for the old one is forgotten. The job's own kind and its own list were never touched.
        state = self.state()
        self.assertEqual((state["node"], state["gpu_node"]), (self.here, self.here))
        self.assertNotIn("gpu_avoid", state)
        self.assertNotIn("avoid", state)

    def test_a_batch_of_checks_that_declare_gpus_is_held_to_the_kind_of_the_batches_that_need_gpus(self):
        # With a partition of their own, and without: the probe was given no GPU of a check's, and on a
        # partition of mixed nodes it may have run on another kind of machine than the one that has them.
        render = fakes.passing("render", gpus=1)
        for settings in ({"gpu_partition": "gpu"}, {}):
            with self.subTest(**settings):
                self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "keep_alive": 0, **settings}
                self.resolve(requested="slurm", node=OTHER)  # the probe ran on another kind of node than this machine
                before = len(self.scheduler.ran("sbatch"))
                self.assertEqual([item["status"] for item in self.run_checks(render)], ["passed"])
                # Held to the probe's kind it would have run nothing here, and been sent again three times.
                self.assertEqual(len(self.scheduler.ran("sbatch")), before + 1)
                self.assertEqual((self.state()["node"], self.state()["gpu_node"]), (OTHER, self.here))
                # A later one is held to what the first said: sent again without the node that answered
                # otherwise, and run where the job's own request lands after all, which the state then says.
                self.resolve(requested="slurm", gpu_node=OTHER)
                before = len(self.scheduler.ran("sbatch"))
                self.run_checks(render)
                submitted = self.scheduler.ran("sbatch")[before:]
                self.assertEqual(len(submitted), check_executor.OTHER_NODE_TRIES + 1)
                self.assertTrue(all(option(argv, "partition") == [settings.get("gpu_partition", "cpu")] for argv in submitted))
                self.assertEqual((self.state()["node"], self.state()["gpu_node"]), (self.here, self.here))
                # The job's checks that declare none are held to the probe's kind, as they were.
                self.resolve(requested="slurm", gpu_node=OTHER)
                before = len(self.scheduler.ran("sbatch"))
                self.run_checks(fakes.passing("cpu"), render, fakes.passing("b"))
                self.assertEqual([option(argv, "partition") for argv in self.scheduler.ran("sbatch")[before:]],
                                 [["cpu"], *[[settings.get("gpu_partition", "cpu")]] * (check_executor.OTHER_NODE_TRIES + 1),
                                  ["cpu"]])
        # A job that settled before checks went by need has no word yet of what kind of node its batches of
        # GPU checks run on, and its probe's node names GPU models (it asked for the GPUs of the job's checks,
        # as a probe still does where the owner's ``gpus`` asks for some). Such a batch on the job's one
        # partition is held to the probe's kind, as it was, and not to none. (Review F-9: it ran on
        # whatever node came, and nothing noticed.)
        self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "keep_alive": 0}
        self.resolve(requested="slurm", node={**OTHER, "gpu": ["NVIDIA A100"]})
        before = len(self.scheduler.ran("sbatch"))
        self.run_checks(render)
        self.assertEqual(len(self.scheduler.ran("sbatch")), before + check_executor.OTHER_NODE_TRIES + 1)
        self.assertEqual(self.state()["gpu_node"], self.here)  # where it ran after all, which the state then says
        # A batch that goes to a partition of its own is another partition's: nothing of the probe is expected there.
        self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu", "keep_alive": 0}
        self.resolve(requested="slurm", node={**OTHER, "gpu": ["NVIDIA A100"]})
        before = len(self.scheduler.ran("sbatch"))
        self.run_checks(render)
        self.assertEqual(len(self.scheduler.ran("sbatch")), before + 1)
        # Before the job's first baseline the kind moves as the job's own does; the record names the partition
        # of its own where the batch went to one.
        moved = []
        self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "keep_alive": 0}
        self.resolve(requested="slurm", gpu_node=OTHER)
        check_executor.first_baseline(self.config, lambda: self.run_checks(render), moved.append)
        self.assertEqual((moved[0]["from"], moved[0]["to"], "partition" in moved[0]), (OTHER, self.here, False))

    def test_the_nodes_left_out_of_one_partition_are_not_left_out_of_the_other(self):
        self.resolve(requested="slurm", gpu_node=OTHER, avoid=["cpu-b07"], gpu_avoid=["gpu-b01"])
        self.run_checks(fakes.passing("cpu"))
        self.assertEqual(option(self.scheduler.ran("sbatch")[0], "exclude"), ["cpu-b07"])
        self.measure(GPU_BENCH)
        self.assertEqual(option(self.scheduler.ran("sbatch")[1], "exclude"), ["gpu-b01"])

    def test_the_jobs_state_is_never_replaced_by_what_one_read_of_it_gave(self):
        # The kind of the GPU partition is written onto the state the job resolved. Written onto a second
        # read of the file, one read that failed (a stale handle) left a state of that one key, and every
        # later batch of the job had no place to run in.
        self.resolve(requested="slurm")
        before = self.state()
        with patch.object(SlurmExecutor, "_saved", return_value={}):
            self.measure(GPU_BENCH)
        self.assertEqual(self.state(), {**before, "gpu_node": self.here})
        self.assertEqual([item["status"] for item in self.run_checks(fakes.passing("cpu"))], ["passed"])

    def test_before_the_jobs_first_baseline_the_gpu_partitions_kind_moves_as_the_jobs_does(self):
        self.resolve(requested="slurm", gpu_node=OTHER)
        moved = []
        value = check_executor.first_baseline(self.config, lambda: self.measure(GPU_BENCH), moved.append)
        self.assertIn(value["reason"], ANSWERED)
        [record] = moved
        self.assertEqual((record["from"], record["to"], record["partition"]), (OTHER, self.here, "gpu"))
        state = self.state()
        self.assertEqual((state["node"], state["gpu_node"], state["node_moves"]), (self.here, self.here, [record]))
        # A move of the job's own kind names no partition, as it did.
        self.resolve(requested="slurm", node=OTHER)
        del moved[:]
        check_executor.first_baseline(self.config, lambda: self.run_checks(fakes.passing("cpu")), moved.append)
        self.assertNotIn("partition", moved[0])


class AllocationTests(unittest.TestCase):
    """Allocations that stay for the job's next batch (keep_alive), which run as processes here."""
    run_checks, folders = fakes.ServingTests.run_checks, fakes.ServingTests.folders

    def setUp(self):
        fakes.ServingTests.setUp(self)
        # A job that measures what the project declares: the only kind whose files name a device, and the
        # kind whose measurements' own allocations end with them. (What a job that measures its leaves
        # does is asked where a test says so.)
        self.config["performance"] = DECLARED

    def measure(self, *checks, **settings):
        self.config["check_executor"] = {**self.config["check_executor"], **settings}
        return measured(SlurmExecutor(self.config, command=self.scheduler), self.root, *checks)

    def served(self):
        """What each allocation ran, by the partition it was sent to and whether it asked for GPUs."""
        found = {}
        for argv in self.scheduler.ran("sbatch"):
            found.setdefault((option(argv, "partition")[0], bool(option(argv, "gpus"))), []).append(
                self.scheduler.served(Path(argv[-1]).parent))
        return found

    def alive(self):
        """The scheduler jobs of this test's allocations that still run, by the partition and the GPUs each asked for."""
        found = []
        for index, argv in enumerate(self.scheduler.ran("sbatch")):
            process = self.scheduler.serving.get(str(4711 + index))
            if process is not None and process.poll() is None:
                found.append((option(argv, "partition")[0], option(argv, "gpus")))
        return found

    def test_the_allocation_of_a_gpu_measurement_ends_when_it_has_answered_and_every_other_stays(self):
        # The first job that used gpu_partition: a measurement of 18 minutes, then fifteen minutes of one GPU
        # held idle by keep_alive, after every such measurement. Its next GPU measurement was a designer
        # round away, so the wait bought nothing.
        for keep in (60, 900):
            with self.subTest(keep_alive=keep):
                settings = {"partition": "cpu", "gpu_partition": "gpu", "keep_alive": keep}
                before = len(self.scheduler.ran("scancel"))
                self.run_checks(**settings)
                self.measure(BENCH, **settings)       # a measurement of processor files: the checks' allocation takes it
                self.assertEqual(self.alive(), [("cpu", [])])
                self.measure(GPU_BENCH, **settings)
                # Ended by its id as soon as its answer was read; nothing of it is left, and the others stay.
                [cancelled] = self.scheduler.ran("scancel")[before:]
                self.assertRegex(cancelled[-1], r"\A[0-9]+\Z")
                self.assertEqual(self.alive(), [("cpu", [])])
                self.assertEqual([json.loads((folder / "job.json").read_text()).get("gpu_partition") for folder in self.folders()],
                                 [None])
                # The next one queues for an allocation of its own, which ends the same way.
                submitted = len(self.scheduler.ran("sbatch"))
                self.measure(GPU_BENCH, **settings)
                self.assertEqual((len(self.scheduler.ran("sbatch")), len(self.scheduler.ran("scancel")[before:]), self.alive()),
                                 (submitted + 1, 2, [("cpu", [])]))
                self.run_checks(**settings)           # and the job's checks still find theirs
                self.assertEqual(len(self.scheduler.ran("sbatch")), submitted + 1)
                self.scheduler.stop()
                for folder in self.folders():
                    shutil.rmtree(folder)
        # keep_alive 0: every batch is a scheduler job of its own, which ends by itself; nothing is cancelled.
        before = len(self.scheduler.ran("scancel"))
        self.measure(GPU_BENCH, partition="cpu", gpu_partition="gpu", keep_alive=0)
        self.assertEqual((self.scheduler.ran("scancel")[before:], self.alive(), self.folders()), ([], [], []))

    def test_without_a_gpu_partition_the_allocation_of_a_gpu_measurement_ends_too(self):
        # The rule is the measurement's, not the partition's: on the job's own partition a GPU is as scarce.
        self.run_checks(partition="cpu")
        self.measure(GPU_BENCH, partition="cpu")
        self.assertEqual((self.alive(), len(self.scheduler.ran("scancel"))), ([("cpu", [])], 1))

    def test_an_allocation_stays_a_minute_at_most_for_the_files_its_time_did_not_reach(self):
        # The one case in which the next GPU measurement follows at once: the batch's time did not reach
        # every file, and those are sent again as another measurement (performance._batch).
        self.assertEqual(check_executor.GPU_STAY, 60)
        reached = {"value": {"files": {"bench/a.py": {"cases": {}}, "bench/b.py": {"reason": "contract_files_changed"}}}}
        unreached = {"value": {"files": {"bench/a.py": {"cases": {}}, "bench/b.py": {"reason": "budget_exhausted"}}}}
        self.assertEqual([check_executor._unreached(answer) for answer in (
            unreached, reached, {"value": {"files": {}, "reason": "export_unavailable"}}, {"value": None}, {"value": [1]}, None)],
            [True, False, False, False, False, False])
        settings = {"partition": "cpu", "gpu_partition": "gpu", "keep_alive": 900}
        with patch.object(check_executor, "_unreached", return_value=True):
            self.measure(GPU_BENCH, **settings)
        self.assertEqual((self.alive(), self.scheduler.ran("scancel")), ([("gpu", ["1"])], []))  # it stays
        [allocation] = self.folders()
        # For a minute at most, whatever keep_alive is: the stay the node is told, then how long it lives.
        self.assertRegex((allocation / "batch.sh").read_text().rstrip(), r" 60 [0-9]+\Z")
        self.assertIs(json.loads((allocation / "job.json").read_text())["measurement"], True)
        # The measurement that follows at once is handed to it, and when that one reached every file it is
        # ended, and its folder goes like that of a batch whose scheduler job is over.
        self.measure(GPU_BENCH, **settings)
        self.assertEqual((len(self.scheduler.ran("sbatch")), self.alive(), len(self.scheduler.ran("scancel")), self.folders()),
                         (1, [], 1, []))
        # Where keep_alive is shorter than the stay, the owner's value stands.
        with patch.object(check_executor, "_unreached", return_value=True):
            self.measure(GPU_BENCH, partition="cpu", gpu_partition="gpu", keep_alive=30)
        [shorter] = self.folders()
        self.assertRegex((shorter / "batch.sh").read_text().rstrip(), r" 30 [0-9]+\Z")

    def test_an_allocation_of_the_jobs_checks_that_took_a_measurement_stays_as_it_was(self):
        # Final review: an owner asks for one GPU for every batch and names no gpu_partition. The allocation
        # of the job's checks has exactly the one GPU a measurement of GPU files asks for and takes it; it
        # was then ended by the rule, and the job's next batch of checks queued again. The rule is for an
        # allocation that was started for a measurement.
        settings = {"partition": "cpu", "gpus": 1}
        self.run_checks(**settings)
        self.measure(BENCH, **settings)
        self.measure(GPU_BENCH, **settings)
        self.run_checks(**settings)
        [submitted] = self.scheduler.ran("sbatch")
        self.assertEqual((self.scheduler.served(Path(submitted[-1]).parent), self.scheduler.ran("scancel"), self.alive()),
                         (["run_each", "measure", "measure", "run_each"], [], [("cpu", ["1"])]))
        [record] = [json.loads((folder / "job.json").read_text()) for folder in self.folders()]
        self.assertNotIn("measurement", record)
        # So is the allocation of a check that declares one GPU, of an owner who names no ``gpus``.
        self.scheduler.stop()
        shutil.rmtree(self.folders()[0])
        before = len(self.scheduler.ran("sbatch"))
        render = fakes.passing("render", gpus=1)
        self.run_checks(render, partition="cpu")
        self.measure(GPU_BENCH, partition="cpu")
        self.run_checks(render, partition="cpu")
        self.assertEqual((len(self.scheduler.ran("sbatch")) - before, self.scheduler.ran("scancel")), (1, []))

    def test_an_allocation_started_for_a_measurement_of_processor_files_ends_with_it_when_it_holds_gpus(self):
        # A job on nodes with GPUs for its checks, and no allocation of those checks waits (a designer's
        # round lies before a trial): the measurement of processor files starts one of its own, with the one
        # GPU the partition has to be asked for. It is ended at its answer like a measurement on a GPU.
        self.config.update(manifest={"checks": [fakes.passing("cpu"), fakes.passing("render", gpus=8)]}, performance=DECLARED)
        settings = {"partition": "cpu", "keep_alive": 900}
        self.measure(made("x", "cpu"), **settings)
        [submitted] = self.scheduler.ran("sbatch")
        self.assertEqual((option(submitted, "gpus"), self.alive(), self.folders()), (["1"], [], []))
        [cancelled] = self.scheduler.ran("scancel")
        self.assertRegex(cancelled[-1], r"\A[0-9]+\Z")
        # One that asks for no GPU (no check of the job declares one) stays for the job's next batch, as
        # every allocation of the job's partition does.
        self.config["manifest"] = {"checks": [fakes.passing("cpu")]}
        self.measure(made("y", "cpu"), **settings)
        self.run_checks(**settings)
        self.assertEqual((len(self.scheduler.ran("sbatch")), len(self.scheduler.ran("scancel")), self.alive()),
                         (2, 1, [("cpu", [])]))

    def test_the_allocation_of_a_measurement_lives_as_it_did_in_a_job_that_measures_its_leaves(self):
        # Closing check: an owner's ``gpus`` makes every batch ask for a GPU, a measurement too, under
        # every scope. The rule that ends a measurement's own allocation at its answer read only "a
        # measurement that asks for GPUs", so under scope "leaves" and under no scope, where it stayed for
        # keep_alive on main and took the job's next batch, it was ended, and that batch queued once more.
        settings = {"partition": "cpu", "gpus": 1, "keep_alive": 900}
        for scope in (LEAVES, {key: value for key, value in DECLARED.items() if key != "scope"}, None):
            with self.subTest(scope=(scope or {}).get("scope", "none named") if scope is not None else "no performance"):
                self.config.pop("performance", None)
                if scope is not None:
                    self.config["performance"] = scope
                before, cancelled = len(self.scheduler.ran("sbatch")), len(self.scheduler.ran("scancel"))
                self.measure(bench("leaf"), **settings)
                self.run_checks(**settings)  # the job's next batch, at once
                submitted = self.scheduler.ran("sbatch")[before:]
                self.assertEqual((len(submitted), len(self.scheduler.ran("scancel")) - cancelled), (1, 0))  # main's: one job
                self.assertEqual(self.scheduler.served(Path(submitted[0][-1]).parent), ["measure", "run_each"])
                [record] = [json.loads((folder / "job.json").read_text()) for folder in self.folders()]
                self.assertEqual((record["serving"], record.get("measurement"), record.get("ended")), (True, None, None))
                self.assertRegex((self.folders()[0] / "batch.sh").read_text().rstrip(), r" 900 [0-9]+\Z")
                self.scheduler.stop()
                shutil.rmtree(self.folders()[0])
        # The same job, measuring what the project declares: the measurement's own allocation ends with it,
        # and the job's next batch gets one of its own.
        self.config["performance"] = DECLARED
        before, cancelled = len(self.scheduler.ran("sbatch")), len(self.scheduler.ran("scancel"))
        self.measure(BENCH, **settings)
        self.run_checks(**settings)
        self.assertEqual((len(self.scheduler.ran("sbatch")) - before, len(self.scheduler.ran("scancel")) - cancelled), (2, 1))

    def test_a_cancel_the_scheduler_does_not_take_leaves_the_allocation_as_one_that_stays(self):
        class Deaf(fakes.Scheduler):
            def __call__(self, argv):
                if argv[0] == "scancel":
                    self.calls.append(argv)
                    raise RuntimeError("Scheduler command failed: scancel: Unable to contact slurm controller")
                return super().__call__(argv)
        self.scheduler.stop()
        self.scheduler = Deaf()
        self.addCleanup(self.scheduler.stop)
        patcher = patch.object(check_executor, "_command", self.scheduler)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.measure(GPU_BENCH, partition="cpu", gpu_partition="gpu", keep_alive=900)
        # Asked once, not taken: the record stays open and says what the allocation is, its folder stays, and
        # it ends by itself within the stay. Nothing says that it was ended.
        self.assertEqual((len(self.scheduler.ran("scancel")), self.alive()), (1, [("gpu", ["1"])]))
        [left] = self.folders()
        record = json.loads((left / "job.json").read_text())
        self.assertEqual((record["serving"], record["measurement"], record.get("ended")), (True, True, None))
        self.assertRegex((left / "batch.sh").read_text().rstrip(), r" 60 [0-9]+\Z")

    def test_an_allocation_takes_a_batch_of_its_own_partition_only(self):
        settings = {"partition": "cpu", "gpu_partition": "gpu"}
        self.run_checks(**settings)
        # Kept alive for this test: an allocation of the GPU partition, as it stays while files are sent again.
        with patch.object(check_executor, "_unreached", return_value=True):
            self.measure(GPU_BENCH, **settings)   # the allocation of the job's partition is not asked: it has no GPU
            self.assertEqual(self.served(), {("cpu", False): [["run_each"]], ("gpu", True): [["measure"]]})
            # The newest allocation with enough GPUs is the measurement's. Without the rule it took the next
            # batch whatever that was: the job's checks would run on the GPU partition's node, on a kind of
            # node no baseline of the job was observed on.
            self.run_checks(**settings)
            self.measure(BENCH, **settings)       # a measurement of processor files is a batch of the job's partition
            self.measure(GPU_BENCH, **settings)
            self.run_checks(**settings)
            self.assertEqual(self.served(), {("cpu", False): [["run_each", "run_each", "measure", "run_each"]],
                                             ("gpu", True): [["measure", "measure"]]})
            # The job's own checks that declare GPUs are a batch of that partition: an allocation of it that
            # waits and has the GPUs takes them, and the allocation of the job's partition is not asked.
            # Before: they got an allocation of the job's partition that had some.
            self.run_checks(fakes.passing("render", gpus=1), **settings)
            self.assertEqual(self.served(), {("cpu", False): [["run_each", "run_each", "measure", "run_each"]],
                                             ("gpu", True): [["measure", "measure", "run_each"]]})
            # And the checks that declare none, sent in one call with them, still find theirs.
            self.run_checks(fakes.passing("cpu"), fakes.passing("render", gpus=1), **settings)
            self.assertEqual(self.served(), {("cpu", False): [["run_each", "run_each", "measure", "run_each", "run_each"]],
                                             ("gpu", True): [["measure", "measure", "run_each", "run_each"]]})
            self.assertEqual(len(self.scheduler.ran("sbatch")), 2)
        records = [json.loads((folder / "job.json").read_text()) for folder in self.folders()]
        self.assertEqual(sorted(record.get("gpu_partition", "") for record in records), ["", "gpu"])

    def test_without_a_gpu_partition_an_allocation_with_gpus_takes_whatever_fits_as_before(self):
        self.run_checks(fakes.passing("render", gpus=1), partition="cpu")  # the job's own checks that declare a GPU
        self.run_checks(partition="cpu")
        self.measure(BENCH, partition="cpu")
        self.assertEqual((len(self.scheduler.ran("sbatch")), self.served()),
                         (1, {("cpu", True): [["run_each", "run_each", "measure"]]}))
        [record] = [json.loads((folder / "job.json").read_text()) for folder in self.folders()]
        self.assertNotIn("gpu_partition", record)  # the record of an allocation is what it was

    def test_a_measurement_of_gpu_files_runs_in_no_allocation_that_has_more_gpus_than_the_one_it_asks_for(self):
        # An owner asks for four GPUs for every batch of the job's checks. What runs in such an allocation
        # sees all four: the measurement of GPU files, which uses one, is not handed to it. The
        # measurement of processor files asks for the owner's four and runs there, as on main.
        settings = {"partition": "cpu", "gpus": 4}
        self.run_checks(**settings)
        self.measure(GPU_BENCH, **settings)
        self.measure(BENCH, **settings)
        self.assertEqual([option(argv, "gpus") for argv in self.scheduler.ran("sbatch")], [["4"], ["1"]])
        # The checks and the processor measurement find the checks' allocation again; the measurement of
        # GPU files gets an allocation of its own each time, since the one before ended when it had answered.
        self.measure(GPU_BENCH, **settings)
        self.measure(BENCH, **settings)
        self.run_checks(**settings)
        submitted = self.scheduler.ran("sbatch")
        self.assertEqual([option(argv, "gpus") for argv in submitted], [["4"], ["1"], ["1"]])
        self.assertEqual(self.scheduler.served(Path(submitted[0][-1]).parent), ["run_each", "measure", "measure", "run_each"])
        self.assertEqual(self.alive(), [("cpu", ["4"])])

    def test_an_allocation_of_the_gpu_partition_asks_for_no_longer_than_that_partition_allows(self):
        state = self.job / check_executor.STATE
        state.write_text(json.dumps({**json.loads(state.read_text()), "gpu_time_limit_minutes": 10}))
        self.measure(GPU_BENCH, partition="cpu", gpu_partition="gpu")
        self.run_checks(partition="cpu", gpu_partition="gpu")
        gpu, cpu = self.scheduler.ran("sbatch")
        # Twice the batch's 6 minutes and a minute to stay are 13: the GPU partition lets a job run 10.
        self.assertEqual((option(gpu, "time"), option(cpu, "time")), (["10"], ["13"]))

    def test_a_measurement_that_needs_longer_than_the_gpu_partition_allows_is_not_sent(self):
        # Review: such a batch asked for its own time, more than the partition's recorded limit. A scheduler
        # that does not check the limit at the submission keeps it in the queue for good: the job waited ten
        # times queue_timeout and paused, and a resume met the same. It is unavailable at once now, which
        # the measurement's caller reads as "no GPU can be had" for these files.
        state = self.job / check_executor.STATE
        state.write_text(json.dumps({**json.loads(state.read_text()), "gpu_time_limit_minutes": 10}))
        for keep in (60, 0):
            with self.subTest(keep_alive=keep):
                before = len(self.scheduler.calls)
                with self.assertRaisesRegex(CheckExecutorUnavailable, "the measurement was not sent: it needs 65 minutes, "
                                                                      "and partition gpu lets a job run 10") as raised:
                    self.config["check_executor"] = {**self.config["check_executor"], "partition": "cpu",
                                                     "gpu_partition": "gpu", "keep_alive": keep}
                    measured(SlurmExecutor(self.config, command=self.scheduler), self.root, GPU_BENCH, seconds=3600)
                self.assertEqual(raised.exception.cause, check_executor.NOT_SENT)
                self.assertEqual(self.scheduler.calls[before:], [])  # nothing was asked of the scheduler
                self.assertFalse((self.job / check_executor.BATCHES).exists() and self.folders())
        # One that fits is sent, and one of the job's own partition asks as it did, whatever that limit is.
        self.measure(GPU_BENCH, keep_alive=0)
        self.measure(BENCH, keep_alive=0)
        measured(SlurmExecutor(self.config, command=self.scheduler), self.root, BENCH, seconds=3600)
        self.assertEqual([(option(argv, "partition"), option(argv, "time")) for argv in self.scheduler.ran("sbatch")],
                         [(["gpu"], ["6"]), (["cpu"], ["6"]), (["cpu"], ["65"])])

    def test_a_batch_of_checks_is_sent_to_the_gpu_partition_for_its_limit_at_most_whatever_its_checks_may_take(self):
        # Review F-4. The GPU partition lets a job run 120 minutes; a GPU check with a 30-minute timeout, which a
        # baseline may run five times, has a bound of 155 minutes. By the rule written for measurements that batch
        # was "not sent", which is no batch that got no GPUs: the capture raised with the checks that need no
        # GPU unrun behind it, and the owner's time_minutes changed nothing there, while the same job on one
        # partition ran with it.
        state = self.job / check_executor.STATE
        state.write_text(json.dumps({**json.loads(state.read_text()), "gpu_time_limit_minutes": 120}))
        slow = fakes.passing("train", gpus=1)

        def asked(**settings):
            self.config["check_executor"] = {"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu", "keep_alive": 0,
                                             **settings}
            before = len(self.scheduler.ran("sbatch"))
            results = SlurmExecutor(self.config, command=self.scheduler).call(
                "_run_checks", 300 * 60, root=str(self.root), checks=[slow, fakes.passing("cpu")], inputs={}, blocked=[],
                parallel=[])  # each of the two batches has half of the bound: 150 minutes, and five for the node
            self.assertEqual([item["status"] for item in results], ["passed", "passed"])
            return [(option(argv, "partition"), option(argv, "time")) for argv in self.scheduler.ran("sbatch")[before:]]
        # For the partition's limit, not for the 155 minutes its checks may take: it is sent, and runs. (The
        # job has timed nothing yet, so the batch asks for the most it may take.)
        self.assertEqual(asked()[0], (["gpu"], ["120"]))
        # The owner's time_minutes is honoured there as on the job's own partition, where it is less.
        self.assertEqual(asked(time_minutes=60), [(["gpu"], ["60"]), (["cpu"], ["60"])])
        self.assertEqual(asked(time_minutes=600), [(["gpu"], ["120"]), (["cpu"], ["600"])])

    def test_the_owners_time_for_the_jobs_partition_keeps_no_measurement_from_the_gpu_partition(self):
        # Second review: time_minutes 120 (meant for the job's partition) with a GPU partition of 60 minutes
        # kept every GPU measurement from being sent, also one that needs six. What is compared with that
        # partition's limit is what the batch itself needs, and no more than the limit is asked for.
        state = self.job / check_executor.STATE
        state.write_text(json.dumps({**json.loads(state.read_text()), "gpu_time_limit_minutes": 60}))
        for keep in (60, 0):
            with self.subTest(keep_alive=keep):
                before = len(self.scheduler.ran("sbatch"))
                self.measure(GPU_BENCH, partition="cpu", gpu_partition="gpu", time_minutes=120, keep_alive=keep)
                self.measure(BENCH, partition="cpu", gpu_partition="gpu", time_minutes=120, keep_alive=keep)
                self.assertEqual([(option(argv, "partition"), option(argv, "time")) for argv in self.scheduler.ran("sbatch")[before:]],
                                 [(["gpu"], ["60"]), (["cpu"], ["120"])])
                self.scheduler.stop()
        # One that itself needs longer than the limit is still not sent.
        with self.assertRaisesRegex(CheckExecutorUnavailable, "it needs 65 minutes, and partition gpu lets a job run 60"):
            measured(SlurmExecutor(self.config, command=self.scheduler), self.root, GPU_BENCH, seconds=3600)


class AvailableTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(check_executor.ENVIRONMENT, None)

    def config(self, kind, manifest=(), **settings):
        (self.job / check_executor.STATE).write_text(json.dumps({"kind": kind, "requested": "auto", "confirmed": kind == "slurm",
                                                                 "reason": "test", "node": fakes.HERE}))
        return {"job_dir": str(self.job), "root": str(self.job), "check_executor": {"kind": "auto", **settings},
                "manifest": {"checks": list(manifest)}}

    def test_whether_a_batch_that_asks_for_gpus_can_run_at_all(self):
        cpu, gpu = {"name": "cpu"}, {"name": "render", "gpus": 1}
        with patch.object(check_executor, "gpu_here", return_value=False):
            # On a node: where the owner named a partition for such batches,
            self.assertTrue(check_executor.gpus_available(self.config("slurm", [cpu], gpu_partition="gpu")))
            # or put the job where GPUs are (every batch asks for some, or a check of the manifest does).
            self.assertTrue(check_executor.gpus_available(self.config("slurm", [cpu], gpus=1)))
            self.assertTrue(check_executor.gpus_available(self.config("slurm", [cpu, gpu])))
            self.assertFalse(check_executor.gpus_available(self.config("slurm", [cpu], partition="cpu")))
            # On this machine: when it has a GPU device, whatever the settings name.
            self.assertFalse(check_executor.gpus_available(self.config("local", [cpu, gpu], gpu_partition="gpu")))
            # A job that asks for GPUs for every batch and would run here without one runs nothing here.
            self.assertFalse(check_executor.gpus_available(self.config("local", [cpu], gpus=1)))
            # This process keeps every check on this machine: the job's node does not count.
            os.environ[check_executor.ENVIRONMENT] = "local"
            self.assertFalse(check_executor.gpus_available(self.config("slurm", [cpu], gpu_partition="gpu")))
        with patch.object(check_executor, "gpu_here", return_value=True):
            self.assertTrue(check_executor.gpus_available(self.config("slurm", [cpu], gpu_partition="gpu")))
            os.environ.pop(check_executor.ENVIRONMENT)
            self.assertTrue(check_executor.gpus_available(self.config("local", [cpu])))
            self.assertFalse(check_executor.gpus_available(self.config("slurm", [cpu])))  # a node of a partition without GPUs

    def test_a_check_can_be_given_what_the_settings_say_a_node_of_its_partition_has(self):
        # Review D-2: a designed file was offered a GPU whenever any batch of the job could have one, and held
        # to a constant eight. How many a batch of the job's CHECKS can be given is what the settings say: the
        # owner's gpus, or the most a check of the manifest or a delivery check declares. A job that names a
        # partition for the batches that need GPUs sends its checks' GPU batches there, so it can give one.
        cpu, one, two = {"name": "cpu"}, {"name": "render", "gpus": 1}, {"name": "train", "gpus": 2}
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [cpu])), 0)
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [cpu], partition="cpu")), 0)
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [cpu], gpu_partition="gpu")), 1)
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [cpu], gpus=2, gpu_partition="gpu")), 2)
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [cpu, one, two])), 2)
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [one], gpus=4)), 4)
        self.assertEqual(check_executor.check_gpus({**self.config("slurm", [cpu]), "candidate_checks": [two]}), 2)
        self.assertEqual(check_executor.check_gpus(self.config("slurm", [{"name": "odd", "gpus": True}])), 0)
        # Where such a batch goes: to the partition for the batches that need GPUs, asking for what its check declares.
        config = self.config("slurm", [cpu], gpu_partition="gpu")
        slurm = object.__new__(check_executor.SlurmExecutor)
        slurm.settings, slurm.config = config["check_executor"], config
        request = {"function": "run_checks", "arguments": {"checks": [{"name": "designed", "gpus": 1}]}}
        self.assertEqual((slurm._gpus(request), slurm._apart(request)), (1, True))

    def test_the_answer_is_a_yes_or_a_no_also_where_the_scheduler_cannot_be_asked(self):
        # Review: a job that asked for a node and cannot reach the scheduler raised here, where the
        # interface says bool. No batch can run then, with GPUs or without: False.
        config = self.config("slurm", [{"name": "cpu"}], gpu_partition="gpu")
        (self.job / check_executor.STATE).unlink()
        unreachable = check_executor.CheckExecutorUnavailable("check_executor slurm cannot be used: no partition is up")
        with patch.object(check_executor, "resolved", side_effect=unreachable):
            self.assertIs(check_executor.gpus_available(config), False)
        with patch.object(check_executor, "resolved", side_effect=check_executor.NoGpuHere("this machine has none")):
            self.assertIs(check_executor.gpus_available(config), False)

    def test_the_question_sends_nothing(self):
        config = self.config("slurm", [{"name": "cpu"}], gpu_partition="gpu")
        with patch.object(check_executor, "_command", fakes.unreachable):
            self.assertTrue(check_executor.gpus_available(config))
        self.assertFalse((self.job / check_executor.BATCHES).exists())

    def test_the_main_job_of_a_pair_asks_as_a_job_on_a_node_and_its_draft_job_as_one_here(self):
        base = self.config("slurm", [{"name": "cpu"}], gpu_partition="gpu")
        pair = {"partner_job_id": "f" * 32, "partner_job_dir": str(self.job / "partner"), "partner_root": str(self.job)}
        with patch.object(check_executor, "gpu_here", return_value=False):
            self.assertTrue(check_executor.gpus_available({**base, "pair": {**pair, "role": "main"}}))
            (self.job / check_executor.STATE).write_text(json.dumps({"kind": "local", "reason": "configured"}))
            self.assertFalse(check_executor.gpus_available({**base, "pair": {**pair, "role": "draft"}}))


if __name__ == "__main__":
    unittest.main()
