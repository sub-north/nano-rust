# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a job's checks run: in this process's machine, or on a compute node of a scheduler.

A login node is where a job's worker and its author calls belong (they need the model service)
and the wrong place for its checks: few cores, no accelerators, shared with everyone. The owner's
setting ``check_executor`` says where checks run:

- ``{"kind": "auto"}`` (default): a Slurm compute node when one can be used from here, else here.
- ``{"kind": "slurm", ...}``: a compute node; a job that cannot reach one stops for its owner.
- ``{"kind": "local", ...}``: here.

Only the checks move. A batch of checks (a baseline capture, a comparison, the owner's delivery
checks) is one scheduler job that runs the same code on the node (nanolize.check_worker) and
writes its results where the worker reads them, so a batch queues once however many checks it has.

The scheduler's commands run on the worker's machine, in the worker's environment, which is an
allowlist of its owner's. What a scheduler's client needs to find its controller (CLIENT_ENVIRONMENT)
is not on that list, since it is no check's: the worker carries it apart (CARRIED), and only the
scheduler's commands get it. A client that needs more than that to run at all (a site whose sbatch
finds its libraries through LD_LIBRARY_PATH) is given more by the owner's ``client_environment``:
the names of the variables, whose values are read where the two are read, in the environment of
the process that starts the job (client_names). An owner who names ``slurm`` is told when the
review starts if a worker's commands could not reach the scheduler (preflight).

``auto`` takes Slurm when its commands are installed, a partition is up, and the job's state, the
trees the checks run in, this package and the interpreter are all on a network filesystem a node
can see; anything less is ``local``, with the reason kept in the job's ``check-executor.json``.
A job kept under the temporary directory runs its checks here under ``auto``, wherever that
directory is: it is a test's or a throwaway job, and no test run sends batches to a scheduler
because a cluster keeps its temporary directory on shared storage.

Where a job's checks run is settled once, before its first check and before the environment of
its baseline is observed, by a probe: an empty batch sent to a node. If the probe does not start
within ``queue_timeout`` seconds, or the node cannot read the request, an ``auto`` job runs its
checks here and says why; a ``slurm`` job stops for its owner. After a probe that ran, the job
stays on nodes: a baseline and the candidates compared with it run in the same kind of place
(the kind, the partition and the node's machine, system, Python, CPU model and GPU models are
part of the observed environment; ``constraint`` keeps a partition of mixed nodes to one kind,
and where their features do not tell the kinds apart ``exclude`` names the nodes to leave out,
or ``nodelist`` the one node every batch runs on; the probe goes where the batches will go),
and a node that is no longer reachable stops the job for its owner instead of silently moving
its checks (CheckExecutorUnavailable). A later batch may wait ten times ``queue_timeout`` in the
queue before that happens. The job is then paused, and its owner chooses: resume it once the
scheduler runs batches again, or move its checks to this machine (move_local; a resume with
``checks_local``), where the original's baseline is captured again before anything is compared.

That holds from the job's first checkpoint on, the seal of its contract. Before it (the freeze)
a node that cannot be used meets a job that has no checkpoint to wait at. And before it nothing
binds the job to the node: a baseline capture keeps nothing unless it returns. So a job under
``auto``, whose owner left the place to nanolize, makes the move itself there (fall_back) and
makes the capture that met the node again on this machine, from its first observation
(in_freeze): no baseline holds what two places observed. It says so in an event and in its state
(``moved_from``). A ``slurm`` job ends, as it did, and is told how the next one avoids it.

A batch that the scheduler ended for its memory (its processes held more than it had asked for,
and it left no result) is sent once more with half the checks at once and the same memory
(SlurmExecutor._with_fewer), and the job says so (told: "halved"). That is one more request and
no ladder: where the second one is ended for its memory too, or where the batch ran its checks
one at a time, the job stops with a cause of its own (OUT_OF_MEMORY) and with both numbers of
checks at once in what it says. Such a job never moves its checks to this machine, whatever its
setting (fall_back): what held more than a batch was given on a node would hold as much here,
beside the job's own worker. Neither does one whose second request ended another way (it did not
start in its time in the queue, its node failed): its error keeps what had happened before
(for_memory). Where the second request answers, the job keeps its number of checks at once for
the kind of batch (FEWER in its state: the check workers of a batch of checks, the pool of the
knockout matrix) and sends its later batches of that kind with no more from the start
(SlurmExecutor._kept_fewer), so that one batch learns it and not every batch anew; one of those
that is ended for its memory all the same is halved from that number, once, and the lower one
is kept. A job that moves its checks to this machine after that, for another end of a later
batch or by its owner's word, takes the number with it (fall_back, move_local) and runs no more
checks at once here (workers), and knocks out no more leaves at once (pool_here): that number
was seen to hold in a batch's memory, the full one was seen not to.

The main job of a pair is bound to its node (bound): its checks must not share this machine with
its draft job's authors, whose load would decide which tests pass the gates. Its kind is ``slurm``
whatever its owner said, and its draft job's is ``local`` (_settings, pair.executor). It never moves and
never goes on without the node: the error is raised from a capture of its freeze and from a
trial of its test design alike (a design is not ended as stopped, with its leaves left as gaps),
the job pauses for its owner with the freeze steps that ended kept (execution's
check_executor_unavailable wait), and a resume takes the step again. The wait before that is the
queue's own: ``queue_timeout`` for the probe, and LATER_QUEUE_FACTOR times it for every later
batch. The main job of a local pair (pair.here: an owner's two jobs on a machine without a
scheduler) is none of that: its kind is ``local``, it is bound to nothing, and its checks run
here beside its draft job's.

A batch that lands on another kind of node than the job's (the probe's, until the job moved) runs
nothing there: it is sent again, without that node, a few times (OTHER_NODE_TRIES). What follows
for a batch that reached no node of the job's kind depends on whether the job has a baseline.

Before it has one (first_baseline: its first baseline capture), nothing the job keeps was
observed on any kind, and the probe's kind was the scheduler's choice for one empty batch, not
the owner's: it does not bind the job. Nothing of the batch runs where it landed, since a capture
that begins on one kind and ends on another is not kept (baseline_guard). The job settles on the
kind those nodes said they are instead (the kind most of them named, the first on a tie: an
allocation of it may still wait), puts the move on record (the job's state, ``node_moves``: from,
to, the nodes that answered, the batch, when and why) and the capture starts again from its first
observation (NodeKindMoved), so the environment a baseline is bound to is the one its checks ran
in. A job moves so KIND_MOVES times at most.

After those, and once the job has a baseline, the kind binds: such a batch runs where it landed
(on the allocation it got first, which waits meanwhile, or, with keep_alive 0, where the job's
own request lands again), which the job's next observation then says.

Consecutive batches share an allocation. The job that runs a batch on a node stays there
(nanolize.check_worker serve) and takes the job's next batches without another wait in the
queue: the repeats of a baseline, the knockout matrix, the comparisons. It asks for twice the
time of its first batch (never for more than its partition lets a job run, and once more for
the batch's own time when the scheduler answers that the longer one is not allowed; no other
request is ever sent again), ends by itself once no batch came for ``keep_alive`` seconds (300; 0
gives every batch a job of its own, as the probe always has), and answers a batch that needs
longer than it has left, or more GPUs than it was given, by leaving it to a new allocation.

A batch asks the scheduler for ``memory_mb`` megabytes of memory, and never for none: what a
partition gives a request that names no memory may be far more than checks need, and a request for
that much waits where a smaller one starts. Unless the owner sets it, that is one number for
every batch of a job, its probe's too (SlurmExecutor._memory): DEFAULT_MEMORY_MB (32 GB) where
the job runs up to eight checks at once, MEMORY_PER_CHECK_MB (4 GB) for each check where it runs
more, and never more than for MEMORY_CHECKS of them (sixteen, 64 GB: what a job in parallel mode
runs). An owner who sets more than sixteen at once by hand names the memory too where the checks
need it: a default that grew with them asked for more than a node has. What a job runs at once
is the most its settings name for any of its batches (_at_once): its ``workers``; the policy's
max_workers, for the knockout matrix and the checks of the baseline it follows, as far as the
owner's ``cpus`` let the matrix go; and in a job that widens, the owner's ``cpus`` where it names
no workers, since a node then runs as many checks at once as it was allocated. In a job without
the mode the owner's ``cpus`` alone raise nothing: they are set for a build's processors as
well, whose checks run one at a time. One number for the job, and not one for each batch: the
probe then asks for what the job's largest batch will ask, and a comparison's batch has the
memory the baseline it is held to had. The owner's ``memory_mb`` is asked for as it is. An
allocation that stays takes a next batch only where it was given the memory that batch asks for.

A batch asks the scheduler for the time its checks may take at most, never more than four hours
unless the owner sets ``time_minutes``. Once the job has measured its checks (a baseline holds how
long each took), a batch asks for less: MEASURED_FACTOR times what its checks took before plus
MEASURED_MARGIN minutes (SlurmExecutor.call's ``measured``), and never for more than the most it
may take. A request of half an hour starts where one of hours waits in the queue. Such a request
is an estimate, and running out of an estimate does not stop a job: a batch the scheduler ends
for the time it asked by measurement is sent once more, for the most it may take (it waits in the
queue again, like any batch). Any other batch the scheduler ends for running out of its time
stops the job with that said. The checks of a capture or a comparison of a controller job ask by
measurement once a baseline of the job measured them. A check no baseline measured (a freshly
designed test in the trial of a design, a check a contract added) does not count with its
timeout: it counts with what it took when it passed in a batch of the job on a node, or else with
what the checks the job has timed typically took (their median), UNMEASURED_SECONDS at least and never
more than its own timeout, which stays what ends the check when it runs. Counted with its
timeout, a trial of 41 designed tests claimed 27 hours where it ran five minutes: it asked for
the four-hour cap, and no allocation that waited for the job's next batch could take it. Such an
expectation is a guess, and a guess decides two things only: what the batch asks the scheduler
for, and whether an allocation that waits takes it. The batch is not ended at it. It runs for
what its allocation has, never longer than its checks may take together, and only when the
scheduler ends the allocation under it is it sent again for the most (_run_limit). What a
check's run spends outside its command (``staging_seconds`` of its result: an install that is lent
to the check's tree and taken away again) is no part of the check's limit, and so of no bound a
caller gives: where the job has measured it, a batch of checks asks for it on top, in its bound and
in its expectation, for every time the batch may run the check (SlurmExecutor._staging). Only a
job that has timed no check yet asks for the most: its first capture, and a fixed job's batches
before one of them answered. What a job's batches took is kept with the job (TIMES), so a worker
that resumes it knows it too. What a check took alone in a baseline of the job (in the tree, where one
check runs at a time, or in the one run a slow check gets in a copy with nothing beside it) is kept
apart (ALONE: timed_alone), for the baselines after it, which settle in its copy a check that is
known to take longer than the light limit alone (verification._observed_in_copies). A
knockout matrix always asks by measurement, in every job: by what the checks it runs took in the
observation it follows (leaf_test_validity.matrix_seconds). It sends its second batch itself
(``again`` False), for what is left of its budget. Nothing is left behind: a batch whose wait ends for any reason is
cancelled (by its id, or by its unique name when the id never became known), and a batch whose
cancel the scheduler did not take, or that a killed worker left, is asked about again when the
job next sends one or is recovered, from a checkpoint or in its freeze (``job.json`` in the
batch's folder). The request, which
carries the worker's environment, is readable by its owner alone and removed when the wait is
over, so a batch that still starts later runs nothing. The folder of a batch whose result was
read is removed; a failed batch keeps its log.

A submission the scheduler does not answer decides nothing: sbatch ran into COMMAND_TIMEOUT, its
answer was lost on the way, or it named no job id, and the scheduler may have taken the batch all
the same. It is asked for a job of the batch's unique name for RECONCILE_SECONDS. The job it
shows is the batch, which waits and runs as after an answer. An answer of the node in the
batch's folder is the batch's result too, whatever the scheduler shows by then (nothing, a job
that ended and was dropped, silence): it is read, the name is cancelled so that an allocation
that stays for a next batch closes, and nothing is submitted again. Where it shows none, the name is
cancelled and the request goes out again as another batch (a folder and a name of its own),
SUBMISSIONS times in all, after a short wait that grows; only after the last one is the batch one
that could not be submitted. A request that may have been taken is so never alive twice: the
scheduler said that it has no job of the earlier name and took the cancel by it. Where it did
not answer that question in UNANSWERED_SECONDS, showed several jobs of the name or did not take
the cancel, a job of that name may be running, and nothing is sent again: the batch ends there.
A batch closed that way is cancelled by its name once more when the job
next sends one or is recovered, and an allocation that starts without its request ends at once
(check_worker): before, one cancel went out as the submission failed, the scheduler registered the
job a moment later, and the allocation idled for its whole keep_alive while the job waited for its
owner. A refusal the scheduler states (an invalid account, partition or QOS, a limit) is its
answer, and is raised at once. So is a failure in words this module does not know, as every
failure was; it is not called a refusal (it has no cause), and is told as what the command
said. A scheduler that leaves the questions about a batch unanswered
(squeue) is waited for by time, UNANSWERED_SECONDS, not for a number of polls.

What kept a batch from its answer is on the error (CheckExecutorUnavailable.cause, one of
CAUSES): the job's owner is told each in words of its own when the job waits for it.

A job says what becomes of a batch that waits in the queue (told): once that it waits, when it
has been there for QUEUE_GRACE seconds, or for the owner's ``queue_timeout`` where that is less
(which batch, how many checks, what it asked the scheduler for and how long it may wait), once
that it was then seen started and about how long after its
submission, and, between the two, once that it has waited longer than the owner's
``queue_timeout``, which only the probe's wait ends at (a later batch waits LATER_QUEUE_FACTOR
times as long, by design). A batch that started before that says nothing, and neither does
one that an allocation took without the queue: a queue that starts batches in seconds leaves the
job's record as it was. A batch that is sent again for the most it may take says why. Before, a
job that waited 42 minutes for a node said "running" and nothing else.

The node writes a batch's answer into the batch's folder, on the network filesystem both machines
see. This machine looks for it by listing that folder, never by asking for the file's name: a
client of such a filesystem that was told once that a name is not there repeats that until it
reads the folder anew, which listing does. Once the scheduler says that a batch has ended, its
answer is looked for RESULT_SECONDS more, longer than such a filesystem keeps a new file from
another client; only then has the node written none (_holds, _awaited).

A check may declare the GPUs it needs (``gpus``): a batch asks the scheduler for as many as its
most demanding check declares. Checks are sent by need (SlurmExecutor.call): those that declare no
GPU form batches that ask for none, those that declare some form batches of their own, so a check
that needs no GPU never waits for the GPUs another check asked for, and one check that declares
twelve does not make every batch of the job a batch of twelve, and takes no check that declares
fewer with it: the checks of one batch declare the same number of GPUs. Before, a baseline, a
comparison and a trial were one batch each, which asked for the most any of its checks declares. A batch
holds checks that follow each other in the order they were given, and the batches go out in that
order, one after another, in the tree the caller named: no check declares which files of an
earlier check it reads, so the order in which the checks run is kept as it was, and what a check
left in the tree is there for the next one, in the same batch or the next. A manifest that
alternates checks with and without GPUs is therefore sent as more batches than one that groups
them.

A batch of checks that declare GPUs may not get them: the scheduler refuses the request, or does
not start it within the time it may wait in the queue (NOT_HAD). That is no node that cannot be
used, and it does not stop the job: each of its checks is recorded as not run, with the reason
(NO_GPU), the job says so in an event (told: "gpus_not_had") and goes on with its other batches
(SlurmExecutor.call, not_had). Before, the job failed in its freeze or paused, with every check
that needs no GPU unrun behind it. That holds for the checks of a baseline, a comparison and a
trial, and for a run of the owner's delivery checks and the replay of an original test, where
such a check counts as one its owner excluded does (NOT_RUN_HERE): not run, neither a pass nor
a failure, a gap of the delivery. A knockout matrix whose batch got no GPUs is sent again
without the checks that declare the most, whose pairs are then not assessed (without_gpus). What
such batches wait in vain adds up, in one launch of the job, to no more than one batch after the
probe may wait (_gpu_wait): a batch that asks after that is given up when the queue does not
start it within a minute (GPU_ASK), until one of them runs. Each still asks, and none is skipped.
A miss counts for every such batch of the job, whatever number it asks for: a batch that asks
for fewer GPUs than one that waited its time out is still asked, for that minute.

Where the job's checks run on this machine and it has no GPU,
those checks cannot be executed (unrunnable), and neither can the owner's installation checks
and preparation recipes that declare GPUs on a machine without one, since they always run here.
The job says so as its freeze starts and waits for its owner, who excludes them (excluded: none
of them runs, each is reported as not run, never as a failure to repair: a behavior check on
neither side and as no criterion, a delivery or installation check as a gap) or runs the job
where a GPU is.

The batches that need GPUs may have a partition of their own (``gpu_partition``, with
``gpu_qos``, else the job's QOS): a batch of checks that declare GPUs, a knockout matrix and a
trial that hold such a check, and a performance measurement of files that run on a GPU are
submitted there. Every other batch goes to the job's partition (``partition``): the probe, the
batches of checks that declare no GPU, a measurement of processor files. So a site names two
partitions, one without GPUs for most of the job and one with GPUs for the checks that need
them, and a job in which a few checks need a GPU is not a job of a GPU partition. Before, only
the measurement went there, and the job's own checks that declare GPUs stayed on the job's
partition, which therefore had to be one of GPU nodes for the whole job; a batch that asked such
a partition for no GPU (the trial of designed tests) was refused by it. An allocation of that
partition takes the batches that go there, and no other allocation takes one. Without the
setting there is one partition, which every batch goes to, each asking for what it needs.

What an observation says of where the checks run (identity) is the job's own partition and the
kind of node the probe ran on, as it was: the probe asks for what a batch of checks without
GPUs asks for, and goes where those go. The kind of node is kept apart for the batches of
checks that declare GPUs, with or without a partition of their own: they are held to the kind
of node the first of them that ran said it was (the state's ``gpu_node``, with ``gpu_avoid``),
never to the probe's, whose batch was given no GPU and names no GPU model. A batch of
``gpu_partition`` asks for no longer than that partition lets a job run, also of an owner whose
``time_minutes`` says more, and a measurement that itself needs longer is not sent at all (the
scheduler would refuse it, or keep it waiting for good): it is unavailable at once. A batch of
checks is sent for that limit at most. Whether a batch that
asks for GPUs can run at all is asked before a measurement is sent (gpus_available).

A partition of GPU nodes may take no job that asks for none. Where the job's partition is such a
one, its owner says so with ``gpus``: the GPUs every batch asks for, the probe too. A batch of
checks that declare none then asks for that many, and a batch of checks that declare more asks
for what they declare. Without that word a batch of checks that declare none asks for none, on
one partition and on two: that a check of the job declares GPUs does not say that its partition
refuses a job without one (a partition of nodes with and without GPUs starts such a batch on a
node without, and for some hours such a batch asked for a GPU there, queued for the GPU nodes and
held a device). Nothing here finds out by itself what a partition takes or can give: that is the
scheduler's to say when the request is made, and the trial before a job asks it once
(check_trial: ``gpu_less_batch``).

Two things about a request for GPUs are a site's and not a check's, and the owner says them, since
nothing here asks the scheduler what it takes. The form of the request (``gpu_request``): a batch
writes ``--gpus=N`` unless the owner names ``gpus-per-node`` (``--gpus-per-node=N``) or ``gres``
(``--gres=gpu:N``), which ask for the same devices of a batch's one node; a site may refuse the
first and name the others. And the least a job is given (``gpu_minimum``): where every QOS of the
partition gives a job whole nodes, a request for fewer GPUs than a node has is refused as against
policy, so every batch that asks for GPUs asks for that many at least (_gpus), while a check goes
on declaring the fewest its command runs with, which is what a designed file may ask for
(check_gpus) and what names the check in a message. Checks that declare no more than that least
are sent together (_by_need). A refusal of the form or of the number is no want of GPUs
(_NO_SUCH_GPUS): the job stops for its owner with the scheduler's words, and the message names
the two settings (execution._gpus_asked). That holds in the words of a want of GPUs too, where a
setting made the request what it is (SlurmExecutor.not_had): no node has as many as
``gpu_minimum`` or the owner's ``gpus`` made a batch ask for above what its checks declare, or
the scheduler calls a request in the form the owner named an invalid specification.

A measurement of benchmark files that run on a GPU asks for one GPU (``gpu_minimum`` where that is
more), whatever the owner's ``gpus``
asks for the job's checks, and no allocation that was given more takes it: every performance
measurement on a GPU is made with exactly that many. A measurement of files that run on the processor
asks for a GPU where the job is on nodes with GPUs: the larger of the owner's ``gpus`` and one,
where the job has one partition and any check of the job declares a GPU (in its manifest or among
its owner's delivery checks). An owner whose ``gpus`` asks for GPUs for every batch, or whose
checks declare some where there is one partition, has put the job on a partition of GPU nodes,
and such a partition may refuse a job that asks for none; the
command of a benchmark file can declare no GPU itself, so the job's own checks are what says
where the job is, and one GPU is all such a partition needs to be asked for. It may run in an
allocation of the job's checks that has a GPU. That benchmark is kept off the devices by its
environment, which the measurement sets. A job that measures every selected leaf names no device
and measures as it did: its measurement asks for the owner's ``gpus`` and nothing of the job's
checks, and its allocation stays for ``keep_alive`` like any other.

In a job that measures what the project declares, an allocation that was started for a
measurement and holds GPUs does not wait for the job's next
batch, whatever ``keep_alive`` says: it is ended when the measurement has answered, since the
next measurement is a designer round or a candidate away and the GPUs would idle until then.
Only where the measurement's time did not reach every file, which are then sent again at once,
does it stay, for GPU_STAY seconds at most. An allocation of the job's checks that took a
measurement as its next batch is as it was.

Leaf knockouts move with the checks: the whole matrix (the control export, every leaf's export
and each confirming run) is one batch on a node, in exports on the node's own disk, so a check
is knocked out in the kind of place its baseline was observed in. A node without git cannot
export the frozen commit, and the matrix then runs where the worker runs. Not everything a job
executes moves: the owner's preparation recipes run where the worker runs (they may need the
network).

``workers`` (any kind) is how many checks may run at once, each in a private copy of the tree
(see verification._run_checks): 1 here unless the owner says more; on a node the allocated CPUs
when the owner set ``cpus``, else 1. A batch asks for the owner's ``cpus``, or else for as many
CPUs as its checks run at once, and at least for as many as the job's knockout matrix runs leaves
at once when the batch is that matrix or the checks of the baseline it follows (the policy's
max_workers: the two share an allocation). On the node the matrix runs as many leaves at once as
the allocation has CPUs and never more than the policy's max_workers: the pool follows the
allocation up to the policy's number (leaf_test_validity.knockouts). Environment variable NANOLIZE_CHECK_EXECUTOR=local keeps every check of this process
local, whatever is installed and whatever a job resolved before: for test suites and machines
whose scheduler must not be used. A job whose baseline was observed on a node then compares in
another place, and its reports say that the environment changed.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

KINDS = ("auto", "local", "slurm")
OPTIONS = {"kind", "workers", "partition", "account", "qos", "cpus", "memory_mb", "gpus", "time_minutes",
           "queue_timeout", "python", "constraint", "exclude", "nodelist", "keep_alive", "gpu_partition", "gpu_qos",
           "client_environment", "gpu_request", "gpu_minimum"}
# How a batch writes its request for GPUs (the owner's ``gpu_request``; "gpus" where it names none). A
# batch is one node (--nodes=1), so the three ask for the same devices; which of them a site takes is
# the site's choice (one refuses the job-scoped --gpus and names the other two), and it is never
# guessed: the owner asks the scheduler and says.
GPU_REQUESTS = {"gpus": "--gpus=%d", "gpus-per-node": "--gpus-per-node=%d", "gres": "--gres=gpu:%d"}
SLURM_COMMANDS = ("sbatch", "squeue", "scancel", "sinfo")
# What a scheduler's client reads to find its controller: its configuration file, or the server
# that hands the configuration out (a cluster without one on every machine). Nothing else of
# SLURM_*: inside an allocation those name that allocation, and a batch submitted with them
# would take its settings. A host that starts nanolize's server with an environment of its own
# choosing is told these names (the Codex plugin's mcp.json, ``env_vars``: the same two).
CLIENT_ENVIRONMENT = ("SLURM_CONF", "SLURM_CONF_SERVER")
# What the owner's ``client_environment`` may add to them: names of variables the client's programs
# need to run (LD_LIBRARY_PATH for a client whose libraries are in no standard place), MAX_CLIENT_NAMES
# at most. Never a variable the scheduler's client reads as a setting of its own (SLURM_*, and the
# input variables of its commands: SBATCH_PARTITION would send a batch where the job's record does
# not say, SQUEUE_FORMAT would change the answer this module reads), and never one of nanolize's.
MAX_CLIENT_NAMES = 16
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_CLIENT_OWN = re.compile(r"(?:SLURM|SBATCH|SQUEUE|SINFO|SCANCEL|SALLOC|SRUN|SACCT|NANOLIZE)_", re.I)
# Nor a name that reads as a credential's: what is carried is kept with the job (a worker that a scheduler
# starts has it in its launch script, in clear), and a worker's environment promises that no key, token or
# login of its owner's is in it. A client needs a library path or a module's directory, not a secret.
_CLIENT_SECRET = re.compile(r"SECRET|PASSWORD|PASSWD|CREDENTIAL|TOKEN|(?:^|_)(?:KEYS?|AUTH|JWT|COOKIE)(?:_|$)", re.I)
# How a job's worker has them (carried): one variable of nanolize's own that no check and no author
# is given. The worker's environment itself is its checks' environment, and stays what it was.
CARRIED = "NANOLIZE_SCHEDULER_ENVIRONMENT"
# Filesystem types a compute node can be expected to mount too; anything else is this machine's own.
NETWORK_FILESYSTEMS = frozenset({
    "nfs", "nfs4", "lustre", "gpfs", "beegfs", "ceph", "cephfs", "glusterfs", "fuse.glusterfs", "panfs", "wekafs",
    "cifs", "smb3", "afs", "pvfs2", "orangefs", "fuse.sshfs", "fuse.juicefs", "fuse.gcsfuse", "vast", "quobyte"})
STATE = "check-executor.json"   # in a job directory: what the job resolved and why
# In that state, of a job on nodes, once a batch that the scheduler had ended for its memory answered when it was
# sent once more with half the checks at once (SlurmExecutor._with_fewer): the most the job's later batches of
# that kind run at once, {"checks": the check workers of a batch of checks, "knockouts": the pool of the knockout
# matrix}, each only where a batch of that kind was halved. A job of which no batch was halved has no such key.
# The state of a job that moved its checks to this machine keeps it (_taken_along), and bounds what runs at once here.
FEWER = "fewer_at_once"
TIMES = "check-times.json"      # in a job directory: how long each check took when it last passed in a batch on a node
STAGING = "check-staging.json"  # beside it: how long that run spent outside the check's command, putting its places in order
ALONE = "check-times-alone.json"  # beside it: how long each check took when it last passed alone, in a capture of the job
BATCHES = "check-batches"       # in a job directory: one folder for each batch sent to a node
ENVIRONMENT = "NANOLIZE_CHECK_EXECUTOR"
MAX_WORKERS = 64
COMMAND_TIMEOUT = 30
POLL_SECONDS = 2.0
PROBE_SECONDS = 120        # what the probe batch may take on a node
MAX_BATCH_MINUTES = 240    # the most a batch asks the scheduler for, unless the owner sets time_minutes
# The memory a batch asks the scheduler for, in megabytes, unless the owner sets memory_mb: 32 GB. A
# request that names no memory is given the partition's default, which may be a share of a node for
# each CPU (184 GB for four CPUs where this was met): such a request waited 42 minutes behind other
# jobs in a queue that started the same batch within a second once it asked for 16 GB.
DEFAULT_MEMORY_MB = 32 * 1024
# What a batch asks for each check it runs at once, where that is more than DEFAULT_MEMORY_MB (so from the
# ninth check on): the 4 GB a check had of the 32 when a job in parallel mode ran eight at once. Sixteen
# at once on 32 GB are 2 GB a check, and a batch whose processes hold more than it asked for is ended by
# the scheduler with nothing of it kept.
MEMORY_PER_CHECK_MB = 4 * 1024
# The most checks at once that the default follows: what a job in parallel mode is configured with
# (execution.WIDENED, WIDE_CHECK_WORKERS). So no default asks for more than 64 GB. A default that grew with an
# owner's 45 to 64 workers asked for more than a node of the partition it was met on has (181 GB): the
# scheduler refused the request it had started at once with 32 GB, and the job lost its node.
MEMORY_CHECKS = 16
MEASURED_FACTOR = 2        # a batch whose checks were measured asks for so many times what they took,
MEASURED_MARGIN = 10       # plus so many minutes (the node's start, exports and copies); never for more than without
# The least a check that no baseline of the job measured is expected to take, in seconds (SlurmExecutor._expected).
# What the job's timed checks typically took may be a fraction of a second, and a freshly designed test starts an
# interpreter and imports the project like any of them. With MEASURED_FACTOR and MEASURED_MARGIN a batch of such
# checks is given its time as long as they take 20 s each on average; one that takes longer is sent again for
# the most it may take, as it asked before.
UNMEASURED_SECONDS = 10
# What one run of a check counts with of the time it spent outside its command (SlurmExecutor._staging).
# Nothing under STAGING_FLOOR: every result holds such a time, some tenths of a second where nothing is lent
# or a mount does it, which is the price of starting a check anywhere. No bound ever held it and no batch
# ran out for it, so a job whose checks are lent nothing asks for what it asked: counted for each check
# and each run, two hundred checks at 0.4 s raised a batch from 37 to 48 minutes.
# The floor holds for each run of each check, so it has an edge that is known: two hundred checks that
# each spend 9.9 s count with nothing, and at 10 s with all of it. A batch of many checks that each
# spend a little under the floor (an install of middle size that is copied for each) asks for its
# expectation without that time, runs out, and is sent once more for its bound (call's branch for a batch
# that ran out): one batch wasted, no job stopped. A floor on a batch's sum would close the edge and
# raise what the many jobs without any lending ask for, which is what the floor is there to prevent.
# And STAGING_MOST at most: fifteen minutes, which is more than the eight to nine an install of two
# gigabytes took to copy and to remove in the run this is for. One run that took longer (the first lend
# on a cold node took twenty) is no time to plan every later batch by: at 1,200 s for one of six checks,
# a batch of minutes asked for three hours, more than some partitions let a job run.
# A value above STAGING_SANE is no measurement at all: no batch runs that long, so no run of a check
# spent it, and a record that says so was damaged (two of 1e308 made a batch's time infinite).
STAGING_FLOOR = 10.0
STAGING_MOST = 900.0
STAGING_SANE = 60.0 * MAX_BATCH_MINUTES
LATER_QUEUE_FACTOR = 10    # a batch after the probe waits this many times queue_timeout
# The batches of checks that are sent by need (SlurmExecutor.call): the functions that return one result for
# each check they were given, in order. A knockout matrix and the trial before a job are one batch each.
BY_NEED = ("_run_checks", "run_each")
# Seconds a batch is in the queue before the job says that it waits (told), and nothing is said of one
# that started sooner. Under a queue_timeout that is less, a batch says so when it has waited that long.
QUEUE_GRACE = 20
# How long a batch that needs GPUs waits in the queue once the job's batches of that kind have waited
# their time out together (SlurmExecutor._gpu_wait): about one round of a scheduler's main loop, so that a
# batch whose GPUs are free is started and one whose GPUs are not is given up. Less where the owner's
# queue_timeout is less.
GPU_ASK = 60
# How long the scheduler may leave the questions about a batch unanswered (squeue fails, or runs into
# COMMAND_TIMEOUT) before the job stops for its owner. By time: counted as five polls in a row, it was
# ten seconds of a controller that restarts, where each question failed at once.
UNANSWERED_SECONDS = 300.0
# A submission that got no answer (sbatch ran into COMMAND_TIMEOUT, its answer was lost on the way, it
# named no job id) may have been taken all the same. Nothing is decided then: the scheduler is asked
# for a job of the batch's unique name for so long (the value and the reason of
# execution_backends.SlurmBackend.RECONCILE_GRACE: it may still be processing the request). A job it
# shows is the batch, which goes on as after an answer. Where it shows none, the name is cancelled and
# the request goes out again as another batch, SUBMISSIONS times in all, after RESUBMIT_SECONDS and
# then three times that (SlurmExecutor._submit_once, _reconciled).
RECONCILE_SECONDS = 120.0
SUBMISSIONS = 3
RESUBMIT_SECONDS = 10.0
# A scheduler command whose client failed before it asked the scheduler anything (_unsent: it could not
# read the cluster's configuration) decided nothing either, and there is nothing to look for: nothing was
# sent. The same command is asked again, CLIENT_TRIES times in all, after CLIENT_SECONDS and then three
# times that each time (20, 60 and 180 s: a controller that restarts or a configuration that is being
# replaced is back within minutes). Before, one such moment ended the job that met it: in its freeze for
# good, and a job under ``auto`` that met it as it started ran every check on this machine.
CLIENT_TRIES = 4
CLIENT_SECONDS = 20.0
# How long a batch's answer is looked for after the scheduler says the batch ended. The node writes it
# into the job's folder on a network filesystem, where this machine is another client, and a client
# does not see a file another machine created while its own view of the folder is older than the
# file: NFS reads a folder's attributes anew after 30 to 60 seconds (acdirmin, acdirmax), and until
# then repeats an earlier "no such file". Ten seconds, as it was, gave up on batches that had
# succeeded, and with them on the node: an auto job then ran every check on this machine.
RESULT_SECONDS = 75.0
RESULT_POLLS = math.ceil(RESULT_SECONDS / POLL_SECONDS)  # looks for it, POLL_SECONDS apart
KEEP_ALIVE = 300           # seconds an allocation waits for the job's next batch before it ends (keep_alive; 0: never)
OTHER_NODE_TRIES = 3       # submissions a batch spends on reaching a node of the kind the job's checks run on
KIND_MOVES = 2             # times a job without a baseline settles on another kind of node than it expected (first_baseline)
HOLD_MARGIN = 30           # seconds of its keep_alive an allocation that waits for such a batch is not counted on for
# An allocation that was started for a performance measurement and holds GPUs does not wait for the
# job's next batch: it is ended when the measurement has answered, whatever keep_alive says. The next
# measurement is a designer round or a whole candidate away, and the GPUs would idle until then
# (fifteen minutes after every measurement on a GPU, in the first job that used gpu_partition). One
# case has a next batch at once: the measurement's time did not reach every file, and those are sent
# again as another measurement (performance._batch). Only then does the allocation stay, and for so
# many seconds at most. It holds for a measurement of files that run on a GPU and for one of
# processor files that asks for a GPU because the job is on nodes with GPUs (_gpus) alike, in a job
# that measures what the project declares (_measuring); the allocations of a job that measures its
# leaves live as they did. An allocation of the job's checks that took a measurement as its next
# batch is not ended by it.
GPU_STAY = 60
# How long a job that leaves its node by itself (fall_back) waits for the scheduler to end what the
# job cancelled. A scheduler ends a batch that was running over some seconds (Slurm: KillWait, 30 by
# default, then the node's own clean-up), and until then its checks may still run in the job's trees.
GONE_SECONDS = 90.0
# What of a node belongs to the observed environment: its architecture, system, Python, CPU model
# and the models of the GPUs a batch was given.
NODE_IDENTITY = ("machine", "system", "python", "cpu", "gpu")
_CONSTRAINT = re.compile(r"[A-Za-z0-9_.:&|*()\[\],-]{1,256}\Z")  # node features, as sbatch --constraint takes them
_NODES = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\[\],-]{0,1023}\Z")  # node names and ranges, as sbatch --exclude takes them
_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
             "DEADLINE", "REVOKED"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


# What kept a batch from its answer, where this module knows (CheckExecutorUnavailable.cause): the
# job's owner is told each in a sentence of its own when the job waits for it (execution's pause).
UNANSWERED = "submission_unanswered"    # no submission of it got an answer, and the scheduler showed no job of its name
REFUSED = "submission_refused"          # the scheduler answered that it does not take the request
QUEUE_LIMIT = "queue_limit"             # it did not start within the time it may wait in the queue
ALLOCATION_ENDED = "allocation_ended"   # the scheduler job that ran it ended under it
SCHEDULER_SILENT = "scheduler_silent"   # the scheduler stopped answering while it was submitted, waited or ran
NO_RESULT = "no_result"                 # it ended on its node without a result
OUT_OF_MEMORY = "out_of_memory"         # the scheduler ended it because its processes held more memory than it had asked for
RAN_OUT = "ran_out"                     # it ran out of the time it had asked the scheduler for
SEVERAL_JOBS = "several_jobs"           # its submission got no answer and the scheduler then showed several jobs of its name
NOT_SENT = "measurement_not_sent"       # a measurement that needs longer than the partition for the batches that need GPUs lets a job run
CAUSES = (UNANSWERED, REFUSED, QUEUE_LIMIT, ALLOCATION_ENDED, SCHEDULER_SILENT, NO_RESULT, OUT_OF_MEMORY, RAN_OUT, SEVERAL_JOBS,
          NOT_SENT)
# The causes that say of a batch that needs GPUs that it did not get them: the scheduler did not start it
# within the time it may wait in the queue, or refused the request because no node can give it what it
# asks for (a refusal in the words of _NO_SUCH_GPUS, and no other). Nothing of such a batch ran, and
# nothing is wrong with the scheduler or with the job's other batches: the job goes on without what the
# batch would have run (SlurmExecutor.not_had). Any other cause is the scheduler's or the node's trouble,
# which a batch without GPUs would have met too, and stops the job for its owner as it did.
NOT_HAD = (QUEUE_LIMIT, REFUSED)
# What a scheduler says when it refuses a request for want of the resource: no node of the partition can
# give what is asked ("Requested node configuration is not available"), or the partition has no such
# generic resource at all ("Invalid generic resource (gres) specification", the same of a TRES). The
# scheduler's own sentences, and no single word of them: a site that refuses one form of the request
# names the forms it takes ("... or --gres=gpu[:TYPE]:N"), and a policy names what it counts
# (QOSMinGRES), which says nothing of whether a node has the GPUs. Only
# such a refusal of a batch that asks for GPUs says that the batch got no GPUs. Every other refusal (an
# account, a partition or a QOS that is not valid, a submit limit, a time limit, a batch script that
# cannot be opened, a partition closed for maintenance) says something of the job's settings or of the
# site, which a batch without GPUs would be told too: the job stops for its owner with the scheduler's
# words, as it did. And so does one that names another resource the request cannot have
# (_OTHER_RESOURCE: the scheduler's companion line for memory or CPUs), whatever else it says.
_NO_SUCH_GPUS = re.compile(r"node configuration is not available|invalid generic resource|invalid trackable resource",
                           re.I)
_OTHER_RESOURCE = re.compile(r"memory specification|cpu count|cpus? per (?:node|task)|time ?limit", re.I)
# The two of _NO_SUCH_GPUS that call the request itself invalid. Of a batch that writes its request in a
# form its owner named (gpu_request), that is said of the form, and no want of GPUs (SlurmExecutor.not_had).
_INVALID_GPUS = re.compile(r"invalid generic resource|invalid trackable resource", re.I)
# Why a check has no result: it declares GPUs, and the batch it was sent in did not get them (NOT_HAD). A
# check's ``reason`` beside ``not_run``, on the original and on a candidate alike. It was never observed:
# on the original it is no oracle and leaves the baseline unverified; on a candidate it is unverified, a
# gap of the delivery; a knockout pair of it is not assessed, with this reason. A candidate's row says
# so too where the original's run of the check got no GPU: nothing could be compared, so the check is
# not sent again with every comparison (capability_verification).
NO_GPU = "no_gpu_within_wait_limit"


class CheckExecutorUnavailable(RuntimeError):
    """The compute node a job's checks run on cannot be used now. No check ran: nothing was
    observed, so nothing is evidence. The job stops for its owner, who waits or moves it; in its
    freeze, where nothing can stop for anyone, a job under ``auto`` moves itself (fall_back).

    ``cause``: which of CAUSES it was, None for anything else (no scheduler, a partition that is
    not up, a batch that could not be written, a submission that failed with words this module
    does not know).

    ``asked``: what the batch asked the scheduler for GPUs, where it asked for any
    (SlurmExecutor.asked: how many, and the check that declares the most); None for a batch that
    asked for none and for an error no batch raised. ``probe``: the batch was the job's probe
    (resolved), which holds no check."""

    public_reason = "The compute node this job's checks run on is unavailable"
    cause = None
    asked = None
    probe = False

    def __init__(self, *arguments, cause=None):
        super().__init__(*arguments)
        if cause is not None:
            self.cause = cause


class _NotStarted(CheckExecutorUnavailable):
    """The scheduler did not take a batch, or did not start it within its time in the queue: nothing
    of it ran on any node. For its owner that is a node that cannot be used, like the rest."""


class _Unanswered(_NotStarted):
    """A batch's submission got no answer, and asking the scheduler for a job of the batch's name
    found none to go on with (SlurmExecutor._reconciled). ``absent``: the scheduler said that it has
    no job of that name; False where it did not answer the question in its time, or showed more
    than one. ``cancelled``: the scheduler took the cancel by that name that followed. Only with
    both is nothing of this batch alive: its request then goes out again, as another batch
    (_submit_once). Without ``absent`` a job of that name may be running, which a cancel ends over
    some seconds and not at once, and nothing is sent beside it."""

    cancelled, batch = False, None  # batch: the name the batch had, for what is told of it
    short = False  # the submission was also told that the time it asked for is not allowed (_batch)

    def __init__(self, message, cause=UNANSWERED, absent=False):
        super().__init__(message)
        self.cause, self.absent = cause, absent


class _RanOut(CheckExecutorUnavailable):
    """The scheduler ended a batch because the time it had asked for was over, or the batch ran
    past that time on its node. Of a batch that asked by measurement that is an estimate that
    fell short: it is sent again for the most it may take (SlurmExecutor.call).

    ``had``: the minutes the batch was given to run in (SlurmExecutor._given), which a batch that
    is sent again says. None where this machine does not know them: an allocation that waited
    took the batch and its time ended under it, so the batch had what was left of that time."""

    def __init__(self, message, had=None):
        super().__init__(message, cause=RAN_OUT)
        self.had = had


class NodeKindMoved(Exception):
    """A batch of the job's first baseline capture reached no node of the kind the job expected,
    and the job settled on the kind it landed on instead (SlurmExecutor._move). Nothing of the
    batch ran, and the job's state names the new kind already: what observed the old one observes
    again. Raised only under first_baseline, which starts the capture again. ``record``: the move
    as the job's state keeps it (``node_moves``)."""

    def __init__(self, record):
        super().__init__("The job's checks moved to another kind of compute node before its first baseline")
        self.record = record


class NoGpuHere(CheckExecutorUnavailable):
    """The owner asked for GPUs for every batch (check_executor gpus) and the job's checks would
    run on this machine, which has none. No scheduler has to recover for this job to go on: it
    needs a place with GPUs, or checks that say themselves which of them need one."""

    public_reason = "This job's checks ask for GPUs for every batch and this machine has none"


def gpu_option(settings, gpus):
    """The option by which a batch asks the scheduler for ``gpus`` GPUs on its one node, in the form
    the owner's ``gpu_request`` names (GPU_REQUESTS; --gpus=N where ``settings`` names none)."""
    return GPU_REQUESTS[settings.get("gpu_request") or "gpus"] % gpus


def normalize(value=None):
    """The owner's setting, validated; None is ``{"kind": "auto"}``."""
    value = {"kind": "auto"} if value is None else dict(value)
    kind = value.get("kind", "auto")
    if kind not in KINDS or set(value) - OPTIONS:
        raise ValueError("check_executor has kind auto, local or slurm and options " + ", ".join(sorted(OPTIONS - {"kind"})))
    value["kind"] = kind
    for field, low, high in (("workers", 1, MAX_WORKERS), ("cpus", 1, 4096), ("memory_mb", 1, 16 * 1024 * 1024),
                             ("gpus", 0, 64), ("gpu_minimum", 1, 64), ("time_minutes", 1, 7 * 24 * 60),
                             ("keep_alive", 0, 3600)):
        if field in value and (type(value[field]) is not int or not low <= value[field] <= high):
            raise ValueError("check_executor " + field + " must be an integer from " + str(low) + " to " + str(high))
    if "queue_timeout" in value and (type(value["queue_timeout"]) not in (int, float) or isinstance(value["queue_timeout"], bool)
                                     or not math.isfinite(value["queue_timeout"]) or not 1 <= value["queue_timeout"] <= 86400):
        raise ValueError("check_executor queue_timeout must be a number of seconds from 1 to 86400")
    for field in ("partition", "account", "qos", "gpu_partition", "gpu_qos"):
        if field in value and (not isinstance(value[field], str) or not _NAME.match(value[field])):
            raise ValueError("Invalid check_executor " + field)
    if "gpu_request" in value and (not isinstance(value["gpu_request"], str) or value["gpu_request"] not in GPU_REQUESTS):
        raise ValueError("check_executor gpu_request is the form of a batch's request for GPUs: one of "
                         + ", ".join(GPU_REQUESTS) + " (" + ", ".join(form % 2 for form in GPU_REQUESTS.values())
                         + " for two)")
    # A QOS for the partition of the batches that ask for GPUs, which only gpu_partition names: alone it
    # would be a setting that does nothing.
    if "gpu_qos" in value and "gpu_partition" not in value:
        raise ValueError("check_executor gpu_qos is the QOS of the batches that go to gpu_partition: name that "
                         "partition too")
    if "python" in value and (not isinstance(value["python"], str) or not Path(value["python"]).is_absolute()):
        raise ValueError("check_executor python must be an absolute executable path")
    if "client_environment" in value:
        names = value["client_environment"]
        from .execution import SYSTEM_ENV  # what a worker has itself: its own value wins, and nothing would be carried
        if (not isinstance(names, list) or len(names) > MAX_CLIENT_NAMES or len(set(map(str, names))) != len(names)
                or not all(_client_name(name) and name not in SYSTEM_ENV for name in names)):
            raise ValueError("check_executor client_environment is a list of at most " + str(MAX_CLIENT_NAMES)
                             + " distinct names of environment variables that the scheduler's commands are given "
                             "beside " + " and ".join(CLIENT_ENVIRONMENT) + " (LD_LIBRARY_PATH, for one): names "
                             "only, never a value, and no variable of the scheduler's own (SLURM_*, SBATCH_*, ...) "
                             "or of nanolize's, none that a worker has itself (PATH, HOME, ...), and none that "
                             "reads as a credential's (a key, a token, a secret, a password): what is carried is "
                             "kept with the job")
    if "constraint" in value and (not isinstance(value["constraint"], str) or not _CONSTRAINT.match(value["constraint"])):
        raise ValueError("Invalid check_executor constraint")
    if "exclude" in value and (not isinstance(value["exclude"], str) or not _NODES.match(value["exclude"])):
        raise ValueError("Invalid check_executor exclude: name nodes as the scheduler lists them (node01,node[03-08])")
    # One node: the scheduler puts a job on every node of a node list, and a batch is one node (--nodes=1).
    if "nodelist" in value and (not isinstance(value["nodelist"], str) or not _NAME.match(value["nodelist"])):
        raise ValueError("Invalid check_executor nodelist: check_executor nodelist names one node, on which every "
                         "batch runs (the scheduler puts a job on every node of a list, and a batch is one node); "
                         "to keep batches to several nodes, leave the others out with exclude")
    return value


def cpu_model(cpuinfo="/proc/cpuinfo"):
    """The CPU model of this machine as its system names it; None when it does not say."""
    found = {}
    try:
        with open(cpuinfo, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                name, _, value = line.partition(":")
                found.setdefault(name.strip(), value.strip())
                if not line.strip() and found:
                    break  # the first processor's block says it
    except OSError:
        pass
    if found.get("model name"):
        return found["model name"]
    parts = [found[name] for name in ("CPU implementer", "CPU part") if found.get(name)]  # ARM names no model
    return " ".join(parts) if parts else (found.get("cpu") or found.get("Hardware") or None)


def gpu_models(command=None):
    """The distinct models of the GPUs this process was given, sorted; [] without one. None when
    there are devices that cannot be asked what they are. Models, not devices: a batch that was
    given one GPU of a kind and one that was given two ran on the same kind of node."""
    if not gpu_here():
        return []
    try:
        if command is None:
            program = shutil.which("nvidia-smi")
            if program is None:
                return None
            done = subprocess.run([program, "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                  text=True, timeout=COMMAND_TIMEOUT, check=False)
            if done.returncode:
                return None
            text = done.stdout
        else:
            text = command()
    except (OSError, subprocess.SubprocessError):
        return None
    return sorted({line.strip() for line in text.splitlines() if line.strip()})


def cpu_quota(cgroup="/sys/fs/cgroup/cpu.max"):
    """CPUs this process may really use: its affinity, the cgroup's quota and a scheduler's
    allocation. os.cpu_count() reports the machine, which a container's quota can be a fraction of."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    try:
        quota, period = Path(cgroup).read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            count = min(count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    allocated = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if allocated.isdigit() and int(allocated) > 0:
        count = min(count, int(allocated))
    return max(1, count)


def filesystem(path, mounts="/proc/mounts"):
    """The type of the filesystem ``path`` is on (its longest mount point), or None when unknown."""
    try:
        target = os.path.realpath(path)
        best, kind = "", None
        for line in Path(mounts).read_text().splitlines():
            fields = line.split()
            if len(fields) < 3:
                continue
            point = fields[1].replace("\\040", " ")
            if (target == point or target.startswith(point.rstrip("/") + "/")) and len(point) >= len(best):
                best, kind = point, fields[2]
        return kind
    except OSError:
        return None


def _client_name(name):
    """Whether ``name`` may be a variable the scheduler's commands are given: one of
    CLIENT_ENVIRONMENT, or a name the owner's ``client_environment`` may hold (see MAX_CLIENT_NAMES)."""
    return isinstance(name, str) and (name in CLIENT_ENVIRONMENT
                                      or bool(_VARIABLE.match(name)) and not _CLIENT_OWN.match(name)
                                      and not _CLIENT_SECRET.search(name))


def client_names(settings=None):
    """The names of the variables the scheduler's commands are given beside their process's own
    environment: CLIENT_ENVIRONMENT, then what the owner's check executor setting ``settings`` adds
    (``client_environment``; a job's ``check_executor`` as it is kept, or None). Names alone: the
    values are those of the process that starts the job's worker (carried)."""
    added = (settings or {}).get("client_environment") or ()
    return (*CLIENT_ENVIRONMENT, *(name for name in added if _client_name(name) and name not in CLIENT_ENVIRONMENT))


def _carried(environment):
    """What ``environment`` carries for the scheduler's commands (CARRIED), by name: {} where it
    carries nothing, or something that no launcher of a worker wrote."""
    try:
        found = json.loads(environment.get(CARRIED) or "{}")
    except ValueError:
        return {}
    if not isinstance(found, dict):
        return {}
    return {name: value for name, value in found.items() if _client_name(name) and isinstance(value, str) and value}


def carried(environment, names=CLIENT_ENVIRONMENT):
    """What a job's worker is given of ``environment`` (its launcher's: the owner's shell, a review
    service, a worker) for the scheduler's commands: CARRIED, or nothing when it has none of
    ``names`` (client_names of the job's setting). What a launcher that is itself a worker carries
    is passed on, and what its own environment has of a name wins, name by name, as for the
    commands it starts itself (client_environment)."""
    found = {**_carried(environment), **{name: environment[name] for name in names if environment.get(name)}}
    return {CARRIED: json.dumps(found, sort_keys=True)} if found else {}


def client_environment(environment=None):
    """The environment of a scheduler command started from ``environment`` (this process's): the
    same, with what a worker carries for its owner's client: what the client reads to find the
    controller (CLIENT_ENVIRONMENT) and what the owner's ``client_environment`` named beside it.
    What the process has itself wins: inside an allocation that is the scheduler's own word for
    this node."""
    result = dict(os.environ if environment is None else environment)
    found = _carried(result)
    result.pop(CARRIED, None)
    for name, value in found.items():
        if name not in result:
            result[name] = value
    return result


def _command(argv, environment=None):
    try:
        # What a client prints is read as text whatever its bytes are: a message in another locale's encoding
        # is a message, not an error of this process (it raised UnicodeDecodeError, which no caller expects).
        result = subprocess.run(argv, text=True, errors="replace", capture_output=True, timeout=COMMAND_TIMEOUT,
                                check=False, env=client_environment(environment))
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Scheduler command timed out: " + argv[0]) from error
    except OSError as error:
        raise RuntimeError("Scheduler command could not start: " + argv[0]) from error
    if result.returncode:
        error = RuntimeError("Scheduler command failed: " + argv[0] + ": " + result.stderr.strip()[:500])
        # The message holds the first 500 characters of what the client printed. What reads the answer for
        # what it means (_unanswered, _refused) reads all of it: a site's banner may come before the error.
        error.stated = result.stderr.strip()
        raise error
    return result.stdout


# What a scheduler says when it refuses a job for the time it asks for (its partition's limit, or
# an account's or a QOS's): an answer, so it took nothing of that request. Nothing else a failed
# submission says is read as one: a command that timed out, or whose answer was lost, may have
# been taken all the same.
_TIME_REFUSED = re.compile(r"time ?limit|QOS|polic", re.I)


# What a failed submission says that leaves open whether the scheduler took it: a scheduler's words
# for a message that did not get through (a socket that timed out, a controller that cannot be
# reached, found or resolved, that does not respond or is being switched over, a request it could
# not take for the moment). This module's own word for a command that ran into its limit
# (_command) is decided before these are read (_unanswered). "Temporarily" is no such word alone:
# the client's phrases are "Slurm temporarily unable to accept job" and "Job creation temporarily
# disabled", the system's "Resource temporarily unavailable". A site's filter that refuses one form
# of a request for GPUs says that the form "is temporarily disabled on this cluster", which is an
# answer: a job that took it for none looked for the batch for minutes and sent it three times.
_NO_ANSWER = re.compile(r"timed out|time-?out|unable to contact|not responding|connect(?:ion)? (?:failure|refused|reset)|"
                        r"communication|send/recv|(?:receive|send) failure|unexpected message|header lengths|"
                        r"authentication|zero bytes|transport endpoint|temporarily un(?:able|available)|"
                        r"job creation temporarily disabled|no route to host|"
                        r"network is unreachable|broken pipe|standby mode|unable to resolve|can't find an address|"
                        r"could not establish a configuration source|"
                        # The rest of the scheduler's and the system's texts for a message that did not get through,
                        # or that the controller could not take for the moment: none of them is a refusal.
                        r"timer expired|incompatible versions|i/o stream version|"
                        r"insane message length|missing socket|"
                        r"cannot unpack credential|interrupted system call|input/output error|remote i/o error|"
                        r"protocol error|network is down|network dropped connection|connection abort|host is down|"
                        r"operation (?:now|already) in progress", re.I)
# What a scheduler says when it refuses a request: its answer, after which it holds nothing of it.
# Only these are told to a job's owner as a refusal (REFUSED). A failure in words that are on
# neither list is treated as one (raised at once, never sent again, as every failure was) and
# told as what the command said, with no cause: this module does not know what it was. They are
# read in the client's own error lines (_errors): a site's notice before them may hold any word
# ("this account is approaching the stale data limit").
_REFUSAL = re.compile(r"invalid|not available|not permitted|not allowed|denied|violates|limit|polic|specification|"
                      r"can ?not be satisfied|unrecognized option|unknown option|unable to open file|no such|"
                      r"does not exist|not found|expired|disabled|exceed|"
                      # "Requested GRES option unsupported by configured SelectType plugin": a scheduler whose
                      # configuration does not take the job-scoped --gpus, which gpu_request answers.
                      r"unsupported", re.I)
_ERROR_LINE = re.compile(r"\s*sbatch: (?:error|fatal):", re.I)
# What a scheduler's client says when it could not read the cluster's configuration: it ends there, before
# it asks the scheduler anything. "Unable to process configuration file" is the fatal line that ends every
# failed reading of it, whatever the lines before name ("ClusterName needs to be specified" where the
# configuration it got was empty or cut short, as a client that fetches it from the controller gets for a
# moment while the controller restarts). The request was not sent, so the scheduler holds nothing of it
# and refused nothing. Read in the error lines of the client that ran, of any of the scheduler's commands.
_CLIENT_FAILED = re.compile(r"unable to process configuration file|clustername needs to be specified", re.I)
_CLIENT_LINE = re.compile(r"\s*(?:" + "|".join(SLURM_COMMANDS) + r"): (?:error|fatal):", re.I)
# Three more of the scheduler's texts for a request it could not take for the moment. Their words are
# plain English ("try again", "nodes are busy", "retry momentarily" or, of a newer scheduler, "retry
# later": the one its client does not ask again for by itself), which a site's own notice may
# hold beside a refusal ("remove files and try again"): they count as the scheduler's phrase, whole,
# and in the client's error lines only (_errors).
_NO_ANSWER_PHRASE = re.compile(r"unable to create job record, try again|requested nodes are busy|"
                               r"rate limit exceeded, please retry (?:momentarily|later)", re.I)
# What a client says when it only says that something failed. Where it marks no other line, the
# reason stands in a line it did not mark (_said).
_GENERIC = re.compile(r"unspecified error|terminated with error", re.I)


def _stated(error):
    """What the scheduler's client said when a command failed (``error``: _command's), all of it."""
    whole, text = getattr(error, "stated", None), str(error)
    if isinstance(whole, str):
        return whole.strip()
    return (text.partition("sbatch:")[2] if text.startswith("Scheduler command failed: sbatch:") else text).strip()


def _unanswered(error, names=()):
    """Whether what a failed submission said (``error``: _command's) leaves open whether the
    scheduler took the request. Not when the command never started (nothing was sent), and not
    when the scheduler stated why it takes nothing (an invalid account, partition or QOS, a limit:
    a refusal, which is raised at once and never asked again). This module's own word for a
    command that ran into its limit leaves it open whatever else is known, and so does a command
    that failed without a word: it stated nothing.

    ``names``: the owner's own names the request carries (a partition, an account, a QOS). A
    refusal repeats them, and a word of _NO_ANSWER that stands inside such a name where the
    message quotes it is the owner's word, not the scheduler's: a partition called
    "timeout-queue" is no time-out. Nothing is taken out of the message for that. A name counts
    only where it stands as a whole word, and only a match that lies inside it is set aside: an
    account called "tim" or a QOS called "out" changes nothing about "timed out"."""
    text = str(error)
    if text.startswith("Scheduler command could not start"):
        return False
    if text.startswith("Scheduler command timed out"):
        return True
    stated = _stated(error)
    if not stated:
        return True

    def said(pattern, text):
        """Whether ``text`` holds a match of ``pattern`` that is not inside one of the owner's names it quotes."""
        quoted = [found.span() for name in {name for name in names if isinstance(name, str) and name}
                  for found in re.finditer(r"(?<![A-Za-z0-9_.-])" + re.escape(name) + r"(?![A-Za-z0-9_-])", text)]
        return any(not any(start <= found.start() and found.end() <= end for start, end in quoted)
                   for found in pattern.finditer(text))
    return said(_NO_ANSWER, stated) or said(_NO_ANSWER_PHRASE, _errors(error))


def _unsent(error, names=()):
    """Whether a scheduler command failed (``error``: _command's) before its client asked the
    scheduler anything: the client could not read the cluster's configuration (_CLIENT_FAILED, in
    the lines it marks as its error; in all it said where it marks none). Nothing was sent then:
    the scheduler took nothing and refused nothing, and the same command can be asked again
    (asked_again). Not a command that leaves open whether the scheduler took a request
    (_unanswered, with the owner's ``names`` as there): a time-out, a client that failed without a
    word, a message that did not get through are looked for by the batch's name, as they were. And
    not a command that never started, which says none of these words: that is told at once, as
    it was.

    The owner's names cannot match: a partition, an account or a QOS holds no blank, and both
    phrases do."""
    if _unanswered(error, names):
        return False
    stated = _stated(error)
    lines = [line.strip() for line in stated.splitlines() if _CLIENT_LINE.match(line)]
    return bool(_CLIENT_FAILED.search("\n".join(lines) if lines else stated))


def asked_again(command, argv, sleep, tell=None, names=(), **facts):
    """What ``command(argv)`` returns (a scheduler command), asked again while its client fails
    before it asks the scheduler anything (_unsent): CLIENT_TRIES times in all, after
    CLIENT_SECONDS and then three times that each time. ``tell`` (what a job is told of its
    batches: told) hears "client_failed" before each wait, with ``facts`` (which batch, or which
    ``question``), what the client ``said``, after how many seconds it is asked again
    (``after``) and which ``attempt`` of ``attempts`` that is. Any other failure is raised as it
    is, at once; so is the last one of these, which then says how often it was asked
    (``error.client_tries``) for whoever tells it."""
    for tried in range(1, CLIENT_TRIES + 1):
        try:
            return command(argv)
        except RuntimeError as error:
            if not _unsent(error, names):
                raise
            if tried == CLIENT_TRIES:
                error.client_tries = tried
                raise
            wait = CLIENT_SECONDS * 3 ** (tried - 1)
            if tell is not None:
                tell("client_failed", **facts, said=_client_said(error), after=wait, attempt=tried + 1, attempts=CLIENT_TRIES)
            sleep(wait)


def _client_said(error):
    """What a client that failed before it asked the scheduler said, for a sentence that quotes it:
    its error lines behind this module's words for the failure, or the message as it is."""
    text, marked = str(error), [line.strip() for line in _stated(error).splitlines() if _CLIENT_LINE.match(line)]
    head = text.partition(": ")[0] + ": " + text.partition(": ")[2].partition(": ")[0] + ": "
    return (head + " ".join(marked))[:500] if marked and text.startswith("Scheduler command failed: ") else text[:500]


def _errors(error):
    """The lines of what the scheduler's client said that it marks as its error ("sbatch: error:",
    "sbatch: fatal:"), in one string; all of what it said where it marks none. What a site puts
    before them (a notice, a warning of its submit plugin) is not the answer to this request."""
    stated = _stated(error)
    lines = [line.strip() for line in stated.splitlines() if _ERROR_LINE.match(line)]
    return "\n".join(lines) if lines else stated


def _refused(error):
    """Whether what a failed submission said (``error``: _command's) is a refusal the scheduler
    states (_REFUSAL, read in the client's error lines), asked of a failure that does not leave
    the submission open (_unanswered)."""
    return not str(error).startswith("Scheduler command could not start") and bool(_REFUSAL.search(_errors(error)))


def _said(error):
    """What a failed command said, for a sentence that quotes it: the client's error lines where it
    marks some that say what failed, behind this module's own words for the failure, as long as
    the message is (_command); the message itself otherwise. A site's notice or warning comes
    first in what the client prints and would fill what a public record keeps of the sentence,
    where the error is what its reader needs."""
    text, marked = str(error), [line.strip() for line in _stated(error).splitlines() if _ERROR_LINE.match(line)]
    head = "Scheduler command failed: sbatch: "
    # Where every line the client marks only says that something failed, the reason is in a line it did
    # not mark (a filter on the client's side that logs why it rejects): all of it is quoted, as it was.
    if not marked or not text.startswith(head) or all(_GENERIC.search(line) for line in marked):
        return text
    return head + " ".join(marked)[:500]


def _unreached(answer):
    """Whether a measurement's ``answer`` (a node's: {"value": the measurement's result, ...}) says
    that the batch's time did not reach every file: those files are sent again at once, as another
    measurement (performance._batch), and the allocation that answered may take it. Anything else,
    also an answer that is no measurement's, says that nothing follows at once."""
    value = answer.get("value") if isinstance(answer, dict) else None
    files = value.get("files") if isinstance(value, dict) else None
    return isinstance(files, dict) and any(
        isinstance(found, dict) and found.get("reason") == "budget_exhausted" for found in files.values())


def _brief(said, most=120):
    """What a command said, short enough to stand inside a sentence of this module's that goes on
    after it: its first ``most`` characters. Cut here, where it is the scheduler's words that go,
    and not where a public record cuts the whole message at its end (execution.public_reason)."""
    said = " ".join(str(said).split())
    return said if len(said) <= most else said[:most].rstrip() + " ..."


_REAL_COMMAND = _command  # the scheduler's own commands (a test puts its scheduler in _command's place)


def detect(settings, paths, *, which=None, command=None, mounts="/proc/mounts", named=True):
    """Resolve ``auto`` (or confirm ``slurm``) for a job whose state and trees are ``paths``:
    ``{"kind": "slurm" | "local", "reason": ...}``. Read-only: nothing is submitted. ``named``:
    whether the kind is the owner's own word; False for the ``slurm`` a pair gives its main job
    (pair.executor), which is held to what ``auto`` is held to before any scheduler command."""
    which, command = which or shutil.which, command or _command
    kind = settings["kind"]
    if os.environ.get(ENVIRONMENT) == "local" and kind != "local":
        return {"kind": "local", "reason": ENVIRONMENT + "=local"}
    if kind == "local":
        return {"kind": "local", "reason": "configured"}
    if kind == "auto" or not named:  # see the module docstring; an owner who names slurm is taken at their word
        # Before any scheduler command: a test run asks the scheduler nothing. A main job there (its pair was
        # made by a test: no owner's setting makes one under the temporary directory) runs its checks here.
        temporary = os.path.realpath(tempfile.gettempdir())
        kept = [str(path) for path in paths if (os.path.realpath(path) + os.sep).startswith(temporary + os.sep)]
        if kept:
            return {"kind": "local", "reason": "kept under the temporary directory: " + kept[0]}
    missing = [name for name in SLURM_COMMANDS if which(name) is None]
    if missing:
        return _fallback(kind, "no scheduler: " + ", ".join(missing) + " not found")
    try:
        partitions = [line.split() for line in command(
            ["sinfo", "--noheader", "--format=%P %a %l"] + (["--partition=" + settings["partition"]]
                                                              if settings.get("partition") else [])).splitlines()]
    except RuntimeError as error:
        return _fallback(kind, str(error))
    up = [fields for fields in partitions if len(fields) >= 2 and fields[1] == "up"]
    if not up:
        return _fallback(kind, "no partition is up")
    # How long the partition a batch goes to lets a job run: the one the owner named, else the
    # scheduler's default (marked *). An allocation that stays for the next batch never asks for more.
    chosen = up if settings.get("partition") else [fields for fields in up if fields[0].endswith("*")]
    limits = [_minutes_of(fields[2]) for fields in chosen if len(fields) > 2]
    limit = min((value for value in limits if value), default=None)
    python = settings.get("python", sys.executable)
    local = [str(path) for path in [*paths, Path(__file__).resolve().parent, python]
             if filesystem(path, mounts) not in NETWORK_FILESYSTEMS]
    if local:
        return _fallback(kind, "not on a filesystem a compute node can see: " + local[0])
    return {"kind": "slurm", "reason": "configured" if kind == "slurm" else "a scheduler and a shared filesystem were found",
            **({"time_limit_minutes": limit} if limit else {}), **_gpu_partition_limit(settings, command)}


def _gpu_partition_limit(settings, command):
    """How long the partition of the batches that ask for GPUs (gpu_partition) lets a job run, as the
    job's state keeps it (``gpu_time_limit_minutes``); {} without that setting, and where the
    scheduler names no limit for it or does not answer. An allocation there never asks for more,
    as one of the job's own partition does not. Not a condition of the job: a GPU partition that
    cannot be used keeps the batches that go there from running, like any batch, and no other."""
    if not settings.get("gpu_partition"):
        return {}
    try:
        rows = [line.split() for line in command(["sinfo", "--noheader", "--format=%P %a %l",
                                                  "--partition=" + settings["gpu_partition"]]).splitlines()]
    except RuntimeError:
        return {}
    limits = [_minutes_of(fields[2]) for fields in rows if len(fields) > 2 and fields[1] == "up"]
    limit = min((value for value in limits if value), default=None)
    return {"gpu_time_limit_minutes": limit} if limit else {}


def preflight(settings, paths, environment, **probe):
    """Before a review starts: an owner who asked for a node (kind slurm) learns now what a job
    would learn a second after it was submitted, that the scheduler cannot be used as a job's
    worker will use it. The scheduler is asked what a job's first resolution asks (detect: nothing
    is submitted), by commands that get ``environment``, a worker's (execution._worker_environment),
    not this shell's: a client can work in the one and not in the other. ``paths``: where the
    jobs' state and the checked tree are. Any other kind settles when a job runs."""
    settings = normalize(settings)
    if settings["kind"] != "slurm":
        return
    failed = []  # the scheduler's commands that did not answer

    def command(argv):
        try:  # a test's scheduler stays in the scheduler's place
            return _command(argv) if _command is not _REAL_COMMAND else _REAL_COMMAND(argv, environment)
        except RuntimeError:
            failed.append(argv[0])
            raise
    try:
        detect(settings, paths, command=command, **probe)
    except CheckExecutorUnavailable as error:
        if not failed:
            raise  # no scheduler found, no partition up, state that no node can see: the same in any environment
        raise CheckExecutorUnavailable(str(error) + " (asked as a job's worker will run it: with the environment a "
                                       "worker keeps, not this shell's)") from None


def reach(environment=None, *, command=None, names=CLIENT_ENVIRONMENT):
    """Whether a job started from this process would reach the scheduler, for a host that asks
    before it starts a review (doctor.task_doctor). ``environment``: a job worker's
    (execution._worker_environment); this process's without it. ``names``: the variables the
    job's setting gives the scheduler's commands (client_names). Read-only: one question that
    lists partitions, as a job's first resolution asks it (detect), asked with exactly the
    environment a worker's commands get. Nothing is submitted.

    A host cannot learn this from its own shell: the server that starts the jobs has the
    environment its client gave it, and a client that passes on only some of it (Codex, to a
    plugin's server) leaves out what the scheduler's client finds its controller by. The shell
    then reaches the scheduler and no job does.

    The answer says which of the scheduler's commands were found (``commands``), which of
    ``names`` the scheduler's commands would be given (``configuration``: present or
    not, never a value), which of the names the owner added are not there to give (``missing``:
    the server's environment has no such variable, so the client runs without what its owner
    said it needs), what the question was answered (``query``: ``answered``, and
    ``partitions_up`` or the client's ``error``; None where nothing was asked) and
    ``reachable``: True, False, or None where there is nothing to reach (no client is installed,
    or NANOLIZE_CHECK_EXECUTOR=local keeps every check of this process here), with the ``reason``."""
    found = {name: shutil.which(name) is not None for name in SLURM_COMMANDS}
    given = client_environment(environment)
    result = {"scheduler": "slurm", "commands": found, "query": None, "reachable": None,
              "configuration": {name: bool(given.get(name)) for name in names},
              "missing": [name for name in names if name not in CLIENT_ENVIRONMENT and not given.get(name)]}
    # Said with whatever the question is answered: the owner named these for the client, and no command gets them.
    lacks = ("; the server's environment has no " + ", ".join(result["missing"]) + ", which check_executor "
             "client_environment names for the scheduler's commands" if result["missing"] else "")
    if os.environ.get(ENVIRONMENT) == "local":
        return {**result, "reason": ENVIRONMENT + "=local keeps every check of this process on this machine: the "
                                    "scheduler was not asked"}
    if not any(found.values()):
        return {**result, "reason": "no scheduler client is installed here: a job's checks run on this machine"}
    missing = [name for name in SLURM_COMMANDS if not found[name]]
    if missing:
        return {**result, "reachable": False, "reason": "not found: " + ", ".join(missing)}
    argv = ["sinfo", "--noheader", "--format=%P %a %l"]
    try:
        if command is not None:
            listed = command(argv)
        else:  # a test's scheduler stays in the scheduler's place, as for preflight
            listed = _command(argv) if _command is not _REAL_COMMAND else _REAL_COMMAND(argv, environment)
    except RuntimeError as error:
        named = [name for name in CLIENT_ENVIRONMENT if result["configuration"][name]]
        return {**result, "reachable": False, "query": {"command": "sinfo", "answered": False, "error": str(error)[:500]},
                "reason": "the scheduler's client did not answer; of what it finds its controller by ("
                          + ", ".join(CLIENT_ENVIRONMENT) + ") this process has " + (", ".join(named) or "nothing")
                          + lacks}
    up = sum(1 for line in listed.splitlines() if len(line.split()) >= 2 and line.split()[1] == "up")
    return {**result, "reachable": up > 0, "query": {"command": "sinfo", "answered": True, "partitions_up": up},
            "reason": "the scheduler answered" + ("" if up else ", and no partition is up") + lacks}


def _minutes_of(text):
    """A scheduler's time limit ("30:00", "4:00:00", "1-00:00:00") in whole minutes; None for
    "infinite" and anything else that is no bound."""
    found = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text.strip())
    if not found:
        return None
    days, hours, minutes, _ = (int(value or 0) for value in found.groups())
    return (days * 24 + hours) * 60 + minutes or None


def gpu_here():
    """Whether this machine has a GPU device a check could use."""
    return any(Path("/dev").glob("nvidia[0-9]*"))


# What CUDA_VISIBLE_DEVICES holds where it hides every device from a process: nothing, or no index of one.
_NO_DEVICE = ("", "-1", "NoDevFiles")


def gpu_visible(environment=None, models=None):
    """Whether a check that runs on this machine finds a GPU it can use, asked of the devices and
    not read from a file's name: a device node is there (gpu_here), the environment a check
    inherits does not hide every device from it (``environment``: this context's,
    runtime_guard.inherited; an owner's CUDA_VISIBLE_DEVICES set to nothing reaches every check,
    since nanolize neither sets nor clears it), and the devices answer when asked what they are
    (gpu_models; ``models``: what asks them, for a test). A node that a driver left behind is no
    GPU: the tool that asks lists none, fails ("couldn't communicate with the NVIDIA driver") or
    does not answer in its time. Only devices that there is no tool to ask (no nvidia-smi on
    PATH) count as there: nothing shows that a check could not use them.

    What a test designer and its reviewer are told (execution._designed_gpu) where the job's
    checks run on this machine. A check's sandbox binds every device node (check_sandbox.DEVICES)
    and takes none away, so what this process finds is what a check finds."""
    if not gpu_here():
        return False
    if environment is None:
        from . import runtime_guard
        environment = runtime_guard.inherited()
    hidden = environment.get("CUDA_VISIBLE_DEVICES")
    if isinstance(hidden, str) and hidden.strip() in _NO_DEVICE:
        return False
    found = gpu_models(models)
    if found is None:  # nobody answered: no tool to ask, or one that failed or hung
        return models is None and shutil.which("nvidia-smi") is None
    return bool(found)


# Why a check has no result: it cannot be executed where this job's checks run, and the job's owner
# excluded it for that reason (a check's ``reason`` beside ``not_run``; a not_criteria reason).
EXCLUDED = "excluded_cannot_run_here"
# The reasons beside ``not_run`` under which a check of the owner's (a delivery check, an installation
# step, a preparation recipe) did not run for where the job's checks run, and not for anything the
# candidate does: its owner excluded it because it cannot be executed there (EXCLUDED), or its batch got
# no GPU (NO_GPU). Such a check neither passes nor fails. It does not end a run of the owner's checks,
# ``all_passed`` is of the others, no author is asked to repair it, and a delivery lists it as not run:
# a gap that no tool of the job closes.
NOT_RUN_HERE = (EXCLUDED, NO_GPU)


# The owner's checks of a job by kind (UNRUNNABLE_KINDS) and where each kind runs: "checks" where the
# job's checks run (a compute node, or this machine), "here" always on this machine, where the worker runs.
UNRUNNABLE_KINDS = (("behavior", "checks"), ("delivery", "checks"), ("installation", "here"), ("preparation", "here"))


# In a job's configuration: the names of the manifest's checks that declare GPUs and belong to capabilities
# the job's selection leaves out, as its submission found them (execution's _unselected_gpu_checks). Such a
# check never runs in the job, so nothing about it is asked of anybody (declared_checks).
UNSELECTED = "unselected_gpu_checks"


def declared_checks(config, kind):
    """The checks of ``kind`` (see UNRUNNABLE_KINDS) that the job ``config`` declares: the manifest's
    behavior checks, the owner's delivery checks (``candidate_checks``), installation checks
    (``installation_checks``) or preparation recipes (``prepare_checks``). Not the behavior
    checks its submission named as those of capabilities the selection leaves out (UNSELECTED):
    a job stopped for its owner over a check that declares GPUs and that it would never run."""
    checks = ((config.get("manifest") or {}).get("checks") if kind == "behavior" else
              config.get({"delivery": "candidate_checks", "installation": "installation_checks",
                          "preparation": "prepare_checks"}[kind]))
    left_out = set(config.get(UNSELECTED) or ()) if kind == "behavior" else ()
    return [check for check in checks or [] if isinstance(check, dict) and check.get("name") not in left_out]


def unrunnable_kinds(config):
    """The names of the job's checks that cannot be executed where they run, by kind (UNRUNNABLE_KINDS;
    kinds without one are left out): checks that declare GPUs on a machine without one. The
    manifest's and the owner's delivery checks run where the job's checks run, so only where that
    is this machine; the owner's installation checks and preparation recipes run here wherever the
    other checks run. The owner's exclusion leaves out every one of them (excluded). Settles where
    the checks run (resolved) when the job has not yet and that matters."""
    found = {kind: [check.get("name") for check in declared_checks(config, kind) if check.get("gpus")]
             for kind, _ in UNRUNNABLE_KINDS}
    if not any(found.values()) or gpu_here():
        return {}
    local = (not any(found[kind] for kind, place in UNRUNNABLE_KINDS if place == "checks")
             or resolved(config)["kind"] == "local")
    return {kind: found[kind] for kind, place in UNRUNNABLE_KINDS if found[kind] and (place == "here" or local)}


def unrunnable(config):
    """The names of the job's checks that cannot be executed where they run (unrunnable_kinds), the
    manifest's first, then the owner's delivery, installation and preparation checks. Empty when
    every check can run."""
    return [name for names in unrunnable_kinds(config).values() for name in names]


def excluded(check):
    """Whether ``check`` is one the owner of the job whose tool runs now excluded because it
    cannot be executed here (its GPUs; ``exclude_unrunnable_checks``). Never on a node."""
    config = _current()
    return bool(_NODE is None and config is not None and config.get("exclude_unrunnable_checks")
                and isinstance(check, dict) and check.get("gpus"))


def unseen_interpreters(config, mounts="/proc/mounts"):
    """The Python interpreters that the checks of the job ``config`` start and that a compute node
    cannot be expected to see, each as {"interpreter": the program a command names, "resolved":
    that program once its links are followed, "checks": the names of the checks that start it}.

    Static, and by the rule that decides for the job's state, its trees and nanolize's own
    interpreter (detect): the file that is started has to lie on a network filesystem. The
    ``bin/python`` of a test environment is a link to the interpreter the environment was made
    from, so an environment on shared storage that was made from an interpreter on this
    machine's own disk passes every look at its own path and starts on no node. Field report: a
    job of such an environment failed nine seconds after it started on its node.

    Read of the commands that run where the job's checks run (UNRUNNABLE_KINDS: the manifest's
    checks and the owner's delivery checks) and of the command of designed tests (the leaf test
    policy's ``test_template``), where the program is an absolute path with an interpreter's
    name. A program found through PATH is whatever a node's PATH finds, and is not read. Nothing
    is run."""
    from .runtime_guard import PYTHON_NAME
    commands = [(check.get("name"), check.get("argv")) for kind, place in UNRUNNABLE_KINDS if place == "checks"
                for check in declared_checks(config, kind)]
    template = (config.get("check_validation") or {}).get("test_template")
    if isinstance(template, dict):
        commands.append(("test_template", template.get("argv")))
    found = {}
    for name, argv in commands:
        program = argv[0] if isinstance(argv, list) and argv and isinstance(argv[0], str) else None
        if program and os.path.isabs(program) and PYTHON_NAME.fullmatch(Path(program).name):
            found.setdefault(program, []).append(name)
    return [{"interpreter": program, "resolved": os.path.realpath(program), "checks": names}
            for program, names in sorted(found.items()) if filesystem(program, mounts) not in NETWORK_FILESYSTEMS]


# The code of what interpreter_notes tells, as a readiness audit's notes have one.
INTERPRETER_UNSEEN = "check_interpreter_not_on_shared_storage"


def interpreter_notes(config, paths, environment=None, **probe):
    """What the owner of a review is told before a job is submitted about interpreters that its
    checks start and that no compute node may see (unseen_interpreters): one note for each,
    shaped like a readiness audit's notes (``code`` INTERPRETER_UNSEEN, ``checks``, ``paths``:
    the program and what it resolves to, ``detail``: the sentence, which names the resolved
    path). [] where there is none, and where the job's checks would not go to a node anyway
    (detect for the review's setting and ``paths``, its jobs' state and its tree; asked only when
    there is something to say, with ``environment``, a job worker's, as the start of a review asks
    the scheduler (preflight), and nothing is submitted).

    Told, never a refusal, and the job's checks go where they went: a path on this machine's
    own disk may be one that every node has on its own disk too (the system's interpreter of
    one image), which nothing read here can know."""
    found = unseen_interpreters(config, probe.get("mounts", "/proc/mounts"))
    if not found:
        return []
    if environment is not None and "command" not in probe:  # a test's scheduler stays in the scheduler's place
        probe["command"] = lambda argv: (_command(argv) if _command is not _REAL_COMMAND
                                         else _REAL_COMMAND(argv, environment))
    try:
        if detect(_owners(config), paths, **probe)["kind"] != "slurm":
            return []
    except CheckExecutorUnavailable:  # the owner's slurm cannot be used: said where the review asks for it (preflight)
        return []
    notes = []
    for item in found:
        names = [str(name) for name in item["checks"]]
        listed = ", ".join(names[:3]) + (" and %d more" % (len(names) - 3) if len(names) > 3 else "")
        same = item["resolved"] == os.path.abspath(item["interpreter"])
        notes.append({"code": INTERPRETER_UNSEEN, "checks": names, "paths": [item["interpreter"], item["resolved"]],
                      "detail": "The interpreter of " + ("1 check" if len(names) == 1 else "%d checks" % len(names))
                                + " of this review (" + listed + "), " + item["interpreter"]
                                + ("," if same else ", resolves through its links to " + item["resolved"] + ", which")
                                + " is on this machine's own disk, not on a filesystem a compute node can be "
                                "expected to see. The job's checks go to a compute node, and a node that has no "
                                "file at " + item["resolved"] + " starts none of them: they fail on the original "
                                "there. Make the test environment from an interpreter on shared storage and name "
                                "that environment in the checks, or keep the checks on this machine (check_executor "
                                "kind local). Where every node has that file on its own disk, nothing needs to "
                                "change: this is told, and nothing is refused for it."})
    return notes


def no_gpu(check, cause=None):
    """The result of ``check``, which declares GPUs and was in a batch that did not get them (NO_GPU):
    it did not run. Shaped like the result of any check that did not run, with the ``cause`` where
    the caller knows which of NOT_HAD it was: the scheduler refused the request for want of the
    GPUs (REFUSED: no node can give them), or the batch did not start in the time it may wait
    (QUEUE_LIMIT: the queue was busy). The first says something of the machine and the second
    nothing, which is what decides whether a capability is left out of an edition for it
    (untested.causes)."""
    return {"name": check["name"], "status": "not_run", "exit_code": None, "reason": NO_GPU,
            **({"cause": cause} if cause in NOT_HAD else {})}


def starved(config, checks):
    """The error of a capture of ``config``'s job that is not kept because the checks that got no GPU
    (``checks``: how many of its rows say NO_GPU) leave it without anything to judge a candidate
    by: no check that passed, or no output check that passed.

    A batch of checks that gets no GPUs leaves them not run and the job goes on, where it can go
    on. A job whose checks all declare GPUs (or whose output checks all do) cannot: the baseline
    gate would refuse such a baseline for good, where the same job waited for its owner before
    checks went by need (the main job of a pair paused, kept the freeze steps that had ended and
    asked again when it was resumed). So the capture raises what its batch raised then: the
    error of the job's last batch that got no GPUs (not_had keeps it), with its cause and what
    the batch asked for, as a node that cannot be used. The job then waits, moves or fails as
    it did, and the message names the check that asked for the most GPUs."""
    with _LOCK:
        last = _STARVED.get(str(Path(config["job_dir"])))
    said = str(last) if last is not None else "a batch of checks that declare GPUs got none"
    error = CheckExecutorUnavailable(
        said + "; without the " + str(checks) + (" check" if checks == 1 else " checks") + " that did not run for want of "
        "GPUs (" + NO_GPU + ") the baseline has no check that passed, or no output check that passed, to judge a "
        "candidate by, so it is not kept", cause=getattr(last, "cause", None) or QUEUE_LIMIT)
    error.asked = getattr(last, "asked", None)
    error.starved = True  # for what the job's owner is told became of the capture (execution._node_cause)
    return error


# The signals by which one process stops another on purpose: what a kill by name sends (TERM, or KILL where
# it is asked for), and what the system sends a process when memory runs out (KILL). Not the signals of a
# program's own crash (a segmentation fault, an abort): a check that dies of those failed by itself.
STOPPING_SIGNALS = tuple(getattr(signal, name) for name in ("SIGTERM", "SIGKILL") if hasattr(signal, name))
RERUN = "rerun_after_signal"  # on the result of a run that is a second one: why, and whether it ended the same way
RERUNS = "check-reruns.json"  # in a job's directory: every run of the job that was started a second time (twice_if_stopped)
MAX_RERUNS = 500  # rows kept there; a job that reran more keeps counting them (``more``)


def ended_by_signal(result):
    """The number of the stopping signal by which the run that gave ``result`` ended, as far as its
    exit status says: one of STOPPING_SIGNALS as the status of the process itself (the negative
    number) or as a shell reports a child that a signal ended (128 plus the number: what a
    sandboxed check's status is). A program that exits with such a status by itself reads the
    same (``timeout -s KILL`` around a test); nothing here can tell the two apart, so the status
    is all that is claimed (the job's event says "ended with status N, as ... does").

    None for every other end, and for an end this program made itself: its time limit, the size of
    its output, a limit of processes, of memory or of time that a step under limits passed
    (verification.OVER_LIMIT: its processes are ended by the verifier's launcher), and the
    interruption of the batch the run was in (a hold, a deadline, a cancel, another check's
    exception), whose runs are ended by the verifier's own kill."""
    code = result.get("exit_code")
    if (type(code) is not int or result.get("status") in ("timed_out", "output_limit_exceeded", "limit_exceeded")
            or result.get("error") == "interrupted"):
        return None
    number = -code if code < 0 else code - 128
    return number if number in STOPPING_SIGNALS else None


# On a check as a measurement runs it: whose tree the run is in, "original" or "candidate" (twice_if_stopped).
TREE = "_tree_side"


def twice_if_stopped(check, run, gate="check"):
    """The result of ``check`` that counts: of ``run(check)``, or, where that run ended as a
    stopping signal ends one (ended_by_signal) in a job of a local pair (the job whose tool runs
    now, pair.here), of one more run. ``run`` runs the check once and returns its result.
    The side of the run, "original" or "candidate", is what the check says: a measurement, which
    runs one benchmark file or one declared command in both trees, puts it on the check (TREE);
    a check that runs on a candidate carries what the comparison put on it
    (verification.as_candidate); any other run is the original's.

    Both jobs of a local pair run on this machine, and where a session has no process space of
    its own it can stop the other job's processes: sessions that were told nothing stopped
    their own stuck commands by name, which stops every process of that name, a benchmark
    file's run first of all. A run that was stopped did not fail. So it is started once more, for
    the time the first run left of its limit, and what that run gives is the result, a second
    such end too. That holds on the original and on a candidate alike (a candidate's run is
    stopped by another job as easily), which is why nothing of it is silent: the result says
    that it is a second run (RERUN: the signal's number, and ``stopped_again`` where it ended
    the same way), the job keeps every such run in its directory (RERUNS: the ``gate``, the
    check by its number, the side, how the second run ended), which its delivery counts, and
    the job is told ("rerun_after_signal", see told). A candidate whose own code ends its run
    with such a status gets its second run in plain sight.

    Every other job, here and on a node, gets ``run(check)`` and nothing else."""
    first = run(check)
    config = _current()
    if config is None or _NODE is not None:
        return first
    from . import pair
    number = ended_by_signal(first) if pair.here(config) else None
    if number is None:
        return first
    with _LOCK:
        tell = _TOLD.get(str(config.get("job_dir")))
    if tell is not None:
        tell("rerun_after_signal", function="_run_checks", checks=1, check=check.get("name"), signal=number,
             status=first.get("exit_code"))
    limit, spent = check.get("timeout"), first.get("duration_seconds")
    again = (check if type(limit) not in (int, float) or type(spent) not in (int, float)
             else {**check, "timeout": max(1.0, limit - spent)})
    second = run(again)
    stopped = ended_by_signal(second) is not None
    second[RERUN] = {"signal": number, **({"stopped_again": True} if stopped else {})}
    _note_rerun(config, {"gate": gate, "check": check.get("name"), "signal": number,
                         "side": check[TREE] if check.get(TREE) in ("original", "candidate") else (
                             "candidate" if "_verifier_cases" in check else "original"),
                         "second": "stopped" if stopped else str(second.get("status"))})
    return second


def stopped_twice(result):
    """Whether ``result`` (a run's result, a baseline's row, a comparison's ``current``) is that of a
    second run that a stopping signal ended again (RERUN with ``stopped_again``: twice_if_stopped).
    Such a run gave no verdict: another process stopped it, twice. Its status and its exit status
    read like a failure, so whoever asks whether a check failed asks this first."""
    mark = result.get(RERUN) if isinstance(result, dict) else None
    return isinstance(mark, dict) and mark.get("stopped_again") is True


def _note_rerun(config, row):
    """Keep ``row`` among the job's second runs (RERUNS, in its directory): the check is kept by its
    number in the job's record, never by its name. A record that cannot be written loses the row,
    never the run."""
    from . import execution
    path = Path(config["job_dir"]) / RERUNS
    row = {**{key: value for key, value in row.items() if key != "check"},
           "item": execution._check_number(row["check"], config) or execution.UNNUMBERED}
    with _LOCK:
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
        rows = kept.get("reruns") if isinstance(kept.get("reruns"), list) else []
        more = kept.get("more") if type(kept.get("more")) is int else 0
        if len(rows) < MAX_RERUNS:
            rows.append(row)
        else:
            more += 1
        with contextlib.suppress(OSError):
            _save(path, {"schema_version": 1, "reruns": rows, **({"more": more} if more else {})})


def reruns(config):
    """The runs of ``config``'s job that were started a second time (RERUNS), as the job kept them:
    ``[{"gate", "item", "side", "signal", "second"}]``; [] for a job that kept none."""
    try:
        kept = json.loads((Path(config["job_dir"]) / RERUNS).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return []
    rows = kept.get("reruns") if isinstance(kept, dict) else None
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def scheduler_installed(which=None):
    """Whether a scheduler is installed on this machine, as far as this process can tell: one of its
    commands (SLURM_COMMANDS) is found on the PATH. Not whether it can be used (detect): a
    machine with none of them has no cluster to send a batch to, which is what makes an owner's
    two jobs a local pair (pair.local_possible). The PATH is the server's own, and nothing else
    is asked: a cluster's machine whose server was started without the scheduler's directory
    reads as one without a scheduler, which is why a local pair's first event says exactly what
    was looked for and where (execution.local_pair_said)."""
    which = which or shutil.which
    return any(which(name) is not None for name in SLURM_COMMANDS)


def _fallback(kind, reason):
    if kind == "slurm":  # the owner asked for a node: a job that cannot have one does not quietly run here
        raise CheckExecutorUnavailable("check_executor slurm cannot be used: " + reason)
    return {"kind": "local", "reason": reason}


# ---- the job whose tool is running now ------------------------------------------------------------
_LOCK = threading.RLock()
_ACTIVE = []     # the configurations of the jobs whose tools run in this process, innermost last
_RESOLVING = {}   # job directory -> the lock of its first resolution: one probe for a job, and no job waits for another's
_WAITING = set()  # the batches this process waits for now, by folder


def _holds(folder, name):
    """Whether ``folder`` holds ``name``, read from the folder itself: how this machine looks for
    every file a node writes (a batch's answer, an allocation's word that it closed).

    Asking for the one name (is_file, exists, open) is not enough on a network filesystem. A
    client that was told once that the name is not there repeats that from its own memory,
    however long ago the node created the file, until it reads the folder's attributes again
    (RESULT_SECONDS), and this machine asks while the batch runs. Opening the folder to list it
    reads them (NFS: close-to-open), so a file that is there is seen at the next look."""
    try:
        with os.scandir(folder) as entries:
            return any(entry.name == name for entry in entries)
    except OSError:
        return False


def _answer(folder):
    """The answer a node wrote into ``folder`` (result.json, written whole); None while there is none."""
    if not _holds(folder, "result.json"):
        return None
    try:
        return json.loads((folder / "result.json").read_text())
    except (OSError, ValueError):
        return None
_UNBOUND = {}     # job directory -> how many first baseline captures of the job run in this process (first_baseline)
_TOLD = {}        # job directory -> who is told what becomes of the job's batches in the scheduler's queue (told)
_NODE = None     # in a node's worker (check_worker): {"workers": the owner's setting or None}


def on_node(workers=None):
    """This process is a node's worker: checks run right here. Kept in the process, not in its
    environment, which is the checks' environment."""
    global _NODE
    _NODE = {"workers": workers}


@contextlib.contextmanager
def active(config):
    """For the duration of one job tool call: checks run where ``config`` (a job's) says."""
    with _LOCK:
        _ACTIVE.append(config)
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE.remove(config)


def _current():
    with _LOCK:
        return _ACTIVE[-1] if _ACTIVE else None


@contextlib.contextmanager
def told(config, tell):
    """For as long as the block runs, ``tell`` is told what becomes of each batch ``config``'s job
    submits to the scheduler from this process and that waits there: ``tell(state, **facts)`` with
    state "queued" (it has been in the queue for QUEUE_GRACE seconds, or for the owner's
    queue_timeout where that is less), "waits" (it has waited longer than the owner's
    queue_timeout; only where the batch may wait longer than that) and "started" (a node runs
    it, or has run it; only of a batch that said "queued"), each once for a submission at most.
    A batch that starts before it said "queued" is not told of at all.
    The facts name the scheduler's job (``job``), the batch (``function``,
    ``checks``: how many it holds), what it asked for (``minutes``, ``cpus``, ``memory_mb``,
    ``gpus``, ``partition``), how long it may wait in the queue (``waits``), the owner's
    ``queue_timeout`` and how long it has waited (``waited``), all in seconds. ``waited`` is what
    this process saw by asking the scheduler every POLL_SECONDS, from the submission on: about
    the scheduler's own figure, not that figure.

    "sent_again" is told of a batch that had asked by an expectation, ran out of its time and is
    sent once more, for the most it may take (call), with ``function``, ``checks``, the minutes
    it was given to run in (``had``: its claim where every check of it was measured, and the
    time of its allocation where it asked by a guess, which does not end it; None where an
    allocation that waited took it and that allocation's time ended, which had run other batches
    before) and the minutes it asks for now (``most``).

    "halved" is told of a batch that the scheduler ended for its memory and that is sent once more
    with half the checks at once (_with_fewer), with ``function``, ``checks``, the megabytes the
    batch that ended had asked for (``memory_mb``; None where this process does not know them)
    and how many checks it ran at once and runs at once now (``at_once``, ``fewer``). It is the
    one word on that number: the job's later batches of that kind go out with no more, and say
    nothing of it.

    Of a submission that got no answer three more things are told, each when it happens, since the
    job sends nothing else for up to minutes. "unanswered": the scheduler is asked for a job of the
    batch's name (``function``, ``checks``, the ``name`` it asks for, what the command ``said``,
    for how many ``seconds``, and which ``submission`` of the request this is, of ``submissions``).
    "found": the scheduler shows that job, which is the batch (``job``, ``name``, ``waited``: how
    long it was asked for); what follows is told as of any batch. The same state with ``job``
    None: the scheduler showed no single job of the name, and the node's answer was in the
    batch's folder, so the batch ran and its result is read. "resubmitted": the scheduler said
    that it has no such job, the name was cancelled, and the request goes out again as another
    batch (``name``: the one that was cancelled, ``after`` how many seconds, as which
    ``submission`` of ``submissions``). A batch that ends there instead says nothing here: the
    error does.

    "client_failed" is told of a scheduler command whose client failed before it asked the
    scheduler anything, and that is asked again (asked_again): of a batch's submission
    (``function``, ``checks``, the batch's ``name``) or of a question the job asks as it settles
    where its checks run (``question``: the command), with what the client ``said``, ``after``
    how many seconds it is asked again and which ``attempt`` of ``attempts`` that is.

    "gpus_not_had" is told of a batch that needs GPUs and did not get them, which the job goes on
    without (SlurmExecutor.not_had): ``function``, how many ``checks`` of the batch declare GPUs
    (``of`` how many it holds), the ``gpus`` it asked for, the ``check`` that declares the most (its
    name, for whoever numbers it) and how many it ``declared``, the ``partition`` it was sent to,
    the ``cause`` (QUEUE_LIMIT or REFUSED), what the executor ``said``, the owner's
    ``queue_timeout``, and of the time such batches may wait in vain together in one launch
    (``allowance``) how much they have ``waited`` and how long the ``next`` one waits at most.

    A job's worker says them as events (execution.batch_events). What ``tell`` raises
    ends the wait for the batch like anything else that does, and the batch is cancelled."""
    key = str(Path(config["job_dir"]))
    with _LOCK:
        before = _TOLD.get(key)
        _TOLD[key] = tell
    try:
        yield
    finally:
        with _LOCK:
            if before is None:
                _TOLD.pop(key, None)
            else:
                _TOLD[key] = before


def _owners(config):
    """The owner's check executor setting of ``config``'s job, validated."""
    return normalize((config or {}).get("check_executor") or {"kind": "local"})


def _settings(config):
    """The check executor setting ``config``'s job runs under: its owner's, as the job's part in a
    pair has it (pair.executor). A pair's main job reads as kind ``slurm`` whatever its owner said,
    with an allocation that waits for the next batch unless the owner named a time (as ``local``
    in a local pair); a draft job as ``local``; a single job as its owner said. Everything here
    that asks for the setting asks this."""
    from . import pair
    return pair.executor(config or {}, _owners(config))


def bound(config=None):
    """Whether the job (``config``'s; the one whose tool runs now without it) is bound to a compute
    node: it is the main job of a pair, whose checks run on a node and nowhere else whatever its
    owner's setting says (see the module docstring). For such a job a node that cannot be used is
    never a reason to go on without it: no move to this machine in its freeze (fall_back), no test
    design ended as stopped (execution._freeze_designed_tests); the job waits for its owner. False
    for a single job, whatever its setting (one whose owner named ``slurm`` stops where it did),
    for a draft job and where no job's tool runs, and for the main job of a local pair
    (pair.here), which has no node: its checks run on this machine from the start."""
    config = _current() if config is None else config
    if config is None:
        return False
    from . import pair
    return pair.role(config) == "main" and not pair.here(config)


_MEASURED = {}  # job directory -> {check name: the seconds it took when a baseline of the job observed it}
# job directory -> the seconds its batches that needed GPUs waited in the queue and got none, in this process,
# since one of them last ran (SlurmExecutor._gpu_wait). In the process and not with the job: a resume, which
# is a new worker, starts with nothing waited.
_GPU_WAITED = {}
_STARVED = {}  # job directory -> the error of the job's last batch that needed GPUs and got none, in this process (starved)
_TIMED = {}     # job directory -> {check name: the seconds it took in the newest batch of the job that ran it on a node} (_times)
# The same two for what a run of a check spends outside its command (a result's ``staging_seconds``: an install
# that is lent to the check's tree and taken away again): by a baseline (remember), and by a batch on a node.
_STAGED, _STAGING = {}, {}


def _durations(results, field="duration_seconds"):
    """Check name -> the seconds its run took, of ``results`` (checks' results, each with ``name`` and
    ``duration_seconds``); what names no check or holds no time is left out. No time: anything but
    a number that is finite and not negative, and an integer that no float holds. ``field``: the
    time that is read; ``staging_seconds`` is what the run spent before its command started and
    after it ended, putting the check's places in order, which ``duration_seconds`` does not hold."""
    took = {}
    for item in results or []:
        if not (isinstance(item, dict) and isinstance(item.get("name"), str)
                and type(item.get(field)) in (int, float)):
            continue
        try:
            seconds = float(item[field])
        except OverflowError:  # an integer of hundreds of digits, which only a record edited by hand holds
            continue
        if math.isfinite(seconds) and seconds >= 0:
            took[item["name"]] = seconds
    return took


def remember(config, results):
    """Keep how long each check of ``config``'s job took, from the results of a baseline of it
    (``results``: a capture's ``checks``, each with ``name`` and ``duration_seconds``): what a later
    batch of those checks asks the scheduler's time by (SlurmExecutor.call). Kept in this process,
    for the newest baseline told. A job that was told none knows what its batches on nodes took
    (_timed), and one that has timed nothing asks for the most a batch may take. With each check's
    time, what its run spent outside its command where the result says it (``staging_seconds``):
    a batch's time on a node holds both (SlurmExecutor._staging)."""
    took, staged = _durations(results), _durations(results, "staging_seconds")
    with _LOCK:
        for kept, found in ((_MEASURED, took), (_STAGED, staged)):
            if found:
                kept[str(Path(config["job_dir"]))] = found
            else:
                kept.pop(str(Path(config["job_dir"])), None)


def _times(directory, kept=None, name=TIMES):
    """What the batches of the job in ``directory`` took on nodes (_timed): check name -> seconds.
    With ``kept`` _STAGING and ``name`` STAGING: what their checks' runs spent outside their commands.
    Read from the job's directory (TIMES) the first time a process asks, so a worker that resumes
    the job knows what the workers before it learned: its first batch may be the trial of a
    design, which would otherwise claim the timeouts' sum again. A record that cannot be read
    counts for nothing, whatever the file holds instead (text that is no JSON or is nested too
    deep to be read, a file too large for this process): the record saves time in the queue and
    is never a reason for a batch not to be sent. Call under _LOCK."""
    key, known = str(Path(directory)), _TIMED if kept is None else kept
    if key not in known:
        try:
            read = json.loads((Path(directory) / name).read_text())
        except (OSError, ValueError, RecursionError, MemoryError):
            read = None
        known[key] = _durations([{"name": check, "duration_seconds": seconds} for check, seconds in read.items()]
                                if isinstance(read, dict) else None)
    return known[key]


def _timed(directory, results):
    """Keep how long each check that passed took in a batch of the job in ``directory`` that ran on
    a node (``results``: the batch's answer). What a job knows of checks no baseline of it
    measured: the tests of a design that is being tried, and every check of a job whose baseline
    holds none. Only a pass says how long a check takes: a candidate's check that fails as it
    starts would have the next candidate's batch ask for seconds. The newest time of each check
    is kept, in this process and with the job (TIMES, written whole like its other records, for
    the next worker: _times). A record that cannot be written costs an expectation, no batch.
    What those runs spent outside their commands is kept the same way, beside it (STAGING)."""
    passed = [item for item in results if isinstance(item, dict) and item.get("status") == "passed"] \
        if isinstance(results, list) else None
    for took, kept, name in ((_durations(passed), None, TIMES), (_durations(passed, "staging_seconds"), _STAGING, STAGING)):
        if took:
            with _LOCK:
                known = _times(directory, kept, name)
                known.update(took)
                try:
                    _save(Path(directory) / name, known)
                except OSError:
                    pass


def _alone(directory):
    """What the captures of the job in ``directory`` saw of its checks alone (ALONE): check name ->
    ``{"seconds", "mark"}``, the time of the check's first run in the tree, where one check runs at a
    time, and the mark of the check that ran (verification: what it runs and the inputs it was frozen
    with). TIMES beside it is no such record: it holds what a check took in its newest batch on a
    node, which may be a time beside fifteen others in a copy. A record that cannot be read counts
    for nothing, and so does an entry that is no time with a mark. Call under _LOCK."""
    try:
        read = json.loads((Path(directory) / ALONE).read_text())
    except (OSError, ValueError, RecursionError, MemoryError):
        return {}
    known = {}
    for name, entry in read.items() if isinstance(read, dict) else ():
        took = _durations([{"name": name, "duration_seconds": entry.get("seconds")}]) if isinstance(entry, dict) else {}
        if took and isinstance(entry.get("mark"), str):
            known[name] = {"seconds": took[name], "mark": entry["mark"]}
    return known


def timed_alone(results, marks):
    """Keep, with the job whose tool runs now, what each check of a capture's ``results`` took that
    passed in the tree: there one check runs at a time, so that time is the check's time alone. A
    result of a copy (``ran_in``) is a time beside others and is not kept; where it names one more
    run alone, in a copy with nothing beside it (verification.WEIGHED: a check that was over the
    light limit in every run of its first copy), that run's time is. ``marks``: check name ->
    the mark of the check as the capture ran it; the newest time of a check replaces the one
    before. Nothing is kept without a job (a capture by hand; a node's worker, which knows no job:
    the process that sent it the batch keeps what it answered). A record that cannot be written
    costs one more run of a check alone in a later capture, nothing else."""
    config = _current()
    if config is None or not config.get("job_dir"):
        return
    from .verification import ALONE_IN_COPY, WEIGHED
    passed = [item for item in results or [] if isinstance(item, dict) and item.get("status") == "passed"]
    took = _durations([item for item in passed if item.get("ran_in") != "copy"])
    took.update(_durations([{"name": item.get("name"), "duration_seconds": item[WEIGHED].get("seconds")} for item in passed
                            if item.get("ran_in") == "copy" and isinstance(item.get(WEIGHED), dict)
                            and item[WEIGHED].get("run") == ALONE_IN_COPY]))
    found = {name: {"seconds": seconds, "mark": marks[name]} for name, seconds in took.items() if name in marks}
    if not found:
        return
    with _LOCK:
        known = _alone(config["job_dir"])
        known.update(found)
        try:
            _save(Path(config["job_dir"]) / ALONE, known)
        except OSError:
            pass


def heavy_alone(marks, seconds):
    """The checks among ``marks`` (check name -> the mark of the check as it is now) that an earlier
    capture of the job whose tool runs now saw take longer than ``seconds`` alone (timed_alone:
    in the tree, or in the one run alone it got in a copy), sorted. Only a check that is the one that was timed: one whose mark differs (it
    runs something else, or a file it is frozen with changed) is not known. None without a job."""
    config = _current()
    if config is None or not config.get("job_dir"):
        return []
    with _LOCK:
        known = _alone(config["job_dir"])
    return sorted(name for name, mark in marks.items()
                  if name in known and known[name]["mark"] == mark and known[name]["seconds"] > seconds)


def _node_identity(node):
    return {name: node.get(name) for name in NODE_IDENTITY} if isinstance(node, dict) else None


def first_baseline(config, capture, moved=None):
    """``capture()``, the first baseline capture of ``config``'s job, made while the kind of node
    the job's checks run on does not bind it yet (see the module docstring).

    A batch of the capture that reached no node of that kind runs nothing where it landed: the
    job settles on the kind it landed on (SlurmExecutor._move), ``moved`` is told the record of
    the move, and the capture is made again, from its first observation. That happens KIND_MOVES
    times at most; the capture after the last move runs as every later batch of the job does.
    Nothing else of the capture changes, and where no batch goes to a node nothing changes at all."""
    key = str(Path(config["job_dir"]))
    for _ in range(KIND_MOVES):
        with _LOCK:
            _UNBOUND[key] = _UNBOUND.get(key, 0) + 1
        try:
            return capture()
        except NodeKindMoved as move:
            if moved is not None:
                moved(move.record)
        finally:
            with _LOCK:
                _UNBOUND[key] -= 1
                if not _UNBOUND[key]:
                    del _UNBOUND[key]
    return capture()


def node_moves(config):
    """The moves of ``config``'s job to another kind of node before its first baseline, oldest
    first, as its state keeps them (SlurmExecutor._move); [] for a job that never moved."""
    try:
        moves = json.loads((Path(config["job_dir"]) / STATE).read_text()).get("node_moves")
    except (OSError, ValueError, AttributeError):
        return []
    return [move for move in moves if isinstance(move, dict)] if isinstance(moves, list) else []


def kind_difference(old, new):
    """In which of what a node says of itself (NODE_IDENTITY) ``new`` is another kind of node than
    ``old``, in words: "cpu B instead of A"."""
    def said(value):
        return ", ".join(map(str, value)) if isinstance(value, list) else str(value)
    old, new = old or {}, new or {}
    return "; ".join(name + " " + said(new.get(name)) + " instead of " + said(old.get(name))
                     for name in NODE_IDENTITY if old.get(name) != new.get(name))


def same_kind(expected, node):
    """Whether ``node`` (what a node says of itself) is the kind of node ``expected`` (the job's
    probe's) is: the same architecture, system, Python and CPU model, and the same GPU models
    where both name some (a batch that was given no GPU says nothing about the node's)."""
    return (all(expected.get(name) == node.get(name) for name in NODE_IDENTITY if name != "gpu")
            and (not expected.get("gpu") or not node.get("gpu") or expected["gpu"] == node["gpu"]))


def resolved(config, executor=None, **probe):
    """Where ``config``'s job runs its checks, deciding and recording it the first time (STATE).

    A job that would use a node sends the probe first (see the module docstring), so the decision
    and the node's identity are fixed before anything is observed: an environment observed before
    a batch is the one observed after it. (Until the job has a baseline the kind may still move,
    before a batch runs and never under one: first_baseline.) ``executor`` sends the probe (a
    test's scheduler).

    NANOLIZE_CHECK_EXECUTOR=local answers for this process and is never saved: neither over what
    the job resolved before, nor as the decision of a job that has not resolved yet."""
    directory = Path(config["job_dir"])
    path = directory / STATE
    override = os.environ.get(ENVIRONMENT) == "local"
    settings = _settings(config)

    def here(found, settled=None):
        """``found`` (checks run on this machine), unless the owner asked for GPUs for every batch
        and this machine has none. Which checks need one is not said then, so none runs here,
        where they would fail on the original and be set aside: the job stops for its owner
        instead, whatever kept its checks from a node (no scheduler, no partition, no shared
        filesystem, a probe that failed, the variable that keeps checks local). ``settled``: what
        the job had decided before ("local", "slurm"), None for a decision made now."""
        if settings.get("gpus") and not gpu_here():
            error = NoGpuHere("check_executor asks for GPUs, which this machine has not, so the job's "
                              "checks are not run here (" + str(found.get("reason")) + ")")
            # For the owner's message: why its checks would run here, and what the job had settled
            # (a resume decides again only for a job that had settled nothing).
            error.why, error.settled = found.get("reason"), settled
            raise error
        return found

    def saved():
        """What the job decided before, as it holds in this process. It is held to the same as a
        new decision (here): a job that settled on a node and is kept on this machine by the
        variable, or one that settled here on a machine that had a GPU, does not run checks that
        ask for GPUs where there is none."""
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        settled = state.get("kind")
        if override and settled != "local":
            state = {**state, "kind": "local", "reason": ENVIRONMENT + "=local"}
        return here(state, settled) if state.get("kind") == "local" else state

    state = saved()
    if state is not None:
        return state
    if override and settings["kind"] != "local":
        return here({"kind": "local", "reason": ENVIRONMENT + "=local", "requested": settings["kind"], "confirmed": False})
    with _LOCK:
        lock = _RESOLVING.setdefault(str(directory), threading.Lock())
    with lock:
        state = saved()
        if state is not None:
            return state
        paths = [directory] + [Path(config[key]) for key in ("root",) if isinstance(config.get(key), str)]
        # Whether the kind is the owner's own word, or the one a pair gives its main job (_settings).
        named = _owners(config)["kind"] == settings["kind"]
        # The question which partitions are up is asked again where the scheduler's client fails before it
        # asks (asked_again): a moment in which it cannot read the cluster's configuration says nothing of
        # whether the job's checks can run on a node, and it moved a job under ``auto`` to this machine for good.
        asks = probe.get("command")
        with _LOCK:
            tell = _TOLD.get(str(directory))

        def patient(argv):
            return asked_again(asks or _command, argv, executor.sleep if executor is not None else time.sleep, tell,
                               question=argv[0], function=None, checks=0)
        state = {**detect(settings, paths, named=named, **{**probe, "command": patient}),
                 "requested": settings["kind"], "confirmed": False}
        if state["kind"] == "slurm":
            sender = executor or SlurmExecutor(config)
            try:
                answer = sender._submit({"function": "probe", "arguments": {}}, PROBE_SECONDS, probe=True)
            except CheckExecutorUnavailable as error:
                error.probe = True  # no batch of checks was sent: never a batch of GPU checks that got none (not_had)
                if isinstance(sender, SlurmExecutor):
                    sender.asked(error, {"function": "probe", "arguments": {}}, probe=True)
                if settings["kind"] != "auto":
                    raise  # the owner asked for a node: nothing is recorded, the next start asks again
                # Checks that declare the GPUs they need do not run on a machine without one either:
                # the job asks its owner about those as its freeze starts (unrunnable; execution._unrunnable_gate).
                state = {"kind": "local", "reason": "fell back: " + str(error), "requested": "auto", "confirmed": False}
            else:
                state = {**state, "confirmed": True, "node": _node_identity(answer.get("node"))}
        if state["kind"] == "local":
            here(state)  # nothing is recorded when it raises: the next start decides again
        _save(path, state)
        return state


def _save(path, value):
    """Write ``value`` to ``path`` whole: into a file beside it, which then takes its place. Where
    that fails (a full disk, a directory of that name) nothing of the attempt stays beside it."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def workers():
    """How many checks may run at once where this process runs them. On this machine, of a job
    that keeps a number from a batch of checks that had to be halved for its memory on a node
    (FEWER, kept_here): no more than that number. Before, a job that had moved its checks here
    after such a batch ran the full number at once, which it knew to hold more than a batch's
    memory, beside its own worker."""
    if _NODE is not None:
        return max(1, min(MAX_WORKERS, _NODE["workers"] or cpu_quota()))
    config = _current()
    if config is None:
        return 1
    most, kept = max(1, min(_settings(config).get("workers", 1), MAX_WORKERS)), kept_here(config, "checks")
    return most if kept is None else min(most, kept)


def kept_here(config, kind):
    """The number of checks at once that the job of ``config`` keeps for its batches of ``kind``
    ("checks", "knockouts": FEWER in its state), or None where it keeps none: no batch of that kind
    of the job had to be halved for its memory, or there is no job (a capture by hand)."""
    if not config.get("job_dir"):
        return None
    try:
        state = json.loads((Path(config["job_dir"]) / STATE).read_text())
    except (OSError, ValueError):
        return None
    kept = state.get(FEWER) if isinstance(state, dict) else None
    most = kept.get(kind) if isinstance(kept, dict) else None
    return most if type(most) is int and most > 0 else None


def pool_here(policy):
    """``policy`` as a knockout matrix takes it that runs on this machine: with no more leaves at
    once (``max_workers``) than the job keeps from a matrix that had to be halved for its memory
    on a node (FEWER: knockouts). The policy itself where the job keeps none, as always."""
    config = _current()
    kept = kept_here(config, "knockouts") if config is not None and _NODE is None else None
    if kept is None or type(policy.get("max_workers")) is not int or policy["max_workers"] <= kept:
        return policy
    return {**policy, "max_workers": kept}


def _taken_along(state):
    """What a job's state on this machine keeps of its state on nodes (``state``) when its checks
    move here: the numbers of checks at once that held in a batch's memory there (FEWER)."""
    return {FEWER: state[FEWER]} if isinstance(state.get(FEWER), dict) else {}


def identity():
    """What an environment observation says about where checks run: None here (as it always was);
    on a node the kind, the partition and what the node of the job's kind is (the probe's, until
    the job moved), so a baseline captured in one kind of place is no baseline for a candidate
    run in another. It is the same before and after a batch that ran on that kind. It changes
    when the job settles on another kind before its first baseline (first_baseline: the capture
    is made again), and when a batch ran on another kind after all (call)."""
    config = _current()
    if config is None or _NODE is not None:
        return None
    state = resolved(config)
    if state["kind"] != "slurm":
        return None
    return {"kind": "slurm", **({"partition": _settings(config)["partition"]} if _settings(config).get("partition") else {}),
            "node": state.get("node")}


def saved_identity(config):
    """identity() of the job ``config`` as it was resolved, without resolving anything: None for a
    job that has not decided yet, whose checks run here, or in a process that keeps checks local."""
    if _NODE is not None or os.environ.get(ENVIRONMENT) == "local":
        return None
    try:
        state = json.loads((Path(config["job_dir"]) / STATE).read_text())
    except (OSError, ValueError, KeyError):
        return None
    if state.get("kind") != "slurm":
        return None
    return {"kind": "slurm", **({"partition": _settings(config)["partition"]} if _settings(config).get("partition") else {}),
            "node": state.get("node")}


def held(config):
    """Stop (NoGpuHere) a job that has settled where its checks run, asks for GPUs for every batch,
    and would run them on this machine without one: asked as a job resumes, before it pays an
    author for a candidate it cannot check. Decides nothing for a job that has not settled."""
    if (Path(config["job_dir"]) / STATE).is_file():
        resolved(config)


def gpu_bound(config):
    """Whether the job's checks need a GPU that this machine has not: they cannot run here."""
    declared = [check.get("gpus") for check in (config.get("manifest") or {}).get("checks", []) if isinstance(check, dict)]
    return bool(_settings(config).get("gpus") or any(declared)) and not gpu_here()


def gpus_available(config):
    """Whether a batch of ``config``'s job that asks for GPUs can run at all, for what decides
    whether to send one (a benchmark that is measured on a GPU). No batch is sent to find out:
    the answer is the settings' and this machine's. Where the job's checks run on a node: when
    its setting names a partition for such batches (gpu_partition), or the job's own partition
    is taken to have GPUs (the owner's ``gpus`` asks for them for every batch, or a check of the
    manifest declares some: the owner put the job where those run). Where they run on this
    machine: when it has a GPU device. A job that has not settled where its checks run settles
    it now (resolved, as unrunnable_kinds does); a job's freeze has settled it before anything
    asks this. Whether the scheduler then gives the batch a GPU is the batch's to find out: one
    it refuses or does not start ends as any batch does. Never raises for a node that cannot be
    used: the answer is then False."""
    try:
        if resolved(config)["kind"] != "slurm":
            return gpu_here()
    except CheckExecutorUnavailable:
        # Its checks would run here, where there is no GPU (NoGpuHere), or the job asked for a node and
        # the scheduler cannot be asked now: no batch can run, with GPUs or without. The answer is a
        # yes or a no; that the job cannot go on is said where its batches are sent.
        return False
    settings = _settings(config)
    declared = [check.get("gpus") for check in (config.get("manifest") or {}).get("checks") or [] if isinstance(check, dict)]
    return bool(settings.get("gpu_partition") or settings.get("gpus") or any(declared))


def check_gpus(config):
    """The most GPUs a check of ``config``'s job may declare and have its batch be given them, where
    the job's checks run on a node; 0 where none can be had. What a designed test file may ask
    for (execution._designed_gpu).

    A batch of checks asks for what its checks declare (SlurmExecutor._gpus): of the partition
    for the batches that need GPUs where the owner named one (gpu_partition), of the job's own
    otherwise (_apart). Nothing asks the scheduler what a node has, and what a batch's node says
    of itself names its GPU models, not how many it holds, so the number is known from what the
    owner said: the owner's ``gpus`` (every batch asks for them), the most a check of the
    manifest or an owner's delivery check declares (the owner put the job where those run), and
    one where the owner named gpu_partition (a partition of GPU nodes by that word: a
    measurement on a GPU asks it for one, and so may a check). A job that names none, and whose
    settings and checks ask for none, is on a partition that nothing says has any. And from what
    the job found: fewer than the fewest GPUs a batch of the job that needed some asked for and
    did not get, until a batch that asks for as many ran (the state's ``gpus_not_had``:
    SlurmExecutor.not_had), so that no designer writes a file for GPUs the job just waited for
    in vain. A file that asks for more than this gets a batch the scheduler refuses or never
    starts, which costs the design those GPUs for the rounds after (leaf_test_design: NO_GPU).
    Whoever sends batches of checks elsewhere keeps this the truth."""
    settings = _settings(config)
    declared = [check["gpus"] for kind in ("behavior", "delivery") for check in declared_checks(config, kind)
                if type(check.get("gpus")) is int]
    most = max([settings.get("gpus") or 0, 1 if settings.get("gpu_partition") else 0, *declared])
    try:
        missed = json.loads((Path(config["job_dir"]) / STATE).read_text()).get("gpus_not_had")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        missed = None
    return min(most, missed - 1) if type(missed) is int and missed > 0 else most


def movable(config):
    """Refuse (ValueError) a move of ``config``'s checks to this machine that cannot be made: the
    job's checks do not run on a node, or they need a GPU this machine has not."""
    try:
        state = json.loads((Path(config["job_dir"]) / STATE).read_text())
    except (OSError, ValueError):
        state = {}
    if state.get("kind") != "slurm":
        raise ValueError("This job's checks do not run on a compute node: there is nothing to move")
    if gpu_bound(config):
        raise ValueError("This job's checks need a GPU, which this machine has not: they cannot be moved here")
    return state


def move_local(config):
    """The owner's word that a job whose node cannot be used runs its checks here from now on.

    Never taken by the job itself (what a job does by itself, and only in its freeze, is
    fall_back). What the job left with the scheduler is cancelled first. The
    place is part of what every observation is bound to, so nothing observed on the node counts
    for what runs here: the original's baseline is captured again before a candidate is compared.
    The number of checks at once that the job keeps from a batch that had to be halved for its
    memory goes with it (FEWER), and no more run at once here."""
    state = movable(config)
    reap(config, everything=True)
    _save(Path(config["job_dir"]) / STATE, {
        "kind": "local", "reason": "moved here by the owner: the compute node could not be used",
        "requested": state.get("requested"), "confirmed": False,
        "moved_from": {"kind": "slurm", "node": state.get("node")},
        # What a batch of the job had to be halved to on a node bounds what runs at once here (workers).
        **_taken_along(state)})


# Why a job in its freeze did not move its checks to this machine by itself (fall_back says it on
# the error it was asked about, ``kept``): its owner named slurm; its checks need a GPU this
# machine has not; the scheduler did not show that the batches the job had sent are gone; it is
# the main job of a pair, which is bound to its node (bound).
ASKED_FOR_A_NODE, NEEDS_A_GPU, NOT_GONE = "owner_asked_for_a_node", "checks_need_a_gpu", "batches_not_gone"
BOUND_TO_A_NODE = "main_job_of_a_pair"
# And: the scheduler ended the batch for its memory (for_memory). Said of every such job, whatever else
# would keep it: what helps the next one is its memory or its checks at once, not another place.
HELD_TOO_MUCH = "batch_held_too_much_memory"


def for_memory(error):
    """Whether ``error`` is of a batch that the scheduler ended for its memory: by its own cause
    (OUT_OF_MEMORY), or by what the error of the request that was sent once more with half the
    checks at once keeps where that request ended another way (``after_memory``:
    SlurmExecutor._with_fewer). Either way as many checks at once as the batch ran held more
    memory than it had, so the job's checks are not moved to this machine (fall_back) and the
    job's owner is not offered that move (execution)."""
    return getattr(error, "cause", None) == OUT_OF_MEMORY or bool(getattr(error, "after_memory", None))


def fall_back(config, error):
    """Move the checks of ``config``'s job to this machine by the job's own decision, because the
    compute node they run on cannot be used (``error``: what a batch raised). Only for a job in
    its freeze: its caller says that it is (in_freeze). Returns the job's new state, or None
    where the job does not move itself; ``error.kept`` then says why.

    ``auto`` means a node when one can be used and this machine otherwise. The probe decides that
    for a job as it starts; this decides it again for a job whose node could be used then and
    cannot be used under a batch before its contract is sealed, where the other end is the loss
    of the job (see the module docstring). What the caller observes after the move it observes
    here, from the start.

    Not moved: a job whose owner named ``slurm``; the main job of a pair, whatever its owner's
    setting (bound); a job whose checks need a GPU this machine has not (as movable refuses); a
    job of which the scheduler may still run something; and a job whose batch the scheduler ended
    for its memory, whatever its setting and whatever became of the request that was sent once
    more with half the checks at once (for_memory). A job that moves for another end of a LATER
    batch takes with it the number that an earlier batch had to be halved to (FEWER, _taken_along).
    What the job left with the scheduler is cancelled first, as for the owner's move. The
    owner's move is followed by a resume, minutes later; this one is followed at once by checks
    in the same trees, and a batch that was running when the job gave it up is ended by the
    scheduler over some seconds. So every batch the job sent must be closed on its record and
    gone from the scheduler, or shown in a final state, which is waited for GONE_SECONDS."""
    if isinstance(error, NoGpuHere):
        return None  # its checks were to run here already, and cannot
    if for_memory(error):
        # Before: such a job moved like any other, and as many checks at once as held more than the batch's
        # memory on a node ran on the machine of the job's worker, whose end nothing would have told. And
        # until the request that was sent once more counted too, a job whose second request did not start in
        # its time in the queue, or lost its node, moved all the same and ran the full number at once here.
        error.kept = HELD_TOO_MUCH
        return None
    if bound(config):
        error.kept = BOUND_TO_A_NODE
        return None
    asked = _settings(config)["kind"]
    if asked != "auto":
        if asked == "slurm":
            error.kept = ASKED_FOR_A_NODE
        return None
    directory = Path(config["job_dir"])
    try:
        state = json.loads((directory / STATE).read_text())
    except (OSError, ValueError):
        state = {}
    if not isinstance(state, dict) or state.get("kind") != "slurm":
        return None  # nothing of the job is on a node: the error is no node's
    if gpu_bound(config):
        error.kept = NEEDS_A_GPU
        return None
    executor = SlurmExecutor(config)
    executor.reap(everything=True)
    started = executor.clock()
    while executor.left():
        if executor.clock() - started > GONE_SECONDS:
            error.kept = NOT_GONE
            return None
        executor.sleep(POLL_SECONDS)
        executor.reap(everything=True)  # a cancel the scheduler did not take is asked again
    moved = {"kind": "local", "reason": "fell back in the freeze: " + str(error), "requested": state.get("requested"),
             "confirmed": False, "moved_from": {"kind": "slurm", "node": state.get("node")},
             # The kinds of node the job settled on before (first_baseline) stay on record, as its events said.
             **({"node_moves": state["node_moves"]} if isinstance(state.get("node_moves"), list) else {}),
             # And what an earlier batch of the job had to be halved to: the capture that is made again here
             # runs no more at once (workers). Before, it ran the full number, which the job knew to hold more
             # than a batch's memory on a node.
             **_taken_along(state)}
    _save(directory / STATE, moved)
    return moved


def in_freeze(config, capture, moved=None):
    """``capture()``, a baseline capture of ``config``'s job that is made before the job's contract
    is sealed, so that a compute node that cannot be used under it does not end the job.

    When a batch of the capture raises CheckExecutorUnavailable and the job may move itself
    (fall_back), ``moved`` is told the job's new state and the error, and the capture is made
    again, once: on this machine, from its first observation. Nothing of the first one is kept
    (a capture keeps nothing unless it returns), so the baseline that comes of it was observed
    in one place. Where the job does not move, the error is raised as it was. Nothing else of
    the capture changes, and where no batch goes to a node nothing changes at all."""
    try:
        return capture()
    except CheckExecutorUnavailable as error:
        state = fall_back(config, error)
        if state is None:
            raise
        if moved is not None:
            moved(state, error)
    return capture()


def remote():
    """The node executor of the job whose tool runs now, or None when its checks run here."""
    config = _current()
    if config is None or _NODE is not None:
        return None
    return SlurmExecutor(config) if resolved(config)["kind"] == "slurm" else None


def release(config):
    """End the allocations this process kept for the job's next batch: the launch is over, and
    nothing follows from here. One cancel for each, by its id, and no question to the scheduler;
    what a killed worker left is a recovery's to find (reap)."""
    directory = Path(config["job_dir"]) / BATCHES
    if not directory.is_dir():
        return
    executor, here = SlurmExecutor(config), socket.gethostname()
    for record in sorted(directory.glob("*/job.json")):
        try:
            sent = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(sent, dict):
            continue  # JSON, and no record
        job = sent.get("job_id")
        if (sent.get("serving") and not sent.get("ended") and sent.get("pid") == os.getpid() and sent.get("host") == here
                and re.fullmatch(r"[0-9]+", str(job)) and record.parent.name not in _WAITING):
            executor._ended(record.parent, executor._cancel(job))


def reap(config, everything=False):
    """Cancel what a killed worker of ``config``'s job left with the scheduler (a job is recovered);
    with ``everything`` also the allocations this process keeps for the job's next batch."""
    if (Path(config["job_dir"]) / BATCHES).is_dir():
        SlurmExecutor(config).reap(everything)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, TypeError, ValueError):
        return True
    return True


def _spawn(argv):
    """Run ``argv`` to its end without subprocess.Popen; returns its exit status (None when it had
    to be killed). A cancelled background operation's thread starts no process through Popen
    (job_tools.background), and cancelling its batch is the one process that must still run then."""
    null = os.open(os.devnull, os.O_RDWR)
    try:
        pid = os.posix_spawnp(argv[0], argv, client_environment(), file_actions=[
            (os.POSIX_SPAWN_DUP2, null, 0), (os.POSIX_SPAWN_DUP2, null, 1), (os.POSIX_SPAWN_DUP2, null, 2)])
    finally:
        os.close(null)
    deadline = time.monotonic() + COMMAND_TIMEOUT
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return None


class SlurmExecutor:
    """Runs a batch of checks as one job on a compute node."""

    def __init__(self, config, command=None, sleep=None, clock=None):
        self.config, self.command = config, command or _command
        self.sleep, self.clock = sleep or time.sleep, clock or time.monotonic
        self.settings, self.directory = _settings(config), Path(config["job_dir"])

    def call(self, function, seconds, *, measured=None, again=True, **arguments):
        """Run ``function`` (one of check_worker.FUNCTIONS) with ``arguments`` on a node, as _one
        does, and by need where it is a batch of checks that returns one result for each (BY_NEED:
        a baseline's, a comparison's and a trial's checks, the owner's delivery checks).

        Such a batch is sent as one batch for each run of checks that follow each other and are
        alike in whether they declare GPUs (_by_need), in order, each when the one before it has
        answered: the checks run in the order they were given, in the tree the caller named, as
        they did in one batch, so a check that reads what an earlier one left there still finds
        it. Each batch asks for what its own checks need: none of the GPUs another run's check
        declares, and of ``seconds`` (and ``measured``) the share its checks have of the time the
        checks may take together. The answers are one list again, in the checks' order. A run
        of the owner's checks that ended at a check that did not pass (run_each's ``stop``) ends
        there: the batches after it are not sent.

        A batch of checks that declare GPUs may not get them: the scheduler refuses the request,
        or does not start it within the time it may wait in the queue (not_had). That does not
        stop the job, as it did when such a check sat in one batch with all the others. Each of
        its checks has a result that says it did not run and why (no_gpu, NO_GPU), the job is
        told, and the batches after it go out. What becomes of a check that did not run is its
        reader's to say, as for any check that did not run: no oracle on the original,
        unverified on a candidate. In a run of the owner's checks (``run_each``: the delivery
        checks, the replay of an original test) such a result neither passes nor ends the run,
        like that of a check its owner excluded (NOT_RUN_HERE): the delivery lists the check as
        not run, a gap, and nothing is repaired for want of a GPU.

        None when the job's checks run here after all, as for one batch."""
        parts = self._by_need(function, arguments, self._least())
        if parts is None:
            return self._one(function, seconds, measured=measured, again=again, **arguments)
        checks, limits = arguments["checks"], arguments.get("timeouts") or {}

        def weight(positions):
            return sum(limits.get(checks[position].get("name"), checks[position].get("timeout", 0)) for position in positions)
        whole, values = weight(range(len(checks))), []
        for positions in parts:
            part, share = arguments, None
            if len(parts) > 1:
                share = weight(positions) / whole if whole > 0 else 1 / len(parts)
                part = {**arguments, "checks": [checks[position] for position in positions]}
                if function == "run_each" and arguments.get("stop") is not None:
                    # The positions at which the run ends when the check there does not pass, counted in this batch.
                    part["stop"] = [position - positions[0] for position in arguments["stop"]
                                    if positions[0] <= position <= positions[-1]]
            try:
                value = self._one(function, seconds if share is None else seconds * share,
                                  measured=measured if share is None or measured is None else measured * share,
                                  again=again, **part)
            except _NotStarted as error:
                if not self.not_had(error, {"function": function, "arguments": part}):
                    raise
                value = [no_gpu(check, error.cause) for check in part["checks"]]
            if value is None:
                return None  # the job's checks run here after all: the caller runs all of them
            values.extend(value)
            if len(value) < len(positions):
                break  # the run ended at a check that did not pass (run_each): nothing after it runs
        return values

    def not_had(self, error, request):
        """Whether ``error`` says that the batch ``request``, which needs GPUs (_needs), did not get
        them: the scheduler did not start it within the time it may wait in the queue, or refused
        the request for want of the resource (NOT_HAD, _NO_SUCH_GPUS; any other refusal stops the
        job as it did). The caller then goes on without what the batch would have run,
        and says so in what it returns (call: each check did not run, NO_GPU; a knockout matrix:
        without_gpus).

        Told once, here: the job's owner reads in the job's record that such a batch got no GPU,
        what it had asked for and which check declares the most ("gpus_not_had", see told), since
        nothing else stops for it. What the batch waited in vain counts against what the job's
        batches that need GPUs may wait together (_gpu_wait). And the job keeps how many GPUs
        were not had (the state's ``gpus_not_had``: the fewest a batch asked for and did not
        get, until a batch that asks for as many runs, _had), for whoever asks what a check of
        the job can be given (check_gpus: a designed file is offered fewer)."""
        # The job's probe is sent from inside its first batch where nothing settled the place before
        # (resolved): an error of the probe says nothing of the GPUs the batch would have asked for.
        if error.probe or not (isinstance(error, _NotStarted) and error.cause in NOT_HAD and self._needs(request)):
            return False
        if error.cause == REFUSED and (not _NO_SUCH_GPUS.search(str(error)) or _OTHER_RESOURCE.search(str(error))):
            return False  # a refusal that is not for want of GPUs: the job's settings or the site, as for any batch
        if error.cause == REFUSED and (self._gpus(request) > self._needs(request) or (
                self.settings.get("gpu_request", "gpus") != "gpus" and _INVALID_GPUS.search(str(error)))):
            # The scheduler refused what a setting of the owner's made of the request, not what the checks
            # declare. The number: gpu_minimum, or the owner's gpus, raised it above the most a check of the
            # batch declares, and so many is what no node has (a minimum of eight where nodes have four made
            # every batch that needs a GPU ask for eight). Or the form: the owner named one, and the scheduler
            # calls the request no valid specification. The checks would run under another setting, so
            # recording them as "no GPU" left them out of a job that went on: the job stops for its owner
            # with the scheduler's words and the settings' names, as for any refusal. A batch that asks for
            # what its checks declare, and one that waited its time out, keep the rule above.
            return False
        self.asked(error, request)
        with _LOCK:
            key = str(self.directory)
            _GPU_WAITED[key] = waited = _GPU_WAITED.get(key, 0.0) + (getattr(error, "waited", None) or 0.0)
            _STARVED[key] = error  # for a capture that these checks leave nothing of (starved)
            tell = _TOLD.get(key)
        state = self._saved()
        missed, fewest = self._needs(request), state.get("gpus_not_had")
        if missed <= self._least():
            missed = 1  # it asked for the least a batch that needs GPUs asks for: a check that declares one asks for as many
        if state.get("kind") == "slurm" and not (type(fewest) is int and 0 < fewest <= missed):
            # Onto the state as it is read now, and only onto one that says where the job's checks run: a read
            # that failed gives nothing to write onto, and this fact only spares designers a file nothing runs.
            with contextlib.suppress(OSError):
                _save(self.directory / STATE, {**state, "gpus_not_had": missed})
        if tell is not None:
            asked, checks = error.asked or {}, (request.get("arguments") or {}).get("checks") or ()
            tell("gpus_not_had", function=request.get("function"), checks=len(self._declaring(request)), of=len(checks),
                 gpus=asked.get("gpus"), check=asked.get("check"), declared=asked.get("declared"),
                 partition=self.settings["gpu_partition"] if self._apart(request) else self.settings.get("partition"),
                 cause=error.cause, said=str(error), queue_timeout=self.settings.get("queue_timeout", 120),
                 # What the job's batches that need GPUs have waited in vain in this launch, of how long they may
                 # together, and how long the next one waits at most.
                 waited=waited, allowance=self._gpu_allowance(), next=self._gpu_wait(self._gpu_allowance()))
        return True

    def _gpu_allowance(self):
        """How long the batches of the job that need GPUs may wait in the queue in vain, all of them
        together, in one launch of the job: as long as one batch after the probe may wait
        (LATER_QUEUE_FACTOR times the owner's ``queue_timeout``)."""
        return LATER_QUEUE_FACTOR * self.settings.get("queue_timeout", 120)

    def _gpu_wait(self, limit):
        """How long a batch that needs GPUs waits in the queue, where any batch after the probe may
        wait ``limit`` seconds: what is left of the time such batches of the job may wait in vain
        together (_gpu_allowance) once those before it waited theirs out (not_had), and never
        less than the time in which a queue that has what is asked for starts a batch
        (GPU_ASK, or the owner's queue_timeout where that is less).

        Before checks went by need, a job's one batch waited ``limit`` for its GPUs and the job
        then stopped. Now the job goes on, and a baseline, each of its repeats, a trial and every
        comparison send such batches again, one for each run of checks that declare GPUs. Each
        waiting ``limit`` would be hours in the queue for GPUs that do not come (seven where the
        job had waited five); each waiting queue_timeout after the first miss, as it was for some
        hours, gave up on a cluster whose queue takes longer than that for good, also after a
        resume. So the vain waits of one launch add up to what one batch waited before, and a
        batch that asks after that is a question, not a wait: it starts where its GPUs are free
        and is given up at once where they are not. A batch that runs gives the job the whole
        time again (_one), and so does a resume: what was waited is kept in this process alone."""
        with _LOCK:
            waited = _GPU_WAITED.get(str(self.directory), 0.0)
        least = min(GPU_ASK, self.settings.get("queue_timeout", 120))
        return min(limit, max(least, self._gpu_allowance() - waited))

    def _had(self, gpus, state):
        """A batch of the job that needs ``gpus`` GPUs ran: its batches that need GPUs may wait their
        whole time again (_gpu_wait), and the job no longer holds that so many cannot be had
        (the state's ``gpus_not_had``, where that is no more than ``gpus``). Returns ``state`` (the
        job's, as its caller read it) without what was forgotten."""
        with _LOCK:
            _GPU_WAITED.pop(str(self.directory), None)
        fewest = state.get("gpus_not_had")
        if not (type(fewest) is int and fewest <= gpus):
            return state
        kept = self._saved()
        if kept.get("kind") == "slurm" and "gpus_not_had" in kept:
            with contextlib.suppress(OSError):
                _save(self.directory / STATE, {name: value for name, value in kept.items() if name != "gpus_not_had"})
        return {name: value for name, value in state.items() if name != "gpus_not_had"}

    def without_gpus(self, error, checks, results, policy=None, every=False):
        """For a knockout matrix whose batch raised ``error``: the ``results`` to send the matrix
        with instead (check name -> the baseline's result of it), or None where the error is not
        that the batch got no GPUs (not_had), which is then the caller's to raise. In them the
        checks of ``checks`` (name -> check) that made the batch ask for what it did not get did
        not run (no_gpu): those that declare the most GPUs among the checks the matrix knocks out
        (_declaring; ``policy``: the matrix's), and with ``every`` each check that declares any.
        The matrix knocks out only checks that passed, so it then asks for fewer GPUs, or none,
        and the pairs of those checks are not assessed, with that reason (leaf_test_validity). A
        check that declares fewer than the one that asked for the most keeps its knockouts: the
        caller sends the matrix again, a few times at most."""
        request = {"function": "knockouts", "arguments": {"checks": checks, "results": results, "policy": policy}}
        if not self.not_had(error, request):
            return None
        # Checks that declare no more than the least such a batch asks for (_least) all make the matrix ask
        # for that: leaving out the ones that declare the most would send the same request again.
        most = self._needs(request)
        most = 1 if every or most <= self._least() else most
        return {**results, **{name: no_gpu(check) for name, check in checks.items()
                              if isinstance(check, dict) and (check.get("gpus") or 0) >= most}}

    @staticmethod
    def _by_need(function, arguments, least=0):
        """The checks of a batch as the batches they are sent in (call): the positions of each run of
        checks that follow each other and declare the same number of GPUs (none, or how many), in
        order; one run, of all of them, where they are all alike. None for a batch that is not
        sent by need (any function not in BY_NEED, whose answer is not one result for each check).
        ``least``: the fewest GPUs a batch of the job asks for where it asks for any (_least).
        Checks that declare some and no more than that are alike: each makes its batch ask for
        ``least``, so one that declares one and one that declares two share a batch where a site
        gives no job fewer than four, and wait for one node between them and not for two.

        By the number, not by whether a check declares any: a batch asks for as many GPUs as its
        most demanding check declares, so a check that declares twelve beside two that declare one
        made a batch of twelve of the three, and where no node has twelve the two were recorded as
        having got no GPU though nobody had asked for one. Each check now waits for what it
        declares itself, and one that asks for more than its neighbours costs them nothing.

        Runs, and not each number as one batch: nothing a check declares says which files
        an earlier check left it, so the only order known to be right is the one the checks were
        given in, and it is kept."""
        checks = arguments.get("checks")
        if function not in BY_NEED or not isinstance(checks, list) or not checks:
            return None
        runs, last = [], None
        for position, check in enumerate(checks):
            needs = (check.get("gpus") or 0) if isinstance(check, dict) else 0
            needs = max(needs, least) if needs else 0
            if needs != last:
                runs.append([])
                last = needs
            runs[-1].append(position)
        return runs

    def _one(self, function, seconds, *, measured=None, again=True, **arguments):
        """Run ``function`` (one of check_worker.FUNCTIONS) with ``arguments`` on a node; ``seconds``
        bounds its run time. ``measured`` is what the batch is expected to take, in seconds, by
        what the job measured of its checks before (None: nothing was measured): the batch then
        asks the scheduler for less than its bound (_minutes), and when the scheduler ends it for
        that time it is sent once more, for its bound. An owner's ``time_minutes`` decides alone.
        ``again`` False leaves that second send to the caller, which is told with the error
        (_RanOut): one that would send other arguments the second time (the knockout matrix,
        whose own time is among them).

        A batch that the scheduler ended for its memory is sent once more with half the checks at
        once (_with_fewer). Where that request answers, the job keeps the number for the kind of
        batch (FEWER in its state, _keeps_fewer), and its later batches of that kind are sent
        with no more from the start (_kept_fewer), each once and without a word of it.

        None when the job's checks run here after all (its probe fell back, or this process keeps
        every check local): the caller runs the batch itself. A node that cannot be used after the
        probe stops the job for its owner (CheckExecutorUnavailable). Under the job's first
        baseline capture, a batch that reached no node of the job's kind is not run: the job
        settles on the kind it landed on and the capture begins again (NodeKindMoved)."""
        state = resolved(self.config, executor=self)
        if state["kind"] != "slurm":
            return None
        request = {"function": function, "arguments": arguments}
        # A job of which a batch of this kind had to be halved for its memory, and answered so, sends this one
        # with no more at once from the start (_kept_fewer), in the memory it asks for as it was given. Before,
        # every later batch went out with the full number, was ended, and went out once more. Of a job that
        # never had a batch halved nothing is read and nothing changed: its request is the one it always sent.
        most, memory = self._kept_fewer(request, state), None
        if most is not None:
            memory, request = self._memory(request), self._fewer(request, most)
        guessed = False
        # A batch of checks is bounded by what its checks may take together, which counts their commands. What
        # their runs spend outside the commands (staging) is added where the job has measured it: to the bound,
        # and to what the batch is expected to take. A caller that says what its batch takes has counted it.
        staged = self._staging(function, seconds, arguments) if measured is None else 0.0
        if measured is None:
            measured = self._expected(function, seconds, arguments)
            guessed = measured is not None and self._guessed(arguments)
            measured = measured if measured is None else measured + staged
        seconds += staged

        def sent(request, memory=None):
            """The node's answer to ``request``, which is sent once more for its bound where it ran out of the
            time it had asked for by an expectation. ``memory``: what it asks for instead of its own."""
            try:
                return self._submit(request, seconds, measured=measured, guessed=guessed, memory=memory)
            except _RanOut as ended:
                if not again or measured is None or self._minutes(seconds, measured) >= self._minutes(seconds):
                    raise  # it had asked for the most it may take: the job stops with that said, as before
                # The estimate fell short. Nothing of the batch is kept (a batch keeps nothing unless it answers).
                with _LOCK:
                    tell = _TOLD.get(str(self.directory))
                if tell is not None:  # the job's record then shows a second request, for hours: it says why (told)
                    tell("sent_again", function=function, checks=len(arguments.get("checks") or ()), had=ended.had,
                         most=self._minutes(seconds))
                return self._submit(request, seconds, memory=memory)
        try:
            try:
                answer = sent(request, memory)
            except CheckExecutorUnavailable as ended:
                if ended.cause != OUT_OF_MEMORY:
                    raise
                # Once more, with half the checks at once; it answered, so the job keeps that number.
                answer, fewer = self._with_fewer(request, ended, sent, memory)
                state = self._keeps_fewer(request, fewer, state)
        except CheckExecutorUnavailable as error:
            self.asked(error, request)  # the GPUs the batch asked for, and the check that declares the most
            raise
        if function == "_run_checks":
            _timed(self.directory, answer.get("value"))  # what a later batch of checks no baseline measured asks by
        if self._needs(request):
            state = self._had(self._needs(request), state)  # a batch that needs GPUs got them (not_had, _gpu_wait)
        if self._own_kind(request):
            # A batch that needs GPUs (on the partition of its own, or checks that declare GPUs on the job's
            # one partition): what its node is says nothing about the kind the job's other checks run on.
            # The first one that ran says what kind such batches are held to (_submit), and one that ran
            # on another kind after all says the kind from then on, with the nodes left out for the old
            # one forgotten. Written onto the state the job resolved, as below: never onto a second read
            # of the file, which may fail.
            node = _node_identity(answer.get("node"))
            if node is not None and node != state.get("gpu_node"):
                _save(self.directory / STATE, {**{name: value for name, value in state.items() if name != "gpu_avoid"},
                                               "gpu_node": node})
            return answer["value"]
        node, known = _node_identity(answer.get("node")), state.get("node") or {}
        if node is not None and not node.get("gpu") and known.get("gpu"):
            node["gpu"] = known["gpu"]  # a batch that was given no GPU says nothing about the node's
        if node != state.get("node"):
            # Another kind of node than the job's: the environment did change, and the next observation
            # says so. The nodes the job left out (avoid) were nodes of the kind it is on now: forgotten.
            _save(self.directory / STATE, {**{name: value for name, value in state.items() if name != "avoid"},
                                           "node": node})
        return answer["value"]

    def _checks_at_once(self, request):
        """How many checks the node runs beside each other for the batch ``request``, as this process
        can tell: the leaves a knockout matrix knocks out at once (matrix_pool); for a batch of
        checks the node's check workers, which are what the request names where it was sent with
        fewer (_fewer), else the owner's ``workers``, else the CPUs its owner set, and never more
        than the batch has checks that go into private copies: all of a baseline's and a trial's
        (``probe_copies``), and of a comparison's those that a baseline marked (``parallel``),
        without the designed files of a compiled language, which run in the tree one after
        another (verification._beside). One for everything else: a comparison's checks that run
        in the tree, the owner's checks (run_each), a measurement, the items of a trial before a
        job and the builds of a designed file run one after another."""
        function, arguments = request.get("function"), request.get("arguments") or {}
        if function == "knockouts":
            policy = arguments.get("policy")
            pool = policy.get("max_workers") if isinstance(policy, dict) else None
            return self.matrix_pool(policy) if type(pool) is int and pool > 0 else 1
        checks = arguments.get("checks")
        if function != "_run_checks" or not isinstance(checks, list):
            return 1
        from .verification import is_compiled
        marked = None if arguments.get("probe_copies") else set(arguments.get("parallel") or ())
        copied = sum(1 for check in checks if isinstance(check, dict) and not is_compiled(check)
                     and (marked is None or check.get("name") in marked))
        named = request.get("workers")
        node = named if type(named) is int else self.settings.get("workers") or self.settings.get("cpus") or 1
        return max(1, min(MAX_WORKERS, node, copied))

    @staticmethod
    def _fewer(request, fewer):
        """``request`` as it is sent once more to run ``fewer`` checks at once: a knockout matrix with a
        pool of that many (the node's pool is the least of its CPUs and the policy's max_workers:
        leaf_test_validity.knockouts), a batch of checks with that many check workers
        (_submit_once: the request's own number is what the node is told)."""
        if request.get("function") == "knockouts":
            arguments = request["arguments"]
            return {**request, "arguments": {**arguments, "policy": {**arguments["policy"], "max_workers": fewer}}}
        return {**request, "workers": fewer}

    @staticmethod
    def _halved_kind(request):
        """The kind of the batch ``request`` in what a job keeps of a halving (FEWER): "knockouts" for
        the knockout matrix, "checks" for a batch of checks (a baseline's, a trial's, a
        comparison's alike: what a baseline that ran so many beside each other marked is then run
        beside no more by the comparisons after it). None for every other batch, which runs its
        checks one at a time and is never halved."""
        return {"knockouts": "knockouts", "_run_checks": "checks"}.get(request.get("function"))

    def _kept_fewer(self, request, state):
        """The number of checks at once the batch ``request`` is sent with instead of its own, by what
        the job keeps of a batch of its kind that had to be halved (``state``: the job's, FEWER);
        None where the job keeps none for that kind, or the batch runs no more than that anyway
        (it is then sent as it is)."""
        kept = state.get(FEWER)
        most = kept.get(self._halved_kind(request)) if isinstance(kept, dict) else None
        return most if type(most) is int and 0 < most < self._checks_at_once(request) else None

    def _keeps_fewer(self, request, fewer, state):
        """The batch ``request`` answered when it was sent once more with ``fewer`` checks at once
        (_with_fewer): the job keeps that number for its later batches of that kind (FEWER in its
        state, _kept_fewer), and the lower one where it kept one already (a batch that went out
        at the kept number and was halved again, or one of fewer checks). Returns ``state`` (the
        job's, as its caller read it) with the number.

        Written onto the state as it is read now, and only onto one of a job on nodes (its kind
        is slurm), as _had: a job that moved its checks to this machine meanwhile took the numbers
        it kept along (_taken_along), and what a batch that answers after the move learned is not
        written onto that state. A write that fails loses only what was learned: the next batch
        of the kind is ended and halved again, and tells it again."""
        kind = self._halved_kind(request)

        def with_number(value):
            kept = value.get(FEWER) if isinstance(value.get(FEWER), dict) else {}
            lower = min(fewer, kept[kind]) if type(kept.get(kind)) is int and kept[kind] > 0 else fewer
            return {**value, FEWER: {**kept, kind: lower}}
        saved = self._saved()
        if saved.get("kind") == "slurm":
            with contextlib.suppress(OSError):
                _save(self.directory / STATE, with_number(saved))
        return with_number(state)

    def _with_fewer(self, request, ended, sent, asked=None):
        """The node's answer to the batch ``request`` when it is sent once more with half the checks
        at once, after the scheduler ended it for its memory (``ended``: that error), and that
        number: (answer, checks at once). ``sent`` sends a request for a memory (_one);
        ``asked``: the memory the batch asked for where that was not its own (a batch that went
        out with the number the job keeps: _one).

        The second request asks for the memory the first one had (the batch's own, or that of the
        allocation that stayed and took it, which is the error's), and not for what half the
        checks would ask for by themselves: fewer checks in the same memory is what may pass. The
        job is told before it goes out ("halved": told), so its record says that the batch ran
        twice and why. A batch that answers the second time is the batch: its answer is returned,
        and the job keeps the number for its later batches of that kind (_one, _keeps_fewer).

        One more request, and no ladder. Where the second one is ended for its memory too, the
        error says both numbers of checks at once. Where the batch ran its checks one at a time
        (_checks_at_once), nothing can be halved and the error is raised at once, with that said.
        Any other end of the second request is raised as it is, and keeps that the batch had been
        ended for its memory before (``after_memory``: the megabytes, the first number and the
        halved one, as the "halved" event names them): the job is not moved to this machine for
        it either (for_memory, fall_back), and what its owner is told says both things."""
        first = self._checks_at_once(request)
        memory = getattr(ended, "memory", None) or asked or self._memory(request)
        if first < 2:
            raise self._held_too_much(memory, getattr(ended, "folder", None), (first,)) from ended
        fewer = first // 2
        with _LOCK:
            tell = _TOLD.get(str(self.directory))
        if tell is not None:
            arguments = request.get("arguments") or {}
            tell("halved", function=request.get("function"), checks=len(arguments.get("checks") or ()), memory_mb=memory,
                 at_once=first, fewer=fewer)
        try:
            return sent(self._fewer(request, fewer), memory), fewer
        except CheckExecutorUnavailable as again:
            if again.cause != OUT_OF_MEMORY:
                again.after_memory = {"memory_mb": memory, "at_once": first, "fewer": fewer}
                raise
            raise self._held_too_much(getattr(again, "memory", None) or memory, getattr(again, "folder", None),
                                      (first, fewer)) from again

    def _saved(self):
        """The job's saved decision on where its checks run (STATE); {} when there is none to read."""
        try:
            value = json.loads((self.directory / STATE).read_text())
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def _partition_minutes(self, apart=False):
        """The time limit of the partition the job's batches go to (``apart``: of the one for its
        batches that ask for GPUs), as it was read when the job settled where its checks run; None
        when the scheduler named none."""
        value = self._saved().get("gpu_time_limit_minutes" if apart else "time_limit_minutes")
        return value if type(value) is int and value > 0 else None

    def _declaring(self, request):
        """The checks of the batch ``request`` that it runs and that declare GPUs, in the batch's
        order. A knockout matrix names its checks and knocks out only those that passed when the
        baseline observed them and were light there (its ``results`` and its ``policy``'s
        light_seconds, where the request holds them): a check that did not run there, failed or
        took longer is not run by the matrix either (leaf_test_validity._knockouts_here), so the
        matrix asks for nothing on its account. (A check that has no pair in the matrix's scope is
        not run by it either, and is still counted here.)"""
        arguments = request.get("arguments") or {}
        checks, results = arguments.get("checks"), arguments.get("results")
        if isinstance(checks, dict):
            policy = arguments.get("policy")
            light = policy.get("light_seconds") if isinstance(policy, dict) else None
            from .verification import weight_seconds  # the time the matrix reads a check's lightness from
            checks = [check for name, check in checks.items() if not isinstance(results, dict) or (
                isinstance(results.get(name), dict) and results[name].get("status") == "passed"
                and results[name].get("exit_code") == 0
                and (type(light) not in (int, float) or weight_seconds(results[name]) <= light))]
        return [check for check in checks if isinstance(check, dict) and type(check.get("gpus")) is int
                and check["gpus"] > 0] if isinstance(checks, list) else []

    def _needs(self, request, probe=False):
        """The most GPUs a check of the batch ``request`` declares, for a batch of the job's checks
        (a baseline's, a comparison's, a trial's, a knockout matrix): what makes it a batch that
        needs GPUs, which goes to the partition for those where the owner named one (_apart) and
        is held to the kind of node such batches run on (_own_kind). 0 for a batch none of whose
        checks declares any, for the probe, and for a performance measurement, whose files say
        which device they run on (_gpu_files)."""
        if probe or request.get("function") == "measure":
            return 0
        return max((check["gpus"] for check in self._declaring(request)), default=0)

    def _gpus(self, request, probe=False):
        """The GPUs a batch asks the scheduler for: what its checks and the owner's ``gpus`` make it
        ask for (_wanted) and, where that is any, no fewer than the least a batch that needs GPUs
        asks for on this site (the owner's ``gpu_minimum``). A partition whose every QOS gives a job
        whole nodes refuses a request for fewer GPUs than a node has (QOSMinGRES), so a check that
        declares the one GPU its command runs with would never get a batch there. A batch that
        asks for none asks for none with the setting too: it says nothing of where such batches go.
        A performance measurement on a GPU is then made on a node that gave it that many, the same
        number for every such measurement of the job."""
        wanted = self._wanted(request, probe)
        return max(wanted, self.settings.get("gpu_minimum", 0)) if wanted else 0

    def _least(self):
        """The fewest GPUs a batch of the job asks for where it asks for any: the owner's ``gpus``
        (which every batch asks for) or ``gpu_minimum``, whichever is more; 0 without either.
        Checks that declare no more than this make their batches ask for the same number,
        whatever each of them declares."""
        return max(self.settings.get("gpus", 0), self.settings.get("gpu_minimum", 0))

    def _wanted(self, request, probe=False):
        """The GPUs a batch asks for before the least of a site is applied (_gpus): the owner's
        ``gpus`` (for every batch), or as many
        as the batch's most demanding check declares. The probe asks for what a batch of checks
        that declare none asks for (the owner's ``gpus``): it goes where those go, and
        the node it reports is the kind of node they run on. (Before, it asked for the most any
        check of the manifest declares, so a job with one check that no node could give its GPUs
        never got past its probe.)

        A measurement of benchmark files that run on a GPU (_gpu_files) asks for one, whatever the
        owner's ``gpus`` is and whatever a check declares: every performance measurement on a GPU
        uses exactly one. A measurement of files that run on the processor asks for a GPU where
        the job is on nodes with GPUs, and may run where the job's checks run: the larger of the
        owner's ``gpus`` and one, where the job's one partition is one of GPU nodes (on_gpu_nodes;
        in a job that measures what the project declares, _declares). Such a benchmark is kept
        off the devices by its environment, which is the measurement's to set.

        A measurement of command claims that run on a GPU (performance_commands: the project's own
        benchmark command) asks for as many as the most demanding of them declares, on the one node
        every batch is."""
        least = self.settings.get("gpus", 0)
        if probe:
            return least
        if self._gpu_files(request):
            return max([1, *(item["check"].get("gpus", 0) for item in request["arguments"]["files"]
                             if isinstance(item, dict) and item.get("kind") == "command"
                             and isinstance(item.get("check"), dict))])
        declared = [check["gpus"] for check in self._declaring(request)]
        if request.get("function") != "measure":
            return max([least, *declared])
        if self._declares() and self.on_gpu_nodes():
            # A measurement of processor files. The command of a benchmark file can declare no GPU (it
            # is made from the command for a designed test, which carries none), so its checks say
            # nothing of where the job is. The job's own checks do: a job one of whose checks declares
            # a GPU was put on a partition of GPU nodes for it, which may take no job that asks for
            # none. One is what such a partition needs to be asked for. The most that a check declares
            # (eight, for one multi-GPU test) would hold eight devices that this benchmark never
            # touches, wait in the queue for them, and fit no allocation of the job's other checks.
            declared.append(1)
        return max([self.settings.get("gpus", 0), *declared])

    def on_gpu_nodes(self):
        """Whether the job's one partition is taken to be one of GPU nodes for a measurement of
        processor files (_gpus), which then asks for one GPU: the job names no partition of its
        own for the batches that need GPUs (gpu_partition), and a check of its configuration
        declares GPUs (its manifest's, or one of its owner's delivery checks). The rule is that
        measurement's, as it was before checks went by need, and no other batch's: a batch of
        checks that declare none asks for the owner's ``gpus`` and nothing more."""
        return not self.settings.get("gpu_partition") and any(
            check.get("gpus") for kind in ("behavior", "delivery") for check in declared_checks(self.config, kind))

    def _most(self, request, probe=False):
        """The check that declares the most GPUs among those the batch ``request`` asks its GPUs for
        (_declaring; none for the probe, which asks for no check's), and how many: (name,
        GPUs), the first in the batch's order where several declare as many; (None, 0) where none
        declares any."""
        declared = [] if probe else [(check.get("name"), check["gpus"]) for check in self._declaring(request)]
        return max(declared, key=lambda item: item[1], default=(None, 0))

    def asked(self, error, request, probe=False):
        """Put on ``error``, which kept the batch ``request`` from its answer, what the batch asked
        the scheduler for GPUs (``error.asked``), where it asked for any: ``gpus``, how many, and,
        where a check of the batch declares GPUs, ``check`` (the name of the one that declares the
        most) and ``declared`` (how many that is). A batch asks for as many GPUs as its most
        demanding check declares, so one check decides what the whole batch waits for, and the
        owner of a job that stops over such a batch is told which (execution names the check by
        its number in the job's record, never by its name). An error that says it already keeps
        what it says: the first batch that met the scheduler is the one that is told."""
        gpus = self._gpus(request, probe)
        if not gpus or getattr(error, "asked", None) is not None:
            return
        name, declared = self._most(request, probe)
        error.asked = {"gpus": gpus, **({"check": name, "declared": declared} if isinstance(name, str) else {})}

    def _declares(self):
        """Whether the job measures what the project itself declares (the owner's performance scope
        "declared", performance.scope). A job that measures every selected leaf, the earlier
        behaviour, and one whose configuration names no scope ask for a measurement what they
        asked: the owner's ``gpus`` and what its files' checks declare."""
        from . import performance
        return performance.scope(self.config) == "declared"

    @staticmethod
    def _gpu_files(request):
        """Whether the batch ``request`` is a performance measurement of benchmark files that run on a
        GPU: a ``measure`` one of whose files says device "gpu". A job that measures what the
        project declares sends the files of each device as a batch of their own
        (performance._batches); a job that measures every selected leaf names no device, and its
        measurements are batches like any other."""
        files = (request.get("arguments") or {}).get("files")
        return request.get("function") == "measure" and isinstance(files, list) and any(
            isinstance(item, dict) and item.get("device") == "gpu" for item in files)

    def _stay(self, request, probe=False):
        """How long the allocation of the batch ``request`` waits for the job's next batch, in
        seconds: the owner's ``keep_alive`` (0: every batch a scheduler job of its own, as the
        probe always is). Never longer than GPU_STAY for a measurement that asks for GPUs
        (_measuring), whose allocation is ended as soon as the measurement has answered unless
        another one follows at once (_unreached)."""
        keep = 0 if probe else self.settings.get("keep_alive", KEEP_ALIVE)
        return min(keep, GPU_STAY) if keep and not probe and self._measuring(request) else keep

    def _measuring(self, request):
        """Whether an allocation started for the batch ``request`` is one for a performance
        measurement with GPUs in its hands, which does not wait for the job's next batch: a
        ``measure`` that asks for some (_gpus), in a job that measures what the project declares
        (_declares). In a job that measures every selected leaf, and in one whose configuration
        names no scope, the allocation of a measurement lives as it did: it stays for keep_alive
        and takes the job's next batch, with the owner's ``gpus`` or without."""
        return request.get("function") == "measure" and self._declares() and self._gpus(request) > 0

    def _apart(self, request):
        """Whether the batch ``request`` goes to the partition the owner named for the batches that
        need GPUs (gpu_partition) and not to the job's own: a batch of the job's checks one of
        which declares GPUs (_needs), and a performance measurement of files that run on a GPU
        (_gpu_files). Every other batch goes to the job's partition: checks that declare no GPU,
        whatever the owner's ``gpus`` asks for them, and a measurement of processor files.
        Without the setting no batch goes anywhere else."""
        return bool(self.settings.get("gpu_partition") and (self._gpu_files(request) or self._needs(request)))

    def _own_kind(self, request):
        """Whether the batch ``request`` is held to a kind of node of its own (the state's
        ``gpu_node``, with ``gpu_avoid``) and not to the probe's: a batch that goes to the
        partition for the batches that need GPUs (_apart), and a batch of checks that declare
        GPUs wherever it goes. The probe asked for no GPU of a check's, so what its node says of
        itself names no GPU model, and on a partition of mixed nodes it may be another kind of
        machine than the one that has the GPUs: such batches are held to what the first of them
        that ran said its node is."""
        return self._apart(request) or self._needs(request) > 0

    def _expected(self, function, seconds, arguments):
        """What a batch of checks (``_run_checks``) is expected to take, in seconds, by what the job
        has timed: ``seconds``, its bound, in the proportion of what the checks are expected to
        take to what they may take. A check counts with what it took when a baseline of the job
        measured it (remember). One no baseline measured counts with what it took when it passed
        in a batch of the job (_timed), or else with what the checks the job has timed typically
        took (the median of both), and with UNMEASURED_SECONDS at least: never with its limit,
        which claims hours for a batch of minutes (see the module docstring). No check counts with
        more than its limit. None for any other batch and for a job that has timed nothing yet:
        such a batch asks for its bound."""
        with _LOCK:
            took = dict(_MEASURED.get(str(self.directory)) or {})
            timed = dict(_times(self.directory))
        checks = arguments.get("checks")
        known = {**timed, **took}
        if function != "_run_checks" or not known or not isinstance(checks, list):
            return None
        typical = statistics.median(known.values())
        limits, most, expected = arguments.get("timeouts") or {}, 0.0, 0.0
        for check in checks:
            name, limit = check["name"], limits.get(check["name"], check["timeout"])
            most += limit
            expected += min(limit, took[name] if name in took else max(UNMEASURED_SECONDS, timed.get(name, typical)))
        return seconds * expected / most if most > 0 else None

    def _staging(self, function, seconds, arguments):
        """What the runs of a batch of checks are expected to spend outside their commands, in
        seconds: 0.0 for any other batch (only BY_NEED's are bounded by their checks' limits) and for
        a job that has measured no such time. A check counts with what its newest run that
        passed on a node spent (_timed), else with what a baseline of the job measured for it
        (remember), else with what the job's checks typically spent (the median of both): it is a
        property of where the checks run (an install that is lent to each check's tree) more than
        of the check, so a freshly designed test costs what the others did, and what the place
        showed last is what holds (a first lend on a cold node, or a kind of node the job has left,
        says little of the next batch: the other way round than for a check's own time, where the
        baseline's stands). Each counts once for every time the batch may run it: ``seconds`` is
        its checks' limits taken that many times. A run counts with nothing under STAGING_FLOOR
        (for each check: the edge of that is said at the constant) and with STAGING_MOST at most,
        and a time above STAGING_SANE is no measurement.

        Before, this time was in no batch's request. Where a check's limit is short and its
        staging long (a designed test of a minute whose install took eight minutes to lend), the
        batch asked for the most its commands may take, ran past it and was not sent again: it had
        asked for the most."""
        checks = arguments.get("checks")
        if function not in BY_NEED or not isinstance(checks, list) or not checks:
            return 0.0
        with _LOCK:
            staged = {**(_STAGED.get(str(self.directory)) or {}), **_times(self.directory, _STAGING, STAGING)}
        staged = {name: spent for name, spent in staged.items() if spent <= STAGING_SANE}
        if not staged:
            return 0.0
        typical, limits = statistics.median(staged.values()), arguments.get("timeouts") or {}

        def counted(spent):
            return 0.0 if spent < STAGING_FLOOR else min(spent, STAGING_MOST)
        most = sum(limits.get(check["name"], check["timeout"]) for check in checks)
        runs = max(1.0, seconds / most) if most > 0 else 1.0
        return runs * sum(counted(staged.get(check["name"], typical)) for check in checks)

    def _guessed(self, arguments):
        """Whether what a batch of checks is expected to take (_expected) holds a guess: a check among
        them that no baseline of the job measured, which counts with an expectation and not with
        what it took here."""
        with _LOCK:
            took = _MEASURED.get(str(self.directory)) or {}
        return any(check["name"] not in took for check in arguments.get("checks") or [])

    def _given(self, seconds, measured, guessed, minutes=None):
        """The minutes a batch is given to run in on a node. ``minutes``: what the batch's own
        allocation asked the scheduler for; None for a batch that an allocation which waited took.

        A batch that asked by a measurement is given the time it asked for, as it was. One that
        asked by a guess (``guessed``) is not ended at the guess: the guess decides what the
        batch asks for and whether an allocation that waits takes it, and the batch then runs
        for what its allocation has, never longer than its checks may take together (its bound).
        Only the scheduler ends it before that, when the allocation's time is over, and it is
        then sent again for the most (call). Ended at the guess, a fresh test that was slower
        than expected lost its run in an allocation that had hours left, and queued for one of
        four hours."""
        if not guessed:
            return self._minutes(seconds, measured)
        most = self._minutes(seconds)
        return most if minutes is None else min(minutes, most)

    def _run_limit(self, seconds, measured, guessed, minutes=None):
        """How long this machine waits for a batch that a node runs, in seconds, before it takes the
        batch to have run past its time (_RanOut): what the batch is given (_given) and two minutes."""
        return 60 * self._given(seconds, measured, guessed, minutes) + 120

    def _minutes(self, seconds, measured=None, own=False):
        """The minutes a batch that may take ``seconds`` asks the scheduler for: the owner's
        ``time_minutes``, else its bound and five minutes, at most MAX_BATCH_MINUTES; with
        ``measured`` (what its checks took before, in seconds) MEASURED_FACTOR times that and
        MEASURED_MARGIN minutes when that is less. ``own``: what the batch itself needs, whatever
        the owner's ``time_minutes`` says."""
        if self.settings.get("time_minutes") and not own:
            return self.settings["time_minutes"]
        most = min(MAX_BATCH_MINUTES, max(5, math.ceil(seconds / 60) + 5))
        if measured is None:
            return most
        return min(most, max(5, math.ceil(MEASURED_FACTOR * max(0.0, measured) / 60) + MEASURED_MARGIN))

    def batch_seconds(self, seconds, measured=None):
        """How long the scheduler lets a batch that may take ``seconds`` (and, by what was measured,
        ``measured``) run before it ends it."""
        return 60 * self._minutes(seconds, measured)

    def _pool(self, request):
        """How many leaves a knockout matrix of the job knocks out at once (the policy's
        max_workers), for a batch that is the matrix, or the checks of a baseline with leaf test
        validation, whose matrix follows on the same allocation; 1 for any other batch."""
        arguments = request.get("arguments") or {}
        if request.get("function") == "knockouts":
            policy = arguments.get("policy")
        elif request.get("function") == "_run_checks" and arguments.get("repeat_light"):
            policy = self.config.get("check_validation")
        else:
            return 1
        workers = (policy or {}).get("max_workers")
        return workers if type(workers) is int and workers > 0 else 1

    def matrix_pool(self, policy):
        """How many leaves a knockout matrix of the job knocks out at once on a node, for what the
        matrix is expected to take (leaf_test_validity.matrix_seconds): the policy's max_workers,
        and no more than the CPUs its owner asked for (``cpus``), which decide alone what a batch
        gets (_cpus)."""
        return max(1, min(policy["max_workers"], self.settings.get("cpus") or policy["max_workers"]))

    def _widens(self):
        """Whether the job is one of parallel mode with widen (execution._widens, of its strategy)."""
        strategy = self.config.get("strategy")
        if not isinstance(strategy, dict):
            return False
        from .execution import _widens
        return _widens(strategy)

    def _at_once(self, request=None):
        """How many checks the job is set to run beside each other on a node at most, in any of its
        batches: its checks in their copies (the job's ``workers``, the owner's or what a job in
        parallel mode was configured with; in such a job the owner's ``cpus`` where it names no
        workers, which a node then counts; one otherwise) or the leaves of its knockout matrix
        (the policy's max_workers, and no more than the owner's ``cpus``, as matrix_pool),
        whichever is more. ``request``: a batch whose own pool counts too (_pool: a matrix that
        is given a policy of its own). The owner's ``cpus`` in a job without the mode count for
        nothing here, though a node runs as many checks at once as it was allocated: they are
        also what a build is given, and what such a job asked for is kept.

        The same for every batch of the job. Before, each batch counted for itself: the probe
        asked by the workers and the baseline by the pool, so a site that gives 32 GB and not 64
        took the probe and refused the first baseline; and a comparison's batch beside the
        owner's ``cpus`` had half the memory of the baseline it is compared with, for the same
        sixteen checks at once."""
        cpus, policy = self.settings.get("cpus"), self.config.get("check_validation")
        pool = policy.get("max_workers") if isinstance(policy, dict) else None
        pool = max(pool if type(pool) is int and pool > 0 else 1, self._pool(request) if request else 1)
        checks = self.settings.get("workers") or (cpus if self._widens() else None) or 1
        return max(checks, min(pool, cpus or pool))

    def _memory(self, request=None):
        """The megabytes of memory a batch asks the scheduler for: the owner's ``memory_mb`` as it
        is, else DEFAULT_MEMORY_MB, and MEMORY_PER_CHECK_MB for each check where the job runs so
        many at once (_at_once) that that is more, MEMORY_CHECKS of them at most. Before, every
        batch asked for the 32 GB, also one that runs sixteen checks at once."""
        return self.settings.get("memory_mb") or max(
            DEFAULT_MEMORY_MB, MEMORY_PER_CHECK_MB * min(MEMORY_CHECKS, self._at_once(request)))

    def _cpus(self, request):
        """The CPUs a batch asks for: the owner's ``cpus``, else as many as its checks run at once
        (``workers``) and as its knockout pool has threads (_pool). A measurement of command claims
        that declare processors (performance_commands: ``cpus``, the processors every run of the
        claim is confined to) asks for no fewer than the most one of them declares: before, the
        number came from this setting alone, whatever the benchmark's threads."""
        asked = self.settings.get("cpus") or max(self.settings.get("workers", 1), self._pool(request))
        files = (request.get("arguments") or {}).get("files") if request.get("function") == "measure" else None
        return max([asked, *(item["cpus"] for item in files or () if isinstance(item, dict) and type(item.get("cpus")) is int)])

    def _submit(self, request, seconds, probe=False, measured=None, guessed=False, memory=None):
        """The answer of a node to ``request`` (``memory``: the megabytes it asks for where they are
        not its own, _submit_once). A batch (not the probe) names the kind of node the
        job's checks run on (its state's ``node``: the probe's, until the job moved): a node of
        another kind runs nothing of it and says so (check_worker), and the batch is sent again,
        without that node, OTHER_NODE_TRIES times at most. The nodes that answered so are left
        out of the job's later batches too (the job's state, ``avoid``).

        All of that is an attempt beside the job's own request, never instead of it. A submission
        that leaves such nodes out asks for less than the owner did: when the scheduler does not
        take it, or does not start it within the time the probe had in the queue, the attempts
        are over. In a job that has no baseline yet the batch then runs nowhere: the job settles
        on the kind of the nodes that answered and observes again (_move, NodeKindMoved). In any
        other the batch goes out once more as the job's own request, with what the owner left
        out and nothing else, and runs where that lands, as every batch did before: the job's
        next observation says so when the node is of another kind.

        With allocations that stay (keep_alive) the batch does not depend on that request being
        started again: the first allocation that landed on another kind is not ended. It waits
        as it would for the job's next batch, while the attempts take no longer than it waits,
        and takes the job's own request, which is asked of it first. It is ended once a node of
        the probe's kind took the batch. Without such allocations (keep_alive 0) the batch's own
        scheduler job is over when its node has answered, and the job's own request has to be
        started again: only then, when it is not, the job stops where it would have run before.

        A batch that needs GPUs (_own_kind: one that goes to the partition of its own, and a
        batch of checks that declare GPUs wherever it goes) is held to the kind of node the first
        one that ran said it was (the state's ``gpu_node``, with ``gpu_avoid`` for the nodes it
        leaves out), never to the probe's: those machines may be another kind. Until one has
        run, nothing is expected of its node."""
        state = self._saved()
        apart = not probe and self._apart(request)
        own = not probe and self._own_kind(request)
        kind_of, left_out = ("gpu_node", "gpu_avoid") if own else ("node", "avoid")
        expected = None if probe else _node_identity(state.get(kind_of))
        if own and not apart and expected is None and (_node_identity(state.get("node")) or {}).get("gpu"):
            # No batch of checks that declare GPUs has said yet what kind of node such batches run on, and the
            # probe's node names GPU models: the probe was given GPUs on the partition this batch goes to (the
            # owner's ``gpus``; a job that settled before checks went by need asked for its checks' GPUs).
            # The batch is held to that kind, as such a job's batches were, and not to none.
            expected = _node_identity(state.get("node"))
        avoid = [name for name in state.get(left_out) or [] if isinstance(name, str) and _NAME.match(name)]
        keep = self._stay(request, probe)
        held = None  # the allocation of another kind that waits for the batch: (its folder, its scheduler job)
        others = []  # the nodes of another kind that answered: (what each says it is, its name), in order
        for _ in range(OTHER_NODE_TRIES if expected else 0):
            # Each attempt asks the waiting allocation first (it answers again and waits on), so from
            # then on it stays for its keep_alive: an attempt may queue for less than that.
            queue = None if held is None else keep - HOLD_MARGIN
            if queue is not None and queue <= 0:
                break
            try:
                answer = self._submit_once({**request, "node": expected}, seconds, probe, avoid, hold=held is None,
                                           queue=queue, measured=measured, guessed=guessed, memory=memory)
            except _NotStarted as unstarted:
                if not avoid and held is None:
                    raise  # the job's own request, and nothing waits for the batch: as it always was
                # An attempt whose submission got no answer ends the attempts like one the scheduler did
                # not take only when nothing of it can be alive (_Unanswered). Otherwise the job's own
                # request does not go out beside it.
                if isinstance(unstarted, _Unanswered) and not (unstarted.absent and unstarted.cancelled):
                    raise
                break
            if not (isinstance(answer, dict) and answer.get("other_node")):
                if held is not None:  # a node of the probe's kind took the batch: the other one is not needed
                    self._ended(held[0], self._cancel(held[1]))
                return answer
            held = held or answer.get("held")
            host = answer.get("host")
            others.append((_node_identity(answer.get("node")), host))
            if isinstance(host, str) and _NAME.match(host) and host not in avoid:
                avoid.append(host)
                _save(self.directory / STATE, {**state, left_out: avoid})
        if others:
            self._move(state, expected, others, held, request.get("function"), apart, own)
        return self._submit_once(request, seconds, probe, measured=measured, guessed=guessed, memory=memory)

    def _move(self, state, expected, others, held, function, apart=False, own=False):
        """In a job that has no baseline yet (first_baseline), settle on the kind of node a batch
        landed on when it reached none of the kind the job expected, and raise NodeKindMoved: the
        batch ran nowhere, and what observed the old kind observes again. Returns, having done
        nothing, where the kind binds: the job has a baseline, it moved KIND_MOVES times already,
        or no node that answered said what it is.

        ``others``: what the nodes that answered say they are, in the order of the batch's
        submissions. The job takes the kind most of them named, and the first of those on a tie:
        with allocations that stay, the first one waits for the batch (``held``) and takes it at
        once when the capture is made again. One that waits on any other kind is ended. The
        nodes the job had left out are forgotten, as whenever its kind changes (call): they may
        be nodes of the kind it is on now. ``own``: the batch is held to the kind of node of the
        batches that need GPUs, and that is the kind that moves (_submit); ``apart``: it went to
        the partition of its own, which the record names."""
        with _LOCK:
            unbound = _UNBOUND.get(str(self.directory))
        moves = node_moves(self.config)
        kinds = [None if kind is None else kind if kind.get("gpu") or not expected.get("gpu")
                 else {**kind, "gpu": expected["gpu"]}  # a batch that was given no GPU says nothing about the node's
                 for kind, _ in others]
        named = [kind for kind in kinds if kind is not None]
        if not unbound or len(moves) >= KIND_MOVES or not named:
            return
        chosen = max(named, key=named.count)
        if held is not None and kinds[0] != chosen:
            self._ended(held[0], self._cancel(held[1]))  # it waits on a kind no batch of this job is for now
        record = {"from": expected, "to": chosen, "batch": function, "submissions": len(others),
                  "nodes": [host for _, host in others if isinstance(host, str) and _NAME.match(host)],
                  "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "reason": "No node of the kind the job expected took the batch in " + str(len(others))
                            + (" submissions" if len(others) != 1 else " submission") + ", and the job had no "
                            "baseline yet: nothing ran, and the job expects the kind it landed on from here on.",
                  **({"partition": self.settings["gpu_partition"]} if apart else {})}
        kind_of, left_out = ("gpu_node", "gpu_avoid") if own else ("node", "avoid")
        _save(self.directory / STATE, {**{name: value for name, value in state.items() if name != left_out},
                                       kind_of: chosen, "node_moves": [*moves, record]})
        raise NodeKindMoved(record)

    def _submit_once(self, request, seconds, probe=False, avoid=(), hold=False, queue=None, measured=None, guessed=False,
                     memory=None):
        """One submission of ``request``. ``avoid`` names nodes of another kind to leave out beside
        the owner's own (_submit); such a submission waits in the queue as long as the probe may,
        and never longer than ``queue`` seconds. ``memory``: the megabytes the batch asks for
        where they are not what it would ask for itself (a batch that is sent once more with fewer
        checks at once asks for what the first one had: _with_fewer). ``hold``: an allocation that stays and answers
        that it is of another kind is not ended; the answer names it (``held``). ``measured``: what
        the batch is expected to take by measurement (call); ``guessed``: that expectation holds a
        guess for a check never measured, which does not end the batch while it runs (_run_limit).

        A submission is one batch: a folder and a name of its own (_batch). One the scheduler did
        not answer, and of whose name it then said it has no job (_Unanswered), is sent again as
        another batch once its name was cancelled, SUBMISSIONS times in all, after RESUBMIT_SECONDS
        and then three times that. Only the job's own request is: a submission beside it (``avoid``,
        ``queue``) that the scheduler did not take ends the attempts, as it did (_submit). And only
        when the scheduler said that it has no job of the name and took the cancel by it: nothing of
        the earlier batch is alive then, so a request that may have been taken is never alive twice.
        Where it did not answer that question, or showed several jobs, one may be running, and the
        batch ends there. A refusal the scheduler states is raised at once. Where the message that
        left a submission open also said that the longer time of an allocation that stays is not
        allowed, the next submission asks for the batch's own time: the second request such an
        answer always got, made once nothing of the first can be alive."""
        self.reap()
        # The node gets the GPUs the owner set, or as many as the batch's most demanding check declares (_gpus).
        checks = [] if probe else request.get("arguments", {}).get("checks", [])
        gpus = self._gpus(request, probe)
        apart = not probe and self._apart(request)  # a batch that goes to the partition of its own
        # The environment the job's checks inherit here (runtime_guard.inherited): a worker's own, and a
        # worker's as well when its owner calls a tool by hand, never the owner's shell, whose checks on
        # this machine do not see it either. Tokens included: its owner's alone, and gone when the batch
        # has ended. Without what a worker carries for the scheduler's commands (CARRIED), run here only.
        from . import runtime_guard
        cpus, needed = self._cpus(request), self._minutes(seconds, measured)
        memory = memory or self._memory(request)
        # A batch of checks that goes to the partition for the batches that need GPUs asks for no longer than
        # that partition lets a job run, and for the owner's time_minutes where that is less: what its checks
        # may take together is a bound (a baseline's bound counts every check's whole timeout several times),
        # not what they take. Only a measurement that itself needs longer is not sent (_batch).
        fits = self._partition_minutes(True) if apart and request.get("function") != "measure" else None
        if fits:
            needed = min(needed, fits)
        # How many checks run at once on the node: the owner's ``workers``, else the allocation's CPUs where
        # the owner set ``cpus`` (None: the node counts them), else one. CPUs asked for a knockout pool alone
        # leave the checks running one at a time, as they did on the one CPU a batch asked for before. A batch
        # that is sent once more with fewer checks at once names that number itself (_fewer).
        request = {**request, "environment": {name: value for name, value in runtime_guard.inherited().items()
                                              if name != CARRIED},
                   "workers": request["workers"] if type(request.get("workers")) is int
                   else self.settings.get("workers") or (None if self.settings.get("cpus") else 1),
                   # What an allocation that stays is asked to have left for it: the time it asks the scheduler for.
                   "needs_seconds": min(seconds, 60 * needed) if measured is not None or fits else seconds}
        keep = self._stay(request, probe)
        if keep:
            # An allocation that still waits for this job's next batch takes it, without the queue.
            for server in self._servers(gpus, cpus, apart, exact=self._gpu_files(request), memory=memory):
                answer = self._send(server, request, seconds, measured, guessed)
                if answer is not None:
                    if request.get("function") == "measure" and self._for_measurement(server[0]) and not _unreached(answer):
                        # The measurement is done, and this allocation was started for one, with GPUs in
                        # its hands: it is ended now, and its folder goes (GPU_STAY). A cancel that is not
                        # taken leaves it to end by itself, within that stay. An allocation of the job's
                        # checks that took the measurement stays as it was.
                        if self._cancel(server[1]):
                            self._ended(server[0], True)
                            shutil.rmtree(server[0], ignore_errors=True)
                    return answer
        count = 0 if probe else len(checks)  # how many checks the batch holds, for what is told of it
        short = False  # a submission that got no answer was also told that the longer time is not allowed
        for sent in range(1, SUBMISSIONS + 1):
            try:
                return self._batch(request, seconds, probe, avoid, hold, queue, measured, guessed, gpus, cpus, needed, count,
                                   sent, short, memory)
            except _Unanswered as unanswered:
                own = not avoid and queue is None  # the job's own request: the one that is sent again
                if not (own and unanswered.absent and unanswered.cancelled):
                    raise
                if sent == SUBMISSIONS:
                    unanswered.args = (str(unanswered) + " (so it went in each of its " + str(SUBMISSIONS)
                                       + " submissions, each a batch of its own)",)
                    raise
                wait = RESUBMIT_SECONDS * 3 ** (sent - 1)
                short = short or unanswered.short  # the next one asks for the batch's own time (_batch)
                with _LOCK:
                    tell = _TOLD.get(str(self.directory))
                if tell is not None:  # the job's record then shows one batch submitted twice: it says why (told)
                    tell("resubmitted", function=request["function"], checks=count, name=unanswered.batch, after=wait,
                         submission=sent + 1, submissions=SUBMISSIONS)
                self.sleep(wait)

    def _sent(self, argv, mine, tell, request, count, name):
        """The scheduler's answer to the submission ``argv`` of the batch called ``name``, asked again
        while the client fails before it asks the scheduler anything (asked_again): nothing of the
        batch was sent then, so it is the same batch, under the same name, that is submitted, and
        there is nothing to look for or to cancel first. ``mine``: the owner's names in the request."""
        return asked_again(self.command, argv, self.sleep, tell, mine, function=request["function"], checks=count, name=name)

    def _batch(self, request, seconds, probe, avoid, hold, queue, measured, guessed, gpus, cpus, needed, count, number=1,
               short=False, memory=None):
        """One batch for ``request`` (as _submit_once has completed it): a folder and a name of its
        own, one request to the scheduler, the wait for its start and its answer. ``gpus``, ``cpus``
        and ``needed`` (minutes) are what it asks for, ``count`` how many checks it holds,
        ``number`` which submission of the request it is; the rest as for _submit_once. ``short``:
        an earlier submission of the request was told that the longer time of an allocation that
        stays is not allowed, in a message that also left that submission open; this one asks for
        the batch's own time, as the second request after such an answer does.

        The scheduler's answer to the submission decides what follows. A job id: the batch waits
        for its node. A refusal it states (an invalid account, partition or QOS, a limit): raised
        at once (_NotStarted), except the one for a longer time than the batch itself needs, which
        is asked once more for the batch's own. No answer (_unanswered: the command ran into its
        limit, the message did not get through, no job id came back): the scheduler may have taken
        the batch all the same, so it is asked for a job of the batch's name (_reconciled). The
        one it shows is this batch, which goes on as after an answer; where it shows none,
        _Unanswered is raised.

        However the wait ends without the batch's answer, the batch is cancelled: by its id, or by
        its name when the id never became known. Where it is closed that way while its submission
        was still open (no answer, or an interrupt while the scheduler was asked), the cancel may
        have come before the scheduler knew the job: the record says so (``unanswered``), and reap
        asks by the name once more."""
        keep = self._stay(request, probe)
        apart = not probe and self._apart(request)  # a batch that needs GPUs, where those have a partition of their own
        partition = self.settings["gpu_partition"] if apart else self.settings.get("partition")
        most = self._partition_minutes(True) if apart else None
        if most:
            # What that partition lets a job run bounds what is asked of it. A measurement that itself
            # needs longer is not sent: the scheduler would refuse it, or keep it in the queue for
            # good. Nothing was asked of the scheduler. The owner's time_minutes is for the job's own
            # partition and no reason not to send: where it is more than this limit, the limit is asked for.
            # A batch of checks is always sent, for this limit at most: the time its checks may take
            # together is no measure of what they need, and it runs out of its time like any batch
            # where they do need longer. (Review F-4: such a batch was not sent, which stopped the job
            # with the checks that need no GPU unrun behind it, whatever the owner's time_minutes said.)
            own = self._minutes(seconds, measured, own=True)
            if own > most and request.get("function") == "measure":
                raise _NotStarted("the measurement was not sent: it needs " + str(own) + " minutes, and partition "
                                  + partition + " lets a job run " + str(most), cause=NOT_SENT)
            needed = min(needed, most)
        batch = self.directory / BATCHES / uuid.uuid4().hex
        name = "nanolize-checks-" + batch.name  # unique: a batch is found by it when its id never became known
        python = self.settings.get("python", sys.executable)
        # An allocation that stays asks for twice its first batch's time, so the next ones fit, and
        # never for more than its partition lets a job run (read once, when the job settled where
        # its checks run): a longer request would be refused, or wait in the queue for good.
        minutes = needed if not keep or self.settings.get("time_minutes") or short else max(needed, min(
            MAX_BATCH_MINUTES, 2 * needed + math.ceil(keep / 60), self._partition_minutes(apart) or MAX_BATCH_MINUTES))
        argv = ["sbatch", "--parsable", "--export=NIL", "--job-name=" + name,
                "--chdir=" + str(batch), "--output=" + str(batch / "batch.log"), "--error=" + str(batch / "batch.log"),
                "--nodes=1", "--ntasks=1", "--cpus-per-task=" + str(cpus)]
        # Where it goes: the job's partition and QOS, or, for a batch that needs GPUs where the
        # owner named a partition for those, that partition and its QOS (gpu_qos, else the job's). The
        # features and the one node the owner named (constraint, nodelist) are the job's own
        # partition's: a batch of the other one is not asked to have them.
        named = {**self.settings, "partition": partition}
        if apart:
            named = {**named, "qos": self.settings.get("gpu_qos") or self.settings.get("qos"), "constraint": None,
                     "nodelist": None}
        for option in ("partition", "account", "qos", "constraint", "nodelist"):
            if named.get(option):
                argv.append("--" + option + "=" + named[option])
        left_out = ",".join([*filter(None, [self.settings.get("exclude")]), *avoid])  # the owner's, and other kinds of node
        if left_out:
            argv.append("--exclude=" + left_out)
        # Always stated (the probe's too, which goes where the batches will go): the owner's, else what the
        # batch runs at once asks for (_memory).
        memory = memory or self._memory(request)
        argv.append("--mem=" + str(memory) + "M")
        if gpus:
            argv.append(gpu_option(self.settings, gpus))
        script = batch / "batch.sh"

        def written(minutes):
            """The batch script for an allocation of ``minutes``, and the command that submits it."""
            # The node finds this package by path, not by PYTHONPATH: the environment is the checks', as it is here.
            launch = ("import sys; sys.path.insert(0, " + repr(str(Path(__file__).resolve().parent.parent))
                      + "); from nanolize.check_worker import main, serve; "
                      + ("serve(sys.argv[1:])" if keep else "main(sys.argv[1:])"))
            try:
                script.write_text("\n".join([
                    "#!/bin/sh", "set -eu",
                    "exec " + shlex.quote(python) + " -B -c " + shlex.quote(launch) + " " + shlex.quote(str(batch))
                    + ((" " + str(keep) + " " + str(60 * minutes)) if keep else ""), ""]))
                script.chmod(0o700)
            except OSError as error:
                raise CheckExecutorUnavailable("the batch could not be written: " + type(error).__name__) from error
            return [*argv, "--time=" + str(minutes), str(script)]

        measuring = bool(keep) and self._measuring(request)  # an allocation for a measurement, with GPUs in its hands
        record = {"name": name, "pid": os.getpid(), "host": socket.gethostname(),
                  **({"serving": True, "gpus": gpus, "cpus": cpus, "memory_mb": memory} if keep else {}),
                  **({"gpu_partition": partition} if apart else {}),  # which batches an allocation there takes (_servers)
                  **({"measurement": True} if measuring else {})}  # it ends when its measurement has answered (GPU_STAY)
        job, settled, finished = None, True, False  # settled: the scheduler holds nothing of this batch
        released = False  # an allocation that would have stayed was ended once its batch had answered (GPU_STAY)
        asked, stated = False, False  # the scheduler was asked to take the batch; it answered what became of it
        timed = False  # a submission that was left open was also told that the time it asked for is not allowed
        # The owner's own names in the request: a refusal repeats them, and they are no word of the scheduler's.
        mine = [self.settings.get(option) for option in ("partition", "account", "qos", "gpu_partition", "gpu_qos",
                                                         "constraint", "nodelist", "exclude")]
        # Waited for from before its record exists: a reap of this process never takes it for a batch nobody waits for.
        _WAITING.add(batch.name)
        try:
            try:
                batch.mkdir(mode=0o700, parents=True)
                with os.fdopen(os.open(batch / "request.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
                    stream.write(json.dumps(request))
                submission = written(minutes)
                # On record before the scheduler is asked: a submission that is interrupted is found by its name.
                _save(batch / "job.json", record)
            except OSError as error:
                raise CheckExecutorUnavailable("the batch could not be written: " + type(error).__name__) from error
            settled = False
            with _LOCK:
                tell = _TOLD.get(str(self.directory))
            unanswered = None  # what a submission said that leaves open whether the scheduler took it
            try:
                asked = True
                try:
                    job = self._sent(submission, mine, tell, request, count, name).strip().split(";", 1)[0]
                except RuntimeError as error:
                    # Only an answer is a refusal of the time: what leaves the submission open is looked
                    # for by the batch's name first (below), whatever else its message holds. A client that
                    # never asked the scheduler got no answer either, whatever a site's notice before its
                    # lines says of a QOS or a policy: it was started as often as it is, and ends here.
                    if (getattr(error, "client_tries", None) or minutes == needed or _unanswered(error, mine)
                            or not _TIME_REFUSED.search(str(error))):
                        raise
                    # The scheduler answered that the time asked for is not allowed, so it took
                    # nothing. This allocation asked for more than its batch needs, so that the next
                    # ones fit, and a limit the partition does not show (an account's, a QOS's) may
                    # be what refused it: it asks once more, for the batch's own time. Only after
                    # that answer: a request that may have been taken is never sent twice.
                    minutes = needed
                    job = self._sent(written(minutes), mine, tell, request, count, name).strip().split(";", 1)[0]
            except CheckExecutorUnavailable:
                stated = True  # the first request was refused for its time, and the second was never sent
                raise  # the script could not be written for the second request
            except RuntimeError as error:
                job = None
                if not _unanswered(error, mine):
                    # The scheduler's answer, and it took nothing (or a command that never started and
                    # asked it nothing). The batch is cancelled by its name all the same (below), as
                    # every submission that failed is. Only what is known to be a refusal is called
                    # one: a failure in other words has no cause, and is told as what was said.
                    stated = True
                    tries = getattr(error, "client_tries", None)
                    if tries:
                        # Never sent: the scheduler refused nothing, whatever words the client's lines hold.
                        raise _NotStarted("the batch could not be submitted: the scheduler's client failed before it "
                                          "asked the scheduler, each of the " + str(tries) + " times it was started "
                                          "over " + str(int(CLIENT_SECONDS * (3 ** (tries - 1) - 1) / 2)) + " s ("
                                          + _client_said(error) + ")") from error
                    raise _NotStarted("the batch could not be submitted: " + _said(error),
                                      cause=REFUSED if _refused(error) else None) from error
                unanswered = _said(error)
                # The message says both: that the longer time is not allowed, and something that leaves the
                # submission open (a site's notice beside the refusal). Nothing is sent a second time beside
                # a batch that may have been taken; once the scheduler said that it has none of the name,
                # the request goes out for the batch's own time (_submit_once).
                timed = minutes != needed and bool(_TIME_REFUSED.search(str(error)) or _TIME_REFUSED.search(_stated(error)))
            else:
                if not re.fullmatch(r"[0-9]+", job):
                    job, unanswered = None, "the scheduler returned no job id"
            if unanswered is not None:
                # Nothing is decided yet: the scheduler may have taken the batch. The job of its name
                # is this batch (its request and its folder are untouched); none within the time
                # raises, and the cancel by the name follows (below). The job sends nothing else
                # meanwhile, for minutes: it says what it waits for, and what came of it (told).
                if tell is not None:
                    tell("unanswered", function=request["function"], checks=count, name=name, said=unanswered,
                         seconds=RECONCILE_SECONDS, silence=UNANSWERED_SECONDS, submission=number, submissions=SUBMISSIONS)
                looked = self.clock()
                # The scheduler's id of the batch, or None: the node's answer is in the batch's folder, so
                # the scheduler took the batch and a node ran it, whatever the scheduler shows now.
                job = self._reconciled(name, unanswered, batch)
                if tell is not None:
                    tell("found", job=job, function=request["function"], checks=count, name=name,
                         waited=self.clock() - looked)
            stated = True
            answered = job is None  # read without the scheduler's id (above)
            if not answered:
                record = {**record, "job_id": job}
                _save(batch / "job.json", record)
            limit = self.settings.get("queue_timeout", 120) * (1 if probe or avoid else LATER_QUEUE_FACTOR)
            if not probe and self._needs(request):
                limit = self._gpu_wait(limit)  # what is left of the time the job's batches that need GPUs wait in vain
            limit = limit if queue is None else min(limit, queue)
            said = []  # what was said of this batch's time in the queue (told), each once

            def say(state, waited):
                """Tell ``state`` of this submission, once. Only a batch that was said to wait
                ("queued") is told of any further: one that started within the grace says nothing."""
                if tell is None or state in said or (state != "queued" and "queued" not in said):
                    return
                said.append(state)
                tell(state, job=job, function=request["function"], checks=count, minutes=minutes,
                     cpus=cpus, memory_mb=memory, gpus=gpus,
                     partition=partition, waits=limit,  # the partition this batch was sent to
                     queue_timeout=self.settings.get("queue_timeout", 120), waited=waited)
            queued = self.clock()
            try:
                # An answer that was read from the folder has no word of the scheduler's on how the batch ended.
                ended = None if answered else self._wait(
                    job, batch, self._run_limit(seconds, measured, guessed, minutes), limit, say)
                value = self._answered(self._result(batch, ended, minutes), batch)
            except _RanOut as late:
                late.had = self._given(seconds, measured, guessed, minutes)  # in this allocation, its own
                raise
            say("started", self.clock() - queued)  # it answered: it ran, though this machine never saw it running
            finished = True
            if answered:
                # Its answer is read, and the scheduler's id of it never became known: whatever of it still
                # lives (an allocation that stays for a next batch nobody can hand it) is cancelled by the
                # name. A cancel that is not taken leaves the record open, and reap asks again.
                settled = self._cancel(None, name)
                return value
            settled = not keep  # an allocation that stays is still the scheduler's: it ends by itself, or reap ends it
            if keep and isinstance(value, dict) and value.get("other_node"):
                if hold:  # it waits: the batch is for it when no node of the job's kind takes it (_submit)
                    value = {**value, "held": (batch, job)}
                else:
                    settled = self._cancel(job)  # it stays on a node of another kind: no batch of this job is for it
            elif measuring and not _unreached(value):
                # The measurement is done, and nothing of it follows at once: the allocation does not
                # wait for a next batch with GPUs in its hands (GPU_STAY). A cancel that is not taken
                # leaves it as an allocation that stays, which ends by itself within that stay.
                released = settled = self._cancel(job)
            return value
        except BaseException as error:
            if not settled:
                # Whatever ended the wait, nothing of this batch stays in the queue: by its id, or by
                # its name when the id never became known. A cancel the scheduler did not take leaves
                # the record open, and reap asks again.
                settled = self._cancel(job, name)
            if isinstance(error, _Unanswered):
                error.cancelled = settled  # only then is nothing of this batch alive, and its request sent again
                error.batch, error.short = name, timed
            raise
        finally:
            _WAITING.discard(batch.name)
            # Closed without the scheduler's id while it had not said what became of the submission: the
            # cancel by the name may have come before the scheduler knew the job, so reap asks once more.
            self._ended(batch, settled, unanswered=asked and not stated and job is None)
            if finished and keep and job is not None and not released:
                (batch / "result.json").unlink(missing_ok=True)  # the allocation stays for the next batch: only this request's answer goes
            elif finished and (job is not None or settled or not keep):
                # Its result was read: nothing of it is needed (a failed batch keeps its log). Not where the
                # answer was read without the scheduler's id and the cancel of an allocation that stays was
                # not taken: that record stays open, for reap.
                shutil.rmtree(batch, ignore_errors=True)

    @staticmethod
    def _answered(value, batch):
        """A batch's result as the node wrote it, unless the node says its process failed."""
        if isinstance(value, dict) and value.get("failed"):
            raise CheckExecutorUnavailable(str(value["failed"]) + " (see " + BATCHES + "/" + batch.name + "/batch.log)",
                                           cause=NO_RESULT)
        return value

    @staticmethod
    def _for_measurement(batch):
        """Whether the allocation in ``batch`` was started for a performance measurement and holds
        GPUs, as its record says (_batch): the one kind that does not wait for the job's next batch."""
        try:
            sent = json.loads((batch / "job.json").read_text())
        except (OSError, ValueError):
            return False
        return isinstance(sent, dict) and sent.get("measurement") is True

    def _servers(self, gpus, cpus=1, apart=False, exact=False, memory=0):
        """The allocations of this process that still wait for the job's next batch and have the
        GPUs, the CPUs and the memory it needs (``memory``: what the batch would ask for itself; an
        allocation that asked for less runs fewer checks at once than this batch does), newest first. One that said it closed, or that the scheduler
        no longer runs, is not asked. An allocation takes a batch of its own partition only
        (``apart``: the batch is a measurement that goes to gpu_partition): one that was sent to
        that partition takes such measurements and nothing else, and one of the job's partition
        takes none of them. ``exact``: the batch is a measurement of files that run on a GPU
        (_gpu_files), which runs with the one GPU it asks for and no more: an allocation that was
        given more is not asked, since what runs there sees every device of it."""
        here, found = socket.gethostname(), []
        for record in (self.directory / BATCHES).glob("*/job.json"):
            try:
                sent = json.loads(record.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(sent, dict):
                continue  # JSON, and no record
            if not (sent.get("serving") and not sent.get("ended") and sent.get("pid") == os.getpid()
                    and sent.get("host") == here and re.fullmatch(r"[0-9]+", str(sent.get("job_id")))
                    and record.parent.name not in _WAITING):
                continue
            if _holds(record.parent, "closed"):
                # It ended by itself, idle: nothing of it is needed any more.
                shutil.rmtree(record.parent, ignore_errors=True)
                continue
            if bool(sent.get("gpu_partition")) != apart:
                continue
            if exact and sent.get("gpus", 0) != gpus:
                continue
            if (sent.get("gpus", 0) >= gpus and sent.get("cpus", 1) >= cpus
                    and sent.get("memory_mb", DEFAULT_MEMORY_MB) >= memory):
                found.append((record.stat().st_mtime, record.parent, sent["job_id"]))
        serving = []
        for _, batch, job in sorted(found, reverse=True):
            state = self._state(job)
            if state is None or state in _TERMINAL:
                self._ended(batch, True)  # the scheduler ended it without a word from it: its log stays
            elif state == "RUNNING":
                serving.append((batch, job))
        return serving

    @staticmethod
    def _given_memory(batch):
        """The megabytes of memory the allocation in the folder ``batch`` asked for, by its record; None
        where the record does not say."""
        try:
            memory = json.loads((batch / "job.json").read_text()).get("memory_mb")
        except (OSError, ValueError, AttributeError):
            return None
        return memory if type(memory) is int and memory > 0 else None

    def _send(self, server, request, seconds, measured=None, guessed=False):
        """Hand ``request`` to the allocation ``server`` and wait for its answer. None when it does
        not take it (it closed meanwhile, ended, or has too little time left): the batch then gets
        an allocation of its own. Whatever else ends the wait ends the allocation too. ``measured``
        and ``guessed``: as for _submit_once."""
        batch, job = server
        try:
            numbers = [int(entry.name.split("-")[0]) for entry in (batch / "next").iterdir() if entry.name.split("-")[0].isdigit()]
            # In order by its number; never a name another request had or has (the node answers a name once).
            folder = batch / "next" / (str(max(numbers, default=0) + 1) + "-" + uuid.uuid4().hex[:12])
            staged = batch / "next" / (folder.name + ".tmp")
            staged.mkdir(mode=0o700)
            try:
                with os.fdopen(os.open(staged / "request.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
                    stream.write(json.dumps(request))
                os.rename(staged, folder)  # whole at once: the node never reads half a request
            except OSError:
                shutil.rmtree(staged, ignore_errors=True)  # the request holds the worker's environment: it does not stay
                raise
        except OSError:
            return None  # the allocation is gone: a new one serves the batch
        _WAITING.add(batch.name)
        settled, value = False, None
        try:
            started, silent = self.clock(), None  # silent: since when the scheduler has not answered
            while value is None:
                value = _answer(folder)
                if value is not None:
                    break
                state = self._state(job)
                if state == "UNKNOWN":
                    silent = self.clock() if silent is None else silent
                    if self.clock() - silent > UNANSWERED_SECONDS:
                        raise CheckExecutorUnavailable("the scheduler stopped answering while the batch ran",
                                                       cause=SCHEDULER_SILENT)
                elif state is None or state in _TERMINAL:
                    # The allocation ended. Its answer may still be on its way (a network filesystem).
                    value = self._awaited(folder)
                    if value is None:
                        settled = True
                        if _holds(batch, "closed"):
                            return None  # it had closed before it saw the request: nothing of it ran
                        # An allocation the scheduler ended for its time ran out under this batch (_RanOut).
                        why = ("the allocation ended while the batch ran (the batch ended "
                               + str(state or "unknown").lower() + "; see " + BATCHES + "/" + batch.name + "/batch.log)")
                        if state == "OUT_OF_MEMORY":
                            raise self._held_too_much(self._given_memory(batch), batch.name)
                        raise _RanOut(why) if state == "TIMEOUT" else CheckExecutorUnavailable(why, cause=ALLOCATION_ENDED)
                    break
                else:
                    silent = None
                if self.clock() - started > self._run_limit(seconds, measured, guessed):
                    raise _RanOut("the batch ran past its time on the node", self._given(seconds, measured, guessed))
                self.sleep(POLL_SECONDS)
            if isinstance(value, dict) and value.get("refused"):
                return None  # too little of its time is left for this batch
            if isinstance(value, dict) and value.get("other_node"):
                # On another kind of node than this request asks for. It is not ended here: it may be
                # the one that waits for this very batch (_submit); otherwise it ends by itself, idle.
                return None
            return self._answered(value, batch)
        except BaseException:
            if not settled:
                settled = self._cancel(job)
                self._ended(batch, settled)
            raise
        finally:
            _WAITING.discard(batch.name)
            if settled:
                self._ended(batch, True)
            # The request, with the worker's environment, and its answer go. Renamed first, in one
            # step, so that the node never writes into a folder that is being removed.
            gone = folder.with_name(folder.name + ".done")
            try:
                os.rename(folder, gone)
            except OSError:
                gone = folder
            shutil.rmtree(gone, ignore_errors=True)

    def _awaited(self, folder):
        """The answer in ``folder`` once the scheduler says that its batch, or the allocation that
        ran it, has ended: looked for as long as a network filesystem may keep it from this machine
        (RESULT_SECONDS). None when none came in that time: the node wrote none."""
        for _ in range(RESULT_POLLS):
            value = _answer(folder)
            if value is not None:
                return value
            self.sleep(POLL_SECONDS)
        return _answer(folder)

    @staticmethod
    def _held_too_much(memory, folder, at_once=()):
        """The error of a batch that the scheduler ended for its memory (its state OUT_OF_MEMORY) and that
        left no result: a cause of its own, which says what the batch had asked for (``memory``,
        megabytes; None where the one that raises it does not know it: a batch with a scheduler
        job of its own, whose sender does) and where its log is (``folder``: the name of its folder). Before, it was a batch that "wrote no result", or an allocation that
        "ended", and nothing told its owner that memory was the reason. Where the scheduler ends
        one process of a check and the node's worker lives, the batch answers and none of this is
        said: its answer stands, with that check as one that did not pass there.

        ``at_once``: how many checks the batch ran at once, where the error is the job's stop
        (_with_fewer): the first number and the halved one of a batch that was sent once more and
        ended the same way, or the one number of a batch that ran its checks one at a time, which
        nothing could halve. None for the error of one request (_result, _send), which _one takes.
        The error keeps what it says (``memory``, ``folder``, ``at_once``)."""
        asked = " the " + str(memory) + " MB" if memory else " what"
        if len(at_once) == 2:
            said = ("the scheduler ended the batch for its memory, and again when it was sent once more with half the "
                    "checks at once: its processes held more than" + asked + " it had asked for with "
                    + str(at_once[0]) + " checks at once and with " + str(at_once[1]))
        else:
            said = ("the scheduler ended the batch for its memory: its processes held more than" + asked + " it had asked for"
                    + (", with its checks one at a time" if at_once else ""))
        error = CheckExecutorUnavailable(
            said + (" (see " + BATCHES + "/" + folder + "/batch.log)" if folder else ""), cause=OUT_OF_MEMORY)
        error.memory, error.folder, error.at_once = memory, folder, tuple(at_once)
        return error

    def _result(self, batch, ended, minutes):
        value = self._awaited(batch)
        if value is not None:
            return value
        if ended == "OUT_OF_MEMORY":
            raise self._held_too_much(None, batch.name)  # what the batch had asked for is its sender's to say (_with_fewer)
        if ended == "TIMEOUT":
            raise _RanOut("the batch ran out of the " + str(minutes) + " minutes it asked for (set check_executor "
                          "time_minutes to give its checks longer) (see " + BATCHES + "/" + batch.name + "/batch.log)")
        why = "the node wrote no result" + (" (the batch ended " + ended.lower() + ")" if ended else "")
        raise CheckExecutorUnavailable(why + " (see " + BATCHES + "/" + batch.name + "/batch.log)", cause=NO_RESULT)

    def _state(self, job, name=None):
        """The scheduler's word for the batch ``job`` (its id; asked by ``name``, which is unique,
        when the id never became known): its state, None once the scheduler shows it no more,
        "UNKNOWN" when the scheduler did not answer."""
        try:
            rows = self.command(["squeue", "--noheader", "--jobs=" + job if job else "--name=" + name,
                                 "--format=%T"]).split()
        except RuntimeError as error:
            # A job the scheduler no longer knows has ended. Any other failure (a timeout, a controller
            # that does not answer) says nothing about the batch: it may still be queued.
            return None if "Invalid job id" in str(error) else "UNKNOWN"
        return rows[0] if rows else None

    def _named(self, name):
        """The scheduler's ids of the jobs called ``name`` (a batch's unique name), in whatever state
        they are: one that has ended is still shown for some minutes. None when the scheduler
        did not answer."""
        try:
            rows = self.command(["squeue", "--noheader", "--name=" + name, "--states=all", "--format=%i"]).split()
        except RuntimeError:
            return None
        return sorted({row for row in rows if re.fullmatch(r"[0-9]+", row)}, key=int)

    def _reconciled(self, name, said, batch):
        """The scheduler's id of the batch called ``name`` (its folder: ``batch``), whose submission
        got no answer (``said``: what the command said instead). The scheduler may have taken the
        batch all the same, and may still be processing the request: it is asked for a job of that
        name every POLL_SECONDS, for RECONCILE_SECONDS. The job it shows is the batch, whatever its
        state: the wait for it goes on as after a submission that answered, and one that has ended
        says so there.

        None when the node's answer is in the batch's folder and the scheduler does not show one
        job of the name (it is silent, has dropped a job that ended, or shows several): the answer
        is the proof that the scheduler took the batch and a node ran it, as it is for a batch that
        is waited for (_wait), and nothing is submitted a second time for a batch that answered.

        Raises _Unanswered where it shows none when that time is over (said by the scheduler, which
        makes the error ``absent``: a question it did not answer says nothing, so the time runs on
        while it is silent, for UNANSWERED_SECONDS at most), and where it shows more than one job
        of the name, of which none can be taken for the batch. The caller cancels by the name
        then; only an ``absent`` batch is sent again."""
        started, silent, said = self.clock(), None, _brief(said)  # silent: since when the scheduler has not answered
        while True:
            found, now = self._named(name), self.clock()
            if found is not None and len(found) == 1:
                return found[0]
            if _holds(batch, "result.json"):
                return None
            if found is None:
                silent = now if silent is None else silent
                if now - silent > UNANSWERED_SECONDS:
                    raise _Unanswered("the batch could not be submitted: " + said + ", and the scheduler did not answer "
                                      "for " + str(int(UNANSWERED_SECONDS)) + " s when it was asked for the batch",
                                      cause=SCHEDULER_SILENT)
            elif found:  # which of them is the batch is not known
                raise _Unanswered("the batch could not be submitted: " + said + ", and the scheduler shows "
                                  + str(len(found)) + " jobs of the batch's name", cause=SEVERAL_JOBS)
            else:
                silent = None
                if now - started >= RECONCILE_SECONDS:
                    raise _Unanswered("the batch could not be submitted: " + said + ", and the scheduler showed no job "
                                      "of the batch's name in the " + str(int(RECONCILE_SECONDS)) + " s after", absent=True)
            self.sleep(POLL_SECONDS)

    def left(self):
        """Whether the scheduler may still run something of this job, asked after reap: a batch whose
        record is still open (a cancel the scheduler did not take, a scheduler that does not
        answer, a batch another process waits for), or one the scheduler still shows in a state
        that is not final. A batch that was cancelled while it ran is such a one for some
        seconds: the scheduler is ending it, and its checks may still run in the job's trees."""
        for record in sorted((self.directory / BATCHES).glob("*/job.json")):
            try:
                sent = json.loads(record.read_text())
            except (OSError, ValueError):
                continue  # as reap reads it: a folder that went meanwhile holds nothing to ask about
            if not isinstance(sent, dict):
                continue
            job, name = sent.get("job_id"), sent.get("name")
            job = job if re.fullmatch(r"[0-9]+", str(job)) else None
            name = name if isinstance(name, str) and re.fullmatch(r"nanolize-checks-[0-9a-f]{32}", name) else None
            if not (job or name):
                continue
            if not sent.get("ended"):
                return True
            state = self._state(job, name)
            if state is not None and state not in _TERMINAL:
                return True
        return False

    def _wait(self, job, batch, seconds, limit, say=None):
        """Wait until the batch has ended; returns the scheduler's last word (None when it only left the queue).
        ``say`` is told, with how long the batch has waited by then, when it has been in the queue for
        QUEUE_GRACE seconds or, where that is less, for the owner's queue_timeout ("queued"), when it has
        waited there longer than the owner's queue_timeout where ``limit`` lets it ("waits"), and when it is
        first seen out of the queue ("started")."""
        queued, started, silent = self.clock(), None, None  # silent: since when the scheduler has not answered
        say, configured = say or (lambda state, waited: None), self.settings.get("queue_timeout", 120)
        while True:
            if _holds(batch, "result.json"):
                if started is None:
                    say("started", self.clock() - queued)  # it began and ended between two looks
                return "COMPLETED"
            state = self._state(job)
            if state is None or state in _TERMINAL:
                return state
            now = self.clock()
            if state == "UNKNOWN":
                # Tolerated by time (UNANSWERED_SECONDS): a question that fails says nothing about the batch.
                silent = now if silent is None else silent
                if now - silent > UNANSWERED_SECONDS:
                    raise CheckExecutorUnavailable("the scheduler stopped answering while the batch waited",
                                                   cause=SCHEDULER_SILENT)
            else:
                silent = None
                if state in {"PENDING", "CONFIGURING"} and started is None:
                    if now - queued > limit:
                        late = _NotStarted("the batch did not start within " + str(int(limit)) + " s in the queue",
                                           cause=QUEUE_LIMIT)
                        late.waited = now - queued  # for what the job's batches that need GPUs may wait together
                        raise late
                    if now - queued > QUEUE_GRACE:
                        say("queued", now - queued)  # each once (the caller's ``say``)
                    if now - queued > configured:
                        say("queued", now - queued)  # also under a queue_timeout shorter than the grace: never "waits" alone
                        say("waits", now - queued)  # a probe never gets here: its limit is that value
                elif started is None:
                    started = now
                    say("started", now - queued)
            if started is not None and now - started > seconds:
                raise _RanOut("the batch ran past its time on the node")
            self.sleep(POLL_SECONDS)

    def _cancel(self, job, name=None):
        """Ask the scheduler to cancel the batch ``job`` (its id; by ``name`` when the id never became
        known); whether it took the request."""
        argv = ["scancel", job] if job else ["scancel", "--name=" + name]
        try:
            if self.command is _REAL_COMMAND:
                return _spawn(argv) == 0  # not through Popen, which a cancelled operation's thread may not use
            self.command(argv)
            return True
        except Exception:  # a scheduler that cannot be reached now
            return False

    def _ended(self, batch, settled=True, unanswered=False):
        """The wait for a batch is over. Its request goes in every case: without it a batch that the
        scheduler still starts runs nothing. Its record says that no one waits for it only when the
        scheduler holds nothing of it any more (``settled``); otherwise reap asks the scheduler again.
        ``unanswered``: it is closed without the scheduler's id, on a cancel by its name that may
        have come before the scheduler knew the job; the record says so, and reap asks by the name
        once more."""
        try:
            (batch / "request.json").unlink(missing_ok=True)
            record = batch / "job.json"
            if settled and record.is_file():
                _save(record, {**json.loads(record.read_text()), "ended": True, **({"unanswered": True} if unanswered else {})})
        except (OSError, ValueError):
            pass

    def reap(self, everything=False):
        """Cancel the batches of this job that no live process waits for: a worker that was killed
        while it waited left them with the scheduler, where they would run in the job's trees later.
        ``everything``: also the allocations this process keeps for its next batch (the job leaves
        the scheduler)."""
        here = socket.gethostname()
        for record in sorted((self.directory / BATCHES).glob("*/job.json")):
            try:
                sent = json.loads(record.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(sent, dict):
                # JSON, and no record (a list, a number: a file edited by hand). Skipped like one that cannot
                # be read: before, it raised, and that ended every launch of a job that reaps as it starts.
                continue
            job, name = sent.get("job_id"), sent.get("name")
            job = job if re.fullmatch(r"[0-9]+", str(job)) else None
            name = name if isinstance(name, str) and re.fullmatch(r"nanolize-checks-[0-9a-f]{32}", name) else None
            if sent.get("ended") and sent.get("unanswered") is True and name and record.parent.name not in _WAITING:
                # Closed without the scheduler's id while its submission was open (_batch): if the
                # scheduler took it after that cancel, it is cancelled now. Asked once: a cancel that is
                # not taken now is asked again next time.
                if self._cancel(None, name):
                    with contextlib.suppress(OSError):
                        _save(record, {key: value for key, value in sent.items() if key != "unanswered"})
                continue
            if sent.get("ended") or record.parent.name in _WAITING or not (job or name):
                continue
            if sent.get("host") == here and sent.get("pid") != os.getpid() and _alive(sent.get("pid")):
                continue  # another process of this machine waits for it (a tool the owner called by hand)
            if job is None:
                # Interrupted while it was submitted, or left open by a cancel the scheduler did not take:
                # cancelled by its name, whether or not it exists. Before the allocations this process
                # keeps: one without the scheduler's id is handed no batch (_servers), so it is kept for nothing.
                self._ended(record.parent, self._cancel(None, name))
                continue
            if sent.get("serving") and sent.get("host") == here and sent.get("pid") == os.getpid() and not everything:
                continue  # an allocation this process keeps for its next batch: it ends by itself when idle
            state = self._state(job)
            if state == "UNKNOWN":
                continue  # the scheduler does not answer now: asked again next time
            # Gone or ended by itself, or cancelled now; a cancel the scheduler did not take is tried again.
            self._ended(record.parent, state is None or state in _TERMINAL or self._cancel(job))
