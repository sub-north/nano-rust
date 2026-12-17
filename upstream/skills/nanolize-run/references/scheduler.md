# Settling the scheduler's values

Reference for step 9 of stage 01 of [nanolize-run](../SKILL.md): how a host finds the
account, the partitions and the QOS that a job's batches are submitted with, what it
asks the scheduler, and what follows from each answer. Everything here reads or asks.
Submit, start and cancel nothing on the scheduler yourself.

The commands are the ones that only read (`sinfo`, `sacctmgr show`, `scontrol show`,
`squeue`) and `sbatch --test-only`, which asks the scheduler whether and when a request
would start and submits nothing (its answer names a job number, and no such job
exists). They need the network: in a shell that is kept from it, run them with the
access your client grants for that. What the user gave is used as it is and never
replaced; find each value they did not give.

## The candidates

- **Account**: the user's default account (`sacctmgr -nP show user $USER
  format=defaultaccount`); where none is set, the one account they have. A site whose
  `sacctmgr` answers nothing keeps no accounts: leave the account and the QOS out.
- **Partition**: read the listing (`sinfo -o "%P %a %D %G"`: the name, whether it is up,
  its nodes, and its GPUs, `(null)` for none; the `*` after the site's default is not
  part of its name) and leave out what is down, has no nodes, or says by its name that
  it is for something else (moving data, interactive work, debugging). In the order the
  scheduler lists them, the partitions without GPUs are the candidates for
  `"partition"` and those with GPUs the candidates for `"gpu_partition"`. The second is
  settled only when the run has a batch that needs a GPU: a check of the manifest or a
  delivery check that declares `gpus`, a performance claim whose `device` is `gpu`, a
  command claim whose `gpus` is not 0 (one that names no `gpus` runs with one GPU: write
  `"gpus": 0` for a benchmark on the processor). Never put the whole job on a partition
  of GPU nodes
  for one check or one claim. Two kinds of site have one partition for everything:
  - *Every partition has GPUs.* Name one as `"partition"` and no `"gpu_partition"`.
    No batch asks for a GPU on account of another batch's checks: where the partition
    takes no request without a GPU, say `"gpus": 1` (below).
  - *One partition has nodes with and without GPUs and takes requests for none.* Name
    it once, as `"partition"`: its batches that need no GPU ask for none.

  A partition the user gave for the batches that need a GPU, and its QOS, are used as
  they are: ask the scheduler once with them, and take nothing from the listing.
- **QOS**: one the user named (`qos=`, `gpu_qos=`) is used as given, whatever its name
  says it is for. Choosing by yourself, of those the account may use (`sacctmgr -nP show assoc user=$USER
  format=account,partition,qos`), leave out what is made for something else, by its name
  or its flags (interactive sessions, moving data, free or preemptable tiers, and
  reservations, flag `RequiresReservation`), and what has a time limit under 240
  minutes, the most one batch asks for (`sacctmgr -nP show qos format=name,maxwall,flags`;
  a limit of exactly four hours is enough). The rest are candidates in the order of
  their time limits, the shortest first, which is the queue for short jobs; one without
  a limit comes last. A site whose accounts list no QOS needs none. The QOS of
  `"gpu_partition"` is found by the same rule, the job's own first when the account may
  use it there: leave `gpu_qos` out where the site needs no QOS, and where the QOS for
  the GPU partition, found or given by the user, is the job's own, the one settled
  above: the batches of that partition take the job's QOS then.

## The question

Ask the scheduler about what a batch asks for, with the first candidate of each:
`sbatch --test-only --account=A --partition=P --qos=Q --nodes=1 --ntasks=1 --mem=32768M
--time=240 --wrap=true`, without an option that has no value (`--mem=NM` where the
`check_executor` will say `memory_mb`; without it, what a batch of the run asks for by
itself, which for a run in parallel mode is `--mem=65536M`, or 4096 MB for each of its
`cpus` where the `check_executor` names fewer than sixteen, 32768 MB at least). Ask it of `"partition"` without `--gpus`, and
of `"gpu_partition"` with `--gpus=N`: N is the most one check declares, the GPUs of a
command claim, and 1 for a claim whose `device` is `gpu`. Ask it with the processors
a batch asks for as well: `--cpus-per-task=N` where the `check_executor` will say `cpus`,
else `--cpus-per-task=16` for a run in parallel mode and `--cpus-per-task=4` otherwise
(the leaf test policy's `max_workers`, which the batch of the baseline's checks and the
knockouts asks for). Of a site's one partition
ask both, with `--gpus=N` (1 where nothing declares any) and without. `--gpus=N` is the
first question about GPUs and not the last: before you conclude that no GPU can be
had, ask in the other two forms (`--gpus-per-node=N`, `--gres=gpu:N`) and, in the form
that is taken, with larger numbers (2, 4, 8 and no further), as the answers below say.
Nothing of a job tries another form or another number by itself.

## The answers

- It accepts the request: those are the values. When the start it names is more than
  half an hour from now (`date`), ask about the other pairs of partition and QOS too and
  take the one that starts soonest. Where even that one is more than an hour away, ask
  the QOS you left out for its name as well (interactive work, a free tier), each
  that the account may use: one that the partition takes with this request and that
  starts sooner is the one to use (on a busy site the general QOS named a start 13
  hours away where the one called "interactive" started at once). Not one that needs
  a reservation, and a preemptable one only where nothing else starts: a batch that is
  preempted stops the job. Say in the summary which QOS you used, which you passed
  over, and the start each named.
- It refuses the request because of a partition or a QOS you chose: ask again with the
  next QOS, and after the last one with the next partition.
- The one partition accepts the request with `--gpus` and refuses the one without: it
  takes no job without a GPU. Add `"gpus": 1` to the `check_executor`, the setting by
  which every batch of the job asks for at least one GPU, also where a check declares
  `gpus` (the batches of the checks that declare none ask for none). (A job with that
  setting never runs its checks on a machine without a GPU: it stops for its owner
  and says so.)
- It refuses the request for the GPUs themselves (no node of the partition has N):
  lower N to the fewest the check's command runs with, or take the next partition with
  GPUs, and ask again. An evaluation that no single node of the site runs (more GPUs
  than a node has, several nodes) is no check of this run: tell the user (in an
  unattended run, `issues.md`), map in its place the smallest configuration of the same
  program that one node runs, and say in the summary that this configuration was
  verified and not the documented one.
- It refuses `--gpus=N` and says which form it takes (a site's filter: "--gpus/-G
  creates a job-scoped GPU request ... Use a per-node GPU request instead"; the
  scheduler's own "Requested GRES option unsupported by configured SelectType plugin"),
  or for a reason that names no partition, QOS or account: ask again with `--gpus-per-node=N`,
  then with `--gres=gpu:N`. Where one of them is accepted, add
  `"gpu_request": "gpus-per-node"` (or `"gres"`) to the `check_executor`: every batch
  of the job then writes its request for GPUs in that form. A job that was submitted
  without the setting stops at its first batch that asks for GPUs, with the
  scheduler's words.
- It refuses N as against policy (`QOSMinGRES`, "Job violates accounting/QOS policy":
  the QOS gives a job no fewer GPUs than some number, often a whole node's) and
  accepts a larger number: ask with 2, 4 and 8, in the form that is taken, and add
  `"gpu_minimum": M` to the `check_executor`, M the smallest number it accepts. Every
  batch that needs GPUs then asks for M at least (checks that declare no more than M
  share a batch), a check goes on declaring the fewest GPUs its command runs with, and
  a batch that needs no GPU asks for none. Say in the summary that the job's GPU
  batches take M GPUs each. Never set M above what one node of the partition has: a
  batch whose number the setting raised and that no node can give stops the job.
- No partition has GPUs, or the scheduler accepts no pair in any of the three forms
  and with none of those numbers: pass no `"gpu_partition"`. The job then records a claim that is measured on a GPU as not
  measured and says why, which is a result and no error to work around. A check that
  declares `gpus` would never run there (the job records it as not run in every
  capture): take it out, and keep or drop its capability as `untested=` says (step 11,
  reason `needs_gpu`).
- It refuses it because of a value the user gave, or for another reason (the account,
  the memory, a site that does not allow the question): work around nothing. Keep what
  is settled, tell the user what the scheduler answered, and ask. In an unattended
  run put the answer into `issues.md`, and pass the values as they are only where the
  scheduler refused the question (a site that does not allow it) and not the request.
  A request the scheduler has refused is never submitted as it was, since every batch
  of the job would be refused the same way. Where no check declares `gpus`, or this
  machine has a GPU (`nvidia-smi`), keep the checks here with
  `check_executor={"kind": "local"}` and say so: that is the one exception to working
  around nothing. Where checks declare `gpus` and this machine has none, no job could
  run them: end the run at stage 01 with the scheduler's answer as the reason.
- `sbatch` itself fails although the reading commands answered (the client does not
  start, or does not reach its controller): a job would fail the same way, because it
  submits with the environment the nanolize server was started in. One failure is a
  moment and no state: the client says that it could not read the cluster's
  configuration ("ClusterName needs to be specified", "Unable to process configuration
  file"), which a controller that restarts causes for a minute or two. Ask again after
  a minute, three times at most, before you conclude anything from it; a job that meets
  it starts its command again by itself (after 20, 60 and 180 seconds) and says so. For
  every other failure, and for this one when it lasts, no batch of a job gets to a node
  from here. Pass
  `check_executor={"kind": "local"}`: the job's checks then run on this machine and the
  run is one job. Tell the user so with the last lines of the message; what you found
  is not used. (`pair=on` is refused on such a machine: its scheduler is installed and
  cannot be used. Two jobs share one machine only where none of the scheduler's commands
  is on the server's `PATH`.) The usual cause is that this environment does not give the site's client
  its configuration (`SLURM_CONF` is missing, or names a file that does not serve
  here); that is corrected where the agent and its nanolize server are started, not
  from here. One cause is yours to correct first: where the client's own message names
  what it lacks to start (a shared library it cannot load), name the variables it
  needs in `check_executor`, as `"client_environment": ["LD_LIBRARY_PATH"]`, and ask
  step 7's `task_doctor` again with that `check_executor`. Only the scheduler's
  commands get them, with the values of the server's environment; `detail.missing`
  names those that environment has not. The setting takes names only, sixteen at most,
  and none that reads as a credential's (a key, a token, a secret, a password), none of
  the scheduler's own (`SBATCH_...`, `SQUEUE_...` and the like) and none a worker has
  itself (`PATH`, `HOME`): the values are kept with the job. For a client that
  needs a login, the agent has to be started where the client already works.
- The commands answer in this shell and step 7's `check_scheduler` says
  `detail.reachable` false: the server does not reach the scheduler this shell reaches,
  because its client started it with another environment (`detail.configuration` says
  whether it has `SLURM_CONF` and `SLURM_CONF_SERVER`, `detail.query.error` what the
  scheduler's client answered there). The job is started by the server, so it would
  not reach the scheduler either: pass `check_executor={"kind": "local"}` as above,
  and tell the user before the review that the server was started without the client's
  configuration and where that is corrected. The Codex plugin asks Codex to pass the
  two variables on, so there this means that Codex itself was started without them.
  When `detail.reachable` is null there is no scheduler client on the server's `PATH`,
  or the server keeps every check on this machine: nothing to settle.
- No scheduler command answers at all: this shell does not reach the scheduler, which
  says nothing about the job. Pass what the user gave, or no `check_executor` when they
  gave nothing, and say that nothing could be found from here.

What is still open after that (several accounts and no default, no partition that fits,
no QOS that fits) is the user's to say: ask. In an unattended run leave that key out, so
that the scheduler's own default applies.
