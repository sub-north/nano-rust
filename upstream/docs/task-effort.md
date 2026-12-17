# Task effort

`nanolize task-effort-measure` and `nanolize task-effort-report` measure what a coding agent
spends on the same tasks on two copies of a code base, and report the difference as an estimate
with an interval.

## What the tool answers

An agent is given the same task on two copies of a code base: a repository and a smaller
edition of it, or the code before and after a refactoring. How many tokens and how much time
does it need on each, and how far apart are the two?

The answer is an estimate: the second copy's cost as a ratio of the first's, with a 95% interval
that says how far the runs measured so far pin the ratio down. `0.90` with an interval of
`0.74 – 1.10` reads: 10% less in these runs, which the runs cannot yet tell apart from no
difference at all.

What the tool is not:

- **No pass or fail.** Nothing is accepted or rejected. The report states a ratio and how sure
  it is; how many runs are enough is the user's decision.
- **Part of no job.** No nanolize job starts it, waits for it or reads its result. It runs when
  its user starts it, as often as they like.
- **Not bound to nanolize's own output.** It measures any two copies of a code base, Git
  repositories or plain directories. One copy is enough to begin with.
- **No general measure** of how hard a code base is to work in. The figures hold for the tasks,
  the model and the agent command line that were measured (see [Limits](#limits)).

## Usage

```bash
# 1. Measure the first copy. The first command sets the settings and gets the study its tasks
#    (without --tasks an agent designs them), then runs the tasks.
nanolize task-effort-measure /path/to/repo --study /path/to/study --label original \
    --runs 10 --model MODEL --allow-execution

# 2. Measure the second copy on the same tasks.
nanolize task-effort-measure /path/to/smaller-repo --study /path/to/study --label nanolized \
    --runs 10 --allow-execution

# 3. Read the result. This starts no agent and writes nothing but report.json in the study.
nanolize task-effort-report --study /path/to/study

# Later, to narrow the interval: the same command with more runs. Existing runs are kept.
nanolize task-effort-measure /path/to/repo --study /path/to/study --label original \
    --runs 20 --allow-execution
```

- **One copy is enough to start.** With one side the report gives each task's cost and
  completion rate on that copy. A second side adds the ratio. The tasks and the runs stay in the
  study directory, so another copy can be measured into it at any later time.
- **The first side is the reference.** Every later side is reported as a ratio to the side that
  was measured first (`nanolized ÷ original`). A study may hold more than two sides.
- **One measurement of a study at a time.** A second `task-effort-measure` on a study that is
  being measured is refused, so the sides are measured one after the other.
- While it measures, the command writes one line for each run to standard error
  (`original: task retry-on-timeout run 3 completed (independent_checks_passed)`). At the end
  it prints the report, one line when it replaced the study's settings, and, when it stopped
  short, one `Stopped: ...` line for each reason.

### Options of `task-effort-measure`

The last column says whether an option can differ from one command on a study to the next.
"Frozen" means: a later command may leave the option out or name the same value again, and a
command that names another value is refused. The task options are frozen once the study has its
tasks, the others by the study's first run that has a verdict; until then a command that names
another value replaces the earlier one (see
[What is frozen and what is not](#what-is-frozen-and-what-is-not)).

| Option | Meaning | Default | From one command to the next |
| --- | --- | --- | --- |
| `PATH` | The copy to measure: a repository or a plain directory. It is not changed | required | Each measurement names the copy of its side |
| `--study DIR` | The study directory, outside the measured copy: tasks, runs, usage and the report are kept there | required | Names the study |
| `--label NAME` | This copy's name in the study and the report: up to 64 letters, digits, `.`, `-` and `_`, beginning with a letter or a digit | The directory's name | An existing label goes on with that side; another label starts a side |
| `--runs N` | Runs with a verdict that every task is to have on this side, 1 to 200. Existing ones are kept and only the missing ones are run | 10 | Any time |
| `--tasks FILE` | Your own tasks: a JSON file (see [The task suite](#the-task-suite)). Not together with `--design`, `--types` or `--scope-note`. The file is denied to every session | An agent designs the tasks | Frozen with the tasks |
| `--design N` | How many tasks the agent designs, 1 to 20 and at least one for each type | One for each type | Frozen with the tasks |
| `--types TYPE ...` | The types of the designed tasks: `understand`, `diagnose`, `modify`, `execute` | `modify` | Frozen with the tasks |
| `--scope-note FILE` | A text file of at most 16,000 characters for the designing agent: which functions the tasks are to be about. The file is denied to every session | None | Frozen with the tasks |
| `--private PATH ...` | More paths that no session may read: another study of the same tasks, a directory of task files. The study, the measured copies and the files given as `--tasks` and `--scope-note` are denied without it. A path that does not exist when the command runs is refused, by its name: it would deny nothing | None | Any time. What is named is kept with the study, and every later command denies it too |
| `--model NAME` | The model of the agent sessions: 1 to 100 letters, digits and the characters `. _ : / @ -` | Built-in runner: the model of your Codex configuration. A runner of your own: the model its command names with `--model`. A command for which no model is known is refused | Frozen by the first verdict |
| `--effort LEVEL` | The reasoning effort of the agent sessions | None is named. With the built-in runner, where the model is taken from your Codex configuration, its reasoning level is taken with it | Frozen by the first verdict |
| `--runner-argv JSON` | Your own runner instead of the built-in `codex exec`: its command as a JSON array, or a file that holds one. What reads as JSON is the command itself and must be an array; anything else names the file. A command whose program is not found on `PATH` is refused | The built-in `codex exec` | Frozen by the first verdict |
| `--check-python PATH` | Authorizes this Python interpreter to run the acceptance checks of `modify` and `execute` tasks directly, without a judging agent. May be `{worktree}/.venv/bin/python`. Anything else is looked up when the command runs (a bare name on `PATH`, a path that is not absolute from the directory the command runs in) and kept as the absolute path of the program it names; a word that names no program that can be run is refused | None: a judging agent grades every run | Frozen by the first verdict |
| `--run-timeout SECONDS` | Seconds a solver session may take, 0.01 to 604,800. The session that designs the tasks has the same limit | 900 | Frozen by the first verdict |
| `--judge-timeout SECONDS` | Seconds one acceptance check, or the judging agent, may take, 0.01 to 604,800 (never more than `--run-timeout`) | 120 | Frozen by the first verdict |
| `--max-total-tokens N` | What the whole study may spend, design and grading included | 6,000,000 | Any time: raise it and run the command again to go on |
| `--concurrency N` | Runs at once, 1 to 8 | 2 | Any time |
| `--weights NAME=NUMBER ...` | What a token of each category counts in the weighted tokens (see [Metrics and statistics](#metrics-and-statistics)) | `uncached_input=1 cached_input=0.1 cache_write=1.25 output=5` | The first command of a study makes them the study's own. Later they recompute the report this command prints and leave the study's own as they are |
| `--keep-workspaces` | Keep each run's workspace | Off | Any time |
| `--retry-no-verdict` | Let the tasks run again that are held on this side after three runs in a row without a verdict, once what kept them from one is put right. In this command each gets the runs it still misses, as any task does, and is held again after three more without a verdict; the next command finds it held again while its latest runs still have none ([The measuring loop](#the-measuring-loop)) | Off | Any time |
| `--allow-execution` | Required: measuring starts agent sessions and runs task checks on this machine | Off | Every measurement needs it |
| `--json` | Print the result as one JSON object instead of text | Off | Any time |

In short: `--model`, `--effort`, `--runner-argv`, `--check-python`, `--run-timeout` and
`--judge-timeout` say how every run of the study is made; `--tasks`, or `--design`, `--types`
and `--scope-note`, say what the runs are about; everything else can change from one command
to the next.

### Options of `task-effort-report`

| Option | Meaning | Default |
| --- | --- | --- |
| `--study DIR` | The study directory | required |
| `--weights NAME=NUMBER ...` | Recompute the weighted tokens with these weights. Nothing runs, and the study's own weights stay | The study's own |
| `--json` | Print the report as one JSON object instead of text | Off |

The command reads the saved runs and starts no agent. It writes one file, the report it prints,
as `report.json` in the study directory, and nothing else.

### Exit statuses

| Status | Meaning |
| --- | --- |
| 0 | `task-effort-measure`: every task of the side has its runs (`"status": "measured"`). `task-effort-report`: the report was made |
| 1 | The measurement stopped short (`"status": "incomplete"`). What was measured is kept and reported, and each reason is printed as `Stopped: ...` (in JSON: `stops`) |
| 2 | A refusal, with the reason on standard error as `nanolize: ...` (with `--json`: an object with `error` and `message` on standard output). A refused command measures nothing, and a study directory that a refused first command made is removed again |
| 130 | The measurement was interrupted from the keyboard. The saved runs stay, and the same command goes on where it stopped |

With `--json`, `task-effort-measure` prints `status`, `side`, `runs`, `settings_replaced` (the
settings this command replaced, mostly none), `stops` (each with `task`, `reason` and `detail`)
and the `report`; `task-effort-report` prints the report itself.

### What the built-in runner needs

Without `--runner-argv` every session is a `codex exec` of the Codex command line.

- **`codex` on PATH.** A measurement whose runner program is not found is refused before
  anything is kept.
- **A model.** `--model`, or the model of your Codex configuration.
- **A Codex program that its own sandbox may run.** Codex starts every command of a session
  inside its sandbox by running its own program there. nanolize denies a session the account's
  logins, keys and saved agent sessions, and among them the account's Codex directory `~/.codex`,
  unless that directory is the Codex home in use (of the home in use the login file is denied,
  and with it what Codex keeps of its sessions and for itself: the session stores, the history,
  the logs, the database backups and `config.toml`). So when `CODEX_HOME` points to another directory **and** the
  Codex program was installed by Codex's own installer, which puts it under
  `~/.codex/packages/...`, the sandbox cannot start the program and no command of any session
  runs: every one returns `bwrap: execvp .../.codex/packages/.../bin/codex: Permission denied`.
  The same holds for the sessions of a job.

  The tool notices and stops: an examiner none of whose commands succeeded designs nothing, a
  solver none of whose commands succeeded is no verdict, and the command ends with the stop reason
  `environment` and a sentence that quotes the refused command's output (see
  [The measuring loop](#the-measuring-loop)). Nothing is frozen and no side is closed by it.

  Two ways out: leave `CODEX_HOME` at its default while you measure, so that `~/.codex` is the
  home in use; or have the Codex program installed outside `~/.codex` (a copy of the release or
  another installation) and first on PATH. A study that stopped this way goes on with the same
  command once either holds; as long as no run has a verdict it also takes another runner.

## The study directory

A study is a directory of its own. What the tool keeps of a study is in it:

```text
study/
  study.json                 the comparability settings and their digest, what the tasks
                             come from (your file, or what was asked of the examiner), the
                             suite's digest, the task files that are denied to sessions, the
                             primary metric, the weights, the nanolize version
  suite.json                 the frozen tasks
  design/examiner/           the record of the call that designed the tasks (absent when
                             you gave your own)
  sides/<label>/
    side.json                the copy's path, its commit when it is a Git repository, the
                             snapshot's digest, and for each measurement when it ran and
                             under which version of the agent command line
    snapshot.json            the snapshot's inventory: every file with its digest and size
    source/                  the snapshot
    runs/<task>/<n>/         run n of a task on this side:
      binding.json             what the run is bound to: the settings, the tasks, the side,
                               its snapshot, the task and the run's number
      record.json              its status and reason, the receipts of its calls and the
                               solver's and the grader's tokens by category
      solver/  judge/          the records of its two calls: prompt, events, answer, receipt
      changes.json             what the solver changed in its workspace,
      changes.patch            as a list of files and as a patch
      workspace-root           where its workspace was
  usage.json                 every call of the study with its tokens by category
  report.json                the latest report
  .lock                      keeps two measurements from running at once; it stays
```

A run or a design call that was set aside keeps its record beside the one that replaced it, as
`runs/<task>/<n>-interrupted-<id>/`, `design/examiner-interrupted-<id>/` or
`design/examiner-refused-<id>/`.

One thing lies outside the study: the workspaces. A run works under the cache directory
(`$XDG_CACHE_HOME/nanolize/task-workspaces`, default `~/.cache/nanolize/task-workspaces`), and
a workspace kept with `--keep-workspaces` stays there; the run's `workspace-root` names it.

`study.json`, `side.json`, `usage.json` and every `record.json` carry a digest of their own
content, `suite.json` is held to the digest in `study.json` and a snapshot to the digest in
`side.json`. A file of the study that was edited by hand is refused as changed evidence, so
the directory is for reading, not for editing.

### Labels and snapshots

Every copy that is measured is a *side*: a label, a snapshot, and numbered runs of each task.

- **The measured copy is never changed.** The first measurement of a side copies it into
  `sides/<label>/source/`. Every run then works on a fresh copy of that snapshot, in a workspace
  outside the study, and nothing is written to the measured copy.
- **A snapshot holds** the files Git tracks and the untracked files Git does not ignore, when
  the copy is the top level of a Git repository, and every file of a plain directory. Left out
  in both cases: `.git`, `.nanolize`, `.lma`, `graphify-out`, `.codegraph`, `.ua`, `.understand-anything`,
  `.venv`, `venv`, `node_modules`, `__pycache__`, `.pytest_cache`, `.mypy_cache`,
  `.ruff_cache`, `.tox`, `.nox`, `.task-effort`, `.effort`, `.DS_Store` and names that begin
  with `.nanolize-`. A workspace therefore has no Git history and no environment of the copy.
- **Limits of a snapshot:** 20,000 files and 256 MiB. A larger copy is refused, and so is one
  with a file that cannot be read, a file whose name is not UTF-8, a link that leaves the copy,
  a submodule that is checked out, or a special file. The refusal names the entry and, for a
  link, where it leads ("The copy holds a link that leads out of it: shared.cfg ->
  /elsewhere/shared.cfg. A snapshot holds only what lies in the copy: take the link out of the
  copy, or put what it leads to into the copy"). A copy that cannot be frozen leaves no study
  behind.
- **A label names one unchanged copy.** Each later measurement of a label first holds the copy
  against the snapshot. The same label with another path is refused, and so is the same path
  once its files differ from the snapshot: the saved runs measured that snapshot. Restore the
  tree to add runs to the label, or measure the changed tree under another `--label`.
- **The study lies outside the copy**, and the copy outside the study. A run copies the whole
  copy, and its sessions may not read the study, so a study directory inside the measured
  copy is refused.

### What is frozen and what is not

A study holds two things still, each from its own moment on, and every later command is held
to both.

| | What | Frozen | A command that names another |
| --- | --- | --- | --- |
| **The tasks** | The suite, kept as `suite.json` with its digest in `study.json` | Once the study has them: your own suite with the command that gives it, a designed suite when a design is accepted | Refused. Until then (a design that failed or was refused) the other task options take the place of the earlier ones |
| **The comparability settings** | The model and the reasoning effort; the runner's command and a fingerprint of its executable (the path and the SHA-256 of the program the command starts, `codex` for the built-in runner); for one of nanolize's adapters also the SHA-256 of the settings file its command names (`--settings FILE`); how runs are graded (`--check-python`); the time limits of a solver and of a judge; the limit on what a session may print (8 MiB, no option) | By the study's first run that has a verdict, on whichever side | Refused. Until then it replaces them |
| **Operational settings** | `--runs`, `--concurrency`, `--max-total-tokens`, `--keep-workspaces`, and the `--weights` of a report | Never | Free at any time. A later measurement runs only what is missing |

**Before the first verdict** nothing was measured under the settings (a mistyped model, a
runner that could not run). A command that names other settings replaces them, and what it
leaves out stays as it was. The runs that were begun under the earlier settings, none of which
has a verdict, are set aside as `<n>-interrupted-<id>` and stay paid for. The command says so
after its report (with `--json`: `settings_replaced`):

```text
The study's settings were replaced (model): no run under the earlier ones had a verdict, and what was begun under them is set aside.
```

**From the first verdict on**, a command that differs is refused before anything runs, and says
in what:

```text
nanolize: The settings that make this study's runs comparable were frozen by its first run with a verdict, and this command differs in --model. Runs under other settings cannot be compared with the saved ones: measure under them in a new study (another --study directory)
```

The two fingerprints are compared with every command. A runner executable that was replaced is
refused with "the runner's executable was replaced since (an upgrade of the agent command
line?)", and an adapter's settings file whose content changed with "the settings file of the
runner's adapter changed since (its model, its effort or its sandbox?)". Together with another
difference they are named beside it, as what a person changed: "this command differs in
--model, the content of the settings file the runner's command names". The study takes no
further runs then: measure both sides before upgrading, and leave the settings file as it was
(a file that has its earlier content again is accepted again).

**The settings file is also compared while a command measures:** before each session starts
and again when it has ended, because the adapter reads the file at every call. When the file
has another content then, or cannot be read, the command stops (stop reason
`settings_changed`, exit 1): "The settings file of the runner's adapter changed while the study
measured: ... The run that was under way is not sealed and no further one starts; the runs
sealed before stay. Put the file back as it was and run the command again (the open run is
made again), or measure under the changed file in a new study." So no run is sealed whose
session ran under other settings than the frozen ones. The session that was under way is paid
for and counts against the budget; a session that has not started is not started.

**The tasks** are refused in the same way once they are frozen: "This study's tasks are frozen,
and every side is measured on them: --tasks, --design, --types and --scope-note cannot change
them. Leave them out, or start a new study (another --study directory)".

**Refused before anything is kept.** Whatever the state of the study, a command under which no
session could be measured is refused before a session is paid for: no model is known; the
runner's program is not found on `PATH`; the runner is a shell or a command that resumes or
forks a session; `--check-python` names a program that cannot be run (a `{worktree}/...` path
cannot be looked for beforehand); the settings file of an adapter cannot be read, or is named
by a path that is not absolute, by a shortened option (`--setting`) or more than once; the
tasks file, the scope note or a `--private` path lies inside the copy to measure, or a
`--private` path does not exist or is empty; under a runner that nanolize confines with a Codex
permission profile, a path that the profile cannot deny ([Isolation](#isolation)); a value is
out of its range. A study directory that such a
first command made is removed again, and with it the directories above it that the same
command made, each only while it is empty and up to the first that was there before. A command
removes only a directory it made itself and holds: of two commands started at one moment the one that is refused because the other
measures ("Another measurement of this study is running ...") removes nothing.

## The task suite

A study's tasks are frozen once the study has them, as `suite.json`. They come from an agent or
from you.

Every task has one of four types:

| Type | What the task asks for | What a run must do |
| --- | --- | --- |
| `understand` | Predictions for inputs the solver has not seen, with source evidence | Change no source; cite at least one source file and line |
| `diagnose` | A reproduction and causal evidence | Change no source |
| `modify` | A small real change, the behavior it adds and the behavior that stays | Change source or a dependency file, not only tests, documents or outputs |
| `execute` | Actual outputs in a clean environment | Change no source |

### Tasks an agent designs

Without `--tasks`, an examiner (a fresh agent session) designs the suite on a copy of the first
side's snapshot. Its call is metered and counts against the budget.

- **How many, and which types.** `--types` names the types (default `modify`) and `--design` the
  number of tasks (default one for each type). Every named type gets at least one task. With
  no option the suite is one `modify` task.
- **What the examiner is told about the other copy.** The same tasks will also be solved on
  another copy of the project, which has the same public behavior and may be organized
  differently inside: other files, modules and names, less code. Tasks, fixtures and checks
  must therefore rely on public behavior only (what the documentation, the commands, the public
  interface and the file formats promise) and never on an internal path, a private symbol, an
  implementation detail or a bug.
- **The scope note.** `--scope-note FILE` hands the examiner your note on which functions the
  tasks are to be about. Use it when the other copy keeps only a part of the functions: the
  examiner is told to keep every task, fixture and check within the note and to require no
  function it leaves out. The study keeps the note's text, and the file is denied to every
  session ([Isolation](#isolation)).
- **Which copy to measure first.** The tasks are designed on the first copy that is measured.
  When one copy has fewer functions than the other, measure that one first, so that every
  task is about something both have, or give a scope note. The first side is also the
  reference of the report, so the ratio then reads larger copy ÷ smaller copy.
- **A design is checked before any solver runs.** It must hold exactly the number of tasks and
  the types that were asked for, and keep the rules below. A design that does not is set aside
  with the rule it broke, and the measurement stops (`invalid_task_design`). An examiner that
  could not run is run once more; when that fails too the measurement stops
  (`examiner_unavailable`).
- **A design made without reading the copy is not taken.** The record of the examiner's
  session says whether it could read the copy: a command or a tool call that succeeded is the
  evidence ([what counts for each runner](#evidence-that-a-session-could-work)). When the
  session made commands or tool calls and not one of them succeeded, it designed from what the
  model knows, not from the copy. The call is set aside as `design/examiner-refused-<id>` and
  the command stops (stop reason `environment`): "Not one of the commands and tool calls of the
  examiner's session succeeded (2 on its record), so it designed the tasks without reading the
  copy: the design is not taken, and the environment is at fault, not the copy. Its first
  command that failed returned: ... What its commands returned is in .../design
  (examiner-refused-*/stdout.ndjson). Where every command is refused before it runs, the
  session's sandbox keeps it from a program it needs ... Put it right and run the command
  again." See [What the built-in runner needs](#what-the-built-in-runner-needs) for the usual
  cause. When the session ran nothing at all, under a runner whose record names what a session
  did, the design is not taken either (stop reason `design_without_reading`): "The examiner's
  session ran no command and made no tool call, so it designed the tasks without reading the
  copy: the design is not taken ... Run the command again for a new design, or give your own
  tasks with --tasks."
- **After a design that failed** nothing is frozen. The same command asks for another design.
  A command may also name other task options (your own tasks with `--tasks`, another
  `--design`, other `--types`, another scope note), and another model or runner when the one
  it named cannot run.

### Your own tasks

`--tasks FILE` gives the suite as a JSON file of format 2. The tool reads the file, checks it
and freezes its own copy in the study (`suite.json`). Every measurement works from that copy,
so the file is not needed again and a later command leaves `--tasks` out. The file holds the
hidden checks a second time: its path is kept in `study.json`, and the file is denied to every
session of this and of every later command ([Isolation](#isolation)).

```json
{
  "schema_version": 2,
  "tasks": [
    {
      "id": "retry-on-timeout",
      "type": "modify",
      "title": "Retry a request that timed out",
      "prompt": "A request that times out is reported as failed at once. Make the client send such a request again, as often as the `retries` setting says, before it reports the failure. Every other error is reported at once, as it is today. The settings to try it with are in .task-effort/inputs/settings.json.",
      "rubric": "A request that times out is sent again up to `retries` times and then reported as failed. Other errors are still reported at once.",
      "fixtures": [
        {"path": "settings.json", "content": "{\"retries\": 2}\n"}
      ],
      "checks": [
        {"path": "accept.py", "content": "from client import Client\n\nsent = []\n\ndef transport(request):\n    sent.append(request)\n    raise TimeoutError\n\nresult = Client(transport, retries=2).get(\"/status\")\nassert len(sent) == 3\nassert result.failed\n"}
      ]
    }
  ]
}
```

| Field | Required | Meaning and limits |
| --- | --- | --- |
| `schema_version` | yes | `2` |
| `tasks` | yes | 1 to 20 tasks, kept in the order given |
| `id` | yes | The task's name in the study, the report and the run directories: up to 64 letters, digits, `.`, `-` and `_`, beginning with a letter or a digit; unique, whatever the case of its letters |
| `type` | yes | `understand`, `diagnose`, `modify` or `execute`. Several tasks may have the same type |
| `title` | no | A line for the report, at most 160 characters. Default: the id |
| `prompt` | yes | The task as its solver reads it, at most 16,000 characters |
| `rubric` | yes | What a judging agent holds the result against, at most 16,000 characters |
| `fixtures` | no | At most 20 input files, each a `path` and a `content`. A fixture is written to `.task-effort/inputs/<path>` before the solver starts |
| `checks` | yes | 1 to 20 hidden acceptance checks, each a `path` ending in `.py` and a `content`. A check is written to `.task-effort/checks/<path>` only after the solver finished |

Further limits: a `content` holds more than white space and at most 131,072 characters; the fixtures and
checks of one task hold at most 1 MiB together; a `path` is relative, stays inside its
directory, is not repeated and does not lie inside another's (a refusal names the task, the
path and the rule); a task has no other field.

**What a check is.** A standalone Python script with `assert` statements, run as a program by
the acceptance launcher. It passes when it ends without an error after at least one of its
assertions was executed. Whatever else ends it once its code has started, a failed assertion
or anything else, the solution has failed it. A script that only defines tests, or skips them,
passes nothing.

**How a check is run.** From the workspace root, as
`python -I -B .task-effort/runner/acceptance.py CHECK`. Python's isolated mode ignores
`PYTHONPATH` and the current directory. The launcher puts the workspace root and, where the
project has one, its `src` directory on the import path, and nothing else. Nothing of the
project is installed in the interpreter, and no third-party package can be relied on. So a
check imports the project by its public import name (`from client import Client`), which must
resolve at the workspace root or under `src`, and uses the standard library beside it.

**Once a check's code has started, it passes or the solution has failed it; a check that could
not be started decides nothing.** That is what the launcher can tell apart, and it says it in
two ways: on its output, which the program of `--check-python` reads, and by its exit code,
which is all a judging agent's record keeps of a run.

| How the run ends | Exit code | What it counts as |
| --- | --- | --- |
| The check ran to its last line, and at least one of its assertions was executed | 0 | The check passed |
| The check's code started and did not pass, whatever ended it: a failed assertion; another error that the check or the code it calls raised (a `TypeError` because a function does not take the argument the task asks for, an `ImportError` because a name is not there, a `TimeoutError` the solution lets out); an exit, with whatever code (a command line that refuses its arguments); an end without one executed assertion; the time limit; more output than the limit | Not 0 and not 78 (a check's own exit code is passed on, except 78, 126 and 127, which become 1) | **Not completed**: the solution did not pass the check. The record names the end: "Frozen check ended on TypeError (emit() got an unexpected keyword argument 'base') before its assertions held", "Frozen check ran out of time (120 seconds) before its assertions held" |
| The launcher could not start the check: the file does not compile or is no frozen check of the workspace, or the interpreter cannot be run | 78 (126 and 127 from a shell that found no program) | **No verdict**: no solution could have passed or failed it |

So a wrong solution never leaves the completion rate because of how it fails the check. The
other side of the rule: the launcher cannot tell why a check ends, only that it started. A
check that imports a module the interpreter of `--check-python` does not have ends on
`ModuleNotFoundError` like one whose module the solution was to add, and a check that only
defines tests, or leaves with an exit call, ends without a pass whatever the solution is. Such
a check fails every solution, on both sides, and its task goes no further after its first
run. Give `--check-python` an interpreter that has what your checks import, let a check run
to its last line, and try your checks against a copy before measuring.

The launcher detects a check that passed nothing by accident (no assertion reached, an early
exit), not code that sets out to deceive it: a solution that writes the launcher's own record
of the run and leaves with `os._exit(0)` is taken for one that passed. The tool is not built
against a hostile solution, here as in [Isolation](#isolation).

**Leave the existing tests out of the rubric.** Do not write "the existing tests are left
untouched" or "the existing tests still pass" into a prompt or a rubric as a condition for the
judge to establish. The tool sees to it by itself: it puts every existing test the solver
changed back before grading and tells the judge which files the solver changed. A judge that
is asked to establish it in a workspace without history can only answer that it cannot.

### The three design rules

| Rule | Why | Applies to |
| --- | --- | --- |
| Text a solver reads (the prompt and the content of the fixtures) names no hidden check: no path into `.task-effort/checks`, and no check file called `accept.py` or `accept_<word>.py` by its name. No fixture has such a check's name | The checks are not in the solver's workspace. A solver that is sent to one reports the task blocked | Every suite |
| Every file under `.task-effort/inputs` that the prompt, a fixture, the rubric or a check names is one of the task's fixtures | That directory holds the fixtures and nothing else | A designed suite |
| The prompt and the rubric ask for no field of the solver's final answer that the answer does not have. The answer is fixed: `status`, `summary`, `artifacts`, `source_references`, `blocker` | A solver cannot return another field. What a task needs beyond them is a file it names, or a statement in `summary` | A designed suite |

A designed suite also calls every check file `accept.py` or `accept_<word>.py`, in lower case;
the examiner is told to pick a name that no file of the repository and no fixture has. Your own
suite may name its checks as you like, and the second and the third rule are then yours to
keep.

### A suite in the format a job used

A file with `"schema_version": 1`, or with a task that has a `development` or `heldout` variant
or `capabilities`, is the format a nanolize job used and is refused with that reason. A study
measures each task as it is and feeds nothing back to anybody who writes code, so a task has
one prompt, one rubric, its fixtures and its checks. To convert such a file: in every task move
`prompt`, `rubric`, `fixtures` and `checks` of `development` up into the task, drop `development`,
`heldout` and `capabilities`, and set `schema_version` to `2`.

## One run

One run is one measurement of one task on one side.

1. **A workspace.** The side's snapshot is copied into a fresh directory under
   `$XDG_CACHE_HOME/nanolize/task-workspaces` (default `~/.cache/nanolize/task-workspaces`), and
   the task's fixtures are written to `.task-effort/inputs/`.
2. **A fresh solver session** starts in the workspace under the frozen model and settings. It is
   told that it is an independent user of the repository with one task: to use this workspace
   and its inputs only, to keep source unchanged unless the task is a `modify` task, never to
   edit existing tests, to put its probes in `.task-effort/scratch`, to verify its work by
   itself, and that acceptance checks which are not in its workspace are run after it
   finished. After that it gets the task's type, its prompt and the paths of its inputs. Its
   tokens, its time and the commands it ran are recorded.
3. **What it changed is saved**, as `changes.json` and `changes.patch`. Some runs end here (see
   [What a run counts as](#what-a-run-counts-as)).
4. **The hidden checks are written** to `.task-effort/checks/`, with the acceptance launcher
   beside them, only at this point. Before that, existing tests the solver changed are put back
   as the snapshot has them, and outside `modify` tasks test files it added are removed unless
   it declared them as artifacts.
5. **Grading.** A program or a judging agent runs the checks ([Grading](#grading)).
6. **The record is sealed** as `record.json`, and the workspace is removed unless
   `--keep-workspaces` was given.

Both sides are measured by this one rule. A measurement's usage is that of its own solver
session and of nothing else.

### Isolation

No session of a study (examiner, solver, judge) may read:

- the study directory: the suite with its hidden checks, the records of every run, the
  snapshots;
- every copy the study has measured, and its snapshot;
- the file the tasks were given in (`--tasks`) and the file of the scope note
  (`--scope-note`). Their resolved paths are kept in `study.json` (`private_files`), so every
  later command denies them too, and a file that is named again from another place is added;
- none of these may lie inside a copy that is measured: a run copies the repository, so a
  tasks file there would be in every session's own workspace, the hidden checks with it. Such
  a path is refused ("--tasks names a path inside the copy to measure (...) ... Keep it outside
  the copy"), also when an earlier command named it and a later one measures the copy that
  holds it ("A path this study keeps from its sessions lies inside the copy to measure (...)
  ... Take it out of the copy ... and run the command again, or measure a copy that does not
  hold it"). The study remembers the path, to deny it, and a run copies what lies there: the
  refusal holds while something lies at that path and is lifted once it was taken out of the
  copy (to another name inside the copy would not do: the tool knows the path, not what the
  file holds). A path inside a copy the study has already measured cannot be named later
  either: that side's snapshot holds it. The copy itself, or a directory that holds it, may be
  named;
- every path named with `--private`, which is kept in the same place. A path that does not
  exist is refused ("--private names a path that does not exist: ..."; a path that is not
  absolute is read from the directory the command runs in), so that a mistyped one does not
  leave readable what it was meant to name;
- the directory where runs work, which holds the workspaces of the other runs. A session's own
  workspace stays its own.

How that is enforced depends on the runner. One thing first, for the runners that nanolize
confines with a Codex permission profile (the first row): the profile reads a path as a
pattern, so it cannot deny a path that holds a bracket (`[`, `]`), a star, a question mark, a
tab, a line break or a carriage return. Under such a runner every path the tool hands the
profile to deny is held to that: a study directory, a copy, a tasks file, a scope note, a
`--private` path, the directory of the workspaces, and the account's places that every
profile denies (where the coding agents keep their saved sessions, where the account keeps its
logins and keys, the temporary directories its sessions share), each as it is named and where
its links lead. One with such a character in its path is refused before any session starts,
with the path and what it is ("... (where the account keeps its logins and keys, in the home
directory or CODEX_HOME) ..."), so also a home directory, a `CODEX_HOME`, a `TMPDIR` or a
cache directory of that kind: "The path ... holds an opening
bracket, a closing bracket: the permission profile that keeps a Codex session from a path reads
it as a pattern and cannot deny such a path, so every session could read it. Move or rename
it, or have what names it point elsewhere while you measure (HOME, CODEX_HOME,
CLAUDE_CONFIG_DIR, TMPDIR, XDG_CACHE_HOME); or measure with a runner whose sandbox hides it".
nanolize's adapters hide such a path, and a runner of your own is not confined by the tool at
all.

| Runner | What keeps a session from those paths |
| --- | --- |
| The built-in runner (`codex exec --sandbox workspace-write`), or a `codex exec` command of your own that names the sandbox mode `workspace-write` or `read-only`, on a POSIX machine | nanolize starts the command under a Codex permission profile made for the call: the paths above are denied, and so are the saved sessions of coding agents, the account's logins and the machine's shared temporary directories. The session gets its workspace, and a session that may write (`workspace-write`) a temporary directory of its own, which lies in its call's record inside the study and goes when the call ends; a `read-only` command gets none. A session also ignores what the workspace says about agents (`AGENTS.md`, skills, a `.codex` configuration) |
| One of nanolize's adapters (`python -P -m nanolize.runners...`), such as the Claude Code role adapter | The adapter is handed the list and hides the paths in the sandbox it builds for its session. The list reaches it whole, whatever characters a path holds (a study in a directory named `2026-11-20T15:30` is hidden like any other), and an adapter that cannot hide a path it was told (a list that arrived broken, a path it cannot look at) starts no session and says why. The list is handed over in two forms at once: as one JSON array (`NANOLIZE_PRIVATE_PATHS_JSON`), which this version's adapter reads, and separated like `PATH` (`NANOLIZE_PRIVATE_PATHS`), as every earlier version wrote and reads it. So when the interpreter that a study's frozen `--runner-argv` names still has an earlier nanolize (the study was begun before an upgrade into a new environment), its adapter hides what it has always hidden, with two exceptions: a path with a colon in it, which that adapter never hid, and a path that is no text (bytes that are not UTF-8), which the earlier form cannot carry for a session's call (an earlier nanolize ended such a call before it began; now the session starts under the earlier adapter with that path not hidden). One more limit under such an earlier adapter: it takes the variable it knows out of its session's environment and passes the other on, so a session can see the names of the private paths there (`NANOLIZE_PRIVATE_PATHS_JSON`), not what lies at them, except at a path of those two kinds, whose place it is thereby told. Keep such paths out of a study that is continued with an earlier installation's interpreter. With `"sandbox": "none"` in the adapter's settings nothing is hidden |
| Any other command: a program of your own, or a `codex exec` command that turns the sandbox off, names another sandbox mode or none, or names a permission profile of its own | Nothing. The command is started as you gave it and is not told the list. The solver's instructions still say to stay in the workspace; no mechanism holds it to that |

The honest limits:

- **This is not a security sandbox against a hostile agent.** It keeps an ordinary session from
  reaching the checks, another run or the other copy, by accident or as a shortcut. It is not
  built to contain a session that works to get out, and the tool makes no such claim.
- **A copy the study has not measured yet is not on the list.** While the first side is
  measured, the tool does not know where the second copy lies. Keep the copies apart, not one
  inside or beside the other in a directory a session works in.
- **Only what is named to the tool is denied.** Another study of the same tasks holds the same
  hidden checks and other sessions' solutions, and it is on no list of this study; neither is
  a copy of your tasks, or a directory of task files, somewhere else on the machine. This
  document itself sends you to a second study directory in some cases (other settings, an
  upgraded agent command line). So keep studies of the same tasks where no session comes by
  them, or name them with `--private`, in each study the other one. A denied file is denied
  by its path: a second name of the same file (a hard link) is not, and a file that was moved
  is readable at its new place until it is named again. Do not save a denied file anew while a
  measurement runs: under one of nanolize's adapters a single file that is replaced (an editor
  that saves by renaming) becomes readable to the sessions that are under way, because the
  sandbox covers the file that was there when the session started. Files inside a denied
  directory are not affected.
- **A session of the built-in runner can tell which side it works on.** Its temporary
  directory lies at `<study>/sides/<label>/runs/<task>/<n>/solver/tmp`. The directories that
  lead to it can be listed, one entry each, and nothing else of the study can be read:
  no file, no other side, no other run. So the session can learn the label of its side, the
  task's id and the run's number, and `$TMPDIR` tells it the same three. If a session is not
  to learn which copy it works on, choose labels that say nothing (`a`, `b`).
- **The checks are also kept back by time.** Whatever a runner enforces, the check files do not
  exist in a workspace until its solver has finished.
- **Checks are code.** A check that a program runs (`--check-python`) is a script of the suite,
  run with the interpreter you named on this machine. That is what `--allow-execution`
  permits.

### Grading

| | When | How |
| --- | --- | --- |
| **Programmatic** | `--check-python PATH` was given and the task is a `modify` or `execute` task | The interpreter runs every check through the launcher, from the workspace root (`PATH -I -B .task-effort/runner/acceptance.py CHECK`). No model is called, so grading costs no tokens, and a reached budget does not stop it. Each check may take `--judge-timeout` seconds. A check that passes decides, and so does one whose code started and did not pass, whatever ended it (the time limit too). One that could not be started (it does not compile, the interpreter cannot be run) leaves the run without a verdict ([Your own tasks](#your-own-tasks)) |
| **A judging agent** | Otherwise: every `understand` and `diagnose` task, and every task when `--check-python` is not given | A fresh agent session gets the task, the rubric, the paths of the checks, the solver's answer and what the tool itself knows of the solver's session: the files it changed, added or deleted (`changed_files`, at most 200 by name) and the existing tests the tool has put back (`tests_restored`). It is told to run every check once through the launcher, in the same form, to verify the cited sources and the declared artifacts, and not to solve the task again or change the solution; that the workspace has no history; and that whether existing tests were left untouched is decided by that list, so it does not block or fail a run because it cannot establish it. It is also told how the launcher runs a check and what a check can import (the workspace root and `src`, nothing installed): that an import of the project outside the launcher fails on a `src` layout and is no blocker, that a check's run through the launcher is the evidence of where imports resolve, how to give a probe of its own the same import path, and that the launcher takes the frozen checks only. It may take `--judge-timeout` seconds, and its tokens count against the budget |

- The interpreter of `--check-python` must be a Python (`python`, `python3`, `python3.12`), and
  the program it stands for must lie outside the workspace. `{worktree}/.venv/bin/python` runs
  the checks in the environment the solver made in its workspace, whose `python` is a link to
  an interpreter outside it. A run whose workspace has no such interpreter gets no verdict
  (the grader is blocked). Anything else is looked for when the command starts, and a word
  that names no program that can be run is refused before anything is kept. The study keeps
  the absolute path of the program the word names then: a bare name (`python3`) is looked up
  on `PATH`, a path that is not absolute (`venv/bin/python`) is read from the directory the
  command runs in. A check runs in a run's workspace, and a later command may stand elsewhere
  or have another `PATH`, where the same word would name another program or none; that program
  decides every verdict. A later command that names the interpreter again has its word looked
  up in the same way and compared by the path it names: another program differs, and so does
  another path to the same program (links are not followed: the interpreter of a virtual
  environment is a link to its base interpreter and is another environment). The refusal names
  both and the ways out: "... this command differs in --check-python. The study runs its checks
  with /envs/a/bin/python3, and this command's --check-python names /envs/b/bin/python3 (...).
  Leave --check-python out to go on with the study's interpreter, or name it by that path. ..."
  So the word a study was made with can be refused later, when `PATH` has changed: leave the
  option out then.
- How a check is run, and what it can import, is said under
  [Your own tasks](#your-own-tasks): the same holds for a designed check, and the examiner is
  told so.
- A judging agent's word alone decides nothing. Its verdict counts only when the commands its
  session ran show a run of every check through the launcher, in exactly the form above, with
  the exit status that fits the verdict. A verdict without that evidence leaves the run without
  a verdict.
- A judging agent that changes the solution, its artifacts or the checks leaves the run without a
  verdict too. A program that runs the checks edits nothing: what changes while it runs is
  changed by the solution's own code under the check, and a check that ran and did not pass
  stays a failure whatever that code changed, left or closed in the workspace meanwhile
  (`acceptance_checks_failed`). Where every check passed and the code changed a file of the
  solution, the run has no verdict (`judge_changed_solution`); where it closed or replaced the
  control directory `.task-effort`, the run is not completed (`workspace_leftover`).
- **The launcher's run decides, not the judge's word about it.** The tool reads from the
  judging session's record which checks it ran through the launcher and how each run ended
  (the exit codes above). A check that ran and did not pass, and never passed, is a failure of
  the solution whatever the judge then answered: failed, blocked, passed, or nothing because
  its session ran out of time. A judge that answers "blocked" although every check passed on
  its record has a completed run. A judge that fails a run whose checks all passed is taken at
  its word (`grader_failed_run`): it ran the checks and held the result against the rubric,
  the cited sources and the declared artifacts. Only where the record holds no run that
  decides (none in the required form, or a check that could not be started) does a judge's
  "blocked" or "failed" leave the run without a verdict.

### What a run counts as

| A run is | The report's word | In `record.json`: `status`, `reason` | Meaning |
| --- | --- | --- | --- |
| **Completed** | `independent_checks_passed` | `passed`, the same word | Every hidden check ran through the launcher and succeeded, and the grader did not fail the result |
| **Not completed** | `acceptance_checks_failed` | `failed`, the same word | A check ran through the launcher and did not pass, whatever ended it, and no run of it passed. What the grader said beside it (failed, blocked, or nothing because its session did not end) changes nothing |
| | `acceptance_command_failed` | `failed`, the same word | The judge passed the run, but its own run of a check did not pass and none succeeded |
| | `grader_failed_run` | `failed`, the same word | Every check passed through the launcher, and the grader failed the result all the same: the rubric, a cited source or a declared artifact |
| | `implementation_change_required` | `failed`, the same word | A `modify` task whose solver changed no source and no dependency file |
| | `unexpected_source_edit` | `failed`, the same word | A task of another type whose solver changed source |
| | `invalid_task_evidence` | `failed`, the same word; `detail` names the reference or the artifact | A cited source file or line that does not exist, a declared artifact that is no file of the workspace (an artifact is a file: a directory is none), or an `understand` task without a source reference |
| | `task_inputs_changed` | `failed`, the same word | The solver changed, added or removed something under `.task-effort/inputs`, `checks` or `runner` |
| | `workspace_leftover` | `failed`, the same word; `detail` names what was left | The solver left its workspace in a state that cannot be graded: a link that leads out of the workspace, a pipe or another special file, a file or a directory it took the permissions from, a name that is no UTF-8, more files than the tool takes stock of (20,000, or 256 MiB), an existing test whose directory it replaced by a link, or the control directory closed to writing |
| | `task_unsupported` | `blocked`, `task_environment_unavailable`; the solver's `blocker` is `unsupported` | The solver itself answered that the code cannot do what the task asks |
| | `solver_gave_up` | `blocked`, `task_environment_unavailable`; the solver's `blocker` is another word | The solver answered blocked (on a resource, on data, on the configuration, or naming nothing) after a session that could work: it had its session and did not do the task |
| | `solver_timeout` | `unverified`, `solver_execution_unavailable`; the solver's `status` is `timeout` | The solver ran into its time limit |
| | `solver_output_limit` | `unverified`, `solver_execution_unavailable`; the solver's `status` is `output_limit` | The solver ran into its output limit |
| | `solver_answer_unusable` | `unverified`, `solver_execution_unavailable`; the solver's `status` is `invalid_result` | The solver returned no usable answer |
| **No verdict** | `solver_blocked_resource`, `solver_blocked_data`, `solver_blocked_configuration`, `solver_blocked_unsupported`, `solver_blocked_none` | `blocked`, `task_environment_unavailable`; the solver's `blocker` is the word's last part | The solver answered blocked, and the record of its session shows that it could not work at all: it made at least one command or tool call and not one of them succeeded |
| | `solver_commands_refused` | What the run recorded, short of a pass | The solver's session made two or more commands and tool calls, not one of them succeeded, and the run did not pass. A sandbox that refuses every command reads like this |
| | `grader_blocked_resource`, `grader_blocked_configuration`, `grader_blocked_data`, `grader_blocked_unsupported`, `grader_blocked_none` | `blocked`, `task_environment_unavailable`; the grader's `blocker` is the word's last part | The grader reached no decision and its record holds no run of a check that decides; or a check could not be started (it does not compile, the interpreter cannot be run) |
| | `solver_execution_unavailable`, `judge_execution_unavailable` | `unverified`, the same word | The agent could not run (an outage, a rate limit), or the judge did not finish |
| | `acceptance_evidence_unconfirmed` | `unverified`, the same word | The judge passed or failed the run, and its session's record holds no run of the checks through the launcher that bears it out (none in the required form, or a check that could not be started) |
| | `judge_changed_solution` | `unverified`, the same word | The solution, its artifacts or the checks changed while the run was graded, and no check that ran failed. A judging agent changed them; or, under a program, the solution's own code did while a check that passed ran (a right solution that writes a source file when it is imported). A solution that passes one check while it rewrites the next is `judge_execution_unavailable`, no verdict either |
| | `task_setup_unavailable`, `task_inventory_unavailable` | `unverified`, the same word | A fault of the machine in the run's workspace: it could not be set up, or the file system failed while its files were listed. Never what the solver left there (`workspace_leftover`) |

The report's word is what the progress line, a `Stopped:` sentence, the report's table and its
JSON (`stopped`, `not_completed_reasons`, a stop's `run_reason`) show. It differs from the
record's where the record has one word for several things: `solver_execution_unavailable` for
a solver that ran into a limit and for an agent that could not run, and
`task_environment_unavailable` for every run that was blocked, whoever blocked it and why.

**The rule behind the table: the verdict is taken from evidence wherever there is evidence, and
a real failure never leaves the completion rate.**

- **The launcher's run of a hidden check decides**, whoever started it (the program of
  `--check-python`, or the judging agent, whose session records it). Passed: completed, unless
  the grader fails the result. Ran and did not pass, for whatever reason once the check's code
  had started: not completed. No word of a judge turns a failed check into a run without a
  verdict.
- **A solver that gives up is not completed**, whatever blocker it names: it had its session
  and did not do the task. The one exception is a session that could not work at all, by its
  own record: see [Evidence that a session could work](#evidence-that-a-session-could-work).
- **What a solver leaves in its workspace never buys a run without a verdict.** A link that
  leads nowhere, in a circle or to a directory of the workspace is recorded as the link it is
  and never followed, and the checks run and decide. What cannot be recorded so, or would not
  be safe to grade (a link out of the workspace, which a check that a program runs would
  follow to files the session itself could not read; a pipe; an entry without permissions; a
  name that is no UTF-8), makes the run not completed (`workspace_leftover`), with the entry
  named.
- **No verdict remains for five things only:** an agent that could not run (an outage, a rate
  limit); a session that could not work at all; a grader that reached no decision, or whose
  verdict has no run to bear it out, and that left no run of a check that decides (or a
  judging agent that changed the solution); a check that could not be started; a fault of the
  machine in the run's workspace (it could not be set up, or the file system failed while it
  was listed). None of them says whether the task can be done on this copy, and none of them
  is the solver's doing.

Runs without a verdict are bounded: after three in a row a task gets no further run on that
side ([The measuring loop](#the-measuring-loop)). The report names how many each side had,
beside the completion rate they are not in, and says so when the two sides differ in them.

#### Evidence that a session could work

A sandbox that refuses every command of a session, or keeps it from the copy, is the
environment's fault and no verdict on a task. The tool reads it from the session's own record:
**the commands and tool calls the runner reported, and how many of them succeeded.**

| Runner | What its record holds of a session |
| --- | --- |
| The built-in runner, or a `codex exec` command of your own | Every shell command with its exit code. A Codex session reads, searches and runs through shell commands, so a session that could work has commands that succeeded |
| One of nanolize's adapters, such as the Claude Code role adapter | Every shell command with its exit code, and every call of another tool (reading, writing, searching a file) with whether it succeeded: such a session works with file tools, and its shell commands alone would show nothing of that |
| Any other command | The commands it reports (`nanolize.command` events), if it reports any |

What follows from it:

| The record shows | An examiner's design | A solver that answers blocked | A solver whose run did not pass otherwise |
| --- | --- | --- | --- |
| A command or a tool call that succeeded | Taken | **Not completed** (`solver_gave_up`, or `task_unsupported`) | A verdict, as graded |
| Commands or tool calls, and not one that succeeded | Not taken; the command stops (`environment`) | **No verdict** (`solver_blocked_...`); the command stops (`environment`) | With two or more: **no verdict** (`solver_commands_refused`), the command stops (`environment`). With one: a verdict, as graded (a session may try one tool that is not installed) |
| Nothing at all | Not taken under the first two runners (`design_without_reading`); taken under a command of your own, whose record may simply name no command | **Not completed**: nothing shows that the environment kept it from working | A verdict, as graded |

Where there is no evidence that the environment was at fault, a run counts as the task's: a
runner of your own that reports no commands gives none, so under it a solver's "blocked" is
always not completed, and a sandbox that refuses everything would show as tasks that are not
completed in their first runs on both sides.

A completed and a not completed run are both measurements: they count as attempts and in the
completion rate. A run without a verdict is no measurement and counts nowhere: its tokens are
still spent, and its task stays open on the side.

## The measuring loop

`task-effort-measure` brings every task of one side to `--runs` runs with a verdict, in this
order.

1. **One run of every task first.** Each task that has no run with a verdict on this side gets
   one, at most `--concurrency` at a time.
2. **A task whose first run was not completed goes no further on this side.** Either the task
   cannot be done on this copy or its design is at fault, and more runs of it would only cost.
   The command says so and exits 1, also when it is asked again:

   ```text
   Stopped: Task retry-on-timeout was not completed in its first run on nanolized (acceptance_checks_failed), so it is not run again there: it cannot be done on this copy, or its design is at fault. The grader said: The request is not sent again after a timeout. accept.py AssertionError at line 10: 1 request was sent, 3 expected
   ```

   The sentence ends with what the run's record shows: "The grader said: ..." (its reason, the
   check that failed and its evidence), "The solver said: ..." (its summary), or the `detail`
   the run recorded. The report keeps the task with its one attempt and leaves it out of every
   ratio. The other tasks go on. A run that is not completed after the first one does not stop
   its task: it counts in the completion rate and is not repeated.
3. **The rest is estimated against the budget.** Every run that is still missing is counted as
   the dearest run of its task so far, solver and grading together: runs of one task differ by
   a factor of two and more, so the mean of a few would often be too little. When the sum is
   more than the budget has left, none of the rest is started:

   ```text
   Stopped: The 9 runs still to do are expected to use about 2.94M tokens, each counted as the dearest run of its task so far, and 868,268 of the budget of 1,500,000 are left: none was started. Raise --max-total-tokens to at least 3,572,320 (more if a run costs more than the dearest so far), or ask for fewer --runs.
   ```

   The sentence names what is left, the budget and the budget that would do to the token. For
   one run it reads "The one run still to do is expected to use ...". (These two sentences were
   printed with the stand-in agent of [the sample below](#the-text-report), the second for a
   budget of 1,500,000; the grader's words in the first are the stand-in's.)

4. **The rest runs**, at most `--concurrency` at a time, until every task has its runs or the
   measurement is stopped.

What else can happen:

- **Adding runs.** The same command with a larger `--runs` runs the difference; steps 3 and 4
  apply to it. A smaller `--runs` than a task already has runs nothing and removes nothing.
- **An interruption.** Sealed runs stay. A run that was under way stays open. The next
  measurement of the side first counts what the calls of every open run used and removes its
  workspace, whether or not that run is asked for again. A run that is still needed is then set
  aside and made again under its number, from the solver. While a process of an interrupted
  call is still alive, the command stops and asks to be run again once it ended.
- **An agent that could not run.** A session that exits with an error or is cancelled (an
  outage, a rate limit) says nothing of the task. Its run is set aside and made once more at
  once, whatever happened to that run number earlier. When the agent cannot run then either,
  twice in a row within one command, the run is sealed without a verdict and the side stops:
  "The agent could not run twice in a row ... Check the runner, then run the command again."
  Runs under way finish, and no further one starts.
- **A solver whose session could not work at all** (not one of its commands and tool calls
  succeeded, see [the evidence](#evidence-that-a-session-could-work)) stops the command at once
  (stop reason `environment`): "The solver of task retry-on-timeout in run 1 on original could
  not work in its environment (solver_blocked_configuration). That is no verdict on the task: the run
  counts nowhere and the task stays open on this side. The solver said: ... Its first command
  that failed returned: ... What its commands returned is in .../solver/stdout.ndjson. Where
  every command is refused before it runs, the session's sandbox keeps it from a program it
  needs ... Put the environment right and run the command again." The sentence quotes the
  solver's own words and what its first refused command returned, as far as the session's
  record holds them. Every further run would meet the same environment, so none is started.
  [What the built-in runner needs](#what-the-built-in-runner-needs) names the usual cause.
- **Runs without a verdict** are listed in the report and counted nowhere, and the command
  exits 1. After a first run without one: "The first run of task retry-on-timeout on original
  gave no verdict (grader_blocked_configuration): it says nothing of the task, counts nowhere,
  and the task stays open on this side. The grader said: ... Run the command again to repeat
  it." After a second one in a row: "Task retry-on-timeout has had 2 runs on original and none
  with a verdict (the last: grader_blocked_configuration): ... Run the command again to repeat
  it; after 3 in a row the task is held." Where a task has runs with a verdict and some
  without: "... gave no verdict and count nowhere. Run the command again to replace them". The next measurement adds runs under further numbers until the task has
  `--runs` runs with a verdict.
- **Three runs in a row without a verdict hold a task on that side** (stop reason
  `no_verdicts`, for that task): "Task retry-on-timeout gave no verdict in 3 runs in a row on
  original (grader_blocked_configuration), so it is not run again there: something other than
  the task is wrong, and each further run would only cost. The grader said: ... The last
  record: ... These runs count nowhere, and the other tasks go on. Once it is put right, run
  the command again with --retry-no-verdict." The count is that of the task's latest sealed
  runs on the side, read from the saved records: it is kept from one command to the next, a
  run with a verdict ends it, and no other task's runs enter it. A task that is held gets no
  run from a later command either, which says the same sentence and exits 1, while the other
  tasks are brought to their runs. `--retry-no-verdict` lets each held task run again in that
  command, and nothing more: it gets the runs it still misses as any task does (one run first
  when it has none with a verdict yet, and the rest only when that one has a verdict), and at
  most three further runs without a verdict. A run with a verdict ends the count and the task
  goes on as before. Where the runs of that command gave no verdict again, the task's latest
  runs in a row still have none, so the next command finds it held and the option is needed
  again; the stop says so ("... gave no verdict in 4 runs in a row ... run the command again
  with --retry-no-verdict"), whatever the command was.
  A task that has a run without a verdict behind it gets no more runs at a time than would
  reach the three; only runs of a task that were under way together when its first one came
  back without a verdict can make it more.
- **The tasks take turns.** After the first runs, the runs still to do are started task by
  task in turn, not all of one task before the next.
- **The budget is reached** while runs go on: see [Cost and budget](#cost-and-budget).

## Metrics and statistics

### What is measured

Every token and time figure comes from the solver sessions of completed runs. A completed run
whose solver did not report complete usage, or reported no token at all, is in no token or time
figure, and the report says how many there are.

A solver session's tokens fall into four categories, which add up to its total:

| Category | Tokens | Weight |
| --- | --- | --- |
| `uncached_input` | Input that was neither read from the provider's cache nor written to it | 1 |
| `cached_input` | Input read from the cache | 0.1 |
| `cache_write` | Input written to the cache. Only a runner that reports it has any (nanolize's Claude Code role adapter does); with any other runner it is 0 and such input is uncached input | 1.25 |
| `output` | Output, reasoning included | 5 |

| Metric | What it is |
| --- | --- |
| **Weighted tokens** | Each category's tokens times its weight, summed: one number for a run's relative cost, counted in uncached input tokens. It is the study's primary metric, named in `study.json` |
| **Total tokens** | The four categories summed without weights: all input, cached input included, plus output |
| **Each category** | By itself |
| **Time** | The seconds the solver session took |
| **Completion rate** | Completed runs over attempts (completed and not completed runs) |

**`--weights`.** The weights are a convention for relative cost, not a price list. To use the
ratios of your own model's prices, name the categories that differ:
`--weights cached_input=0.25 output=4` (several pairs may also share one argument, with
commas). A weight is a number at or above zero, and at least one is above zero. Given to the
first command of a study, the weights become the study's own. Given later, or to `task-effort-report`,
they recompute that report from the saved runs without running anything, and the report says
so in its second line ("Weights of this report (not the ones the study froze): ...").

### Ratio and interval

Costs of repeated runs are skewed and differ by factors more than by amounts, so they are
compared on the log scale.

- **A side's typical value** is the geometric mean of its completed runs. That is what the
  cells of the report's table hold.
- **The ratio** of a task is the later side's geometric mean over the first side's.
- **The interval** is a 95% Welch interval on the logs of the runs, which does not assume that
  both sides vary alike. It needs at least 3 completed runs on each side. With fewer, the
  report gives the ratio and says "too few runs for an interval".
- **Several tasks** are combined as the mean of their log ratios, every task with the same
  weight, so that no task counts for more because it costs more or has more runs. The error is
  combined from the tasks' own errors, and there is an interval only when every task has 3
  completed runs on both sides. The figure describes these tasks and says nothing about
  others. A task without a completed, metered run on a side is in no ratio and is listed
  apart. A metric for which some task has no ratio (a category of which one of its runs has no
  token) is combined over the tasks that have one, and its line says so: "(over 2 of the 3
  tasks)".

How the text reads a ratio with its interval:

| The interval | The report says |
| --- | --- |
| Lies wholly below 1 | `saves 18% (interval 1% to 32%)` |
| Lies wholly above 1 | `costs 22% more (interval 4% to 43%)` |
| Lies wholly on one side, with a percentage below one | That percentage to a tenth, so that a small difference does not read as none: `saves 0.4% (interval 0.1% to 0.7%)` |
| Reaches 1 | `no difference seen` |
| Cannot be given | `too few runs for an interval (3 completed runs a side are needed)` |
| No ratio: a run of a side has no tokens of that category | `no ratio (a run of a side reported none)` |

"No difference seen" is a statement about these runs, not about the code: the interval may
still hold a saving the runs are too few to show.

### How many runs

Under each comparison the report says how many runs would show a difference:

```text
At the spread measured so far, seeing a difference of 10% / 20% / 30% with 80% power takes about 62 / 15 / 7 runs a side (now 10 and 10).
```

The figures come from the spread of the weighted tokens of the runs measured so far, pooled
over both sides and averaged over the tasks. Each is the fewest runs a side at which a true
saving of that size is read as a saving with a probability of 80%. The rule plans for the
interval the tool itself reports: a saving is read as one when that interval, with Student's t
at the degrees of freedom the runs will give it, lies wholly below 1. It does not count on a
spread known beforehand, which would promise too much of a handful of runs, so studies
simulated at the planned runs show the saving about 80% of the time when the spread is what
the figure was computed from. A spread that was itself measured on a few runs is uncertain
(with 5 runs a side the planned runs showed the saving in about 75% of simulated studies), so
read the figures again as runs come in. The figures are never below 3. "Now" is how many completed runs each side has.

How fast an interval narrows depends on that spread. The table below is an illustration at the
spread of one measured example, in which two runs of the same task on the same copy could
differ by a factor of two. Another task, model or code base has another spread, and the line
in your own report is the one to go by.

| Runs a side | Typical interval when the sides do not differ | A saving that is seen with 80% power |
| --- | --- | --- |
| 3 | 0.40 – 2.57 | about 75% or more |
| 10 | 0.70 – 1.43 | about 41% or more |
| 20 | 0.79 – 1.28 | about 30% or more |
| 40 | 0.84 – 1.19 | about 22% or more |

At that spread, seeing a difference of 10% / 20% / 30% takes about 212 / 48 / 20 runs a side.

### Notes the report adds

A comparison carries a note when one of these holds:

| Note | When |
| --- | --- |
| "The completion rates of the two sides differ: the token figures compare only the runs each side completed." | The completion rates over all tasks are 20 percentage points or more apart |
| "A task with no completed, metered run on a side is listed apart and is in no ratio." | A task was left out of the ratios |
| "The two sides were measured on different days: the model or the agent command line may have changed between them." | The measurements of the two sides do not all fall on one day (UTC) |
| "The two sides were measured under different versions of the agent command line." | The versions recorded for the two sides differ (the built-in runner's `codex --version`) |
| "One side is a Git repository and the other a plain directory: the first was frozen without the files Git ignores, the second with every file it holds." | A commit is recorded for one of the two sides and none for the other |

A comparison without the note on different days ends with "Both sides were measured on the same
day under the same version of the agent command line." The second half is left out when no
version is recorded for the sides, as with a runner of your own, or when the versions differ.

### The text report

The report of a study with one designed `modify` task and 10 runs on each of two sides. The
text is the tool's own output. The agent behind it was a stand-in that reported made-up usage,
so the numbers show the layout and how the lines are read; they are no measurement of anything.

```text
Suite: 1 task (modify) · model MODEL / high · primary metric: weighted tokens

Task retry-on-timeout (modify): Retry a request that timed out
           completed / attempts  weighted tokens   total tokens   time
original   10 / 10               73,148            204,437        3 min 57 s
nanolized  10 / 10               66,124            182,734        3 min 14 s
(each cell is the geometric mean of the completed runs)

nanolized ÷ original
  weighted tokens  0.90   95% interval 0.74 – 1.10   no difference seen
  total tokens     0.89   95% interval 0.71 – 1.13   no difference seen
  uncached input   0.88   95% interval 0.65 – 1.19   no difference seen
  cached input     0.89   95% interval 0.71 – 1.13   no difference seen
  cache write      no ratio (a run of a side reported none)
  output           0.92   95% interval 0.71 – 1.18   no difference seen
  time             0.82   95% interval 0.68 – 0.99   saves 18% (interval 1% to 32%)
  At the spread measured so far, seeing a difference of 10% / 20% / 30% with 80% power takes about 62 / 15 / 7 runs a side (now 10 and 10).
  Both sides were measured on the same day under the same version of the agent command line.

Spent: design 305,000, solving 3.98M, grading 445,568, together 4.73M tokens (budget 6M)
```

Reading it: on these ten runs a side the smaller copy used 10% fewer weighted tokens, and the
interval from 0.74 to 1.10 reaches 1, so no difference is seen. Seeing a saving of 10% would take
about 62 runs a side at this spread, one of 20% about 15. The sessions were faster on the
smaller copy, by 18%, and that interval lies below 1. The runner of this study reports no cache
writes, so that category has no ratio.

With several tasks the comparison lists each task with its weighted and its total tokens, then
"all N tasks, each with the same weight" with every metric. Under a side's row the table adds
what there is to say of it: "not run again after its first run was not completed (...)", "not
completed: ..." with the reasons, "2 runs without a verdict, counted nowhere", "1 completed run
without usable usage, in no token or time figure". Runs without a verdict also stand in the
row itself, beside the rate they are not in ("4 / 4  +3 no verdict"), and under a comparison:
"Runs without a verdict, in no figure: original 0, smaller 3." with the note "The two sides
differ in their runs without a verdict, which are in no rate and no token figure: see why
those runs gave none before reading the comparison." when they differ (in `report.json`:
`no_verdict` for each side and each task, `no_verdict_runs` and the note
`no_verdict_runs_differ` in a comparison). With one side the report ends "One side is
measured. Measure another copy into this study to get a ratio.", and while no run of the study
has a verdict it ends "Nothing is measured yet."

`report.json`, and `--json`, hold the same and more: for every side and task the attempts, the
completed runs, the completion rate and each metric's geometric mean; for every comparison each
task's and the combined ratio of every metric with its interval, standard error and degrees of
freedom, the tasks left out, the completion rates, the runs needed and the notes; the cost; and
the tool's own list of limits.

## Cost and budget

Measuring is expensive. A run is a whole agent session on a copy of the code base: often a
hundred thousand to several hundred thousand tokens a run, cached input included. One task with
10 runs on each of two sides is then several million tokens.

A judging agent is a session of its own for every run, and it can cost as much as the solver or
more: in one real study of a `modify` task (16 runs) the judging sessions used about 1.3 times
the tokens of the solver sessions, so more than half of the study went to grading. Checks that
a program runs (`--check-python`) cost no tokens. The sample report further down was made with
a stand-in agent and shows no such proportion.

- **What counts against `--max-total-tokens`.** The total tokens (input with cached input, plus
  output; not the weighted tokens) of every call of the study: the call that designs the tasks,
  every solver session and every judging session, on every side. Calls of runs that were set
  aside (an interruption, an agent that could not run, settings that were replaced) or got no
  verdict count too: they were paid for. Programmatic checks use no tokens. A
  call that ended without complete usage (it was stopped) is counted as the largest complete
  call of its role, so the budget can count more than the calls reported.
- **The default is 6,000,000** for the whole study, both sides together.
- **Before the rest of a side starts,** it is estimated, each missing run as the dearest run of
  its task so far, and not started when the budget does not cover it (step 3 of
  [the loop](#the-measuring-loop)). The sentence names the budget that would do, to the token;
  a run that costs more than the dearest so far needs more.
- **When the budget is reached** while runs go on, no further call starts, and a call that is
  still running is stopped; its run stays open and is run again by a later measurement. The
  command exits 1: "The token budget is reached (SPENT of BUDGET). Raise --max-total-tokens and
  run the command again: the saved runs stay and only the missing ones are run." Both figures
  are given to the token.
- **A command can end with exit 0 and more counted than the budget it was given.** The budget
  decides whether a call starts, and a call that has started is not cut short for its last
  tokens: when one of the last runs costs more than the dearest so far, every run is sealed,
  the command exits 0, and "Spent" (or "The budget counts") stands above the budget.
- **A solver session that finished is graded where no model grades.** Checks that a program
  runs (`--check-python`) use no tokens and are not stopped by a reached budget. A judging
  agent is a call like any other: at a reached budget it does not start, the run stays open,
  and a later measurement makes that run again from its solver, which is paid for a second
  time.
- **Usage is known when a call ends.** Calls that run at the same time can therefore take a
  study somewhat past its budget before any of them has reported.
- **No usage at all.** When no call has reported its tokens, the budget cannot bound anything
  and the measurement stops (`usage_unavailable`): check the runner's records in the study
  directory.

The last lines of the report say what the study has spent so far:

```text
Spent: design 305,000, solving 3.98M, grading 445,568, together 4.73M tokens (budget 6M)
The runner named a cost for N of M sessions: X.XX USD together (for reference).
```

When calls ended without reporting their usage, the budget counts more than was spent, and a
line after "Spent" says so, as do the two budget sentences (in `report.json`:
`cost.counted_tokens` and `cost.calls_without_usage`). From a stand-in study in which one
solver call was stopped:

```text
Spent: design 0, solving 697,458, grading 64,416, together 761,874 tokens (budget 6M)
The budget counts 1.07M: 1 call ended without reporting its usage and is counted as the largest call of its role.
```

```text
Stopped: The one run still to do is expected to use about 326,732 tokens, each counted as the dearest run of its task so far, and 1,000 of the budget of 1,068,466 are left (1,067,466 count against it: 761,874 that calls reported, and 305,592 for calls that ended without reporting their usage, each counted as the largest call of its role): none was started. Raise --max-total-tokens to at least 1,394,198 (more if a run costs more than the dearest so far), or ask for fewer --runs.
```

The second line appears only when the runner names a cost for its calls, as nanolize's Claude
Code role adapter does: N of the study's M agent sessions named one, and X.XX is their sum. A
check run that a program made (`--check-python`) is no session and is not counted. It is the
runner's own figure, shown for reference: no ratio and no budget uses it.

## Running it with Claude Code

The built-in runner is `codex exec`. To measure with Claude Code, name nanolize's Claude Code
role adapter as the study's runner:

```bash
nanolize task-effort-measure ./repo --study ./study --label original --model MODEL \
    --runner-argv '["python", "-P", "-m", "nanolize.runners.claude_role", "--settings", "/path/to/claude-settings.json", "{result_path}", "{schema_path}"]' \
    --allow-execution
```

- `python` is the interpreter nanolize is installed in. `-P` is required: a command that starts
  the adapter without it is refused.
- **Name the model with `--model`.** The adapter's command names none (its `-m` is Python's),
  and a study without a known model is refused. `--model` is what the study records and
  reports; the sessions themselves run on the model the settings file gives them, so name that
  one. The same holds for `--effort` and the file's `effort`.
- **The settings file** says how the adapter runs its sessions: the model, the effort, the
  sandbox, what to hide and what to expose. It is described under "Claude Code adapters" in
  [graph-rewrite.md](graph-rewrite.md). The adapter hides the study's private paths in its
  sandbox by itself (see [Isolation](#isolation)). Name the file by its absolute path, once and
  written out (`--settings FILE` or `--settings=FILE`): the adapter is started in each
  session's workspace, where a relative name would be another file or none, so a command that
  names it otherwise is refused.
- **The settings file is part of what the study freezes.** The adapter reads the file at every
  call, so its content is digested into the comparability settings. Once the study's first run
  has a verdict, a file whose content changed is refused ("the settings file of the runner's
  adapter changed since (its model, its effort or its sandbox?)"), on the same side and on the
  next: the model, the effort and the sandbox of the sessions cannot change unseen. A file
  that cannot be read is refused at any time. A file that changes while a command measures
  stops it, and the run that was under way is not sealed
  (see [What is frozen and what is not](#what-is-frozen-and-what-is-not)).
- **What a session did is on its record.** The adapter reports every shell command of a
  session with its exit code and every call of another tool (reading, writing or searching a
  file) with whether it succeeded, and nothing of what the tool was given or answered. The
  study reads from it whether a session could work at all
  ([Evidence that a session could work](#evidence-that-a-session-could-work)).
- **Cache writes are a category of their own.** The adapter reports the input that was written
  to the cache apart from the rest, so `cache_write` has figures and a ratio, and its weight
  (1.25) enters the weighted tokens. The figure reaches the study through the adapter's usage
  event; the adapter's own `result.json` does not hold it apart (there it is inside
  `input_tokens`). The adapter also names what Claude Code said each call cost, which the
  report totals in its last line.
- **Turns and reasoning are not told apart.** The adapter reports one aggregate for the whole
  call, which names neither, so in a run's record the solver's `usage` has `observed_turns` 0
  and `reasoning_output_tokens` 0. Reasoning is inside the output tokens.
- **The version of Claude Code is yours to hold still.** The executable fingerprint a study
  freezes is that of the program the command starts, here the Python interpreter, and no
  version of the Claude Code program is recorded. Measure both sides in the same period, with
  the same Claude Code.

Any other runner is named the same way: `--runner-argv` is a JSON array of strings in which
`{worktree}`, `{result_path}` and `{schema_path}` are replaced for each call. The command is
started in the session's workspace with the instructions on standard input. It writes its
answer, one JSON object that fits the schema, to the result path, and reports its usage and
the commands its session ran as events on standard output: without them a run has no token
figure and a judge's verdict has no evidence. A shell as the command (`sh`, `bash`), a command
that resumes or forks a session and a program that is not found on `PATH` are refused before
anything is kept: every session of a study is a fresh one. Whether such a runner keeps its
session from the study's files is yours to see to ([Isolation](#isolation)).

## Limits

- The figures hold for these tasks, this model and this version of the agent command line.
  They are no general measure of how hard a code base is to work in.
- Tokens are compared over completed runs only. A run that was not completed counts in the
  completion rate. A side that completes fewer of its runs has its token figure from the runs
  that went well, so read the ratio beside the two completion rates.
- An interval says how far the runs measured so far pin the ratio down. It does not cover a
  difference in the tasks, in the model's behavior over time or in how each side was set up.
- Measure both sides in the same period. A model or an agent command line that changes between
  the two measurements changes the cost too; the report notes sides measured on different
  days.
- A Git repository and a plain directory are frozen by different rules (the first without the
  files Git ignores), so two such sides can differ in more than their code; the report notes
  it.
- For a copy that keeps only a part of the functions, the tasks must be about functions both
  copies have: measure that copy first, or give a scope note. A task that cannot be done on a
  side is listed apart and is in no ratio.
- A few tasks are a small sample of what users do with a code base. The combined figure is
  the average over the tasks of the suite and of no others.
- Weighted tokens are a convention for relative cost (the weights are in the report), not a
  price list.
- Workspaces, prompts and sessions are kept apart and a session is denied the study's files,
  but this is not a security sandbox against a hostile agent. With a runner that is neither
  `codex exec` nor one of nanolize's adapters, nothing enforces it. Another study of the same
  tasks, and task files kept elsewhere, are denied only when they are named with `--private`.
- The token budget stops further calls once reported usage reaches it. Calls that run at the
  same time can pass it before they report.
