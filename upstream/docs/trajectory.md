# Trajectories: a record of what a run did, and a page of it

A run leaves its records in a state directory: what the host agent reported to the run page, the
job's journal, its ledger of artifacts, its public record, one record for every model call. They
are many files of several shapes, the job's public record keeps only its newest hundred events,
and `nanolize reset` removes all of them.

A **trajectory** is one JSON file that holds what those records say of the run, in one shape with a
version. It stays when the state is gone, and it is what a person, a script or an agent reads to
see what a run did, why, how long it took and what it cost. The **trajectory page** is one HTML
file made of one or more trajectories: it shows the run over time, and at any moment chosen on its
timeline what ran then and the repository's function graph with the tests that passed by then.

```bash
# while the job runs: every event is kept, and the page follows the run
nanolize trajectory record --state-root STATE --output run.json --site run.html --follow

# after it ended (or at any moment): what the state holds now
nanolize trajectory record --state-root STATE --output run.json
nanolize trajectory record --job-dir STATE/jobs/jobs/JOB_ID --output run.json

# a page of one run, or of several side by side
nanolize trajectory site run.json --output run.html
nanolize trajectory site main.json parallel-off.json parallel-on.json --output compare.html --title "tqdm, three runs"

# a page of no run: it opens the trajectory files chosen (or dropped) in the browser
nanolize trajectory site --output viewer.html

nanolize trajectory show run.json
```

The tool is part of no job. It reads saved records and writes only the files it is told to write:
it starts no agent, runs no check, imports nothing of the target project, and changes no file of
the state (`tests/test_trajectory.py` holds that against a job that really ran). It has no MCP
tool: an agent that wants a trajectory runs the command.

## Recording

| Option | Meaning |
| --- | --- |
| `--state-root STATE` | The run's state directory. Alone it names its newest run; `--run-id` names a run page's run, `--job-id` a job |
| `--job-dir DIR` | A job directory instead: a job that was started without a run page, a fork (`job-fork`), or a job whose state directory was moved |
| `--output FILE` | The trajectory. A trajectory of the same run that is already there is continued: its events and its label are kept, and `recorder.snapshots` counts the recordings. A file of another run is refused |
| `--follow`, `--interval N`, `--max-seconds N` | Record again every N seconds (5) until the job has ended, or for at most N seconds. A job that waits for its owner has not ended |
| `--site FILE` | Also write the page of this trajectory, at every recording |
| `--call-records DIR` | A directory with the Claude Code adapters' own records of the job's calls (their `record_dir`), which say what each session cost. The directories that the job's runner settings name are read without this option |
| `--label TEXT` | A name for the run, shown beside the project's name |
| `--detail owner\|public` | See [What a trajectory holds, and what it never holds](#what-a-trajectory-holds-and-what-it-never-holds) |

**Why follow a run.** A job's public record holds its newest hundred events and the run page's
record its newest hundred of the host agent's. A trajectory recorded only at the end has those; one
that followed the run has all of them, because each recording adds what is new to what the file
already holds. Everything else of a trajectory is read whole at every recording: the journal is
append-only and artifacts are never rewritten.

The same holds for what is true only while it happens. How far a long step is (the checks of a
comparison that have their result, the knockouts of a capture, the stage and round of a test design)
stands in the job's public record while the step runs and in no record afterwards. A recording
keeps it as a sample (`samples`) whenever it finds it changed, so a run that was followed can be
replayed with its progress, and a run recorded once has only its last state.

A run before its Submit has no job: its trajectory holds what the host agent reported and nothing
else, and following it picks the job up once it exists.

## The document

`kind` is `nanolize.trajectory` and `schema_version` is 1. A reader refuses a newer version
(`trajectory.load`). Times are ISO 8601 in UTC, durations are seconds, tokens are counts.

| Field | Holds |
| --- | --- |
| `project`, `label` | The project's name (the run page's, else the repository directory's) and the owner's label |
| `recorder` | `nanolize` (the version that recorded), `recorded_at`, `first_recorded_at`, `snapshots`, `detail`, and `complete`: whether the job had ended |
| `run` | What the host agent reported, or null for a job recorded without a run page: `run_id`, `created_at`, `language`, the two stages before the job (`discover`, `scope`: `status`, `summary`, `metrics`, `steps`, `updated_at`) and `events` |
| `job` | `job_id`, `status`, `phase`, `strategy`, `branch`, `base_commit`, `created_at`, `ended_at`, `pair`, `settings`, the job's public `result`, and `progress`: the job's records of the contract it froze (`freeze`: the readiness audit, the baseline's counts, the leaf tests, the designed tests, each design call by leaf, the gaps the contract already holds), its `limits`, its `counters`, and `quality`, `export`, `scope_check`, `unresolved` where it has them, as the run page reads them |
| `steps` | Everything the job did, oldest first (see below) |
| `visits` | The path through the stages as the run page draws it: consecutive steps of one stage are one visit, and a visit of an earlier stage than the one before it starts a new `lap` |
| `sessions` | Every model session (see below) |
| `candidates` | Every candidate: `id`, the `step` that saved it, `saved_at`, `made` (by whom, in which mode, restored from or merged of what, the group that made it, the reason given), `files`, `commit`, `comparisons`, `current` / `selected` / `delivered`, and `accepted`: whether its evidence shows its behavior accepted, as the run page counts it |
| `comparisons` | Every comparison with the original: `id` (its artifact), `step`, `at`, `candidate`, `scope` (`full` or `targeted`), `outcome`, `checks` (`total`, `passed`, `not_passed`), `not_passed` (each check's name, status and capabilities) and `size`. A comparison whose record is too large to read (more than 256 MiB) has `unreadable` (`reason`: `too_large`, `bytes`) and, from the journal's line of its call, `scope`, `status` and the `size` a controller job's line holds: no `checks` |
| `graph` | The job's function graph and what places it in time (see [The run at a moment](#the-run-at-a-moment)); absent for a job that had no plan |
| `samples` | The job's state at the moments a recording found it changed: `at`, `status`, `phase`, and `step_progress` while a long step ran |
| `events` | The job's events: `time`, `phase`, `message`, `codes` |
| `owner` | `questions` (the controller's questions with the owner's answers), `flagged_checks`, `unknowns` |
| `draft` | For the main job of a pair: `job`, `steps`, `visits`, `sessions`, `candidates`, `comparisons`, `events`, `owner` and `totals` of its draft job |
| `totals` | `wall_seconds` (submission to the last record), `active_seconds` (the job's own count of its run time), `rounds`, `calls` (by status), `author` (attempts, repairs, optimizations), `sessions` (by role: sessions, seconds, tokens, cost), `candidates`, `comparisons`, and `size` as the newest full comparison measured it |
| `catalog` | The names a reader needs: the stages, the actors, and each job tool's title, stage and actor (`run_flow.catalog`). A page names nothing itself |
| `sources` | Each record that was read, with `missing` or `unreadable` where it was not (`function graph` is `no plan yet` for a job that has not planned). `result.performance` (and `draft job's result.performance`) is there when public detail left a job's `performance` out because it is no record the job's public view knows |
| `limitations` | What a trajectory is no evidence of |

### Steps

Every step has `kind`, `id` and `n` (its position).

| Kind | Fields |
| --- | --- |
| `session` | A worker launch: `session`, `reason` (`start`, `resume`), `at` |
| `round` | A controller round: `round`, `started_at`, `seconds`, `ended_at`, `outcome` (`applied`, `invalid`, `unavailable`, …), `reason` (the controller's own words), `default` and `advice` (what the repair policy advised), `followed`, `tokens`, `cached_input_tokens`, `calls` (each chosen call: `tool`, `params`, `when`, `request_id`, `background`, `dropped`), `follow` (how far it delegated to the mainline), `corrected`, `errors`, `acceptance` (where the job stood against delivery when the round was asked: status, best reachable, gaps) and `sessions` |
| `call` | A tool call: `tool`, `stage`, `actor`, `by` (`controller`, `policy` for a step of the mainline or of the fixed order, `owner`), `round`, `index` (its place in the round's answer) or `follow` (its place in a delegation), `when` (its condition), `started_at`, `seconds`, `ended_at`, `status`, `outcome`, `tone` (`good`, `bad`, `warn`, `neutral`), `candidate` (what it ran on), `made` (the candidate it saved), `artifacts`, `detail` (the few fields the run page shows), `params` and `result` as the journal keeps them, `records`, `sessions` |
| `owner` | An owner's write that saved ledger artifacts (`job-authorize`): `name`, `at`, `artifacts` |

A call that never ran keeps its receipt: `status` is `not_triggered` (its condition was not met),
`skipped` or `invalid`, and it has no time. For a job that has not ended, the calls of its newest
round that wait their turn are steps with `status` `pending`.

`records` says what the artifacts a call saved hold, in a few fields of each: a comparison's scope,
counts, checks that did not pass and measured size; an author call's role, mode, changed files and
how much of its drafts repeats the original; a candidate's making; an installation's counts; a
delivery's gaps. The artifacts themselves stay in the job.

### Sessions

One entry for each model session: `id`, `role` (`controller`, `author`, `test_designer`,
`test_reviewer`, …), `started_at`, `seconds`, `ended_at`, `status`, `exit_code`, `tokens` (`total`,
`input`, `cached_input`, `output`, `reasoning_output`), `turns`, `model`, `effort`, `sandbox`,
`cost_usd`, `where` (the folder of its record, or the author's workspace) and `step`. Where the
job's records say which capabilities a session works on it has `capabilities`: a test designer its
leaf (with the `round` of the design and the `batch` past the first), an author of a parallel group
the capabilities of its request, an author called by itself those of its call's scope. A call for
the whole selection names none, and neither does a reviewer of several leaves.

- A controller's session belongs to its round (`controller/NNNN/`), and takes the round's clock.
- An author's session is a line of `author-usage.jsonl`, which says when it ended.
- Every other role's session is the harness's record of the call (`run.json`). That record has no
  clock: its time is the file's (`clock: "file_time"`), which is right on the machine that ran the
  job and wrong after a copy that does not keep times.
- A design that is taken again (an earlier call of it did not end) takes over the sessions an
  earlier call completed, a designer's, a finishing session's or a reviewer's: each gets the
  earlier session's record again, with `taken_over`, no time and no usage. No model ran for such
  a record, so it is no session: it is in no list and in no sum, and it does not make the cost a
  lower bound. The session that ran is the earlier call's, which has its own record. `sources`
  says how many there were: `call records` reads `N read, M taken over`, where the N records
  read hold the M that were taken over, so `15 read, 4 taken over` is 11 sessions.
- `step` is the call that ran for the longest part of the session's time, among the calls whose
  work the session's role does.
- `cost_usd` is what a Claude Code adapter's record says the session cost. A session that was
  stopped reports none, so `totals.sessions.cost_usd` is a lower bound unless `cost_complete` is
  true, and null means that no session reported a cost, never that the run cost nothing.

### The run at a moment

Every step, session, candidate and comparison has its times, so a reader can say what ran at any
moment. `graph` adds the function graph in the same way. It is the graph the job's run page shows
(`run_dashboard._function_graph`), recorded as the job held it when the trajectory was written:

| Field | Holds |
| --- | --- |
| `nodes` | The capabilities: `id`, `parent`, `label`, `description`, `features`, `files`, `depends_on`, whether each is `in_scope`, `required`, `locked`, `uncovered`, and its `leaf_test` state |
| `checks` | The checks of the contract: `name`, `capabilities`, `role`, `group`, `compare`, `tests` (the tests of the check), `tests_total`, the original's result (`baseline`, `baseline_failed_tests`), and `designed`: whether the test design added it |
| `rounds` | Each round that has results: `n`, `mode`, `status`, `complete`, `checks` (each check's `status` and the tests that failed), the `candidate` it compared, and `at`: when its results came |
| `planned_at`, `baselined_at`, `designed_at` | When the plan was made, when the baseline was first captured, when the test design ended |
| `rebaselined_at`, `sealed_at` | When the baseline was captured again with the designed tests (their results on the original are known from then on), and when the contract was sealed (from then on a page shows results by round) |
| `history` | Which leaves had no valid test of their own (`leaf_test`), as each recording found it: `{at, leaf_test: {capability: state}}`, one entry whenever a recording finds another state. A run that was followed holds the state of each moment; a run recorded once holds its last |
| `scopes` | The capabilities of each scope |

The graph of an earlier moment follows from these: none before `planned_at`; the plan without the
original's results until `baselined_at`; the checks marked `designed` from `designed_at`, with their
results on the original from `rebaselined_at`; the assigned tests until `sealed_at` and the results
by round after it; a round's results from its `at`; and the leaves without a valid test as the
newest entry of `history` before the moment says (of a run recorded once: its last state, from the
last capture of the baseline on). The page does exactly this (`graphAt` in `trajectory.js`). It is
a reconstruction, and `limitations` say so: a check's list of tests is the list the job ended with.

A call whose condition was not met (`not_triggered`) has the time it was passed over and no end: it
never ran, and no moment shows it as running. A run that still goes ends, for a page, where its
record was last written (`recorder.recorded_at`): what runs then is drawn up to there. An author
call that still runs has no session yet in such a record (the author's usage is written when the
call ends), so the page names the call and no session for it.

## What a trajectory holds, and what it never holds

A trajectory is the owner's record. **`owner` detail** (the default) keeps what an agent wrote (a
round's reason, the instructions of an author call, a question and its answer) and each call's
parameters and result as the journal keeps them, with the names of files and checks. A controller
works without the source, so none of that is source code; it is still text about a private project.
It also keeps the job's result as the job wrote it. For a job that holds what its project declares
of performance, that result lists each claim as the owner's pages show it: the file and the line
the claim stands at, the words it quotes there (up to 500 characters of that file), what is
measured, the project's own command and the number of GPUs the project names, and beside the
claims the models of the GPUs a measurement ran on (`result.performance.claims`, `gpu_models`).

**`public` detail** keeps two kinds of things, and they are not alike.

*The words of the run's public records, as written.* The run page's record and the job's public
record are what a run page shows to whoever opens it, with a few texts of the job's own files that
it shows beside them. A public trajectory keeps these words:

- of the run page's record (`run`), the two stages the host agent reported with their summaries,
  steps, metrics and events;
- of the job's public record, its events (`events`), its error (the first 300 characters) and why
  it waits where that record says them, the names the record itself gives (the branch, the phase,
  the ids of the checks and capabilities that failed), and its result;
- of what the controller left for its owner, the first 300 characters of each question, of each
  reason it flagged a check and of each open question, and never an answer;
- of a controller round, where the job stood against delivery when the round was asked
  (`acceptance`), with the tool's sentence of why nothing can be delivered and of what went stale
  (the first 300 characters of each).

These words are the host agent's, the job's and its tools' own, and nothing bounds what they say.
They can name files of the project (one of a job's events lists the files a candidate does not
hold, and the file a performance claim stands in may be among them), the scheduler's account and
partitions, and what the host agent chose to say of the project's claims.

The job's result stays as the job wrote it but for its `performance`, of which public detail
keeps what is listed here and nothing else. It is what the job's own public pages keep of that
record (`performance_evidence.public_view`): the `status`, the `reason` of a job that measured
nothing, the `scope`, the `place`, the numbers of the comparison, and the counts by reason, by
leaf, by repair and by capability, each only where it has its form. Of each performance claim it
keeps what a tool's answer says of it (`performance_evidence.claim_outcomes`), nine keys: `id`,
`capability`, `device`, `status`, `compared`, `gpus`, `reason`, `outcome` and `uncompared` (why
a measured claim was not compared). Not kept: where the claim stands (`source`), what is measured
(`measures`), how the project runs it (`run`), its `kind`, the number of its `criteria`, how many
GPUs the project names (`claimed_gpus`), the models of the GPUs (`gpu_models`), and any key that
view does not list. Claims that are no list are not kept. A `performance` that is no such record
(no object, a status the view does not know, a number it cannot read) is left out whole, the
recording goes on, and `sources` say so in the line `result.performance`: such a job is not one
that measured nothing.

*Of the owner's records, ids, enums, counts and times.* From the journal, the artifacts, the model
sessions, the plan and the function graph a public trajectory has no reason a controller gave for
a round, no instruction, no parameter or result beyond `detail`, no name of a file or a check, and
no answer of the owner. Of the function graph it keeps each capability's id and its place in the
tree (the job's result names capabilities by their ids too) without its title, description,
features or files; a check is `check-N` with its counts and results, and no test is named. Of
`job.progress` it keeps the counts of the freeze, the limits and the counters.

**Read a public trajectory before it is shared.** It has no reason of a round, no instruction of
an author call, no parameter or result of a call and no answer of the owner, but the words listed
above are in it as they were written.

Beyond the words a claim quotes in `owner` detail, neither holds a file's content; and neither
holds a check's command, output or environment, a runner's command, a model's answer or a
credential. Paths under the job directory, the state directory, the repository and the home
directory are written as `<job>`, `<state>`, `<repository>` and `~`.

A trajectory records what a run did. It is no evidence of preserved behavior beyond what its
comparisons observed, and it makes no claim of semantic equivalence; its `limitations` say so in
every file. Do not commit trajectories of private projects. Read a `public` trajectory before it is
shared, and publish of an `owner` trajectory only what the owner chose to show. The command says
which of the two it wrote a page of: `nanolize trajectory site` says when a page holds owner
detail, and it and `record --site` say of a page of public detail that it holds the words of the
run's public records and is to be read before it is shared. With `--json` the command prints no
such line: its answer is JSON alone, and names the detail of each trajectory of the page (a followed
recording that is stopped answers with its notice and that line instead).

## The page

`nanolize trajectory site` writes one HTML file that holds its style, its scripts and the
trajectories. It opens from a disk or any static host, loads nothing from a network and sends
nothing (its own content policy allows neither), and shows every text of a trajectory as text.

The page shows the run **at a moment**. A line on the timeline marks it; it starts at the end of the
record. Click the time axis or drag along it to move it, step to the beginning or end of the next
step, or let it play (the whole run in a minute, or one or ten minutes of the run each second).
What lies after the moment is drawn paler, and two parts follow it: *At this moment* under the
timeline and the function graph.

| Part | Shows |
| --- | --- |
| **Summary** | Run time, rounds, calls, sessions, tokens, cost, candidates, the last full comparison, the size against the original; the result with its gaps; the job's settings |
| **Timeline** | What ran when, in lanes: the host agent, the owner and the worker, the controller's rounds, the tool calls, and each role's sessions, one row for each that ran at the same time. A bar's color says how its step ended; the strip above names the stage and the lap. Idle stretches (a job that waited for its owner) are folded. Clicking a bar opens its step. *At this moment*: the job's status and stage then, the calls that ran and for how long, how far a long step was (where a sample of that time says so), the model sessions at work by role, what the sessions that had ended had used, the candidate and the newest comparison, the last event |
| **Function graph** | The repository's capabilities as a tree, each with the state of its tests at the moment: before the baseline the checks assigned to it, then the original's results, then the results of the newest round that had them, with the round that was at work named. A frame marks a capability a session works on then (designing tests, writing, repairing), and one whose session ended within the running step. Clicking a capability lists its checks and every test with its result; the rounds are tabs. It is the run page's own panel (`run-graph.js`), which the page feeds with the graph of the moment |
| **Job records** | The job's records of the contract it froze, its limits, its counters, the quality of the result, the delivered copy and the scope check, each record under its own name |
| **Steps** | Every round with the controller's reason, what it was advised and where the job stood, and every call under it; the calls no round chose under Mainline. Opening a call shows its instructions, parameters, result, what its records say and its sessions. A search looks in all of it; filters keep the calls with problems, the author calls or the comparisons |
| **Candidates** | The checks passed and the size at each comparison, every candidate, every comparison |
| **Model sessions** | Sessions, time, tokens and cost by role, and every session |
| **Owner**, **Before the job**, **Events** | The questions and flagged checks; what the host agent reported; the job's events |

A page of several trajectories starts with a table that sets them side by side (status, strategy,
time, rounds, calls, tokens, cost, final checks, final size). The page is in the run page's language
unless `--cn` or `--en` says otherwise, and switches at a click; a trajectory's own texts stay as
they were written.

**Open trajectory files** in the page's header (or a file dropped on the page) shows other
trajectories in the same page: one, or several to compare. The files are read in the browser and
sent nowhere, so `nanolize trajectory site --output viewer.html` is a viewer for any trajectory, and
a trajectory recorded by an earlier nanolize opens too, without the parts it does not hold.

A link may say in which language and on which of its runs a page opens: `page.html?lang=zh-CN&run=2`.

### The example page, and runs of which only a Markdown trajectory is left

[trajectory-demo.html](trajectory-demo.html) is the trajectory page with three runs: the
unattended run of 2026-11-24 on tqdm, recorded while it went (`--follow`), and two runs of
detectron2 whose state stayed on the machine that ran them.

```bash
python scripts/trajectory_demo.py build RUN.json::LABEL RUN.md::LABEL ...   # writes docs/trajectory-demo.html
python scripts/trajectory_demo.py refresh                                   # after changing an asset the page uses
python scripts/trajectory_markdown.py build RUN.md RUN.json                 # a trajectory rebuilt from Markdown
```

Of some runs only a trajectory *written as Markdown* is left: tables of the events and operations
of its jobs, its controller rounds, its model sessions, its author calls and its comparisons.
`scripts/trajectory_markdown.py` rebuilds a trajectory from such a document. It reads the tables
as the run page's replay does (`run_page_trajectory.read`) and puts the journal it rebuilds
through the recorder's own reading of a journal (`trajectory._steps`, `_visits`, `_totals`), so a
step of a rebuilt trajectory has the shape of a recorded one and the page needs to know nothing
of it. What the Markdown does not say stays out: a call has no parameters, result or records, a
round no reason; the function graph has the leaves the document names under one root and the
checks its comparisons found failing (`truncated`: a leaf whose checks never failed says that
they are not listed); nothing was sampled while the run went. Such a document says so itself:
`recorder.rebuilt` is `markdown`, its `limitations` end with a line about it, and the page marks it
"rebuilt from a Markdown trajectory". The job shown is the newest main job of the run with the
draft job of its pair.

A page kept beside the code goes stale when the trajectory page's scripts or styles change:
`trajectory_site.refresh(path)` writes it again from the runs it holds (`trajectory_site.held`),
and a test fails for `docs/trajectory-demo.html` until `scripts/trajectory_demo.py refresh` ran.
The example page holds its runs with owner detail, so only runs of public projects belong in it.

## Reading a trajectory in a script

```python
import json

run = json.load(open("run.json"))
steps = {step["id"]: step for step in run["steps"]}
for row in run["comparisons"]:                      # how each comparison went
    print(row["candidate"], row["scope"], row["outcome"], row["checks"]["passed"], "/", row["checks"]["total"])
for step in run["steps"]:                           # every reason the controller gave
    if step["kind"] == "round":
        print(step["round"], step["seconds"], step["reason"])
author = [item for item in run["sessions"] if item["role"] == "author"]
print(sum(item["seconds"] for item in author) / 60, "minutes of author sessions in", len(author))
```

`nanolize.trajectory` is the same in Python: `record(...)` returns the document, `record_to(output,
follow=True, ...)` writes it, `load(path)` reads one, and `nanolize.trajectory_site.build(files,
output)` writes the page.

## Adding to it

- **A job tool** needs nothing: its stage, actor and title come from the catalog, and its
  parameters and result are kept as they are. Give its artifact kind a summary in
  `trajectory._records` when a reader should see more than its id.
- **A record a job writes** (a new file of the job directory): read it in `trajectory._job_parts`
  through `_load`, which names it in `sources`, and keep what it says as ids, counts and bounded
  texts.
- **A field** that only adds is no new schema version. A field whose meaning changes is:
  raise `SCHEMA_VERSION`, and keep the page reading the older one.
- **A word of the page**: write it in English in `trajectory.js` and add its Chinese to `ZH`;
  `tests/trajectory.test.cjs` fails for a word without one.
- **What the run page's graph shows** reaches this page by itself: the page holds `run-graph.js`
  and `run-dashboard.js` (for the words they share) as they are, with the graph's styles cut from
  `run-dashboard.css` between two comments (`trajectory_site.GRAPH_STYLE`), after the theme every
  page holds ([theme.md](theme.md)). `run-dashboard.js`
  starts nothing on a page without the run page's flow, and the page answers the panel's one request
  (`/api/graph`) itself. A new field of the graph that should be shown at a moment is recorded in
  `trajectory_state.graph` and placed in time in `graphAt`.
- **The page in a real browser**: `tests/browser_trajectory_smoke.cjs` records a job that really
  ran and drives its page (it runs when a Playwright module and a Chromium are named, as its head
  says).
