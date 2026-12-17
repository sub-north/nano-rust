# The run page

`nanolize run-dashboard` (MCP `start_run_dashboard`) serves one local page for a run. It only
reads saved state and binds to loopback.

The run's link opens the [overview page](run-overview.md) at `/`: the capabilities as a sky of
stars colored by their progress, and one bar for the run. This page, the run page in full, is at
`/detail`; "Detailed progress" on the overview leads here, and "Overview" in this page's masthead
leads back. Both read `/api/run`, `/api/catalog` and `/api/graph`. The overview also reads
`/api/plan`: the capabilities of the run's plan in labels, counts and names, before a job exists
from `review-plan.json` (which a review saves beside its `review.html` when it starts) and after
that from the plan the job froze. The two pages share the functions that read a capability's
checks (`run-progress.js`) and the tab's title and icon (`tabState` and `tabIcon` in
`run-dashboard.js`), so they say the same of one run.

A fixed job walks its stages in one order. A controller job has none: its agent calls the job's
tools in the order it chooses, goes back to earlier stages, compares before a candidate exists
and delivers when it decides to. The page therefore draws no pipeline of its own. It draws the
run's **flow**: what was done, in what order, by whom, and where the run is now.

To see it without running anything, open [run-page-demo.html](run-page-demo.html) in a browser.
It is the page itself, with a player bar that feeds it two real runs, moment by moment, rebuilt
from the runs' trajectories (see [The pages that replay runs](#the-pages-that-replay-runs)). To
compare what it shows with pair and parallel off and on, open
[run-page-cases.html](run-page-cases.html): four timelines of one project, written by hand.

## What the page shows

Over everything, the header: the run's outcome or state in a word, the stage it is in, its job, and
how long the whole run has taken (from the host agent's first record, or the job's first event,
to now; of a run that ended, to its job's last event). The browser tab says the same to whoever
left the page open: its title begins with "Needs you" while the run waits for its owner and with
the outcome once it has ended, and its icon is the mark with a dot of the state's color. "Notify me" asks the
browser's leave once and then shows one desktop notice when the run comes to need its owner or
ends; the choice is kept in the browser.

| Part | Answers | Read from |
| --- | --- | --- | --- | --- |
| **Now** | What is the run doing or waiting for, who is doing it, who chose it, how far the running step has come (the layer or layers an implementation call writes; what a long freeze step reports of itself, and of a comparison with the original how many of its checks have their result, of how many, and how many may run at once: `job.step_progress`), what bounds the step where a record says so (the time its knockouts are given, how long one author session may run), what comes next in the batch. A job that waits for its owner says so in one sentence, and under it what it needs: the open question or revision request in full, or the job's last event, which names what stopped it. A question the job waits for has a box under it for the owner's answer and a button that sends it (while the job's review serves; a revision request is authorized by its owner's command, never from a page), and the job's resume stands there too, not only under the stage's detail. A run that delivered says what it delivered (its size against the original, the delivered candidate's behavior checks, the local copy's folder and where it lies, and a link to the report the job generated, which the page itself serves). A delivery with gaps says under its sentence whether anything fell short or its gaps are only checks nobody configured; in that case the outcome keeps its word and is drawn as an outline. That is decided from the page's criteria of a delivery (the Outcome item of stage 06) and, where the result names them (`job.result.acceptance.gaps`, a controller job's), from the gaps the delivery recorded: the gaps are "only checks nobody configured" when every criterion that does not hold is one nothing was configured to check and every recorded gap is one such a criterion accounts for (today: the installation check, where none is configured). A recorded gap that a criterion which does not hold stands for is said by that criterion; the one exception is a check nobody configured in a note that says what fell short, which names neither that check nor its gap. Any other recorded gap is said by its name, after the criteria that do not hold (the owner's preparation recipes that did not pass beside the delivered candidate, an unstable observation: gaps no criterion of the page stands for; also a gap whose criterion holds by the page's own records), twenty names at most and then how many more, and nothing is then drawn as an outline. An entry of the list is a gap's name or an object whose `gap` is one, and a name is a code: small letters, digits and underscores, a letter first, 64 characters at most. Whatever else the record holds (an entry of another form, or `gaps` that are there and are no list) is said last, once, as recorded in a form the page cannot read, and such a record is never the lighter case. A result without recorded gaps (a fixed job's, or `gaps` that are null) is read by the criteria alone. Before Submit and after a delivery a link leads to the stage detail that holds the selection page or the delivery. A test design whose designers are at work says how many of its sessions write tests at once. While the draft job of a pair still works, a second line says what it does (its running step and how long that has run, a parallel group's authors counted, the layer or layers they write, how far its comparison is): the two jobs work at the same time. In parallel mode a draft job does not end with its first implementation: once it has compared what it wrote, the line says that it compares and repairs, and whether the main job still freezes or has sealed its contract and waits for the draft job to end. Under it, the milestones reached | `flow.focus`, `flow.milestones`, `job.pause`, `job.events`, `job.result`, `job.step_progress`, `progress.ledger`, `progress.limits`, `progress.export`, `progress.report`, `draft` |
| **Flow** | The path through the stages as it was taken. One column for each stage, one row for each *lap*: the run starts a new row whenever it goes back to an earlier stage, and the row says why (repair, optimize, restore, re-freeze). A cell holds the steps of that visit, grouped by who chose them (`Rn`: the calls of controller round n; rounds of one call each that follow one another share a heading, `R1–5`; `mainline`: a controller job's steps that no round chose, which are its freeze, its first implementation and its first comparison, and in parallel mode its freeze and the steps between the author calls of the first implementation, since a round is then held before each of those calls; `fixed order` in a fixed job). What happens at the same time stands one under the other: a step lists the sessions that work inside it, each by its name with a dot of its own: a parallel group's authors, each by the scope it writes (a speculating group's by its version), and a test design's designers of its newest round, each by the leaf it writes tests for (more than six: those that run or wait first, the rest counted). No session says how long it ran. Under a comparison with the original that runs stands one line: a bar as wide as the share of its checks that have their result, and in words how many of how many and how many may run at once (on a compute node how many there are and how many may run at once, not how many have their result). The draft job of a pair stands under the first lap, in the same columns, and a rail at the left joins the two jobs' rows (the run's own says Main job): one row, and in parallel mode, where it goes on to compare and repair until the main job seals, one more row for each time it went back, which says why (repair, re-freeze, hand-over). A step is called by what it does (the catalog's `title`); its tooltip holds the tool's id and summary. Calls that wait their turn are dashed. Lookups are counted, and so are the calls that had nothing to do because the job has that part switched off (no installation check, no performance acceptance, or a comparison of performance in a job whose project declares none): such a call opens no visit of its stage. The legend under the flow, closed as the page opens, says what a stage's color means (who works in it) and what a step's dot means: done, failed or regressed, not run / with gaps / blocked / waiting, running, done without a verdict, skipped, planned. It lists only the dots this run's flow has, and `Rn` only for a job with a controller. The host agent's steps of a stage it is through, each done or skipped and none failed, are one line ("8 steps done · 1 skipped") that opens at a click | `flow.visits`, `flow.steps`, `flow.stages`, `flow.strategy`, `draft` |
| **Agents** | Who hands work to whom. As the page opens, one line: the actors of the hand-over in flight, in the order work passes between them, and the step. "Show all agents in their layers" draws every actor (the viewer's choice is kept in the browser). The actors then stand in their layers, top to bottom: people (the owner), the entry agent (the host agent), orchestration (the controller, and the fixed order, titled Mainline in a controller job), the job's tools (the worker), and whoever a tool starts (the author, the test agents, the verifier). The line between two layers says how work passes down it. Each actor shows its state (working, waiting, needs you, idle, away, not yet, not in this run) and the step it is on; one with no part in the run keeps its place, dimmed. The hand-over in flight is a moving line through the actors it joins: blue for a call, with who chose it and what it is; amber while the run waits for its owner. Clicking an actor opens its last step | `flow.lanes`, `flow.path`, the catalog's `layers` |
| **Progress** | The tokens and the run time against the owner's limits. One line under them opens the rest ("More counts and settings"; a job whose records count neither tokens nor time shows what it has): controller rounds, author calls, optimization rounds, tool calls and, in parallel mode, the mode's settings and the concurrency. A job whose controller's questions do not pause it says so. The tokens are counted as the owner's limit counts them: the job's controller and authors, and for the main job of a pair what its draft job's authors and controller reported, imported or not. What the draft job of a pair used is a row of its own: its controller rounds, its author calls, its authors' tokens and its controller's (both part of the tokens above). Nothing before a job exists | `flow.budgets`, `flow.lanes`, `draft.used` |
| **Stage detail** | What the stage is for, in a line, and the selected stage's gates, records, candidates, controller rounds, the function graph, the selection page (stage 02, until Submit; in this frame it opens on the capability graph alone, and its Show details button opens its summary, test scope, scope check, notes and chat; where performance acceptance is on for what the project declares, the project's performance claims are listed among those notes, and the button's label ends with how many there are, after the notes it counts ("Show details · 1 note · 5 performance claims"; "· 1 performance claim" for one; "· no performance declared" where the project declares none)) and the job's controls. What is open, running, failed or a gap stands by itself; the stage's items that are settled (done or skipped, with nothing among their criteria that is not) are one line that opens ("5 done · 1 skipped"), and so are the records' own values (the contract and the revisions in force, the counters). One skipped item is never behind that line: where the owner turned performance acceptance on and the project declares no performance, the sentence that says so (the gate of stage 05, the item of stage 06) stands by itself, since nothing else on the page says why the option did nothing. The tables under the stage's items (parallel groups, rounds, candidates, controller rounds) are closed as the page opens too, each headed by its name and how many rows it has; whatever the viewer opens stays open. Of a delivery's criteria, one that nothing was configured to check says so ("Installation check — not configured") and is drawn as skipped, not as a gap that something left; the outcome stays the job's own. After its criteria the Outcome item lists the gaps the delivery recorded that no criterion which does not hold stands for, each as a gap by its name (twenty at most, then how many more), and last one line where the record holds something the page cannot read. It lists them for every job that ended and whose result records gaps (`job.result.acceptance.gaps`), a delivery with failures too, where a recorded failure stands as a gap like any criterion that does not hold; for a delivery that completed with gaps they are the lines the sentence under the page's first line says, which leads here. A result without recorded gaps (a fixed job's) has no such line. In stage 03, a job that designs tests says what the design left: the tests it accepted, rejected and pinned, the refused files that no designer was asked to correct with the tests and scenario functions they held, the scenario functions taken out of accepted files before they ran, and the designer attempts that gave nothing to review, counted by how each ended (`progress.freeze.designed_tests`, from the job's `designed-tests.json`). Among those attempts the record counts, for a language of C/C++, Rust or Go of which no file could be built where the job's checks run, each of its leaves that got no designer, by why (`toolchain_not_available`, `build_failed_on_original`, `not_collected`, `shell_fails_in_edition`): no designer was asked for them. A job whose owner turned performance acceptance on, and only such a job, also shows its performance repairs against the owner's limit (stage 04), each round's comparison with the original on the frozen benchmarks as counts (stage 05, for a controller job each candidate's; `progress.attempts[].performance`, from the job's `attempts/<n>/performance.json`, never a benchmark's file, function or sentence) and, once it delivered, the item "Performance against the original" (stage 06, from `job.result.performance`): done when the comparison passed, a gap otherwise. A job that measures what the project itself declares (the default) lists the project's claims under that item, one line each, after the claims in numbers: how many were measured on the delivered code, how many have a frozen benchmark that the delivered code was not measured against, and how many have no benchmark (where no comparison ran, only how many have a frozen benchmark and how many have none). A claim the delivered code was measured on says on which device, with how many GPUs against how many the project named, and how it ended; a claim whose benchmark is frozen (timed on the original when the contract was frozen) and that the delivered code was not measured against says that, for which device and why, and is never said to be measured; a claim without a benchmark says why it was not measured (`job.result.performance.claims`; the quoted words and the sentence are the owner's and stand in the report). A job whose manifest declares the project's own benchmark commands lists them under the same item, after the claims: one line for each number of a command (which way is better, the medians of the original and of the candidate, how much worse or better the candidate is with what it was allowed, the spread of the original's repeats, and the verdict; a number that is no criterion says so, with why) and one line for a command that did not run on the original when the contract was frozen, with why (`job.result.performance.commands`). Why a claim or a command was not measured is said in the page's own words, in both languages; a reason the page has no words for is shown as its code, with spaces for its underscores. Where the project declares no performance the page says that in one sentence in stages 05 and 06, never as a gap and never as preserved: nothing was measured, and nothing was to be held. Besides that sentence such a job reads as one without the option (`progress.limits.performance.not_declared`): it shows no budget and no count of performance repairs (stage 04), no performance column in the rounds' and the candidates' tables, and no performance repair among the priorities of its next action (stage 05). A delivery whose controller left questions open or blocked, or called reviewers, lists them in stage 06 (from `job.result.unknowns` and `job.result.reviews`): each question nobody settled with what blocks it, a criterion "No question left blocked" that a blocked one fails (the gap `unresolved_unknowns`, named "Blocked questions not settled" wherever the page lists gaps), and each reviewer's report by id with the number of its findings and whether it is about the delivered code, never a finding's text; the reports change no status. Opens for the stage the run is in; click a stage or a step to open another. The page's address then names the open stage by its position, `#stage-1` to `#stage-6`: a link saved from an earlier version's page, which had eight stages, opens the stage that stands at that position now (`#stage-5` was Rewrite and is Verify & repair), and a position beyond the sixth opens the stage the run is in | the stage model and `progress` |
| **Function graph** (in the stage detail) | Stage 02, after Submit: the scope after the selection or before it, at a click. Stage 03: the checks assigned to each selected capability and the original's result. Stages 04–05: every round's result. The graph opens on the capabilities, each with the count of its checks and tests; "Tests in the graph" lists each capability's tests under it, each with its own result and, for a designed test, its name read as words (the viewer's choice is kept in the browser). Clicking a capability lists every test of its checks, in the loop with its result in every round. While somebody works on capabilities, they are framed, in every one of these views: a leaf a designer writes tests for, the capabilities of the scope an author of a group writes, and those an author call that runs by itself works on (the scope it names, or the capabilities it names: `detail.writes`) (working on it, queued, done in this step, not completed in this step), with a line under the name that says what is done to it and, in a pair, that it is the draft job's author. A capability two sessions name says both. The frames go once no such step runs: the graph then shows what the records say. A graph of a large plan shows a part of it and says so; in such a graph a capability whose checks it does not list says "Its checks are not listed here", not that it has no tests, its panel says the same, and the graph's sentence counts the checks listed and, of a round, the capabilities whose checks are not listed apart from those that were not tested The graph uses the width it has: the capabilities with nothing under them come first as a grid of cards, then the groups, which share each row in proportion to what they hold and lay their own cards out in as many columns as fit (one column on a phone). | `/api/graph`, and `flow.steps` (the run's and the draft job's) for what is worked on now |
| **Activity** | Closed as the page opens: one line with the number of steps and the newest one ("Show every step" opens it; the viewer's choice is kept in the browser). Open: every step, newest first, narrowed to decisions, tools or people; a last tab, Events, lists the run's events as they were recorded, in the words of the host agent and of the job. A controller round that chose one call has no line of its own: the call's line says what the round saw and cost | `flow.steps`, and `events` and `job.events` for the Events tab |

### What the page says in a few particular cases

- **A run nobody attends** (`unattended=on`: the review's record says `unattended`, and the view's
  `review` carries it). Its Submit is the host agent's own step, "Submitted the scope for the owner",
  in the host agent's group of the flow and of the activity. Until the job exists the header says
  "Submitting the scope" and the Now bar "The host agent is working: …": the page does not say that
  it waits for its owner, and the tab does not say "Needs you". (Before, such a run was drawn as its
  owner's Submit, and for the seconds before the job the page asked for one.)
- **Optimization rounds of which none is left though none was used**: the row says "none is made
  for size alone" (`budgets.optimizations.withheld`), not "0 left". The rule is
  `strategies.advice.size_only`.
- **A leaf without a valid test of its own** carries a line in the function graph's tree ("No valid
  leaf test", or "Exempted: not covered"), in every mode of the graph. Its sign may well be a pass:
  the checks assigned to it can all pass on the original while none of them is a valid leaf test.
- **A cap's reason** (stage 03 and 06) is said in the page's language, and a reason that only
  repeats its gap is left out.
- **Author calls** in stage 04's sentence are the calls the flow draws: one that only reviews
  ("Author call · reviewer") is a call, though it makes no attempt of its own.
- **A comparison whose record is too large to read.** The page, the status tool and the
  trajectory read a comparison of a candidate with the original with a bound of 256 MiB
  (`records.MAX_COMPARISON_BYTES`; every other record with 32 MiB). For one that is larger the
  round's or the candidate's comparison says "record too large (N bytes)" in place of its counts
  (`unreadable`: `reason` `too_large`, `bytes`): it has no status, no counts and no size, the
  candidate's acceptance is not known, and the function graph lists the round without results.
  The rest of the job is shown as it is. A record that is a link, or that cannot be parsed, is
  still a failure of the page's data.
- **What an edition does not include, and what it keeps as the original's.** A finished run says
  first what its edition does not include because nothing on this machine could verify it
  (`result.dropped_capabilities`), with what to type to keep it (`untested=keep`, or the paths
  under `carry=`). Where a delivery keeps files as the original's, the top shows two figures, the
  rewritten part (the job's own, kept files on neither side) and the whole repository (kept files
  on both sides), and what the tokens are made of (`result.size_parts`): rewritten smaller, not
  in this edition, kept as the original's. Stage 06 lists, after the outcome: what is not in this
  edition; the size, part by part; what is kept as the original's, by the group of its reason;
  the pair on this machine; the names between kept files and rewritten code; what to keep next
  time and the candidates, each with the text to type; and what the delivery lacks against the
  original. Only a missing name between kept and rewritten code is a gap.
- **Two jobs on one machine** (a local pair: `pair=on` where no scheduler is installed) say so in
  stage 03 from the first event on: where the two jobs run and how their sessions' processes are
  kept apart (each in a process space of its own, or by an instruction in the prompts).
- **The review page** lists, before the Submit, what the plan keeps as the original's (files,
  tokens, share of the source, reason), what else could be kept with the text to type, how far
  the whole repository can shrink, and what this edition will not include: a capability its
  host listed as not verifiable on this machine opens unticked, whatever preset is shown,
  marked "Not in this edition", and a tick selects it like any other.

## The model the page draws

`/api/run` answers with the run's view. Its `flow` (`run_flow.build`) holds:

| Field | Meaning |
| --- | --- |
| `steps` | One entry for each thing that happened, oldest first. `kind`: `progress` (a step the host agent reported), `owner` (the submission, an authorization), `session` (a worker launch), `round` (a controller round: what it chose, the advice it saw, its tokens) or `tool` (a job tool call) |
| `visits` | The path: consecutive steps of one stage are one visit, with its `lap`. A visit of calls that only wait is `queued` |
| `stages` | Each stage's state now (`pending`, `active`, `done`, `looped`, `paused`, `gap`, `failed`) and how often it was visited |
| `focus` | The one thing the run does or waits for: `state` (`active`, `attention`, `waiting`, `ended`), `actor`, `stage`, `what`, and the step's position |
| `lanes` | Each actor's state and its last step. A tool call is a step of whoever chose it, of the worker that runs it and of whoever does its work |
| `path` | The hand-over in flight: `actors`, from the one that handed work over to the one that has it, and `direction`. `down`: a call (who chose it, the worker, who does its work; before the job, the owner's request to the host agent). `up`: the run waits for its owner. No direction: one actor works by itself, or nothing is in flight |
| `milestones`, `budgets` | How far the run is, independent of the order it takes |

A tool step says who does the work (`actor`), who chose it (`by`: `controller` with its `round`,
`policy` for a step that no agent chose, `owner`), its `state`, its
`outcome` with a `tone` (good, bad, warn, neutral), the candidate it ran on, how long it took,
and a few fields of what it was about (`role`, `mode`, `scope`, counts). A `policy` step is the
fixed order's in a fixed job and the mainline's in a controller job (`flow.strategy`), and the page
says so wherever it names who took such a step: in the flow, under the run's sentence and in the
stage detail (an operation that has not ended, a delivery that was held back, a parallel group). A parallel group's step has `detail.authors`: one entry for each request, in order, with the
`scope` it names, its session's `state` (`waiting`, `running`, `ended`, `unknown`) and how its
author ended (`status`); where the page's ledger says them, the `capabilities` it writes (ids:
those of its scope, or the ones it names). The step of the job's newest test design has
`detail.designers`: one entry for each designer session that started, by round and name, with
the `leaf` it writes tests for (a capability id), its `round` and `batch`, its `state`
(`running`, `ended`, `unknown`) and its `status`, read from the names of the sessions' own
records, whether a record is there and, of a runner's record, its status alone
(`progress.freeze.design_sessions`, `run_dashboard._design_sessions`). A session that waits
for a free slot has no record yet: the step's own progress counts it. No session carries a
time: the page says who works on what, not for how long.

A step that runs for long says how far it is in `job.step_progress`, a field of the job's
public record that is there while the step runs (`tool`, and what that tool counts): a
capture's stage and its knockouts, a design's stage and round (and, while its designers work,
for how many `leaves` they write tests and in how many `sessions`), and of a comparison with the
original its `checks`: `total`, `done` (those whose result stands), `at_once` (how many may run
beside each other now: the checks the baseline marked as safe run in private copies, as many at
once as the job has check workers, one by default and up to sixteen in parallel mode; every other
check runs in the tree, one at a time) and, for a batch a compute node runs, `place`
(`compute_node`: of such a batch its size and `at_once` are known here, not how many have their result). `off` marks a call that
had nothing to do because the job has that part switched off (its outcome is `disabled` or
`not_configured`): it does not move the run. The knockouts a step runs also say when the time
they are given ends (`knockouts.budget_ends`, a time). An author call that runs by itself says
which capabilities it works on (`detail.writes`, ids): those of the scope it names, or those it
names itself, as the page's ledger reads them from the job's plan (`progress.ledger.writes`,
`run_dashboard._call_writes`), so nothing a call says reaches a step but an id of the plan. A step
is ids (a capability's among them), enums, counts and times only: no command, path, check name,
prompt or output.

Beside `flow`, the view of a pair's main job has `draft`: the draft job's `job_id`, `status`,
`phase` and what its latest event says (`message`), and what it did (`run_flow.draft_flow`): its
tool calls as `steps` (entries like those of `flow.steps`), the `visits` they made of the stages,
`focus`, the position of the call that runs (null when none does), and `used`: its controller
`rounds`, its `author_calls`, its authors' `author_tokens` and its controller's
`controller_tokens` (null where its records do not say), and while one of its long steps runs,
its `step_progress`, as the run's own job has it. A draft job writes the
first implementation; in parallel mode it then compares it with its own baseline and repairs what
fails, its controller asked as in any job, until the main job seals (see Two jobs in
[job-tools.md](job-tools.md)), so its steps may be several laps and a round's. A single job has no
`draft`.

A fixed job journals a tool only when it has ended, so the step that runs is read from the
job's phase (`inferred`). A phase outlives the tool that announced it: once the journal holds a
call of that tool which ended after the phase began, nothing is said to run, and the page shows
the job's newest event instead.

`/api/catalog` (`run_flow.catalog`) answers once with the names: the stages and what each is
for (`does`), the actors, the layers the actors stand in (each with how work reaches it from the
layer above), every job tool with what the page calls it (`title`), its stage, the actor that
does its work and whether it moves the run, and the names of the discovery steps the host agent
reports by id (`host_steps`). The page's scripts name no stage, actor, layer or tool themselves.

The page serves `/api/run`, `/api/catalog` and `/api/graph` only with the cookie it gives to who
opens its link (the address with the page's key, `run_dashboard.DashboardHandler._page`): a
process that merely reaches the loopback port is told nothing.

With the same cookie it serves the report site the job generated at its delivery, at `/report/`
(its page) with `/report/data.json` and `/report/evidence.json`, and tells the page that it can
(`progress.report`). The site is the directory the job's own record names (`report-site.json`),
which must be a `report-site-…` directory of that job; no other file of it and nothing of another
directory is served (`run_dashboard._report_site`). A report site holds what may be published:
public labels, relative file mappings, hashes and summary observations.

The job's controls are relayed to the job's review, as before: cancel, resume, cleanup and, new,
`/api/jobs/<id>/answer` with the question's `request_id` and the `answer`. The review takes it
from its owner alone (a visitor of a public review is refused), checks the contract identity as
for every control, and records what `nanolize job-answer` records
(`ExecutionController.answer`); it runs nothing, and the job stays paused until it is resumed. The recorder opens the link once,
as a browser does, and submits with the review's submit code.

`run_dashboard_status` (CLI `run-dashboard-status`) returns the same `focus`, so the agent that
reports a run can say where it is in one line.

## Adding to it

- **A job tool.** Register it (`job_tools.tool`). Its `stage` places it, its `effects` say who
  does its work (`invoke_runner`: the author; `execute_checks`: the verifier; else the job
  worker), and the common fields of its parameters and result are shown as they are. `run_flow.TOOL_ACTORS` and `PLACEMENT` hold the exceptions.
  Give it a few words in `run_flow.TOOL_TITLES` (and their translation in `run-flow.js`): a
  test asks for one for every registered tool; a tool without one is shown by its id.
- **A stage.** A tool that names a stage the run page does not list gets a column of its own,
  after the listed ones. Add it to `run_dashboard.STAGES` to give it a title, a role and a place,
  and to `run_flow.STAGE_DOES` to say in a line what it is for.
- **An actor.** Add it to `run_flow.ACTORS` with the `layer` it stands in (and its title's
  translation to `run-flow.js`). An actor that another one starts in a way no layer describes
  gets a layer of its own in `run_flow.LAYERS`: its place among the others, and how work
  reaches it. An actor without a layer is drawn in a last, unnamed one.
- **Another kind of work** (a host agent's tool calls, a service beside the job). Register a
  provider in `run_flow.PROVIDERS`: a function `(view, journal, config) -> steps`. Its steps are
  drawn like any other; a page that does not know their ids shows the ids.
- **Another page.** The model is the contract: `schema_version` is in `flow` and in the catalog.
- **The function graph on another page.** The trajectory page ([trajectory.md](trajectory.md))
  draws the graph of a chosen moment with the run page's panel as it is: it holds `run-graph.js`,
  `run-dashboard.js` (for the words they share, which starts nothing on a page without `#flow`) and
  the graph's styles, which `trajectory_site.GRAPH_STYLE` cuts from `run-dashboard.css` between two
  comments. Keep those comments around the graph's styles, name colors by the theme's variables
  (both pages hold `theme.css`; see [theme.md](theme.md)), and keep the panel's one request (`/api/graph`, answered there by the page) and its
  handle (`NanolizeRunGraph.panel`: `refresh`, `redraw`, `stop`) as they are, or change that page
  with them: `tests/test_trajectory.py` holds the cut and the colors,
  `tests/browser_trajectory_smoke.cjs` the panel in a real browser.

## The pages that replay runs

Three pages show a run's pages without a server: two the run page, one the overview page a run's
link opens. Each is one HTML file: the page's own markup, styles and scripts (the ones its markup
names), a number of runs as lists of frames (what `/api/run` would answer at a moment, with the
function graph of that moment) and a player bar that answers the page's requests from the frame
shown (`scripts/run_page_demo.py`: `render`; the player is one script with a few places a page
fills, `PAGES`). Its buttons and its links to routes of the server do nothing there, and say so.

```bash
python scripts/run_page_trajectory.py build RUN-1.md RUN-2.md     # writes docs/run-page-demo.html (keeps its recorded runs)
python scripts/run_page_recorded.py add docs/run-page-demo.html --frames FRAMES --state-root STATE --id ID --title T --title-zh T
python scripts/run_page_cases.py build                             # writes docs/run-page-cases.html
python scripts/run_page_demo.py refresh                            # after changing an asset of the page
python scripts/run_page_demo.py refresh docs/run-page-cases.html   # and the page of the four cases
python scripts/run_page_demo.py overview                           # writes docs/run-overview-demo.html from the two pages above
python scripts/run_page_demo.py refresh docs/run-overview-demo.html  # after changing an asset of the overview page
```

**[run-page-demo.html](run-page-demo.html): real runs.** Two of its runs are rebuilt from their
trajectories, as the next paragraphs say; one is recorded.

*A recorded run* is made of the views its live page really received: a browser kept the run page
open while the run went and saved what `/api/run` and `/api/graph` answered whenever it changed
(a folder of numbered frames, each with `api_run.json` and, where the graph was read,
`api_graph.json`). `scripts/run_page_recorded.py add` puts such a run into the page. A replay
shows the run page of today, so each saved view's flow is made again by today's model
(`run_flow.build`) from the job's journal as it stood at the view's moment (the lines of
`operations.jsonl` written by then); the job's public record, its progress and the host agent's
stages are the saved ones, since no file says what they were at an earlier moment. A test holds
that the journal of a moment gives the flow of that moment. The address of the review's own page
is taken out of the views; they hold no path. The graph a run ended with is read from its records,
because the page reads the graph only while a stage that shows it is open and a run ends on the
stage that shows none. The recorded run of the page is the unattended run of 2026-11-24 on tqdm
(a Codex host session, full scope, one job without parallel mode): 65 views from its first minute
to its delivery with two failing checks.

*A run rebuilt from its trajectory.* A
trajectory is a Markdown file made from a run's own records: a table of every event and every
operation of the run's jobs with their times, every controller round, every model session, every
author call, every comparison and, where the run had one, the host agent's session with its
progress reports. `scripts/run_page_trajectory.py build` reads those tables and makes, for each
moment something of the run began or ended (thinned to two hundred a run), the journal, the public
record and the progress the job had by then, from which the page's own model makes the view
(`run_dashboard.stage_model`, `run_flow.build`, `run_flow.draft_flow`). A run that submitted
several pairs of jobs shows, as its page does, the newest. The page holds two runs of detectron2:
one with pair, parallel mode and performance acceptance on, exported while its job still ran, and
one with pair on that delivered.

Of these two runs no frame is a recording of what a page served, and each says so in its note. What a
trajectory does not hold is not shown. The function graph lists the leaves the trajectory names,
under the project, without their groups, and says that it is a part of the plan. Of the run's
checks it lists those that some comparison found failing: a trajectory has a table of them for
each comparison, with the leaves each is a check of and the test cases whose result changed. Each
stands under its leaves with those cases and with its result in every full comparison, so that a
click on a leaf shows which of its tests failed in which round and when they passed. A check that
passed every time is in no trajectory: a leaf whose checks never failed says that its checks are
not listed, and the graph's counts are of what it lists. A case is named by its function, without
its file, and stands under "…". Also not shown: how far a comparison's checks are, a job's limits,
and what a job keeps in files of its own about its freeze (the readiness audit, the baseline's
counts of leaves). Tokens are the trajectory's: input with
cached input, and output, of the controller's and the authors' sessions that had ended. The
trajectories themselves are not in the repository; the page holds the frames made from them.

Until 2026-11-24 this page played seven runs of a small fixture project, recorded with offline
runners by a `record` command of `scripts/run_page_demo.py`. Those runs, the recorder and its
tests are gone.

**[run-page-cases.html](run-page-cases.html): pair and parallel, off and on.** One project's
course in four timelines to compare, written by hand (`scripts/run_page_cases.py`: a journal for
each moment, from which the page's own model is made), not recorded; the page says so under each.

**[run-overview-demo.html](run-overview-demo.html): the same runs on the overview page.**
`scripts/run_page_demo.py overview` takes the runs of the two pages above, frame for frame, and
writes them under the same player with the overview page's markup, styles and scripts. The
overview page asks one thing more than the run page, the run's plan (`/api/plan`), and the player
answers it as the server does at the frame shown: no plan before a review is linked; then the
review's plan with everything kept and the route a submission goes to; once a job exists, the
job's plan with the selection it was submitted with. Where a run's plan comes from is said in the
run's note:

- *A run that carries its own plan.* `docs/data/` holds `/api/plan` answers saved as JSON:
  `run-overview-plan-detectron2-c52b52e8.json` (111 capabilities, 47 left out) and
  `run-overview-plan-detectron2-c7e2eea8.json` (85 capabilities, 57 left out), the plans the main
  jobs of the two detectron2 runs froze, in the answer's shape (`run_dashboard._plan_shape`:
  labels, counts and names, no path) with the selection of each job's own record. `overview`
  gives a run the plan of the same project that holds every capability the run's function graphs
  name; of these two runs the leaves of the graph are exactly the leaves the plan's selection
  kept (55 and 22). A trajectory's graph lists those leaves under the project, without their
  groups: for a run that carries its plan the player answers `/api/graph` with every capability
  of the plan under its parent and with what the selection left out, as the server does, and the
  graph still says that it is a part (its checks are the ones the trajectory names).
- *A run without one* (the recorded tqdm run, whose job's plan is not at hand, and the four
  timelines). The player makes a plan of the run's function graph: its nodes as capabilities
  under their parents, and around each capability that has none under it between three and
  twelve interface names, a number its id fixes and nothing measured.

The four timelines wait for their owner's scope in their second frame: the page shows its
selection there, and Submit starts nothing. A link to the detailed page says that the replay
holds one page. `?frame=N` in the address opens the Nth frame and stays on it (with the page's own
`?freeze=SECONDS`, for a screenshot).

`refresh` writes a page again from the frames it holds and the assets as they are now;
`tests/test_run_page_demo.py` and `tests/test_run_page_cases.py` fail when a committed page is out
of date. A change of what `/api/run` answers, of the stages or of the catalog needs the frames
made again by the script that made them: the same tests fail when a page's frames are of other
stages or its catalog is not the one that ships. The overview's replay follows the two pages of
the run page: its test fails when it holds other runs than they do, and `overview` writes it
again. The same tests run the built page's player in Node and hold what it answers for the plan
and the graph. `tests/browser_overview_smoke.cjs` is the check of the live overview page in a
real browser (the selection, Submit, the way to the detailed page), run like the other
`browser_*_smoke.cjs`.
