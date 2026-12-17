# The overview page

The link `nanolize run-dashboard` gives opens this page (`/`). It shows the whole run in one
picture: the repository's capabilities as a sky of stars, each in the color of how far it is, one
bar for the run, and the way to the page that has everything ([the run page](run-page.md), at
`/detail`). It reads the same saved state as the run page and changes nothing by itself; the one
thing an owner can do here is choose the scope and press Submit, by the selection page's rules.

## What the page shows

| Part | What it is | Read from |
| --- | --- | --- |
| **Top bar** | The mark, the project, the run's state in a word (the run page's own word and color), how long the run has taken beside it ("running for 59 min", "ran 1 h 37 min": the run page's `runSpan`; a phone shows the time alone), and the two ways out of the sky, of one make: "Capability list", and "Detailed progress", which opens `/detail`. On a phone it is two rows that keep their places. The tab's title and icon say the state as the run page's tab does: "Needs you" first while the run waits for its owner, the outcome once it ended, and the mark with a dot of the state's color | `/api/run`; `run-dashboard.js` `overall`, `tabState`, `tabIcon` |
| **Sky** | One star for each capability, with small stars around it for the public classes and callables it declares, and thin lines along the tree. It turns slowly; the pointer stops it, and dragging turns it. A capability under the pointer opens its card. The wheel (two fingers on a phone) zooms about the pointer; a click on a group frames what stands under it and keeps it framed as the sky turns; "Whole tree" (shown while the sky is zoomed or frames a part), Escape or a double click on empty sky goes back. "Static", at the sky's corner, lets the sky stand still while it is pressed (a drag still turns it by hand); the choice is kept in the browser. Beside it, "3D | 2D" lays the tree flat and takes it back to space (see "The run's tree laid flat"). The sky turns round the middle of its light, not round its root: the body of the picture stands at the stage's middle whichever way it is turned (see "Where the sky turns"). The canvas lies under the whole window: the bars have no rule and no box, the sky fades under them, the scene is fitted to the room between them, and no name is written under a bar | `/api/plan` (the capabilities and the names of their interfaces), `/api/graph` (their states) |
| **Card** | The capability's name, the first sentence of its description, its state in words, its tests (passing of all), its files and tokens, how many public classes and callables it has, what it depends on, and who works on it now. A group's card counts what stands under it: how many capabilities and, once a job exists, how far they are ("Holds 12 capabilities: 8 passing, 2 written, 2 cannot be verified"), and its code is all of it (its own files, tokens and interface names and those of everything under it), never the "0 tokens" of a group's own code. In the selection: whether it is kept and, where its tick box takes no click, why. It never lies over what it speaks of, nor over what its reader is likely to turn to next: in space it stands beside the star, clear of its ring, on the side with more room, and clear of the line at the foot of the sky and of a delivery's facts over it; beside the flat tree it has a column of its own (see "The side column"); on a stage too narrow for that column, and in space on a phone, it is a sheet across the half of the stage the capability is not in | the same, and `run-flow.js` `liveLeaves` |
| **Line** | One sentence at the foot of the sky, only where there is something to say: which step of the discovery runs (with a mark for each of the discovery's nine steps under it: done, skipped, active, failed, not begun; and the run's time under them), that the host agent submits the scope of a run nobody attends, what a job at work does now, how the run ended (with a link to the report where the job made one). What a job does now is the run page's own sentence, word for word (`run-flow.js` `sentence`, the head of its "now" bar: "3 of 13 designers are writing tests at once, one a leaf"); this page words nothing of its own there, and a job that waits for its owner says so in the notice instead. After the sentence stands how long that has been going on (" · 14 min", from the sentence's own `since`); it is written by the stylesheet from the sentence's `data-time`, so the line's text stays the run page's sentence. One moment is said in the run page's second line: a pair's main job that waits for its draft job is on its import step, which takes nothing until the draft job is ready, so the line says what the draft job does (`run-flow.js` `draftSentence`), not "Import the draft job's code". While the repository is mapped the line names the step furthest on, where two run at once. The sky is fitted above the line and writes no name under it, however many lines a narrow window makes of it. A run that delivered with gaps says what the gaps are, from its own records: how many capabilities the function graph marks as not verified or failing, then the run page's own sentence for the delivery (`endNote`: the criteria not shown to hold, the gaps the delivery recorded, or that nothing failed and a check was not configured). Where the criterion about the original tests a conversion left out is among them, the delivery's own count stands beside its name ("Left-out original tests verified (1 of 22 verified by nothing)"). A count of zero is never given as a reason | `/api/run`; `run-flow.js` `sentence`, `draftSentence`; `run-dashboard.js` `endNote` |
| **Facts of a delivery** | Once a job delivered: over its line, what it has to show for it, as the run page's own facts say it (`resultFacts`): its size against the original, the behavior checks of what it delivered, and the time it took | `/api/run`; `run-dashboard.js` `resultFacts`, `runSpan` |
| **Search** | A box among the ways out ("Find a capability"; not on a phone, where the list is the way to find one). A capability is found by a part of its name or id, whatever the case, and the page says how many were found. In space the sky keeps what is found lit, with the groups over it, and lets the rest go faint (a search wins over the legend while it lasts); Enter goes to the next one found, Shift+Enter to the one before: the sky frames it and its card opens. A search that finds a capability the selection left out shows the left-out capabilities as well. In the flat tree the rows that are not found go quiet, the groups over a found row open for as long as the search lasts (the folds the owner left come back after it), the first row found is brought onto the stage, and Enter goes from one to the next. Escape ends the search | the plan's capabilities; `run-sky.js` `emphasize`, `frameOn`, `ghosts` |
| **Note of an empty sky** | A job exists and neither its plan nor its function graph can be read (a service that answers `/api/run` alone, a record that is being written): the sky has no tree to draw, and says so in its middle, with the way to the detailed page, which needs neither. The bar and the line stay as they are | `/api/plan`, `/api/graph` |
| **Notice** | Shown only while the run waits for its owner and this page cannot take the answer (a question, an authorization, a pause, a scope that has to be chosen on the detailed page): one sentence and a button to `/detail` | `flow.focus`, `job.pause` |
| **Bar** | The stage ("Stage 3 / 6 · Freeze contract"), the percentage, the bar with five ticks where the stages end and a lighter track for the part that is the stage the run is in, and under it each stage's name below its own part of the bar (the stage the run is in is the bright one; a narrow window leaves the names out). The fill is blue while the run goes on, green, yellow or red once it ended | `run-progress.js` `progress` |
| **Counts, the legend** | Between the stage and the percentage: the true counts of the kept leaves (selected, and of how many leaves where the selection left some out: "Selected 24 of 68"; tests ready, written, passing, and how many fail or cannot be verified where there are any), each with a dot in the look the sky gives a capability in that state. A count that counts some of the kept capabilities (tests ready, written, passing, failing, cannot be verified) can be pointed at, with the pointer or the keyboard: the sky keeps the capabilities it counts lit, with the groups over them, and lets every other one go faint (`run-sky.js` `emphasize`), so "which two are not ready" is answered by looking. A click keeps them lit until the next click or Escape. A count of none lights nothing. The first count, where the selection left capabilities out ("Selected 24 of 68"), shows what was left out when it is pointed at or clicked: those capabilities stand at their places as faint rings (`run-sky.js` `ghosts`), can be pointed at like any other, and say "Not selected". Before a scope is chosen: how many capabilities were mapped (a white point) and how many public classes and callables they declare (a small point) | the same; `barWords` |
| **Capability list** | Every capability with its state, its tests and who works on it, as a table: for a keyboard and a screen reader, and what the page shows when the canvas cannot be drawn on. `?list=1` opens it. On a phone it is stacked rows: the name on a line of its own, under it the state and the tests, and who works on it where there is somebody. While a scope is chosen it starts under the selection's controls, which stay in reach | the same as the card |

`?freeze=SECONDS` draws the sky as at that time and stops it (pictures and tests).

## The scenes

The page is a state machine over what the run's records say; nothing a viewer does moves it on.
`run-progress.js` `scene(view, plan, graph)` names the scene.

| Scene | When | What is drawn |
| --- | --- | --- |
| `mapping` | No plan can be read yet: the discovery is at work | Dust alone, and in the middle which of the discovery's nine steps runs |
| `cloud` | The plan is there, nothing is submitted, and nobody is asked: before the review opens, in a run nobody attends (`review.unattended`: the host agent submits), and where the scope has to be chosen on the detailed page | Every capability, white, in space |
| `select` | The run waits for its owner's Submit (`flow.focus`: attention, submit), the run is attended, and the answer holds the whole of a current plan (see below) | The sky laid flat as a tree: an outline in columns, a row with a tick box and a name for every capability, and above it one bar: the presets, how much of the code the selection keeps (a bar and "Keeps 62% of the code", from the tokens of the kept capabilities' own files, moving with every tick), the counts, and Submit at its end. Under the bar: what the last change did, and what a lock on a row means. The groups that hold required capabilities stand open as far as the stage allows; the optional ones are folded first |
| `kept` | A job exists and has not ended | Back in space: what the selection kept, each capability in the color of its state; what was left out falls back to dust, and goes out as the tree turns green (see "What was left out goes out"). Until the function graph can be read, the kept capabilities are dim |
| `done` | The job ended | The same, as the last records say. A job that succeeded with every kept leaf passing lights the whole tree once, along its lines. Gaps and failures are shown as they are |

**The selection opens on the map.** A review often asks for the scope the moment the plan is
there, and a page may be opened while it waits, so the white cloud would never be seen. Entering
`select` from anything but the cloud, the page first shows the cloud for a few seconds
(`OPENING_MS`) with the line "The capability map is complete: N capabilities", then lays the same
tree flat: the outline is seen to be that cloud. Where the cloud stood on the stage just before,
the tree follows at once. A page whose sky does not move (`?freeze`, a window that cannot animate,
a reader who asked for less motion) shows the tree from the start. What the owner ticked is kept.

A run that failed before any job existed keeps the scene it was in and says so in its line.

## A capability's states

`run-progress.js` `states(graph, view, live)` decides them from the function graph (`/api/graph`),
with the two functions the run page's function graph uses for a capability's checks
(`nodeAssignment`, `nodeRound`), so the two pages never say different things of one capability.

The words of a state are short, and one set on every page (the card, the list, the legend's counts, the selection
page's cards, the function graph's legend): a capability the selection leaves out is **Dropped**; a selected one is
**To rewrite**, then **Frozen** (its tests stand on the original: the contract is frozen for it), **Rewritten** (an
author has written it), **Verified** (its tests pass on the rewrite) or **Failed**; one whose code stays the
original's is **Kept**. "Selected" counts what is in the scope ("Selected 24 of 68"), kept code included. In Chinese:
丢弃, 待重写, 已冻结, 已重写, 已验证, 未通过, 保留; 选中. Before, the states read "Not selected", "Selected, not
started", "Tests ready", "Written", "Tests passing", "Tests failing" and "Kept as the original's", and "Kept" also
counted what was in the scope.

| State | Drawn as | Decided by |
| --- | --- | --- |
| `out` | Dust: a small, dim white speck round the kept tree, until the green comes near it (below) | Not in scope (`in_scope` is false) |
| `dim` | Dim white | Selected, nothing more |
| `ready` | Brighter white, its lines too | Its tests are ready and nobody has written it yet. Ready: every check of it that has a result on the original passed, at least one has, it carries no mark of a missing test (`leaf_test` `missing` or `exempted`, `uncovered`), and no designer still writes tests for it (below) |
| `wrote` | Dark green: a darker ink than a passing capability's and less light, so the two are told apart at a glance | An author has written it (`written`: the capabilities of a completed request of a parallel group, of a completed author call, of a written layer; in a pair, of each author of the draft job that completed; all of them once the job holds a first implementation), and no full comparison says more |
| `pass` | Bright green | Written, and in the newest full comparison with results its checks passed (at least one of its own ran and passed, none failed), and it carries no mark of a missing test |
| `fail` | Red | Written, and a check of it failed in that comparison |
| `kept` | Blue (the theme's blue; no other state of the sky uses it) | Kept as the original's code, whole: the function graph's node says so (`kept.state` `whole`, with the manifest's reason), from the plan's manifest. Its owner chose that when the run started (`carry=`) or on the selection (below), the rule found it (`carry=auto`), or the job kept it because nothing here verifies it. Nobody writes it, so it is none of the states above from the Submit to the delivery, and is counted apart ("Kept as the original's 3"): the counts of tests ready, written and passing are of the other leaves. A check of it that fails in the newest full comparison still makes it `fail`. A leaf that is kept in part is written like any other; its card says so |

Beside the state, `gap` (a yellow ring): the capability cannot be verified, or only in part (no
valid leaf test, exempted, no usable check, a comparison that left a part of its checks untested).
Such a capability is never `pass`. A gap is said only once it is settled: after the contract is
sealed (the milestone `sealed`), or of a leaf the job's records already exempt. While the tests are
still designed, a leaf without a valid one is simply not ready: dim, no ring, and not counted under
"Cannot be verified". A leaf exempted from a leaf test has no test and none will come: it is never
"ready", it carries the ring from the start, and written it stays `wrote` with the ring (so the
counts read "Frozen 22 / 24 · Rewritten 24 / 24 · Verified 22 / 24 · Cannot be verified 2").

**Ready, leaf by leaf, while the tests are designed** (`designing`). In a freeze that designs tests
(`progress.freeze.workspace.freeze_steps` names `design_leaf_tests`, or a design call runs), a leaf
is ready once the design has what it needs of it, not at the first baseline: no leaf before the
design names its sessions (which leaves it writes tests for is not known before); then every leaf
but those whose designer has not ended (`progress.freeze.design_sessions`). A session that waits
for a free slot is not listed, so while the designers work a leaf with no session counts as left
alone only if the step says how many sessions the round has and all of them are listed
(`job.step_progress.sessions`, which the page's service passes on for this step). After the
designers (the trial, the review), in a later round (it mends what the first wrote), once the
designed tests are recorded and once the contract is sealed, nothing is awaited. So the tree
lights up as the designers end, and what was ready is not taken back.

**Tests that wait for their first run.** A designer's new tests are checks without a result on the
original until the baseline is captured again. They take nothing back: a leaf that was ready stays
ready, because only the checks that have a result are asked. A check that then fails on the
original does take it back, which is what happened.

**The comparison's own conclusion** (`concluded`). Where a comparison names its conclusion of each
capability (`round.capabilities` in the function graph: `passed`, `unverified`, `regressed`), that
conclusion colors the capability, not the comparison's status as a whole: `passed` is `pass`,
`unverified` stays `wrote` with the ring, `regressed` is `fail`. A comparison is unverified as a
whole as soon as one capability has no criterion, and still says of every other one that it
passed; read by its status alone, a run that delivered with one such capability would show nothing
passing. But a comparison also says `passed` of a capability that has no check at all, because
nothing of it failed (a leaf exempted from a leaf test, code carried as it was): `pass` is said
only of a leaf at least one of whose own checks ran and passed in that comparison and that carries
no mark of a missing test. Such a leaf stays `wrote` with the ring, as the delivery's own record
lists it (`result.untested_capabilities`). A record that names no conclusions is read by its
checks, as before. The percentage counts a comparison the same way.

**The four counts agree.** Of the kept leaves: selected, tests ready, written, passing. A leaf that
passes is counted as ready and as written, so "Frozen" is never less than "Verified". `live` (a slow pulse, and a line in the card): somebody works
on it now.

**A pair.** The draft job writes the first implementation in the main job's place, while the main
job freezes its contract, and the main job imports it whole. What the draft job's authors
completed is written as they end (each author of its parallel group that ended completed, each
author call of its own that did: `draft.steps[].detail`), so the tree turns green scope by scope
and the bar moves while the main job waits; a leaf may be written before its tests are ready. The
rewrite's share is short of full until the main job holds the implementation. A draft job that
failed or was cancelled gives nothing: the main job then writes by itself.

A group takes the least advanced state among its leaves in scope, and
`fail` when one of them fails. The color follows the newest full comparison, so a repair that
regresses takes a pass back.

**What was left out goes out.** The capabilities a selection left out stand round the kept tree as
specks of the original's white. They do not stay to the end: as the tree turns green they lose
their light and are gone, so that a finished run shows the nano tree alone (the homepage's first
screen does the same, from its design 14 on). Each speck waits for one kept capability: the one
with nothing kept under it that stands nearest to it in the sky (`run-sky.js` `tipsOf`). Once
that one is written (`wrote`, `pass` or `fail`: it has its nano code), the speck loses its light
evenly over 2.6 seconds and grows smaller, to half; the specks of one capability go one after
another, the nearest first, the last 1.2 seconds after the first (`REST` in `run-sky.js`). So the
white goes where the green comes, piece by piece as the authors end, and none is left once every
kept leaf is written. It follows the records and nothing else: a page opened late, a page that
does not move and a reader who asked for less motion see each speck as it ends, alight or gone;
a record that takes a written capability back (a replay stepped back) lights its specks again.
The far dust that turns with the sky was never a capability and stays. What was left out can
still be looked at after it has gone: the first count ("Selected 24 of 68") shows every such
capability as a ring where it stood, as before.

## Where the sky turns

The layout places a tree round its root (a small tree) or round the middle of its footprint (a
large one), and a selection keeps those places. A selection that keeps one heavy limb and a far
light one then stood to one side of the stage for most of a turn: after a Submit the tree came
back to space left of the middle. The view now turns every scene round the middle of its light,
seen from above (`run-sky.js` `middleOf`: each capability once, and a little more for each of its
small stars), and fits the scene about that point. The body of the picture is at the stage's
middle at every turn, and the whole of it is on the stage; the layout itself is unchanged.

## The run's tree laid flat

At the sky's corner one button of two words, "3D | 2D", lays the run's tree flat and takes it back
to space, with the move the page makes between the selection and the run (the same clock, the
same tree). Flat, it is the selection's tree with nothing to tick: the same outline and folds
(kept for the plan, as the selection's), every capability of the plan in its row, what the
selection dropped included. Where the selection has a tick box the sky draws the capability's own
point of light, in the look it has in space, and the name is in that look's ink: quiet for one
that waits, white once its tests are frozen, green once it is rewritten, pale green once it is
verified, red for one that fails, blue for code that is kept as it is, faint for what was dropped.
A row somebody works on right now says what is done there, in the run page's word ("designing
tests", "writing", "repairing"), and its point beats as it does in space. The legend at the foot
picks rows out as it lights stars; the card stands in the column at the tree's side; a group
shuts and opens by a click on its row (Enter and the arrows on the keyboard); the search finds
rows. The choice is the reader's for as long as the page shows a tree in space, and a run starts
in space again after a selection. `?flat=1` opens the page flat.

## The percentage

`run-progress.js` `progress(view, graph, states, previous)`. Each stage has a share of the bar
(`WEIGHTS`: discover 12, select scope 6, freeze 27, rewrite 25, verify 25, deliver 5) and fills it
by how far it is: the discovery by its steps done (of its nine steps, `DISCOVER_STEPS`: the records list a step only once it began, and a step that runs again after a later one was done still counts), the scope at Submit, the freeze by what its
steps report while they run (below), the rewrite by the leaves written (in a pair, by the draft job's authors as they end; short of all of it until the main job holds a first implementation), the verification by the
leaves that pass in the best full comparison so far (by the comparison's own conclusions where it
names them; while the first comparison runs, the checks that have their result move it), the
delivery when the job delivers. A stage is also
full once the run reached a later milestone. The percentage never goes back for one job (the
verification counts its best round, and the page passes its last answer as `previous`); the three
counts under the bar are always the present ones. 100% is said only of a job that succeeded
(green) or completed with gaps (yellow); a job that failed, was cancelled or delivered with
failures stays where it was, in red.

**The freeze moves while it runs** (`freezeShare`). Its long steps are read from the job's own
account (`progress.freeze`, `job.step_progress`), so the bar does not jump at the first baseline and
then wait: the first baseline is a quarter of the stage (its checks with a result, then its
knockouts by the leaves done); the test design a half (the designer sessions that ended of those
that started, `progress.freeze.design_sessions`, and each round's trial knockouts; a round has half
the room of the one before it, since nobody knows how many rounds there will be); the baseline
captured again for the designed tests a fifth; the seal the rest. A freeze that designs no tests
gives the baseline nine tenths. Records without that account are read by the kept leaves whose
tests are ready, as before.

## The selection, and what it takes from the selection page

The selection scene is a second way to do what the selection page does (stage 02 of the run page
frames that page), with the selection page's own scripts, which the run's service serves to this
page as it packs them into the selection page:

| What | Whose |
| --- | --- |
| The presets, what a tick or an untick takes with it, what is kept | `planner.js` (`scopePreset`, `planCapabilities`), `progressive-graph.js` (`selectGroup`, `summarize`) |
| Submit: the request, its idempotency key, the panel that follows the job, the written reason a refused selection needs | `execution.js` (`mount`), with the same selection payload |
| What holds Submit back ("Review needed", "Checks needed") | `understanding-graph.js` `submitGate` |
| What the scope check says, and how a refusal of the service is described | `understanding-graph.js` `scopeCheck`, `scopeSummary`, `scopeHeld` |
| What a selection that keeps capabilities as the original's sends (`carried`), and what the service makes of it | `execution.js` `selectionPayload`; `modes.py`, `execution_server.ReviewServer.keeping`, `capabilities.owner_keeps` |

### Kept as the original's

Every row of a capability that maps code, and of a group over one, has a small mark at its end (a
diamond; it shows on the row in hand and stays where it is pressed). A click on it, or K on the
row, keeps what stands under the row as the original's code: nobody rewrites it, and it counts on
neither side of the size. Such a row has its name, its tick and its star in blue, so the tree reads
at a glance: green is rewritten, blue stays as it is, empty is left out. A group whose members are
kept in part has a half mark. The bar says how much of what is selected stays so ("62% of the
code selected · 8% kept": the end of the meter, in blue), and the legend under the bar says
what the mark means. What the run's settings keep already (`carry=` at the entry, the rule, what
could not be verified) is shown pressed and takes no click: the page changes what its owner adds,
never what the run was started with.

What is kept as the original's is never edited, so it must name nothing that the selection
drops: a build script that lists the packages of dropped capabilities delivers a result that does
not install. The service reads the kept files of every selection for such names
(`kept_names.py`: paths and modules in strings, joined paths, lists of sources, imports). A
capability the agent proposes to keep against that is taken out of what is kept, and the page
says which and what it names ("Not kept: Package build script", on the way that listed it and
under a reply); a Submit whose kept code names dropped code is held back like a finding of the
scope check, with the same panel: change the choice, or write why the job should start as it is.

### The agent

The bar has "Agent", which opens a panel in the column beside the tree (it gives way to what follows
a Submit). The panel asks the review's agent, as the selection page's chat does: one read-only run
of the review's runner for each request (`review_chat.py`), which reads the capability map, what is
kept as the original's and what else could be, and may read the repository.

- **Suggest ways to choose** (a switch): the agent proposes two to four whole selections, each for
  a use it names (`POST /api/advice`, `review_chat.advise`): what to rewrite, what to leave out
  and what to keep as the original's. Each is a button with its name, when to take it and what it
  selects ("Selects 12 of 30 · 41% of the code · 2 kept"); a click puts the whole
  selection in place through the planner, like any tick, and the tree shows it. The way the tree
  shows now is the pressed one; a tick afterwards leaves none pressed. The service plans every
  option as a submission would and returns only those it can take. What the agent advised is kept
  with the review (`advice.json`): a page that is opened again gets it without a run
  (`GET /api/advice`), and "Ask again" asks for another.
- **A message** (one line): "keep only what inference needs", "keep the kernels as they are". The
  reply stands above the line; a selection it returns is applied the same way, unless the tree was
  changed while the agent was thinking, or the planner refuses it (the panel says why).

Nothing in the panel submits: Submit stays the owner's. The requests and what counts as the same
selection are `execution.js` `createAgent` and `sameSelection`, which the selection page uses too;
`run_dashboard` relays both routes to the review like the chat's. A replay runs no agent: its
player answers the advice with ways made of the plan by rule, so that the panel can be tried. A
scenario made of a run whose owner chose on the page may carry what the review's agent advised
(`advice`, by the page's language: answered in the place of the ways by rule) and what the owner
submitted (`choice`: `excluded`, `carried`): the scenario's plan is then the review's, the replay
makes that choice on the page while it plays by itself (the boxes, then the marks of what was kept
as the original's), and the job's plan is answered with it. What a run recorded is in the language it
was started in (the names of its capabilities, its host's steps and notes); a scenario may carry
those texts in another language (`texts`), and a replay page of that language shows them so.

Submit names the kept capabilities beside the selection (`carried`: ids, only of capabilities the
selection keeps, and no field where there is none). The review's service takes such a submission
with the review made again on the manifest that carries those capabilities' files
(`ExecutionController.keeping`): the job is what a run started with those paths after `carry=`
would be, and no step of a job reads the choice from anywhere but its own manifest. The review
owns the job: the profile of the review made again joins the review's `owner.json`
(`kept_profiles`), by which this page, the detailed page and the commands know the job as the
review's.

The gate and the notes are not computed on the server. `/api/plan` carries, for a review, what
those functions read of the plan (`review`: the structure block's `schema_version`, `provider`
and `review_status`; how many checks the manifest declares; the scope check in classes and counts;
the plan's warnings and limitations; how many source files no capability maps; whether the
inventory is complete), and the page gives it to the functions the selection page calls. A rule or
a sentence that changes in `understanding-graph.js` changes on both pages at once; a version
written in Python would have been a third copy beside that script and the service's own check at
Submit. A page that could not load the script holds a plan with a structure block back, since it
cannot tell.

**The rows.** `run-sky.js` `layout2d` lays the tree out as an outline in columns and gives every row
a box; the canvas draws the hairlines and the page writes one row over each box (`view.flat()`: the
boxes in CSS px from the canvas's corner, with the row's height, the slot of the fold mark, the size
of the tick box and of the names). A row is the label of its tick box, so the whole of it takes the
click; on a phone a row is 40 px tall and the tree is one column. A group has a fold mark before its
box and its count after its name; a group that runs on into the next column has a caption there
("Models, continued"), which is no row; a plan with several roots shows the project's name where the
root's row would be. The scene starts from the layout's own folds (`collapsed: null`: it shuts what
it must for the tree to fit the stage, and `view.state().collapsed` says which); from the owner's
first click on a fold mark the set is the owner's. It is kept for that plan while the page is open
and, by the plan's digest, in the browser (`localStorage`, key `nanolize.overview.folds`, the last
eight plans), so a reload shows the tree as it was left; a browser that refuses storage keeps it
for the page alone. Opening a group moves nothing that comes before it. Where the tree goes on under the bar at
the foot the rows fade and a cue says how many more there are ("12 more below"; a click brings them
up); the wheel and a finger's drag scroll it.

**The side column.** On a stage at least 900 px wide the tree is laid out left of a column 300 px
wide, and what speaks of the tree stands there and never over it: what follows a Submit
(`execution.js`'s panel: the job's progress, or why the scope check holds the selection back and
the field for a reason) at its head, and under it the card of the capability in hand, in the same
place for every row; with nothing in hand the column says what it is for. On a narrower stage
there is no column: the panel stands under the selection's controls and the tree starts below it,
and the card is a sheet across the half of the stage the row is not in, so the rows after a row
that was ticked stay free.

**The keyboard.** One stop for each row, in the order the rows are read: the tick box, or the row
itself where the box takes no click (so a locked row is still reached and says why). Space ticks;
Enter opens or shuts a group, the right arrow opens one and the left arrow shuts it; the arrows up
and down go to the row before and after. A row that takes the focus is brought onto the stage.

**Notes.** Beside Submit the page says how many notes the selection page shows before it
("3 notes"), yellow where this review holds a submission back for one of them; the link opens
`/detail`, and its tooltip lists the first six. Counted are: one note for each class of the scope
check that has something to say (or one that says the check could not be made), the notes the
selection page writes from the plan (source files no capability maps, a plan without a structure
index, a block an earlier version wrote, an incomplete inventory) and the plan's own warnings and
limitations, performance claims among them. Not counted, because they need the checks' record or
the inventory of every file: the check groups a selection leaves out of acceptance, and a budget
below the minimum. Those are said on the detailed page alone. The selection page's sentences are
in English on both pages.

**Locks.** A tick box takes no click where the selection page's takes none: every capability under
it is protected as the selection stands (`summarize`: `protectedCount === total`). The row shows a
small lock, which always shows (in a narrow cell the name is what is cut), and its card and tooltip
say why, in the selection page's order of reasons: a
foundation (`required`), required by the core workflow, pinned, or needed by kept capabilities,
which are named ("untick those first"). With everything kept, every capability that another kept
one depends on is locked: that is the rule, not a mark of this page.

**The size.** "their own code 31,204 of 46,945 tokens" adds up each kept capability's own files
(the plan's `own_tokens`). It is not the selection page's estimate, which is made from the
inventory of every file: that one counts a file two capabilities map once, adds configuration and
unmapped files and holds the result against the retain target. `/api/plan` carries no inventory (a
large repository has thousands of files, and the answer names no path), so the page says what its
number is and leaves the estimate to the detailed page.

**Where the selection is not offered here.** The answer must hold the whole of a current plan: a
review that serves submissions, mode `rewrite`, scope policy `explicit`, and nothing left out
(`truncated`: more than 500 capabilities, 4,000 dependencies or 2,000 relations). Otherwise the
page shows the cloud and a notice that leads to the detailed page. The relationship view, search,
the chat, pins and the export are on the selection page only.

## The key in the address

The link nanolize gives is `/?key=...`: the key is good for the cookie the page is served with. Once
the service has answered a request of the page for that cookie (`/api/run`), the page takes the key
out of the address (`history.replaceState`; what else the address says, such as `?list=1`, stays),
as the run page does at `/detail`. A reload is served for the cookie, and an address copied from the
bar gives nobody the key. A service that does not take the cookie leaves the key where it is.

## `/api/plan`

`run_dashboard.run_plan`. Before a job exists (`phase` `review`) it is the plan of the linked
review, read from `review-plan.json`, which a review saves beside its `review.html` when it starts
(a review an earlier version started has none: its page's data is read instead). Once a job exists
(`phase` `job`) it is the plan the job froze, with the selection that was submitted, so names,
descriptions and interfaces stay through the whole run. It holds labels, counts and names: of a
capability its id, label, parent, description, whether it is required, what it depends on, how
many files it maps, its tokens, the names of its interface and, where the plan's manifest keeps
files of it as the original's code, how much of it and why (`kept`: `state` `whole` or `part`, and
the manifest's `reason`, a code); of the plan the relations and what
a selection is made over (`manifest_sha256`, `retain_percent`, `mode`, `scope_policy`, `locked`,
`excluded`, `operation_contract_digest`, `submit_url`); of a review, `review` as above. Never a
command, an output, a finding of the scope check or a path. It needs the page's cookie, like
`/api/graph`.

## Language

The page is served in the run's language (`<html lang>`). Its own strings are in `ZH` in
`run-overview.js`, keyed by the English text; the words it shares with the run page (a run's
state, the stage titles, the discovery's steps) come from `run-dashboard.js`. A test fails for a
string without a translation and for a translation nothing uses. What `execution.js` writes on
its button and in its panel is put in the page's language where the page has the words
(`EXECUTION_WORDS`). A value the records do not hold is left out: no "null" and no "undefined"
reaches the page, and a test walks every scene with the optional fields emptied.

## The files

| File | What it holds |
| --- | --- |
| `assets/run-overview.html`, `run-overview.css` | The page and its sheet (colors by the theme's names only) |
| `assets/run-overview.js` | The page: polling, the scenes, the selection, the card, the list, the words |
| `assets/run-progress.js` | Pure functions both pages share: a capability's state, the scene, the percentage |
| `assets/run-sky.js` | The sky: the tree, its layouts in space and flat, drawing and picking |
| `tests/run-overview.test.cjs`, `run-progress.test.cjs`, `run-sky.test.cjs`, `tests/test_run_overview.py` | Their tests |

## Adding to it

- **A new state of a capability**: decide it in `run-progress.js` `states`, give it words in
  `STATE_WORDS` and `ZH` (`run-overview.js`), a dot in `run-overview.css` (`.t-<state>`), a light
  in `run-sky.js`'s color table, and where it is counted a count with that dot in `barWords`.
- **A new string**: write it in English as `T("...")` and add its translation to `ZH`.
- **Something more of the plan**: add it to `run_dashboard._plan_shape` (or `_review_reads` for
  what only a review has), keep it to labels, counts and names, and extend
  `tests/test_run_overview.py`, which holds the answer's exact shape.
- **Something more of the selection page**: call the selection page's function with what the
  answer carries. Do not write the rule a second time; where a sentence has to be written here
  (the notes the selection page composes itself), a test holds it to the sentence in `viewer.js`.
- **Pictures**: the page needs no server when its routes are answered by a stand-in; a replay page
  (`scripts/run_page_demo.py`) feeds it recorded frames. A review's plan there carries `review` as the
  service does (a reviewed plan with nothing to say; `REVIEWS` gives one run written by hand a review
  with notes and a Submit that is held back).
