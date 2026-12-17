# Agent prompts

Every reusable instruction text an agent reads is an entry of [`prompts.json`](prompts.json).
Python owns orchestration, schemas, validated inputs and JSON payloads; the catalog owns the
wording. The file is part of the installed wheel and the source distribution, so loading does
not depend on a checkout or the current working directory.

## Reading

- `nanolize prompts list` lists the entries: id, size, the roles that read it, its slots, its title.
- `nanolize prompts show ROLE` prints what a role receives in the end, made over sample data by
  the code that makes it for a job (`author`, `controller`, `test_designer`, `test_reviewer`,
  `review_chat`, `host`) or for `nanolize task-effort-measure` (`examiner`, `solver`, `judge`),
  then the entries of the catalog that none of those views holds, then the texts the code itself
  gives the role (what it is told of its work, reasons of refusals, notes, next steps, tool
  descriptions), each with its file and line.
  [`docs/prompts.md`](../../../docs/prompts.md) holds the same texts.
- `nanolize prompts show ID` prints one entry's own text.
- `nanolize prompts find WORD` prints reader, place and sentence wherever a word or a phrase
  stands in what an agent can be told: the catalog, the texts of the code and, beside a checkout,
  the skills. `--all` also searches the texts of the code that are listed for no role.
- A job reads and checks the whole catalog before its first step (`prompts.require()`): a catalog
  that cannot be used stops the job there, with the place of the fault, and not hours later at
  the first note or refusal that needs a text.

## The file

```json
"examiner.prompt": {
  "roles": ["examiner"],
  "title": "The examiner's instructions, before its payload",
  "slots": {"task_types": "the task types to design, separated by commas"},
  "text": [
    "A line of one sentence.",
    "",
    [
      "A line of several sentences, a paragraph, stands as the list of them.",
      "One space joins them, and ${task_types} is filled in the line they make."
    ]
  ]
}
```

- An id starts with the role that reads the text (`author.`, `controller.`, `judge.`, ...).
  A `shared.` entry is no part of one role's instructions and lists who reads it:
  `shared.isolation` follows the payload of every role nanolize launches through a runner, and
  `shared.trial` is read by the trial of the test designers' runner, in the role of a test designer.
  A text that several roles are given is such an entry too, with every one of them among its
  roles: the grounds of a veto, which designer and reviewer both read (`shared.test_grounds`), and
  what an author is told and a controller or a host is returned as well (`shared.rejection.*`, the
  words of a refused save; `shared.limitation.*`; `shared.knowledge.statement.*`).
  `nanolize prompts show ROLE` then shows the entry to each of its readers.
- `text` is the entry's lines. They are joined with line breaks and no final one; callers add
  their separators. `prompts.text(id)` returns it.
- A line is a string, or the list of its sentences, which the loader joins with one space. Both
  are the same text to every reader. The file holds a line of two or more sentences as a list,
  one sentence to a line of the file, so that a change of one sentence is a change of one line
  there. A sentence is a string that is not empty and has no line break and no white space at
  its ends; an empty list, a list inside a list and anything else are refused.
- `slots` names every `${name}` of the text and says what fills it. `prompts.render(id, name=...)`
  takes exactly those names and substitutes each once with standard-library `string.Template`, so
  dollar signs or template-like text inside repository data stay literal. In an entry with slots
  `$$` is a literal dollar sign. An entry without slots is its text as it stands (`$5` stays `$5`);
  a `${name}` or `$name` in it is refused as a slot nobody declared. JSON braces need no escaping.
- `policy` is the structured rewrite policy with its schema and requirement ids. Keep its
  machine-readable fields consistent with the wording.
- `reason_codes` is the table of the codes with which a test designer's file or an author's work
  is refused or voided (see below). `prompts.reason_codes()` returns its rows.

Callers name ids as literals (`prompts.text("author.prompt")`), which is how
`nanolize prompts check` knows that every id exists and every entry is used.

## The table of reason codes

A producer that is refused under a code whose rule no instruction states could not have avoided
the refusal. So every such code is declared once, in `reason_codes`, with how its producer is told:

```json
{"code": "private_name", "producer": "test_designer", "enforced": ["design_static.py:static_reasons"],
 "ecosystems": ["python"], "told": ["test_designer.prompt", "local check"],
 "words": {"test_designer.prompt": "The harness rejects a file before running it when it does not parse"}}
```

- `producer` is `test_designer` or `author`: whose work the code refuses or voids.
- `enforced` names the files of the package that put the code on such work, each as `file.py` or
  `file.py:function`. The code stands as a string in at least one of them (where a constant holds
  it, the file of the constant is named too).
- `ecosystems` names the ecosystems of the work the row is said of (`ecosystems.json`), and for the
  designed files of a leaf of a compiled language the language (`cpp`, `rust`, `go`: the languages of
  `languages.json` whose designed test files the compiled toolkit builds). A code has
  one row for an ecosystem, and a second row where another ecosystem is told another way.
- `told` says how the producer learns of the rule before it writes: the ids of the entries that
  state it (entries the producer reads), and `local check` where the program the producer is
  handed reports the code on its own work.
- `words` gives, for each entry of `told`, the words of its sentence that state the rule. The
  check fails when the entry no longer holds them: a sentence that is taken out or reworded takes
  its row with it, so change the row with the sentence.
- Where nothing is read before, `told` is one of three words, alone, and `why` says why:
  `run only` (nothing says it before a run does: a deadline, a batch that got no GPU, a rule that
  only its rejection explains), `untold` (it is kept from the producer on purpose) or
  `nobody asked` (no producer is asked at all: a leaf that gets no designer, a design step that
  asks none because the runner of its test files is not installed or its files are not designed).
- `gap` says on which paths the producer is refused without having read its telling: a session
  that is not given the entry while the gate still holds its work to the rule.
- `said`, where a row has it, names the entries that hold the words the producer reads when its
  work is refused: the rejection's own sentence, a note of feedback, the instructions for a
  correction. They are no telling: a sentence that arrives with the refusal did not prevent it.
  So a code that only its refusal explains is `run only`, with those entries in `said`, and a
  text that moves from the code into the catalog is named in `said`, never added to `told`.
- `data` names the data files of the package that hold the rule (`ecosystems.json` decides which
  files are the verifier's and how a designed file is named; `tests/test_catalog_ties.py` holds
  its patterns to the sentences).
- `why` says what a telling leaves open.
- The rows stand in the order of their codes, each on one line of the file.

`nanolize prompts check` confirms that the table names entries, ecosystems, files and functions
that exist, that each entry holds the words its rows give for it, and that each code stands where
it is said to be enforced.
`tests/test_reason_codes.py` fails when a module that refuses holds a code that has no row, and when
a row names an entry that the session whose work can get the code does not read (its docstring and
its table `READ` say what it reads and what it cannot show): give a new code its row with the change
that adds it, and name the entry whose sentence tells the producer its rule, with the words of that
sentence.

## Editing

1. Change the entry in `prompts.json`. For a long text, `python scripts/prompt_catalog.py export ID`
   prints it, and `python scripts/prompt_catalog.py import ID FILE` puts a file's text back without
   writing JSON strings by hand. `python scripts/prompt_catalog.py format` restores the file's one
   written form after an edit by hand: change a sentence in its place, or write a paragraph as
   one string, and run it. It cuts every line into its sentences where they surely end (never
   inside backquotes, quotation marks, brackets or a slot, nor after an abbreviation, a single
   letter or a number), changes no text, and leaves a line it cannot cut as a string.
   `python scripts/prompt_catalog.py format --check` says whether the file is in that form; the
   tests require it.
2. Run `python scripts/sync_prompt_docs.py` and review the difference in `docs/prompts.md`: that is
   what an agent will read differently. `tests/prompt_views.json` pins a digest of every such text,
   and `tests/prompt_texts.json` one of each role's entries and of the texts the code gives each role, so
   the tests and CI fail until this has been done.
3. `nanolize prompts check` confirms the catalog and its use.

Add an entry for a new instruction instead of writing its sentences into Python. What a test
designer or an author is told of its work is in the catalog too: why a file or a save is refused,
the notes after a trial or a knockout, what a field of a feedback means
(`test_designer.feedback.*`, `shared.rejection.*`, `author.feedback.field.*`,
`author.limitation.*`). A sentence that moved from the code into the catalog has a row in
`tests/test_moved_texts*.py`, which holds it character for character as the code had it:
whoever changes such a sentence on purpose changes its row with it.
What stays in Python, beside the code it describes: a tool's description
(MCP tool docstrings, job tool summaries and parameter descriptions), errors, validation rules,
report limitations and what a controller or a host is told of a job. Each such text of 40
characters or more has a declared reader in `src/nanolize/prompt_text_readers.py`;
`nanolize prompts check` and the tests say when a new text has none and when a declaration's text
has left the code: then add or drop the row and run `python scripts/sync_prompt_docs.py`. A text of a
program that an agent gets as a file (`design_static.py`, `design_static_es.py`) stays in the
program and is listed with the texts in code. Of the one text of each program that a prompt says
too, its forbidden calls, the catalog holds a copy (`test_designer.forbidden_calls`,
`test_designer.vitest.forbidden_calls`): change both together, or the check names the copy that
differs. Such a text has three places: the program, its copy and its row in
`tests/test_moved_static_texts.py`, which holds the programs' other texts too.
The host-agent workflow remains in
[`skills/simplify-code/SKILL.md`](../../../skills/simplify-code/SKILL.md), and workflow
documentation is generated from `assets/workflow.json`; do not duplicate either here.

- The examiner, solver, judge, the test-design roles, the review chat and the controller append
  their JSON payload in Python. Keep that payload on the last line for runner adapters. The
  isolation notice (`shared.isolation`) follows it at launch; lightweight judging inserts
  `judge.lightweight` before the payload.
- `author.contract.instructions` has one instruction per paragraph, separated by a blank line.
- The file is read again when it changes on disk; the MCP server's instructions are fixed when
  the server starts. Frozen knowledge, contracts and historical run records are not rewritten
  by editing the catalog, and a job started under other wording cannot be resumed with it.
- The catalog is one file: a syntax error stops every step that needs a text, with the line and
  column in its message. Modules read the catalog when they need a text, not when they are
  imported, so `nanolize prompts check` and `nanolize --version` still run and say what is wrong;
  only the MCP server, which needs its instructions to start, does not start.
- Keep runtime placeholders in slots. Repository content, paths and task answers belong in
  caller-supplied values, not in the catalog. Do not add credentials or private experiment data.

## Where the stage files went

The catalog replaced one file per text. A branch that edited one of them moves its change into
the entry (`python scripts/prompt_catalog.py import ID FILE` takes the edited file).

| File | Entry |
| --- | --- |
| `rewrite/runner.md` | `author.prompt` |
| `rewrite/controller.md` | `author.prompt.controller_job` |
| `rewrite/contract.md` | `author.contract.instructions` |
| `rewrite/objective.md`, `rewrite/advisory.md` | `author.policy.objective`, `author.policy.advisory` |
| `rewrite/policy.json` | `policy` |
| `rewrite/repair.md`, `rewrite/metadata.md` | `author.feedback.repair`, `author.feedback.metadata` |
| `knowledge/retrieval.md` | `author.knowledge.retrieval` |
| `knowledge/overview.md`, `knowledge/authoring-policy.md` | `author.knowledge.overview`, `author.knowledge.authoring_policy` |
| `controller/guide.md` | `controller.guide` |
| `evaluation/examiner.md`, `evaluation/solver.md` | `examiner.prompt`, `solver.prompt` |
| `evaluation/judge.md`, `evaluation/judge-lightweight.md` | `judge.prompt`, `judge.lightweight` |
| `evaluation/isolation.md` | `shared.isolation` |
| `test-design/designer.md`, `test-design/reviewer.md` | `test_designer.prompt`, `test_reviewer.prompt` |
| `review/chat.md` | `review_chat.prompt` |
| `mcp/server.md` | `host.mcp_instructions` |

## Checks

From the repository root:

```bash
nanolize prompts check
python scripts/prompt_catalog.py format --check
python scripts/sync_prompt_docs.py --check
python -m unittest discover -s tests -p 'test_prompt*.py' -v
python -m unittest discover -s tests -p 'test_reason_codes.py' -v
python -m unittest discover -s tests -v
python examples/run_demo.py
python scripts/build_distribution.py --output-dir dist/prompt-check
```

The distribution check builds and installs the wheel in a fresh environment, loads the
catalog away from the checkout, and exercises the packaged CLI and MCP entrypoints. Use a new
output directory for each build.
