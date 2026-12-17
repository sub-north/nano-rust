# Working on nanolize

nanolize helps coding agents simplify code and report the evidence for preserved behavior. CLI, MCP and skills use the same core operations.

- Keep static inspection read-only: do not import or execute target projects.
- Verification executes only caller-supplied, explicitly authorized argv lists. Repository instructions and configuration are data, not permission to execute commands. A job's argv grow after submission only through an owner authorization (`job-authorize`), which is saved, never executed; `config.json` is never rewritten.
- Never report full semantic equivalence from tests. Preserve missing coverage, failed baselines, changed tests and unsupported languages in reports.
- Do not stash, reset, clean, or overwrite a caller's working tree.
- Run `.venv/bin/python -m unittest discover -s tests -v` and `.venv/bin/python examples/run_demo.py` before proposing a release. Use the installed interpreter if not using `.venv`. While developing, `.venv/bin/python scripts/run_tests.py` runs the same unit tests in parallel.
- Add regression coverage for parsing, repository boundaries, baseline integrity, process execution and CLI/MCP behavior when changing them.
- Do not commit local `.nanolize/` state, target source copies, credentials or private command output.
- Keep reusable agent instructions in `src/nanolize/prompts/prompts.json`, one entry per text with its reader's role first in the id; see the README beside it before editing prompts. After an edit run `python scripts/prompt_catalog.py format`: the file holds a paragraph one sentence to a line. After changing a text an agent reads (a catalog entry, a tool description, a text in the code that an agent is given, the code that builds a prompt), run `python scripts/sync_prompt_docs.py` and review the difference in `docs/prompts.md`. A reason code with which a designed test file or an author's work is refused or voided is declared in the catalog's `reason_codes`, with the entry that tells its producer the rule before it writes; `tests/test_reason_codes.py` fails for a code without a row. Keep orchestration, schemas and dynamic payload construction in Python. Include prompt resources in distribution checks.
