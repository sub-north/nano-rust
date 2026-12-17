# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The marketplace entries and the end-to-end run skill stay bound to real operations."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from nanolize.operations import OPERATIONS
from nanolize.runners import _agy_session as agy_session
from nanolize.runners import _claude_session as claude_session

ROOT = Path(__file__).resolve().parents[1]
# The documents a person or a host agent reads for the structure index: the three skills with their
# reference pages, the two manuals, the guides and the examples' own pages.
DOCUMENTS = sorted({*(ROOT / "skills").rglob("*.md"), ROOT / "docs/manual.md", ROOT / "docs/manual.zh-CN.md",
                    *(ROOT / "docs").glob("*.md"), *(ROOT / "examples").rglob("README.md")})
# A command line of the indexing tool, where a document shows code (an inline span, a line of a fenced
# block of commands): the program, by its bare name, by a path that ends in it or as a placeholder,
# with an argument after it. `nanolize codegraph-prepare` is a command of nanolize, and `codegraph.db`,
# `.codegraph/` and `"codegraph"` are names.
CODE_COMMAND = re.compile(r"(?:^|[\s/<\"'])codegraph(?:\.js)?[>\"']?\s+\S")
# The same in running text, where the tool's name is also an ordinary word: its name followed by one of
# its subcommands that change something or keep something running, or by one of the others with an
# option or a path after it.
PROSE_COMMAND = re.compile(r"(?<![\w./-])codegraph\s+(?:(?:init|install|uninstall|upgrade|serve|daemon|telemetry|sync|mcp|watch)\b"
                           r"|(?:status|index|query)\s+(?:--|\.|/))", re.IGNORECASE)
# A package manager asked for the tool.
MANAGER_COMMAND = re.compile(r"\b(?:npx|bunx)\s+\S*codegraph|\b(?:npm|pnpm|yarn)\s+(?:i|install|add|exec|ci|dlx)\b[^\n`]{0,60}codegraph",
                             re.IGNORECASE)
# The fenced blocks that hold commands: those of a shell, and those that name no language.
SHELL_FENCES = {"", "bash", "sh", "shell", "zsh", "console"}
# A sentence that says which mode the scope check's switch has in this version. The switch is one constant
# of the code and a review's receipt names it (mode), so no document may say it: it would be untrue the
# day the constant changes.
MODE_OF_THIS_VERSION = re.compile(
    r"(?i)\bthis version\b[^.]{0,60}\b(only reports|reports and|reports,|report-only|blocks|refuses|is in|runs in|starts in)\b"
    r"|\b(starts|ships|is shipped|is switched|is set) (as|in|to|on) (`?report`?|`?block`?|report-only)\b"
    r"|\bfor now\b[^.]{0,40}\b(reports|refuses nothing|blocks)\b")


def shown_commands(text, markdown=True):
    """The places where ``text`` shows a command of the indexing tool, or asks a package manager for it."""
    found = [match.group(0) for pattern in (PROSE_COMMAND, MANAGER_COMMAND) for match in pattern.finditer(text)]
    if not markdown:
        return found
    prose, fence, shell = [], 0, False
    for line in text.splitlines():
        mark = re.match(r"\s*(`{3,})(.*)$", line)
        if mark and not fence:
            fence, shell = len(mark.group(1)), (mark.group(2).split() or [""])[0].lower() in SHELL_FENCES
            prose.append("")  # a block ends the paragraph before it
        elif mark and len(mark.group(1)) >= fence and not mark.group(2).strip():
            fence = 0
        elif fence:
            if shell and CODE_COMMAND.search(line):
                found.append(line.strip())
        else:
            prose.append(line)
    # A span may run over the end of a line, and never over a paragraph.
    for paragraph in re.split(r"\n[ \t]*\n", "\n".join(prose)):
        found += [span for span in (" ".join(span.split()) for span in re.findall(r"`([^`]+)`", paragraph))
                  if CODE_COMMAND.search(span)]
    return found


def anchors(text):
    """The anchors of a Markdown page's headings, as a link to them is written: lower case, without
    punctuation, hyphens for spaces, and a number after a heading that is there a second time."""
    slugs, seen = set(), {}
    for heading in re.findall(r"^#{1,6} +(.+?) *$", text, re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        seen[slug] = seen.get(slug, -1) + 1
        slugs.add(slug if not seen[slug] else "%s-%d" % (slug, seen[slug]))
    return slugs


class PluginRunTests(unittest.TestCase):
    def test_marketplace_installs_this_plugin_from_the_repository_root(self):
        marketplace = json.loads((ROOT / ".agents" / "plugins" / "marketplace.json").read_text())
        codex = json.loads((ROOT / ".codex-plugin" / "plugin.json").read_text())
        [entry] = marketplace["plugins"]
        self.assertEqual(entry["name"], codex["name"])
        self.assertEqual(entry["source"], {"source": "local", "path": "./"})
        self.assertTrue((ROOT / entry["source"]["path"] / ".codex-plugin" / "plugin.json").is_file())
        self.assertEqual(entry["policy"]["installation"], "AVAILABLE")

    def test_claude_code_marketplace_installs_this_plugin_from_the_repository_root(self):
        marketplace = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
        claude = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
        self.assertEqual(marketplace["name"], "nanolize")  # README: claude plugin install nanolize@nanolize
        self.assertTrue(marketplace["owner"]["name"])
        [entry] = marketplace["plugins"]
        self.assertEqual((entry["name"], entry["source"]), (claude["name"], "./"))
        # What the entry may also declare would be merged into plugin.json or conflict with it: it declares none.
        self.assertFalse({"skills", "commands", "agents", "hooks", "mcpServers", "version", "strict"} & set(entry))

    def test_default_prompts_name_shipped_skills(self):
        codex = json.loads((ROOT / ".codex-plugin" / "plugin.json").read_text())
        skills = ROOT / codex["skills"]
        for prompt in codex["interface"]["defaultPrompt"]:
            for name in re.findall(r"\$([a-z][a-z0-9-]+)", prompt):
                self.assertTrue((skills / name / "SKILL.md").is_file(), name)

    def test_run_skill_only_names_registered_operations(self):
        text = (ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text()
        front = re.match(r"---\nname: ([a-z-]+)\ndescription: .+?\n---\n", text, re.S)
        self.assertIsNotNone(front)
        self.assertEqual(front.group(1), "nanolize-run")
        called = set(re.findall(r"`([a-z][a-z_]+)\(", text))
        mentioned = {token for token in re.findall(r"`([a-z][a-z_]+)`", text)
                     if token.endswith(("_dashboard", "_progress", "_status", "_review", "_job", "_evidence",
                                        "_knowledge", "_capabilities", "_scope", "_doctor", "_understanding", "_environment"))}
        self.assertTrue(called)
        # The code of a local pair's event, a key of a trial's summary, a key of a trial's reduced tree, a
        # reason a capability is kept as the original's and the reason of a design call without a knowledge library
        # end like a tool's name and are none.
        mentioned -= {"beside_draft_job", "capabilities_skipped_for_environment", "fails_for_scope", "needed_by_scope",
                      "no_knowledge"}
        self.assertLessEqual(called | mentioned, set(OPERATIONS))
        for required in ("start_run_dashboard", "record_run_progress", "run_dashboard_status", "start_execution_review",
                         "propose_test_environment", "prepare_test_environment"):
            self.assertIn(required, called | mentioned)
        # The structure index is one tool call, and the manifest is bound by another: no command of a shell.
        for required in ("build_code_index", "bind_understanding"):
            self.assertIn(required, called)
        # The conversation agent observes the rewrite; it never becomes the implementer.
        self.assertIn("never write the rewritten implementation", text)
        self.assertIn("Never submit for them", text)
        # Submitting for the user, and working around errors alone, need the user's statement.
        self.assertIn("## When the run is unattended", text)
        self.assertIn("Without that statement none of this applies", text)
        self.assertIn("Never work around by turning a check off or relaxing an acceptance criterion", text)
        for required in ("propose_contract", "try_runners", "submit_execution_review"):
            self.assertIn(required, called)

    def test_short_entry_applies_defaults_but_keeps_the_submit_gate(self):
        text = (ROOT / "skills" / "nanolize" / "SKILL.md").read_text()
        front = re.match(r"---\nname: ([a-z-]+)\ndescription: .+?\n---\n", text, re.S)
        self.assertEqual(front.group(1), "nanolize")
        self.assertIn("](../nanolize-run/SKILL.md)", text)
        self.assertTrue((ROOT / "skills" / "nanolize-run" / "SKILL.md").is_file())
        for option in ("model=", "public=on|off", "scope=core|all", "agent=codex|claude",
                       "unattended=on|off", "effort=low|medium|high|xhigh|max"):
            self.assertIn(option, text)
        # A job assesses no task effort, so the entry has no option for it: tasks=on is an unknown option, which stops
        # the skill, and no call it describes carries a task_effort setting.
        self.assertNotIn("tasks=", text)
        self.assertNotIn("task_effort", text)
        self.assertIn("Unknown options: stop and list the supported ones.", text)
        # What the page tells the agent to write without model= and effort= is what the adapters use by themselves.
        self.assertIn("`%s` and `%s`" % (claude_session.MODEL, claude_session.EFFORT), text)
        self.assertIn("`effort=low|medium|high|xhigh|max` (default `%s`;" % claude_session.EFFORT, text)
        self.assertIn("`model`=`%s`, `effort`=`%s`" % (agy_session.MODEL, agy_session.EFFORT), text)
        self.assertIn("`%s` for `agent=agy`" % agy_session.EFFORT, text)
        self.assertIn("[effort=LEVEL]", front.group(0))
        self.assertIn("Never push, merge, or press\nSubmit for the user", text)
        self.assertIn("never stash, reset, commit or clean", text)
        self.assertIn("ask before adding characterization checks", text)
        # The gate opens for one thing only, and only when the user said so in the invocation.
        self.assertIn("`unattended=on` is the one exception, and only for Submit", text)
        # One thing is authorized in the repository outside the job's branch, and the skills say the same of it:
        # a branch of nanolize's own, the input branch, on which the recovered test files are committed. The
        # invocation is the user's yes to commits there, so no run stops stage 01 to have one confirmed. Nothing
        # is committed on the user's branch and nothing is written into their checkout: no text says any more
        # that a commit is made "on the branch that is checked out" and that `git revert` takes it back. (The
        # code is held to this in HostPreparationTextTests, where the branch is made and committed on.)
        entry = " ".join(text.split())
        for said in ("it authorizes exactly one thing outside the job's own branch: a branch of nanolize's own, "
                     "`nanolize/input-<id>`",
                     "The user's own branch gets no commit, and nothing is written into their checkout.",
                     "The invocation is the user's yes to commits on the input branch: make them without asking, in an "
                     "attended run as in an unattended one, and never stop stage 01 to have one confirmed",
                     "A user who said with the invocation that no test is to be recovered gets the conversion without "
                     "recovery instead",
                     "name the commits on the input branch, which the invocation authorizes in every run"):
            self.assertIn(said, entry)
        self.assertNotIn("ask before the commit", entry)
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        for said in ("This is the one call of stage 01 that writes into the repository", "If the user does not want the commit",
                     "Do it yourself, attended or not",
                     # Where nobody typed the command, the branch is one of the things asked for once, before the run.
                     "(d) make a branch of nanolize's own in the repository (`nanolize/input-<id>`, checked out in a "
                     "second worktree under the state root) and commit on it the test files the conversion of stage 01 "
                     "recovers",
                     "This is the one time the run asks for any of it: stage 01 does not stop again for the commit.",
                     "In an unattended run end the run at stage 01 with the message as the reason",
                     "Two things are not errors to work around",
                     "The invocation authorizes commits on that branch of nanolize's own"):
            self.assertIn(said, run)
        simplify_text = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text().split())
        for name, said in (("nanolize", entry), ("nanolize-run", run), ("simplify-code", simplify_text),
                           ("docs/manual.md", " ".join((ROOT / "docs/manual.md").read_text(encoding="utf-8").split()))):
            for gone in ("on the branch that is checked out", "`git revert", "into the repository and commit exactly"):
                self.assertNotIn(gone, said, name)
        self.assertNotIn("commit only after a yes", run)
        self.assertNotIn("must leave as it found it.", run)  # the run does write there: step 4 says what
        # A declined commit is undone by the command the conversion reports for it: the steps the skills
        # spelled out themselves (delete "written", check out "changed") missed the files of an earlier
        # conversion that nobody committed, which Git does not know.
        simplify = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text().split())
        for name, said in (("nanolize-run", run), ("simplify-code", simplify)):
            self.assertIn("`recovered_files.discard`", said, name)
            self.assertNotIn("`recovered_files.written`", said, name)
            self.assertNotIn("git checkout --", said, name)
            # Whose commit it is, as Git will have it, and what is recovered without a branch.
            for field in ("`mixed`", "`commit_author`", "`commit_committer`", "what the commit already holds"
                          if name == "simplify-code" else "already holds the recovered files"):
                self.assertIn(field, said, name)
        # An output path that exists ends no run: only a file of the repository that is in the way does.
        self.assertIn("call the conversion again with another output name, as step 5 says for every output file. "
                      "This ends no run.", run)
        self.assertIn("a conversion that refuses because a file of the repository is in the way of a recovered test "
                      "file, and a commit of the recovered test files that fails", run)
        self.assertNotIn("the output path exists; a file would be written through a symbolic link", run)
        self.assertIn("An output path that exists only needs another name.", simplify)
        self.assertIn("nanolize.runners.claude_author", text)
        named = set(re.findall(r"`([a-z][a-z_]+)`", text)) & {name for name in OPERATIONS} | {
            token for token in re.findall(r"`([a-z][a-z_]+)\(", text)}
        self.assertLessEqual(named, set(OPERATIONS))
        self.assertIn("start_execution_review", named)

    def test_the_skills_build_the_structure_index_with_one_call_and_go_on_without_it_when_there_is_none(self):
        import inspect
        from nanolize import mcp_server
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        entry = " ".join((ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split())
        simplify = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text().split())
        reference = " ".join((ROOT / "skills" / "simplify-code" / "references" / "structure-index.md").read_text().split())
        for operation in ("prepare_codegraph", "build_code_index", "bind_understanding"):
            self.assertIn(operation, OPERATIONS)
        for operation in ("prepare_graphify", "import_understanding"):
            self.assertNotIn(operation, OPERATIONS)
        # What the skills pass is what the tools take.
        self.assertLessEqual({"path", "state_root", "allow_execution"},
                             set(inspect.signature(mcp_server.build_code_index).parameters))
        self.assertLessEqual({"path", "manifest_path", "output_path", "state_root"},
                             set(inspect.signature(mcp_server.bind_understanding).parameters))
        # Stage 01 step 2 is one tool call. Nothing is typed, set or looked up for it, and a client
        # that gives up on the call calls again.
        for said in ("2. **Structure index, by default.** Report the `graph` step as `active`, then call "
                     "`build_code_index(path, state_root, allow_execution=True)`. That one call is the whole step",
                     "There is no command for you to run, no environment variable for you to set and nothing to look "
                     "for on the `PATH`: a `codegraph` of your own is never used, and you never start the tool yourself",
                     "if your client gives up on the call before it answers, call it again",
                     "nothing is written into the repository or the home directory except nanolize's own cache",
                     # The receipt's lists are read before the manifest is written: a module that registers
                     # things at import is not made optional without asking who looks them up by name.
                     "It also carries two lists to read before you write the manifest (step 3)",
                     "do not make a module of this list optional before you have asked who looks up what it registers",
                     "The index says nothing about such a file, which is not the same as \"related to nothing\"",
                     # No index: skipped with the reason, the user is told, an unattended run records it,
                     # and nothing that follows hides it.
                     "When the answer is `status=\"unavailable\"`",
                     "mark the step `skipped`, give its `reason` in the stage summary",
                     "tell the user, and continue from static evidence",
                     "in an unattended run also add an entry to `issues.md`",
                     "The run then goes on without a structure index, and never silently",
                     "say in the stage summary and in your final summary that no structure index was used, and why",
                     # What nanolize records of it, down to what the job delivers (the next test holds it to the code).
                     "the `scope_check` of every plan and of the review's receipt says in `index` that no index was read "
                     "(`none`, where the state root holds none) and names in `without_index` the classes "
                     "that are missing or have less for it",
                     "the selection page notes that the plan is not bound to a structure index",
                     "The job says it too, in what it delivers: the result of its delivery carries `structure_index`, "
                     "and its report site says in one sentence that the job ran without a structure index, or that its "
                     "manifest was not bound to the one there was",
                     "With `index=require` do not go on: record stage 01 as `failed` with that reason and stop",
                     "Otherwise skip the structure index only when the user turns it off (`index=off`): then call "
                     "neither `build_code_index` nor `bind_understanding`, and plan both times without `state_root`",
                     "Never get or run the tool another way",
                     # The bind: after the conversion and its commit, before the plan; unbound is no failure.
                     "5. **Bind the manifest to the index, then plan.**",
                     "`bind_understanding(path, manifest_path=<the manifest of step 4>, "
                     "output_path=\"<working root>/notes/bound-manifest.json\", state_root=<the state root>)`: after "
                     "the commit of step 4, and before the plan that is reviewed",
                     # A bound manifest is never edited: what changes, changes in the manifest that was bound.
                     "Never edit the bound manifest.",
                     "change the manifest of step 4 and bind it again, to a new output name, before you plan",
                     # The one refusal of the build that the host can lift: a file its own test run left.
                     "`source_not_clean` says, in `detail`, what of the checkout is not what the commit holds, by its "
                     "name where that is a file, and in `source_reason` what kind of difference it is "
                     "(`source_untracked` for a file that is in no commit)",
                     "any other file is the user's, and you neither remove nor commit it",
                     "For every other difference the answer's `next_step` says whether the run goes on without the "
                     "index, not the name of `source_reason`.",
                     "Only fact relations enter the manifest",
                     "The index is judged current by the content of the files, never by the commit",
                     "An answer `status=\"unbound\"` is not a failure",
                     "go on with the manifest of step 4 as it is, unbound; say so in your final summary",
                     "With `index=require` stop instead, as in step 2",
                     "Say whether the run used a structure index",
                     "**A run without a structure index goes on.**",
                     # What the user authorizes, in the words of the entry.
                     "(b) download and unpack the pinned codegraph into nanolize's own tools directory and run it on "
                     "a copy of the repository"):
            self.assertIn(said, run)
        # The steps come in this order: the index, the manifest, the plan of the draft, the conversion, the
        # bind, the plan that is reviewed.
        places = [run.index(mark) for mark in (
            "`build_code_index(path, state_root, allow_execution=True)`", "3. Author the capability manifest",
            "`plan_capabilities(path, manifest_path=<the manifest of this step>",
            "`propose_contract(path, manifest_path, output_path, inputs=[...])`", "`bind_understanding(path, manifest_path=",
            "Then `plan_capabilities(path, manifest_path=<the bound manifest")]
        self.assertEqual(places, sorted(places))
        steps = run[run.index("Use these step ids"):run.index("The page shows only what you report")]
        self.assertIn("`env`, `evidence`, `graph`, `manifest`, `knowledge`, `bind`, `plan`, `audit`, `doctor`", steps)
        from nanolize import run_dashboard
        self.assertEqual(set(re.findall(r"`([a-z]+)`", steps)), set(run_dashboard.DISCOVER_STEP_IDS))
        # The entry: the option with its three values and what each does, the authorization, the defaults,
        # and the index store in the list of what a Claude Code session of the job may not read.
        front = (ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split("---")[1]
        self.assertIn("[index=on|off|require]", front)
        for said in ("- `index=on|off|require` (default `on`): the structure index.",
                     "the run goes on without one and says so. `require` stops stage 01 there instead. `off` builds "
                     "no index, binds nothing and installs nothing",
                     "to download and unpack the pinned codegraph into nanolize's own tools directory and to run it "
                     "on a copy of the repository",
                     "no installer runs, and nothing is written into the repository or the home directory except "
                     "nanolize's own cache",
                     "- Structure index: `build_code_index` in step 2 of stage 01 and `bind_understanding` before the "
                     "plan of step 5; with `index=off` neither.",
                     '"hide": ["<folder>", "<working root>", "<working root>/state/code-index", "~/.cache/nanolize"]',
                     "The index store, `<state_root>/code-index`, is listed by name all the same"):
            self.assertIn(said, entry)
        # The third skill and its reference page: write the manifest, then bind.
        for said in ("[planning with the structure index](references/structure-index.md): write the manifest, then bind",
                     "`build_code_index` builds the index, with authorization",
                     "`bind_understanding` attaches to it the fact relations",
                     "When no index can be built or the manifest cannot be bound, go on without it and say so",
                     "Binding never runs anything"):
            self.assertIn(said, simplify)
        self.assertFalse((ROOT / "skills" / "simplify-code" / "references" / "graphify.md").exists())
        for said in ("Call `build_code_index(path, state_root, allow_execution=True)`",
                     "`nanolize code-index` does the same from a shell that may write `~/.cache` and use the network; "
                     "in a conversation whose shell is sandboxed it cannot, so call the tool there",
                     "When the answer is `status=\"unavailable\"`, plan from static evidence and say that no structure "
                     "index was used",
                     "after `source_not_clean`, where `detail` names a file your own run left in the checkout (a cache, "
                     "a report of a test run), remove that file and call again, as the answer's `next_step` says",
                     "Then call `bind_understanding(path, manifest_path, output_path, state_root)`",
                     "Only fact relations enter the manifest",
                     "An answer `status=\"unbound\"` is not a failure"):
            self.assertIn(said, reference)

    def test_the_answer_for_a_checkout_that_is_not_clean_says_what_the_skills_and_the_guide_say(self):
        # The one answer of the build whose cause the caller's own run may have left. Its next step, the two
        # skills and the guide's row say the same four things: remove what your own run left and call again,
        # leave the user's files alone, clear an untracked file of the user's before the run goes on at all
        # (no job starts beside it), otherwise go on without the index.
        from nanolize import codegraph_tool
        step = codegraph_tool.SOURCE_NEXT_STEP
        for said in ("by its name where that is a file",
                     "If it is a file your own run left behind (a cache, a report of a test run), remove it and call again",
                     "Any other file is the user's: neither remove nor commit it",
                     "Where source_reason is source_untracked, such a file has to be cleared before the run goes on at "
                     "all, with or without an index: a job does not start with it in the checkout either",
                     "For every other source_reason, or where no file is named: Go on without the structure index and "
                     "say so, with this reason"):
            self.assertIn(said, step)
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        self.assertIn("Where it is a file your own run of the tests in step 0 left behind (a cache, a report), remove it "
                      "and call again; any other file is the user's, and you neither remove nor commit it.", run)
        self.assertIn("For every other difference the answer's `next_step` says whether the run goes on without the index",
                      run)
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8").split())
        row = next(line for line in guide.split(" | | ") if line.lstrip("| ").startswith("`source_not_clean`"))
        for said in ("`source_reason` is the bind's word for what was found (`source_untracked`, `source_modified` and "
                     "the others of [an unbound answer](#bind-a-manifest))",
                     "This is the one reason whose cause the caller's own run may have left, and `next_step` says "
                     "what follows: a file that the caller's own run left behind (a cache, a report of a test run) is "
                     "removed and the call made again; any other file is the user's and is neither removed nor "
                     "committed, and the run goes on without the index",
                     "One `source_reason` is the exception, as for a bind: with `source_untracked` (a file that is no "
                     "test, is in no commit and that no rule ignores) the file is cleared before the run goes on at "
                     "all, with an index or without, because a job does not start with it in the checkout either"):
            self.assertIn(said, row)
        # No other answer of the build or of the installation tells its caller to call again.
        self.assertNotIn("call again", codegraph_tool.BUILD_NEXT_STEP + codegraph_tool.PREPARE_NEXT_STEP)
        # What is not a finding about the files has a reason of its own, which the guide explains apart.
        self.assertIn("| `source_unreadable` | Nothing was found out about the checkout's files", guide)
        self.assertIn("source_unreadable", codegraph_tool.REASONS)
        self.assertIn("a checkout whose files are not exactly the commit's or that Git could not read", run)

    def test_the_documents_say_what_the_index_command_ends_with(self):
        # "No index was built" is an answer of the tool and a status of the command: 1, so that a script which
        # needs the index stops, and 2 for a call that was refused. The documents say so where they show the
        # command, and none calls status 1 "no error" any more.
        import contextlib
        import io
        import tempfile
        from nanolize.cli import main
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-exit-status-")))
        (base / "plain").mkdir()
        (base / "plain" / "module.py").write_text("VALUE = 1\n")

        def run(*argv):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([*argv, "--json"])
            return status, json.loads(output.getvalue())

        # A directory that is no Git checkout: the answer comes before anything is installed or started.
        status, answer = run("code-index", str(base / "plain"), "--state-root", str(base / "state"), "--allow-execution")
        self.assertEqual((status, answer["status"], answer["reason"]), (1, "unavailable", "source_not_clean"))
        self.assertTrue(answer["next_step"])
        self.assertFalse((base / "state").exists())
        for argv in (("code-index", str(base / "plain"), "--state-root", str(base / "state")),
                     ("code-index", str(base / "absent"), "--state-root", str(base / "state"), "--allow-execution"),
                     ("code-index", str(base / "plain"), "--state-root", str(base / "state"), "--allow-execution",
                      "--timeout", "0")):
            status, refused = run(*argv)
            self.assertEqual((status, "error" in refused), (2, True), argv)
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8").split())
        for said in ("An index that cannot be built is an answer, not a failure of nanolize: it says `status: "
                     "unavailable` with a `reason` and a `next_step`",
                     "The command ends with exit status 0 when the index is there, built or found; with 1 for the "
                     "answer `unavailable`, since no index was built: a script that needs the index stops there, and "
                     "one that goes on without it has to accept that status; and with 2 for a call that was refused "
                     "(no `--allow-execution`, a malformed argument, a path that does not exist)",
                     "Over MCP an `unavailable` answer is an ordinary result, no tool error",
                     "A bundle that cannot be installed is an answer, not a failure of nanolize",
                     "The command then ends with exit status 1, because what it was asked for is not there",
                     "The command exits with status 0 for a bound and for an unbound answer alike"):
            self.assertIn(said, guide)
        reference = " ".join((ROOT / "skills" / "simplify-code" / "references" / "structure-index.md").read_text().split())
        self.assertIn("The command ends with exit status 1 where the tool answers `status=\"unavailable\"`: that is the "
                      "answer of step 3 and no failure of the command", reference)
        readme = " ".join((ROOT / "docs/manual.md").read_text(encoding="utf-8").split())
        self.assertIn("The command ends with exit status 0 when the index is there and with 1 when none could be built: "
                      "the answer then says `\"status\": \"unavailable\"` with the reason", readme)
        self.assertIn("建不出来时是 1", (ROOT / "docs/manual.zh-CN.md").read_text(encoding="utf-8"))
        self.assertIn('# Exit status 1 with "status": "unavailable" says that no index could be built',
                      (ROOT / "docs" / "graph-rewrite.md").read_text(encoding="utf-8"))
        for document in DOCUMENTS:
            text = " ".join(document.read_text(encoding="utf-8").split())
            self.assertNotRegex(text, r"is no error[^.]*\(exit status 1\)", document.name)

    def test_what_the_documents_say_of_a_run_without_an_index_is_what_the_code_records(self):
        # A run without an index says so in places of nanolize's own, which the documents name: the scope check
        # of a plan and of a review (index, without_index), the planning notes of the selection page, and what
        # the job delivers: structure_index in the result of its delivery and one sentence of its report site
        # (a report page hides the planning notes, so the sentence is the report's own).
        from nanolize import report_site, scope_check
        from nanolize.job_tools import deliver
        assets = ROOT / "src" / "nanolize" / "assets"
        note = "This plan is not bound to a structure index: references between capabilities are not shown."
        self.assertIn(note, (assets / "viewer.js").read_text(encoding="utf-8"))
        hidden = re.search(r"\.report-page #limitations-panel\b[^{}]*\{([^}]*)\}", (assets / "report.css").read_text(encoding="utf-8"))
        self.assertIsNotNone(hidden)
        self.assertRegex(hidden.group(1), r"display:\s*none")
        # The states the documents name are the code's, and the result's key is the one the delivery writes.
        self.assertEqual(scope_check.STRUCTURE_INDEX_STATES, ("bound", "unbound", "none", "unknown"))
        self.assertEqual(scope_check.structure_index({}), {"state": "unknown", "reason": None})
        self.assertRegex(Path(deliver.__file__).read_text(), r'result\["structure_index"\]\s*=')
        self.assertEqual(report_site._structure_index({"state": "none", "reason": None}), {"state": "none", "reason": None})
        self.assertIsNone(report_site._structure_index({"state": "unknown", "reason": None}))
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text(encoding="utf-8").split())
        observe = run[run.index("## Stages 03"):run.index("## When the run is unattended")]
        for said in ("Read it from `result.structure_index`, which the job takes from its own records and not from "
                     "anything you said",
                     "`state` is `bound` (the manifest the job ran on carries the bind's block), `unbound` (the scope "
                     "check of the Submit read an index, and the manifest carries no block) or `none` (that check read "
                     "no index)",
                     "for `unbound`, `bind_missing` where the manifest could have been bound, else why a bind refuses "
                     "it; for `none`, null where the review had read no index (its receipt says whether the store held "
                     "none or one it could not use), else why the index the review had read could no longer be used at "
                     "the Submit",
                     "A result without `structure_index` is of a job whose review made no check (a review that was not "
                     "started by `start_execution_review`, a job of an earlier version), or whose check could not be made, "
                     "on a manifest that is not bound",
                     "The report site says `unbound` and `none` in one sentence above its graph, and nothing for "
                     "`bound` or for a result without the key"):
            self.assertIn(said, observe)
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8").split())
        for said in ("A run that cannot have one goes on without it and says so: the host agent in its stage summary and "
                     "in its final summary, the scope check of every plan and of the review's receipt (`index`, "
                     "`without_index`), the selection page, and the job itself in what it delivers: `structure_index` "
                     "in the result of its delivery and one sentence of its report site",
                     'the sentence "' + note + '"',
                     "that it was made from the import table alone",
                     "A report page shows none of the planning notes and has a sentence of its own instead: above its "
                     "graph, the report of a delivery says that its job ran without a structure index, or that the "
                     "job's manifest was not bound to the index its scope check read",
                     "of a bound job, and of a job that keeps no such record, it says nothing",
                     "A delivery says whether its job had a structure index at all, where the job knows: `structure_index` in the "
                     "result, `{\"state\": ..., \"reason\": ...}`, which `execution_job_status` returns with the finished job",
                     "nothing a host agent says enters it",
                     "(`summary.structure_index` of `data.json`)",
                     "The record is a state and a code: no path, no file name and no finding of the check"):
            self.assertIn(said, guide)
        # Each state the code has is one item of the guide's list, by its name.
        told = guide[guide.index("A delivery says whether its job had a structure index at all"):guide.index("## Privacy of the store")]
        # Each state a result can carry is one item of the guide's list, by its name; a job that does not
        # know (the fourth state of the function) leaves the key out, and the guide says what that means.
        for state in scope_check.STRUCTURE_INDEX_STATES[:-1]:
            self.assertIn("- `%s`: " % state, told, state)
        self.assertEqual(scope_check.STRUCTURE_INDEX_STATES[-1], "unknown")
        self.assertNotIn("`unknown`", told)
        self.assertRegex(Path(deliver.__file__).read_text(), r'if found\["state"\] != "unknown":\s+result\["structure_index"\] = found')
        for code in ("`bind_missing`", "`manifest_refused`", "`scope-check.json`"):
            self.assertIn(code, told, code)
        self.assertIn('"state": "manifest_refused"', Path(scope_check.__file__).read_text())
        # A bound manifest says bound whatever the job recorded: the key is absent for an unbound one alone.
        self.assertIn("A result without the key is of a job whose review made no check: the manifest carries no block and "
                      "the job keeps no record of a scope check", told)
        self.assertIn("such a result is key for key what it was before", told)
        self.assertEqual(scope_check.structure_index({"understanding": {"schema_version": 2, "provider": "codegraph"}}),
                         {"state": "bound", "reason": None})
        self.assertEqual(scope_check.JOB_RECORD, "scope-check.json")
        # What the missing index cost the scope check goes to the report alone, as names of the check's classes:
        # the guide and the skill say so, and the result keeps its two words.
        cost = {"missing": list(scope_check.INDEX_ONLY), "reduced": list(scope_check.INDEX_REDUCED)}
        self.assertEqual(report_site._structure_index({"state": "none", "reason": None, "without_index": cost}),
                         {"state": "none", "reason": None, "without_index": cost})
        import tempfile
        with tempfile.TemporaryDirectory(prefix="nanolize-index-cost-") as job_dir:
            (Path(job_dir) / scope_check.JOB_RECORD).write_text(json.dumps({"mode": "report", "report": {"without_index": cost}}))
            self.assertEqual(deliver.reported_structure_index(job_dir, {"state": "none", "reason": None}),
                             {"state": "none", "reason": None, "without_index": cost})
            self.assertEqual(deliver.reported_structure_index(job_dir, {"state": "unbound", "reason": "bind_missing"}),
                             {"state": "unbound", "reason": "bind_missing"})
        self.assertIn("For `none` the summary also carries `without_index`, and the sentence names it: the classes that "
                      "the scope check of the Submit did not make for want of an index (`missing`) and the ones it made "
                      "from the import table alone (`reduced`), as the job's own record of that check lists them. They are "
                      "the names of the check's classes and nothing else of the record, said by the labels the selection "
                      "page gives them; the result of the delivery keeps its two words.", guide)
        self.assertIn("For `none` that sentence also names what the missing index cost: the classes that the scope check "
                      "of the Submit did not make, and the ones it made from the import table alone.", observe)
        readme = " ".join((ROOT / "docs/manual.md").read_text(encoding="utf-8").split())
        self.assertIn("the run goes on without the index, and says so: the agent in its summary of stage 01 and in its "
                      "final summary, the scope check of each plan (`index`, `without_index`), the selection page, and "
                      "the job itself in what it delivers: `structure_index` in the result of its delivery (`bound`, "
                      "`unbound` or `none`, read from the job's own records) and one sentence of its report site.", readme)
        self.assertIn("作业自己在交付里也会写明：交付结果里的 `structure_index`（`bound`、`unbound` 或 `none`，取自作业自己的记录），"
                      "以及报告网站上的一句话。", (ROOT / "docs/manual.zh-CN.md").read_text(encoding="utf-8"))
        # No document says any more that a delivery is silent about it, nor makes the promise in the words of
        # the first documents, which named a receipt and a report no code wrote.
        for path in DOCUMENTS:
            if path.name == "prompts.md":
                continue
            said = " ".join(path.read_text(encoding="utf-8").split())
            for gone in ("the delivery report to say that no structure index", "and the delivery report repeats it",
                         "saying so on the selection page and in the delivery report",
                         "The run goes on without the index and says so on the page and in the report",
                         "in the receipt of stage 01, on the selection page and in the delivery report",
                         "选择页面和交付报告里会写明",
                         "No report of the job repeats it", "the report site does not say it",
                         "The report of a delivery does not repeat it", "交付报告里不会再写一遍",
                         "has no sentence that says the run went without an index or unbound"):
                self.assertNotIn(gone, said, str(path.relative_to(ROOT)))

    def test_the_skills_plan_the_draft_before_the_conversion_and_read_the_scope_check_of_both_plans(self):
        import inspect
        from nanolize import mcp_server, run_dashboard, scope_check
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        entry = " ".join((ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split())
        simplify = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text().split())
        reference = " ".join((ROOT / "skills" / "simplify-code" / "references" / "structure-index.md").read_text().split())
        # What the skills pass to the plan tool is what it takes.
        self.assertLessEqual({"path", "manifest_path", "plan_output", "state_root", "scope_preset"},
                             set(inspect.signature(mcp_server.plan_capabilities).parameters))
        draft = ("`plan_capabilities(path, manifest_path=<the manifest of this step>, plan_output=\"<working root>/notes/"
                 "plan-draft.json\", state_root=<the state root>)`")
        real = ("Then `plan_capabilities(path, manifest_path=<the bound manifest, or the manifest of step 4 where there is "
                "none>, plan_output=\"<working root>/notes/plan.json\", state_root=<the state root>)`")
        for said in (
                # The draft: planned once, after the first manifest and before anything is converted, with the
                # state root, so that the check reads the index of step 2.
                "**Check the draft before you convert it.** Still under the `manifest` step, plan the manifest once as "
                "a draft: " + draft,
                "Beside the plan, the answer carries `scope_check`",
                "Nothing is converted, bound or reviewed yet, so a correction now is one edit of the manifest",
                # The whole report: in the state root, which no session of a job reads, and never copied out of it.
                "and `path`: the whole report, written into the state root, under `scope-checks/`, where no session of "
                "a job can read it",
                "read those from the file `path` names",
                "Never copy that file, or a finding of it, into `notes/` or anywhere else outside the state root",
                "A plan made without `state_root` (`index=off`) has no such file, and its answer says `not_written` "
                "where `path` would stand: correct what the answer lists and plan the draft again",
                "findings you leave on purpose stay in the list, and `counts` has them all",
                "Where a class is still in `left_out` when you go on, say so in the stage summary, with the class and "
                "its count: its findings past the twelfth were not read",
                # What is corrected, class by class.
                "- `kept_uses_removed`: a kept file (`source`) uses a file that only removed capabilities own (`target`), "
                "at the lines of `sites`",
                "this is the class a Submit can be refused for (stage 02)",
                # A finding whose every site is guarded is code written to stand without the target: left, and named.
                "One kind of finding is left as it is: a finding marked `guarded`",
                "(`type_checking` for an import under `if TYPE_CHECKING:`, `import_error` for one in a `try` whose "
                "`except` catches the failed import and goes on)",
                "where you read at a site that the code uses the name whatever the import did, treat the finding as "
                "one that is not marked",
                "Do not keep the target for it: leave it, and name it in the stage summary",
                "`counts` has these apart (`guarded_pairs`), and no Submit is refused for them",
                "A finding marked `guarded` (step 3 of stage 01) is not among what refuses",
                "A job whose selection could not be checked says that the same way (`scope_check_unavailable`)",
                "- `init_imports_removed_module`, read together with `runs_at_import`: the `__init__.py` of a kept "
                "package imports a removed module or package whole",
                "`runs_at_import` lists, for every kept file that imports a removed module in whatever form (`form`: "
                "`whole`, `star` or `names`; `from .heads import Head` runs `heads.py` as `from . import heads` does)",
                "call when they are imported (`registrations` counts the calls that read as a registration)",
                "keep the module's capability or declare the dependency",
                # What a declared dependency does to a selection, and the two pairs that get none.
                "- `undeclared_dependencies`: two kept capabilities (`from`, `to`) with a reference between their files "
                "and no declared dependency. A `depends_on` does two things",
                "the second becomes part of every selection that keeps the first, so of every selection when the first "
                "is required",
                "Add `depends_on` where the author of the first has to read the second's files",
                "Do not add one for a pair marked `init_only`",
                "do not add one in both directions for a pair marked `mutual`",
                "- `unreachable_resources`: configuration and data files that no route brings into a candidate",
                "Add the ones that have `named_by` to the manifest's `carry` list",
                # What decides nothing, and what a draft shows by its nature.
                "`init_reexports_removed` lists the names that the `__init__.py` of a kept package takes from a removed "
                "module. The names leave the package with their capability, and `runs_at_import` says what the module "
                "runs when it is imported",
                "Where `scope_check.index` is not `read`, that class is missing and the check does not follow a name "
                "through a package either: look for the kept files that import those names from the package",
                "`hints` are for information",
                "Hints never decide anything",
                "`bind_missing` holds wherever step 2 built an index (the bind comes in step 5)",
                "`readiness` says `not_run` in `counts` (a review fills it)",
                # Without an index the check says so, and the host says which classes that costs.
                "When `scope_check.index` is not `read`, the check was made without a structure index",
                "A plan then says `none` where the store of `state_root` holds no index (step 2 built none), and "
                "otherwise why the index that is there cannot be used, in the words of the bind's reasons (step 5): "
                "`index_not_current` where a source file changed since step 2 built it",
                "`without_index` names the classes that are `missing` and the ones that are `reduced` to what the import "
                "table gives: say in the stage summary which classes those are",
                "A `scope_check` that says `status: \"unavailable\"` could not be made (`reason` says why): the plan "
                "stands",
                # The plan that is reviewed: again with the state root, and its report goes into the stage summary.
                real,
                "Read `scope_check` of this plan as you read the draft's in step 3",
                "`bind_missing` should hold no more",
                "Bind it, as above, and plan again",
                # The class asks the bind's own rule: a run that binds nothing on purpose does not meet it at a plan.
                "A run that binds nothing on purpose does not meet the class here: where the bind answered `unbound`, "
                "the class does not hold and says the bind's reason, and with `index=off` the plan is made without "
                "`state_root`",
                "correct the manifest of step 4, bind it again and plan again",
                # What the check made the host keep widens the scope, and the summary says so.
                "Every capability you made required or a dependency, and every file you moved, for the check makes the "
                "scope wider than the user's preset alone would: name each of them in the stage summary",
                "Then say this second report in the stage summary, in classes and counts",
                "when `scope_check.index` is not `read`, that no structure index was read and which classes "
                "`without_index` names",
                "A summary holds %d characters" % run_dashboard.MAX_SUMMARY):
            self.assertIn(said, run)
        # The state root is on both plan calls (the two strings above), and the draft comes first.
        self.assertLess(run.index(draft), run.index(real))
        # Each written call is followed by the scope it plans: the one the review will open with. (Before: the
        # call of step 5 and the entry skill's draft call said "core preset by default" or nothing, so a host
        # that copied one for a run with scope=all planned and read the check of a selection nobody submits.)
        preset = "(the core preset by default, `scope_preset=\"all\"` where the user asked for everything)"
        self.assertIn(draft + ", with the scope the review will open with " + preset, run)
        self.assertIn(real[len("Then "):] + ", with the scope the review will open with, as for the draft of step 3 "
                      + preset + ", and `audit_check_scope(path, plan_path=<that file>)`", run)
        self.assertNotIn("(core preset by default)", run)
        self.assertEqual(inspect.signature(mcp_server.plan_capabilities).parameters["scope_preset"].default, None)
        self.assertEqual(inspect.signature(mcp_server.start_execution_review).parameters["scope_preset"].default, "core")
        # Every class the code has is named where the skill describes the check of the draft, by its name; and
        # so are the parts of an answer it tells the host to read.
        described = run[run.index("**Check the draft before you convert it.**"):run.index("4. **Give the author the graph")]
        for name in (*scope_check.CLASSES, "without_index", "missing", "reduced", "counts", "remedies", "left_out", "path"):
            self.assertIn("`" + name + "`", described, name)
        # No sentence of the skill sends a finding, or a reason's words, into the working root: `notes/` and
        # `issues.md` lie where a session of the job can read them, the state root does not.
        for gone in ("write the findings into `issues.md`", "with the findings, into `issues.md`"):
            self.assertNotIn(gone, " ".join(run.split()))
        # The place the skill names is the one the plan tool writes to, and the word it gives for no file is the answer's.
        self.assertNotIn("scope-check.json` (", described)
        self.assertNotIn("written beside the plan", described)
        self.assertEqual(scope_check.PLAN_REPORTS, "scope-checks")
        self.assertIn("`not_written`", described)
        self.assertEqual(scope_check.report_path("/state", {"operation": "capability_plan"}).parent, Path("/state/scope-checks"))
        self.assertEqual(scope_check.unavailable(ValueError("why"))["status"], "unavailable")
        self.assertIn("reason", scope_check.unavailable(ValueError("why")))
        # The entry skill says the same in short, among its defaults.
        for said in ("- Scope check: as soon as the first manifest is written (step 3 of stage 01), plan it once as a "
                     "draft, `plan_capabilities(path, manifest_path=<that manifest>, plan_output=\"<working root>/notes/"
                     "plan-draft.json\", state_root=<the state root>)`, with the scope the review will open with (the "
                     "core preset by default, `scope_preset=\"all\"` with `scope=all`), read `scope_check` in the answer "
                     "and correct the manifest before the conversion",
                     "the files of `unreachable_resources` that kept code or kept tests name or that have `kept_with` "
                     "(they go with capabilities kept whole as the original's, which nobody writes: beside their source or "
                     "under their paths), which go into "
                     "the manifest's `carry`",
                     "Then convert, bind and plan again, again with `state_root` and with that scope, and say the classes "
                     "and counts of that second report in the stage summary",
                     "When `scope_check.index` is not `read`, say which classes `without_index` names",
                     "with `index=off` the check is made all the same, from nanolize's import table alone: leave "
                     "`state_root` out of both plan calls then, so that no index is read and `bind_missing` cannot hold",
                     "Hints never decide anything",
                     "only the draft plan of the scope check comes before the conversion"):
            self.assertIn(said, entry)
        # The third skill and its reference page: the same order, in their own words.
        self.assertIn("plan it once as a draft with `state_root` and correct what the plan's `scope_check` names", simplify)
        self.assertLess(simplify.index("plan it once as a draft"), simplify.index("convert it, and then `bind_understanding`"))
        for said in ("## Check the scope before you convert",
                     "`plan_capabilities(path, manifest_path=..., plan_output=..., state_root=...)`",
                     "`nanolize plan PATH --capabilities FILE --output FILE --state-root DIR`",
                     "they never decide anything",
                     "Plan again, again with `state_root`, after the bind"):
            self.assertIn(said, reference)
        self.assertLess(reference.index("## Check the scope before you convert"), reference.index("## Bind the manifest"))

    def test_a_review_names_the_mode_of_the_scope_check_and_a_refused_submit_needs_the_owners_word(self):
        import inspect
        from nanolize import execution, mcp_server, scope_check
        from nanolize.job_tools import deliver
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        entry = " ".join((ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split())
        unattended = run[run.index("## When the run is unattended"):run.index("## Finish")]
        scope = run[run.index("## Stage 02"):run.index("## Stages 03")]
        observe = run[run.index("## Stages 03"):run.index("## When the run is unattended")]
        # Stage 02: the receipt's check, its mode and the two audits.
        self.assertEqual((scope_check.REPORT, scope_check.BLOCK), ("report", "block"))
        self.assertIn(scope_check.ENFORCEMENT, (scope_check.REPORT, scope_check.BLOCK))
        self.assertEqual(set(scope_check.BLOCKING), {"kept_uses_removed", "bind_missing"})
        for said in ("**Read `scope_check` in the receipt before anybody submits.**",
                     "- `mode` is the switch of the nanolize that serves this review. `report`: nothing is refused for "
                     "the check",
                     "`block`: a Submit is refused while a kept file uses a file of a removed capability "
                     "(`kept_uses_removed`) or while the manifest could be bound to the index and is not (`bind_missing`), "
                     "unless the submission carries a written reason",
                     "- `readiness` is the job readiness audit as a submission will make it, for the main job (`main`) "
                     'and, in a review that makes two jobs (`pair="on"`), for the draft job (`draft`; a review that is one '
                     "job has `main` alone)",
                     "and `refuses_submission`",
                     "`scope-check.json` in its directory of the state root",
                     "because a correction ends a review",
                     "the page shows a refusal in classes and counts only, with a field for the reason and the button "
                     "**Submit with this reason**. That reason is theirs to write, never yours"):
            self.assertIn(said, scope)
        # No sentence of the skill says which of the two modes this version has: the receipt does.
        self.assertNotRegex(run, MODE_OF_THIS_VERSION)
        audits = scope_check.audited({"status": "ready", "issues": []},
                                     {"status": "blocked", "issues": [{"code": "check_freezes_production_source"}]})
        self.assertEqual(set(audits), {"status", "main", "draft"})
        self.assertEqual((audits["main"]["refuses_submission"], audits["draft"]["refuses_submission"]), (False, True))
        self.assertEqual(scope_check.JOB_RECORD, "scope-check.json")
        self.assertIn("Submit with this reason", (ROOT / "src" / "nanolize" / "assets" / "execution.js").read_text())
        for said in ("A finding you can still correct is corrected now, in the manifest of step 4 of stage 01 and never "
                     "in the bound one",
                     "They can also keep the capability a finding names and submit again: a Submit is checked for the "
                     "selection it sends",
                     "keeps it in the directory of the job it starts (the main job's, where the run is two jobs)"):
            self.assertIn(said, scope)
        # What a job says when it started all the same (the event's code is made of the decision), and what a
        # delivery says of files that came back.
        self.assertRegex(Path(execution.__file__).read_text(), r'"scope_check_"\s*\+')
        for said in ("code `scope_check_reported` (the switch only reports) or `scope_check_waived` (the submission "
                     "carried a written reason)",
                     "When `result.scope_drift` is there, say that too",
                     "(`files`: how many; `capabilities`: how many of each removed capability)",
                     "The paths are in the job's private `scope-drift.json`",
                     "The report site says it in one line above its graph, in two counts (how many files, of how many "
                     "removed capabilities) and without a path.",
                     "Read it from `result.structure_index`"):
            self.assertIn(said, observe)
        self.assertEqual(deliver.SCOPE_DRIFT, "scope-drift.json")
        self.assertRegex(Path(deliver.__file__).read_text(), r'result\["scope_drift"\]\s*=')
        # The report site's line: two counts that the delivery puts beside the verification it hands the report.
        from nanolize import report_site
        told = deliver.reported_verification({}, {"scope_drift": {"files": 2, "capabilities": {"extra": 2}}})
        self.assertEqual(report_site._scope_drift(told["scope_drift"]), {"files": 2, "capabilities": 1})
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8").split())
        self.assertIn("The report site of such a delivery says it too, in one line above its graph: how many files of how "
                      "many removed capabilities the delivered code holds again (`summary.scope_drift` of `data.json`: the "
                      "record is two counts and names no path and no capability).", guide)
        self.assertIn("scopeDriftText", (ROOT / "src" / "nanolize" / "assets" / "report.js").read_text(encoding="utf-8"))
        # What the check cannot say is said where the pages show it: one line each, held to the pages' scripts.
        assets = ROOT / "src" / "nanolize" / "assets"
        limit = ("The check reads imports and references only, so passing it is necessary and not sufficient: a selection "
                 "that passes can still fail when its job freezes the contract.")
        self.assertIn('the selection page at the end of its section on the check ("' + limit + '"), and the run page in '
                      "the rule of its stage-02 item **Scope check**, in the page's language.", guide)
        self.assertIn('"' + limit + '"', (assets / "understanding-graph.js").read_text(encoding="utf-8"))
        page = (assets / "run-dashboard.js").read_text(encoding="utf-8")
        for said in ("; the check reads imports and references only, so a selection that passes it can still fail when the job "
                     "freezes its contract", "；核对只读导入和引用，所以通过核对的选择在作业冻结契约时仍可能失败"):
            self.assertIn(said, page)
        # An unattended run: a refusal is lifted by a selection that keeps the capability, or corrected in the
        # manifest; a reason is the owner's word, passed on.
        # (ScopeCheckTextTests reads the refusal's words from a real refusal.)
        self.assertIn("scope_reason", inspect.signature(mcp_server.submit_execution_review).parameters)
        for said in ("**A Submit the scope check refuses is lifted by the selection or corrected in the manifest.**",
                     "the tool's error says `The scope check refuses this selection`",
                     "Correct the manifest of step 4 of stage 01, never the bound one",
                     "then stop the review, bind and plan again, start a new review and submit it",
                     # The one reason the options themselves cover: a manifest this run leaves unbound on purpose.
                     "One case is covered by the options themselves: `bind_missing` for a manifest that this run leaves "
                     "unbound on purpose, because the user turned the index off and the review read an earlier run's "
                     "index in its state root, or because the bind answered `unbound` for a reason that only a bind finds",
                     # A supplied manifest gets no reason of the host's either: the pin and the bind change no manifest.
                     "A manifest the user supplied (step 3 of stage 01) is not corrected here either: of the ways above, "
                     "the pin with `locked` and the bind are open to you, since neither changes the supplied manifest, "
                     "and a reason only on the user's own instructions, as for any manifest",
                     "Submit the same selection again with `scope_reason` only where the user's own instructions for "
                     "this run let the job start as selected",
                     "`unattended=on` alone is no such instruction",
                     # `issues.md` lies where a session of the job can read it: no reason's words and no finding there.
                     "Put into `issues.md` that you gave one and for which classes, with their counts; the reason's "
                     "words and the findings go into your final summary and stay with the job (`issues.md` lies where a "
                     "session of the job can read it)",
                     "Never give a reason for a finding you have not read",
                     "end the run there with the refusal as the reason",
                     "Under `mode` `report` nothing is refused"):
            self.assertIn(said, unattended)
        # The call an unattended run submits with carries no reason, and the argument is named only in the
        # point that says when one may be given.
        # The Submit names the pins the review was started with beside the preset: a preset alone is the preset's
        # selection, and a job of it would lack what the scope check and the trial made the host keep.
        self.assertIn("`submit_execution_review(state_root, review_id, scope_preset=<the preset the user named>, "
                      "locked=<the list the review was started with>, allow_execution=True, "
                      "submit_code=<the receipt's submit_code>)`", unattended)
        point = unattended[unattended.index("**A Submit the scope check refuses is lifted by the selection or corrected in the manifest.**"):
                           unattended.index("**A cluster setting you could not settle is left out**")]
        self.assertGreaterEqual(point.count("`scope_reason`"), 1)
        self.assertEqual(run.count("`scope_reason`"), point.count("`scope_reason`"))
        # That refusal is no error to work around, and the skill says so where it names the other two.
        self.assertIn("A Submit that the scope check refuses is no error to work around either", unattended)
        # Nor is its text an entry of `issues.md` as every other error's is: on the owner's channel the refusal
        # ends with its findings, which name files of the original. (Before: "Each time, add an entry ... the
        # error's text", directly after the sentence that names this refusal.)
        self.assertIn("Each time, add an entry to `<working root>/issues.md`: the step, the job id, the error's text, "
                      "what you judge the cause to be, what you changed (which file, which parameter) and what happened "
                      "then. One error's text is not written there whole. For a Submit that the scope check refuses, the "
                      "entry holds the classes that refuse it with their counts and where the review's report lies "
                      "(`scope_check.path` in its receipt, stage 02), never the refusal's own list of files, which "
                      "follows `The findings:` in the error: `issues.md` lies where a session of the job can read it.",
                      unattended)
        from nanolize import execution_server
        self.assertIn('". The findings: "', Path(execution_server.__file__).read_text())
        self.assertIn("Nor does it authorize a written reason for a Submit that the scope check refuses (`scope_reason` "
                      "of `submit_execution_review`)", entry)
        # The entry skill has the run skill's one case that the options themselves cover. (Before: "a reason is
        # passed only where the user's own instructions ... let the job start as selected", without it.)
        self.assertIn("a reason is passed only where the user's own instructions for this run let the job start as "
                      "selected. One case is covered by the options themselves: `bind_missing` for a manifest that this "
                      "run leaves unbound on purpose, where the reason says that the manifest runs unbound (**When the "
                      "run is unattended** in nanolize-run).", entry)
        self.assertIn("so there the reason is that the manifest runs unbound, with the user's option or the bind's "
                      "`reason`", unattended)

    def test_the_guide_and_the_readmes_state_the_scope_check_and_the_bind_as_the_code_has_them(self):
        from nanolize import cli, scope_check, understanding
        from nanolize.job_tools import deliver
        guide = (ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8")
        section = guide[guide.index("## The scope check"):guide.index("## What the pages show")]
        flat = " ".join(section.split())

        def rows(text):
            """The rows of the tables of ``text`` whose first cell is one name: {name: its other cells}."""
            found = {}
            for line in text.splitlines():
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                name = re.fullmatch(r"`([a-z_]+)`", cells[0]) if line.startswith("| `") else None
                if name:
                    self.assertNotIn(name.group(1), found, name.group(1))
                    found[name.group(1)] = cells[1:]
            return found

        # One row for each class the check has, no other, and "yes" in the last cell of exactly the classes a
        # Submit is refused for.
        classes = rows(section)
        self.assertEqual(sorted(classes), sorted(scope_check.CLASSES))
        self.assertEqual({name for name, cells in classes.items() if cells[-1] == "yes"}, set(scope_check.BLOCKING))
        self.assertEqual({name for name, cells in classes.items() if cells[-1].startswith("no")},
                         set(scope_check.CLASSES) - set(scope_check.BLOCKING))
        # The classes that need the index name it as their only source.
        self.assertEqual({name for name, cells in classes.items() if cells[1] == "index"}, set(scope_check.INDEX_ONLY))
        for said in ("whether the import table, the index or both have it (`evidence`)",
                     "Each Submit is checked for the selection it sends, so a selection that keeps the capability a "
                     "finding names is not refused for that finding",
                     "`bind_missing` asks the bind's own rule (`nanolize.understanding.bindable`), so it does not hold "
                     "where a bind answers `unbound`",
                     "(of two jobs, the main job keeps it)",
                     "`" + "`, `".join(scope_check.INDEX_ONLY[:-1]) + "` and `" + scope_check.INDEX_ONLY[-1] + "` are `missing`",
                     "`" + "`, `".join(scope_check.INDEX_REDUCED[:-1]) + "` and `" + scope_check.INDEX_REDUCED[-1]
                     + "` are `reduced`",
                     # The two times a run reads it, and who makes it besides.
                     "A run reads it twice in stage 01",
                     "right after the host agent wrote its first manifest, on a plan of that draft, before the contract "
                     "conversion",
                     "after the conversion and the bind, on the plan that will be reviewed",
                     "A review started with `nanolize review` on the command line asks for no check",
                     # What can refuse, and that the mode is the code's and named by the receipt, not by this page.
                     "Two classes, `kept_uses_removed` and `bind_missing`, and only under the switch `block`",
                     "(`nanolize.scope_check.ENFORCEMENT`, `report` or `block`)",
                     "the receipt of a review names it as `mode`",
                     "`nanolize review-submit --scope-reason TEXT`",
                     "The reason is at most %s characters" % format(scope_check.MAX_REASON, ","),
                     "the first twelve findings of each class that holds something",
                     "Hints never refuse anything",
                     # The files.
                     "| `<state_root>/scope-checks/<the first 16 hex digits of the plan's digest>.json` |",
                     "A plan that is made without a state directory gets the same receipt with `not_written` in the "
                     "place of `path`, and the whole report is kept nowhere: it is never written beside the plan file",
                     "All four lie in the run's state directory",
                     "| `%s` in the review's directory (`<state_root>/reviews/<review id>/`) |" % scope_check.JOB_RECORD,
                     "| `%s` in the job's directory |" % scope_check.JOB_RECORD,
                     "| `%s` in the job's directory |" % deliver.SCOPE_DRIFT,
                     "`scope_check_reported`", "`scope_check_waived`", "`scope_drift`"):
            self.assertIn(said, flat)
        self.assertEqual(scope_check.RECEIPT_ENTRIES, 12)
        self.assertEqual(scope_check.decide({"operation": "other"}, scope_check.BLOCK)["decision"], "unavailable")
        for decision in ("clear", "reported", "waived", "unavailable"):
            self.assertIn("`" + decision + "`", flat)
        self.assertNotRegex(flat, MODE_OF_THIS_VERSION)
        for name in ("docs/manual.md", "skills/nanolize/SKILL.md", "skills/simplify-code/references/structure-index.md"):
            self.assertNotRegex(" ".join((ROOT / name).read_text(encoding="utf-8").split()), MODE_OF_THIS_VERSION, name)
        # The bind: every reason of an unbound answer has its row, and no row names another.
        bind = guide[guide.index("## Bind a manifest"):guide.index("## The scope check")]
        reasons = rows(bind[bind.index("The reasons of an unbound answer"):])
        self.assertEqual(sorted(reasons), sorted(understanding.NEXT_STEPS))
        self.assertIn("(`nanolize.understanding.NEXT_STEPS` holds each with its next step, which the answer repeats)",
                      " ".join(bind.split()))
        # The commands the documents show are commands the parser takes.
        parser = cli._parser()
        planned = parser.parse_args(["plan", "/repo", "--capabilities", "m.json", "--state-root", "/state",
                                     "--output", "plan-draft.json", "--json"])
        self.assertEqual((planned.state_root, planned.output), ("/state", "plan-draft.json"))
        submitted = parser.parse_args(["review-submit", "REVIEW_ID", "--state-root", "/state", "--submit-code", "CODE",
                                       "--scope-reason", "TEXT", "--allow-execution"])
        self.assertEqual(submitted.scope_reason, "TEXT")
        bound = parser.parse_args(["bind-understanding", "/repo", "--manifest", "m.json", "--output", "b.json",
                                   "--state-root", "/state", "--json"])
        self.assertEqual((bound.manifest, bound.output, bound.state_root), ("m.json", "b.json", "/state"))
        self.assertIn("nanolize bind-understanding /path/to/original \\\n  --manifest /path/to/run/graph-capabilities.json "
                      "\\\n  --output /path/to/run/bound-capabilities.json \\\n  --state-root /path/to/private-state --json",
                      bind)
        # Both manuals: the draft plan with the state root, the reason of a refused submission, the report files.
        for name, said in (("docs/manual.md", ("Before the manifest is converted, plan it once as a draft",
                                               "Under the mode `report` nothing is refused.",
                                               "A review started with `nanolize review` on the command line asks for no scope "
                                               "check")),
                           ("docs/manual.zh-CN.md", ("转换清单之前，先用这份草稿规划一次", "`mode` 是 `report` 时不拒绝任何提交。",
                                                     "命令行上用 `nanolize review` 启动的审阅不做范围核对"))):
            text = (ROOT / name).read_text(encoding="utf-8")
            for wanted in (*said,
                           "nanolize plan \"$TARGET_REPO\" --capabilities /path/to/run/capabilities.json \\\n"
                           "  --state-root /path/to/private-state --output /path/to/run/plan-draft.json --json",
                           "nanolize plan \"$TARGET_REPO\" --capabilities /path/to/run/bound-capabilities.json \\\n"
                           "  --state-root /path/to/private-state \\\n",
                           "`nanolize review-submit REVIEW_ID --state-root DIR --submit-code CODE --scope-reason TEXT "
                           "--allow-execution`",
                           "`scope-checks/`", "`not_written`", "`%s`" % scope_check.JOB_RECORD,
                           "`%s`" % deliver.SCOPE_DRIFT, "`scope_drift`", "`bind_missing`", "`without_index`",
                           "](structure-index.md#the-scope-check)"):
                self.assertIn(wanted, text, name)
            for name_ in ("kept_uses_removed", "init_imports_removed_module", "runs_at_import", "undeclared_dependencies",
                          "unreachable_resources"):
                self.assertIn("`" + name_ + "`", text, name)
        self.assertIn("the-scope-check", anchors(guide))

    def test_the_guide_says_what_a_selection_breaks_and_what_only_the_owners_page_shows(self):
        # The list of what a selection breaks is on every page with a block; the places of the references, the
        # hint pairs and the unindexed files are answered by the review service to its own page alone.
        from nanolize import execution_server
        assets = ROOT / "src" / "nanolize" / "assets"
        guide = (ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8")
        pages = " ".join(guide[guide.index("## What the pages show"):guide.index("## Privacy of the store")].split())
        viewer = (assets / "viewer.js").read_text(encoding="utf-8")
        for heading in ("Kept code references what this selection leaves out", "HINTS · INFERRED, MAY BE WRONG"):
            self.assertIn(heading, viewer)
            self.assertIn('"' + heading + '"', pages)
        self.assertEqual(execution_server.STRUCTURE_ROUTE, "/api/structure")
        self.assertIn("(`%s`: a request that came directly over loopback, with the cookie the page was given)"
                      % execution_server.STRUCTURE_ROUTE, pages)
        # The public gateway forwards the routes it names, and this is none of them.
        self.assertNotIn(execution_server.STRUCTURE_ROUTE,
                         (ROOT / "src" / "nanolize" / "public_review.py").read_text(encoding="utf-8"))
        # A report page has neither the list nor the planning notes.
        hidden = re.search(r"\.report-page #scope-references\b[^{}]*\{([^}]*)\}", (assets / "report.css").read_text(encoding="utf-8"))
        self.assertIsNotNone(hidden)
        self.assertRegex(hidden.group(1), r"display:\s*none")
        for said in ("so a shared page has it too (a report page, whose scope is frozen, has not), and nothing is selected "
                     "by it",
                     "It is the page's own reading of the block and not [the scope check](#the-scope-check)",
                     "Where those references are is shown only by a review that is opened on its owner's machine, "
                     "directly or inside the run page",
                     "so a public link, a public preview and a report page show none of it",
                     "and for the owner, on the review's own page (below)"):
            self.assertIn(said, pages)
        self.assertIn("and to the review service, which shows the page on its owner's machine the places of the binding "
                      "report and nothing else of the store", " ".join(guide.split()))

    def test_no_document_names_the_tool_or_the_route_that_were_replaced(self):
        # The option, the tools, the commands and the route of the earlier versions are gone from every
        # document; only the guide's section on earlier versions and the name of an old output directory
        # that stays skipped speak of them.
        guide = (ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8")
        earlier = guide[guide.index("## Records and installations of earlier versions"):guide.index("## How the pin is moved")]
        for said in ("`graphify=on|off` no longer exists", "`prepare_graphify` and `import_understanding`",
                     "with a message that says the record was written by an earlier version",
                     "`rm -rf ~/.cache/nanolize/tools/graphify-*`", "A `graphify-out/` directory"):
            self.assertIn(said, " ".join(earlier.split()))
        texts = {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in DOCUMENTS
                 if path.name not in {"prompts.md"}}  # generated from the catalog and the code: its own test holds it
        texts["docs/structure-index.md"] = guide.replace(earlier, "")
        from nanolize import prompts
        texts["the prompt catalog"] = "\n".join("\n".join(entry["text"]) for entry in prompts.catalog()["prompts"].values())
        # What a reader could still try to use: the option, the two tools and their commands, the files and
        # fields of the route through a draft and a reviewed mapping.
        gone = ("graphify=", "prepare_graphify", "graphify-prepare", "graphify extract", "import_understanding",
                "import-understanding", "understanding_graphs", "community draft", "reviewed mapping", "reviewed-mapping",
                "built_at_commit")
        found = [(name, word) for name, text in texts.items() for word in gone if word in text.lower()]
        self.assertEqual(found, [])
        # Beyond the guide, which also says what became of the old installations, the tool's name is left
        # in one place: the directory name that every list of skipped directories keeps.
        texts["docs/task-effort.md"] = texts["docs/task-effort.md"].replace("`graphify-out`", "")
        named = [name for name, text in texts.items() if "graphify" in text.lower() and name != "docs/structure-index.md"]
        self.assertEqual(named, [])
        # The files that were renamed or removed, and every link that named them.
        for name in ("docs/graphify.md", "skills/simplify-code/references/graphify.md", "examples/understanding_graphs"):
            self.assertFalse((ROOT / name).exists(), name)
        # Every link to a section of the guide or of the skill's reference page, from another document or
        # from the page itself, leads to a section that page has.
        pages = {(ROOT / "docs" / "structure-index.md").resolve(), (ROOT / "skills" / "simplify-code" / "references"
                                                                   / "structure-index.md").resolve()}
        for path in DOCUMENTS:
            for target, anchor in re.findall(r"\]\(([^)#\s]*)#([^)\s]+)\)", path.read_text(encoding="utf-8")):
                if "://" in target:
                    continue
                page = (path.parent / target).resolve() if target else path.resolve()
                if page in pages:
                    self.assertIn(anchor, anchors(page.read_text(encoding="utf-8")), str(path.relative_to(ROOT)))
        self.assertIn("#prepare-the-pinned-tool", guide)  # a link of the guide to a section the tool's package writes
        self.assertIn("structure-index.md#combine-planning-with-behavior-and-installation-gates",
                      (ROOT / "docs" / "reliable-workflows.md").read_text())

    def test_no_document_shows_a_command_of_the_indexing_tool(self):
        # nanolize runs the pinned tool itself, with a fixed environment. A command line in a document is one
        # that somebody runs without it: with telemetry on, on the checkout itself, or the tool's own
        # installer, which edits agents' configuration. So no page shows one, in code or in a sentence.
        for shown in ("`codegraph init --local-only /tmp/copy`", "run `<bundle>/bin/codegraph status --json`",
                      "```bash\ncodegraph index .\n```", "```\n$ codegraph index .\n```", "then run codegraph install once",
                      "npx @colbymchenry/codegraph", "npm install -g @colbymchenry/codegraph",
                      "`<codegraph> init --local-only <copy>`", "`\"/opt/bundle/bin/codegraph\" init`",
                      "`node /opt/bundle/lib/codegraph.js init`", "then run codegraph status --json there",
                      "run `<bundle>/bin/codegraph\nstatus --json` on the copy"):
            self.assertTrue(shown_commands(shown), shown)
        for named in ("`nanolize codegraph-prepare --allow-execution --json`", "a `codegraph` of your own is never used",
                      "`provider: \"codegraph\"`", "`\"provider\": \"codegraph\", \"tool\": {}`", "kept in `codegraph.db`",
                      "a `.codegraph/` directory",
                      "```bash\nnanolize code-index /path --state-root /state --allow-execution\n```",
                      "No codegraph command is ever run by the caller.", "its installer (the `install` subcommand)",
                      "fetched from the npm registry, the package @colbymchenry/codegraph-linux-x64",
                      "No `npm install` runs for codegraph.", "the codegraph index is one file, and its status is recorded",
                      # A span that ends on one line and another that begins on it are two spans.
                      "call `build_code_index(path,\nstate_root)`: it gets the pinned codegraph into its own `~/.cache`",
                      # What an agent reads is printed in a block of text, which is no block of commands.
                      "````text\nnanolize gets the pinned codegraph into its own tools directory\n```\nstill text\n````"):
            self.assertEqual(shown_commands(named), [], named)
        for path in DOCUMENTS:
            self.assertEqual(shown_commands(path.read_text(encoding="utf-8")), [], str(path.relative_to(ROOT)))
        # What the host agent reads beside the documents: the server's instructions and every tool's description.
        from nanolize import prompts
        from nanolize.mcp_server import server
        self.assertEqual(shown_commands("\n".join(prompts.catalog()["prompts"]["host.mcp_instructions"]["text"]),
                                        markdown=False), [])
        for tool in server._tool_manager.list_tools():
            self.assertEqual(shown_commands(tool.description or "", markdown=False), [], tool.name)
        # The pages do speak of the index: the guard above is not passed by silence.
        for name in ("skills/nanolize-run/SKILL.md", "skills/nanolize/SKILL.md", "skills/simplify-code/SKILL.md",
                     "skills/simplify-code/references/structure-index.md", "docs/manual.md", "docs/manual.zh-CN.md",
                     "docs/structure-index.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("build_code_index", text, name)
            self.assertIn("bind_understanding", text, name)
            if name != "skills/simplify-code/SKILL.md":  # which speaks of "the pinned tool" and leaves its name to its reference page
                self.assertIn("codegraph", text, name)

    def test_the_readmes_and_the_guide_state_the_structure_index_as_the_code_has_it(self):
        from nanolize import codegraph_tool
        for name, said in (("docs/manual.md", "the pinned codegraph (`%s`;" % codegraph_tool.VERSION),
                           ("docs/manual.zh-CN.md", "固定版本的 codegraph（`%s`）" % codegraph_tool.VERSION)):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn(said, text, name)
            # The two commands and the bind, and beside the tool's name the pinned version alone.
            for command in ("nanolize codegraph-prepare --allow-execution --json",
                            "nanolize code-index /path/to/repo --state-root /path/to/private-state --allow-execution --json",
                            "nanolize bind-understanding \"$TARGET_REPO\""):
                self.assertIn(command, text, name)
            self.assertEqual(set(re.findall(r"codegraph[ （(]+`(\d+\.\d+\.\d+)`", text)), {codegraph_tool.VERSION}, name)
            self.assertIn("`index=require`", text, name)
        # The option in both lists of options of each manual.
        for name, lists in (("docs/manual.md", ("`scope=all`, `index=off`, `carry=auto`, `untested=keep` or `--cn`",
                                                "`scope=all`, `index=off`, `carry=auto`, `untested=keep`, `--cn`)")),
                            ("docs/manual.zh-CN.md", ("`scope=all`、`index=off`、`carry=auto`、`untested=keep`，或加 `--cn`",
                                                      "`scope=all`、`index=off`、`carry=auto`、`untested=keep`、`--cn`）"))):
            for said in lists:
                self.assertIn(said, (ROOT / name).read_text(encoding="utf-8"), name)
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8").split())
        for heading in ("## What the index is, and what it is not", "## Fact edges and hint edges", "## Bind a manifest",
                        "## What the pages show", "## Privacy of the store", "## Records and installations of earlier versions",
                        "## How the pin is moved"):
            self.assertIn(heading, guide)
        for said in ("`index=on|off|require` (default `on`)",
                     "| `import`, `file-path` | **fact** |",
                     "Only fact edges enter a manifest, can hold back a submission, or count as a sign of a dependency",
                     "`bind_understanding(path, manifest_path, output_path, state_root)`",
                     "`<state_root>/code-index/<tree id>/binding-<digest>.json`",
                     "The answer is `status: unbound` with a `reason` and a `next_step`, never an error",
                     "constants of `src/nanolize/codegraph_tool.py` (`VERSION`, `EXTRACTION_VERSION`, `PACKAGES`)"):
            self.assertIn(said, guide)
        for constant in ("VERSION", "EXTRACTION_VERSION", "PACKAGES"):
            self.assertTrue(hasattr(codegraph_tool, constant), constant)

    def test_an_unattended_run_waits_for_the_queue_before_it_moves_a_jobs_checks_here(self):
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        unattended = run[run.index("## When the run is unattended"):run.index("## Finish")]
        for said in ("A job that paused because its compute node cannot be used waits for the queue.",
                     "`waits_for` `check_executor_unavailable`",
                     "Do not move its checks to this machine at once: resume it as it is (`resume_execution_job`",
                     "Only when it has paused for that reason three times in a row, resume it with "
                     "`checks_local=True` and record that in `issues.md`"):
            self.assertIn(said, unattended)
        # The move is named once, and only after the waiting: no other sentence of the skill sends checks here.
        self.assertEqual(run.count("checks_local"), 1)
        self.assertLess(unattended.index("waits for the queue"), unattended.index("checks_local"))
        # A job in its freeze does not always pause for its node: under the default executor it moves by itself, and
        # the host does nothing. (Before: "a job cannot pause" there, beside the paragraph on the pause for its scope
        # baseline, and although the main job of a pair waits for its node in its freeze too.)
        self.assertIn("Before its contract is sealed a job does not always pause for its node (for its scope baseline "
                      "it can: below). With the default executor it then takes this machine by itself, captures its "
                      "baseline again here and says so in an event (code `checks_moved_here`): nothing is yours to do",
                      unattended)
        self.assertNotIn("a job cannot pause", run)
        # The same of the owner: a job nobody attends does not pause for an answer, and it pauses all the same.
        # The sentence names the pauses that have a rule below, and does not say that these are all there are
        # (execution.WAITS has more). (Before: "does not pause for its owner either, except for its scope
        # baseline", although two more pauses of the record wait for an owner whoever attends the job.)
        self.assertIn("The job itself does not pause for its owner's answer either: nobody attends a job unless "
                      "`controller_policy` says `owner_attends: true`, so what its controller asks its owner goes on "
                      "record and the job goes on. It can still pause, attended or not, and a paused job waits for a "
                      "resume. Five of its pauses have a rule below: for its compute node, for checks that cannot be "
                      "executed where they run, for a stop that its controller's agent left unanswered, for its "
                      "scope baseline, and for the end of its run time.", unattended)
        # The fifth: a job out of run time. Before, the section had no rule for it, and four of four unattended
        # hosts that read such a pause added two hours to the job's time by a number of their own.
        self.assertIn("**A job that paused at the end of its run time stays paused.** The pause is the one stages "
                      "03–06 describe (`waits_for` `budget_exhausted`, or `token_budget_exhausted`). Do not resume "
                      "it, as it is or by either of its ways on: the run time a job has bounds what the run may "
                      "spend, so how much to add to it (`extra_seconds`, `extra_tokens`) is no number of yours to "
                      "choose, and the job paused instead of delivering a candidate that still fails checks so that "
                      "its owner decides that (`deliver=True`). Do not cancel it either. Record the pause in "
                      "`issues.md`, leave the job paused, and end the run with that as its result", unattended)
        # A pair's draft job can pause so as well; as with the two pauses beside it, the run then goes on with the
        # main job. Before, the rule ended the run for either job.
        self.assertIn("Where the job that paused so is the draft job of a pair, record it, leave it paused, and do not "
                      "end the run: the main job finds it stopped at its import and writes the first implementation "
                      "itself (stages 03–06).", unattended)
        self.assertNotIn("except for its scope baseline", run)
        self.assertLess(unattended.index("does not pause for its owner's answer either"),
                        unattended.index("A job that paused for its scope baseline stays paused."))
        self.assertLess(unattended.index("does not always pause for its node"),
                        unattended.index("A job that paused for its scope baseline stays paused."))
        from nanolize import execution
        self.assertIn('event_codes=["checks_moved_here"]', Path(execution.__file__).read_text())
        from nanolize.execution import WAITS
        self.assertIn("check_executor_unavailable", WAITS)

    def test_a_job_paused_for_its_scope_baseline_is_the_users_to_resume_and_an_unattended_run_leaves_it_paused(self):
        # Before: the pause was described only under "When the run is unattended", which told the host to resume the
        # job every time. The owner's decision is that such a job stops and pays no more authors, so the resume only
        # delayed the job; and an attended host had no text for what the job waits for.
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        observe = run[run.index("## Stages 03–06 — observe"):run.index("## When the run is unattended")]
        unattended = run[run.index("## When the run is unattended"):run.index("## Finish")]
        # Every run: what the pause is, where the record is, and the two ways on, which are the user's to choose.
        for said in ("A job can pause in its freeze for its scope baseline, attended or not.",
                     "`waits_for` `scope_failures`", "More than five new ones in one run and the job pauses before it calls "
                     "an author", "Five or fewer such checks in one run and the job goes on by itself",
                     "A check that fails there twice and passes on the unchanged original",
                     "(`<state_root>/jobs/jobs/<job id>/scope-baseline.json`)",
                     "under `checks`, for each check, `attributed` and `missing`",
                     "Tell the user what it found and the two ways on, and take neither without their word: resume the "
                     "job as it is (`resume_execution_job` with `allow_execution=True`), or cancel it "
                     "(`cancel_execution_job`), correct the selection or the manifest of step 4 of stage 01",
                     "the delivery carries it as a gap, never as a passed check",
                     "(`not_criteria.by_reason.fails_in_scope_baseline` in its result, by alias)",
                     "the main job's record then says so in an event (code `draft_paused`)"):
            self.assertIn(said, observe)
        # An unattended run adds one thing: its host does not resume, and ends its run with the pause as the result.
        for said in ("A job that paused for its scope baseline stays paused.",
                     "Do not resume it and do not cancel it. Record the pause in `issues.md`, leave the job paused, and "
                     "end the run with that as its result",
                     "and the two ways on: resume the job as it is (the delivery then carries as gaps of the scope the "
                     "checks a candidate fails only as the scope baseline shows them failing, and the others stay their "
                     "authors'; where its tree attributes no check, all of them do), or cancel it, correct the selection "
                     "or the manifest and submit again.",
                     "A job that found five or fewer goes on by itself and needs nothing."):
            self.assertIn(said, unattended)
        for gone in ("is resumed as it is", "then resume the job as it is", "resume all the same",
                     "Resume it by that id in the same way"):
            self.assertNotIn(gone, run)
        # It is not the one pause in which a job nobody attends waits for its owner: the record knows two more.
        self.assertNotIn("This is the one pause", run)
        from nanolize import execution, repair_policy, scope_baseline
        for waits in ("scope_failures", "checks_unrunnable", "controller_unavailable"):
            self.assertIn(waits, execution.WAITS)
            self.assertIn("`waits_for` `" + waits + "`", unattended)
        # The two others have one point, before the scope baseline's: what each waits for and what a host does.
        point = unattended[unattended.index("**A job whose checks cannot be executed here, or whose controller's agent "
                                            "left a stop unanswered, pauses too, whoever attends it.**"):
                           unattended.index("- **A job that paused for its scope baseline stays paused.**")]
        for said in (
                # Checks that declare GPUs where none can be used: never excluded by a host; resumed as it is, since
                # a compute node may be back; and then the run ends with the job paused.
                "as its freeze started, before it created or observed anything, the job found checks that declare "
                "GPUs where none can be used: its installation checks and preparation recipes, which always run on "
                "this machine, or, where the job's own checks run on this machine too, every check that declares them.",
                "Do not resume it with `exclude_unrunnable=True`: the job would then run without those checks for "
                "good, which is turning checks off and its owner's decision (the main job of a pair refuses it).",
                "Nor is it the last resort that the point on turning a check off allows: the job has done nothing yet "
                "but try its runners, so a run that ends here loses nothing.",
                "A resume as it is (`resume_execution_job` with `allow_execution=True`) calls no model and looks again "
                "where the checks can run: a compute node that could not be used may be back, and where nothing "
                "changed the job pauses again at once.",
                "So resume it as it is, a few minutes apart as for the node pause above, and when it has paused for "
                "that reason three times in a row, record the pause in `issues.md`, leave the job paused and end the "
                "run with that as its result.",
                "the two ways on: resume the job with `exclude_unrunnable=True` (none of them runs then: behavior "
                "checks are no criteria, which leaves the original's baseline unverified, a gap; the owner's delivery "
                "and installation checks are not run, a gap; preparation recipes are left out), or run it where a GPU "
                "can be used.",
                # A stop the controller's agent did not choose at: the message says which of two cases, and a host
                # resumes three times where an agent is asked again, once where only the step is taken again.
                "the job reached a stop that would end it for good (its original baseline is no usable oracle, or a "
                "comparison saw frozen inputs change) and that its controller's agent may override, and the agent did "
                "not choose.",
                "What the job has made is kept, and a resume decides nothing that is its owner's. The pause's message "
                "says which of two cases it is.",
                "`The controller's agent did not answer at a stop it may override`: the agent gave no usable answer or "
                "was asked no more in that launch, and a resume asks it again. Resume the job as it is; when it pauses "
                "for the same reason again, wait a few minutes and resume it again; when it has paused for it three "
                "times in a row, record that in `issues.md`, leave the job paused and end the run with that as its "
                "result.",
                "`The job stopped before its first comparison`: no round is held there, nor in a draft job, so no "
                "agent is asked, and a resumed job takes the step again (in its freeze it captures its baseline once "
                "more), which gets it further only where the cause has gone. Resume it once; when it pauses so again, "
                "record it, leave the job paused and end the run in the same way.",
                "In both cases the pause's own message goes into your final summary.",
                # The jobs of a pair: a paused main job does not hold its draft job, and a paused draft job is left.
                "Where the job you leave paused is the main job of a pair, its draft job is not held by that pause "
                "and writes on: say so in the summary, with its id (`pair.partner_job_id`).",
                "Where the job that pauses with `controller_unavailable` is the draft job of a pair, do not resume it "
                "and do not end the run: the main job finds it stopped at its import and writes the first "
                "implementation itself (stages 03–06)."):
            self.assertIn(said, point)
        self.assertLess(unattended.index("waits for the queue"), unattended.index("`waits_for` `checks_unrunnable`"))
        # What the point says of the two pauses is what the code has. The resume's parameter and who refuses it;
        # which kinds of checks always run on this machine; the words a pause's message begins with in each case.
        import inspect
        from types import SimpleNamespace
        from nanolize import check_executor, mcp_server
        from nanolize.strategies import advice, controller
        self.assertIs(inspect.signature(mcp_server.resume_execution_job).parameters["exclude_unrunnable"].default, False)
        self.assertEqual(dict(check_executor.UNRUNNABLE_KINDS), {"behavior": "checks", "delivery": "checks",
                                                                 "installation": "here", "preparation": "here"})
        source = " ".join(Path(execution.__file__).read_text().split())
        for words in ('"The main job of a pair takes no decision on its checks',
                      '". Nothing was run or spent. Exclude them (nanolize job-resume "'):
            self.assertIn(words, source)
        self.assertEqual(set(execution.EXCLUDED_REPORTED), {"behavior", "delivery", "installation", "preparation"})
        self.assertIn("which leaves the original baseline unverified, a gap of delivery", execution.EXCLUDED_REPORTED["behavior"])
        stop = execution.BaselineUnusable("why")
        asked, unasked = execution.ControllerUnanswered(stop), execution.ControllerUnanswered(stop, asked=False)
        self.assertTrue(asked.public_text.startswith("The controller's agent did not answer at a stop it may override ("))
        self.assertTrue(asked.public_text.endswith("resume it (nanolize job-resume) and the agent is asked again."))
        self.assertTrue(unasked.public_text.startswith("The job stopped before its first comparison ("))
        self.assertTrue(unasked.public_text.endswith("once the cause is gone, and it takes the step again."))
        self.assertEqual(controller.MAINLINE, {"before_first_comparison", "draft_job"})
        # A launch captures an unsafe baseline again once before it stops, and reads only its own operations for
        # that: a resumed job, whose launch has made no capture yet, captures once more.
        forced = {"tool": "capture_baseline", "status": "ok", "params": {"force": True}}
        self.assertTrue(advice._forced(SimpleNamespace(ops=(forced,))))
        self.assertFalse(advice._forced(SimpleNamespace(ops=())))
        self.assertFalse(advice._forced(SimpleNamespace(ops=({**forced, "params": {}},))))
        # The names the text gives a host are the code's: the limit, the record, the result's key, the events' codes.
        self.assertEqual((scope_baseline.LIMIT, scope_baseline.RECORD, repair_policy.SCOPE_FAILURE),
                         (5, "scope-baseline.json", "fails_in_scope_baseline"))
        from nanolize.job_tools import freeze
        for code, module in (('"draft_paused"', execution), ('"scope_baseline_failed"', freeze)):
            self.assertIn(code, Path(module.__file__).read_text())
        # One statement on the jobs of a pair, which is the controller's: the main job's cancel, hold and resume reach
        # the draft job, and the draft job takes each by its own id. (Before: "Control the main job only", and
        # further down "Resume it by that id".)
        self.assertNotIn("Control the main job only", run)
        self.assertIn("Control the pair through the main job: its cancel and its hold reach the draft job, and until the "
                      "main job has made its import so does its resume, which takes a draft job that stopped or paused by "
                      "itself along, also while the main job is under way", observe)
        self.assertIn("The draft job takes a resume, a hold or a cancel by its own id too", observe)
        # One draft job that resume leaves as it is: the one paused for its scope baseline. (Before: no text said so
        # and the code resumed it. An unattended host leaves that draft job paused and resumes a main job that waits
        # for its node, each as this skill tells it, and so started the draft job's authors.)
        self.assertIn("A draft job that paused for its scope baseline (`waits_for` `scope_failures`, next point) is not "
                      "taken along: it stays paused through every resume of the main job, whose record says so (code "
                      "`draft_not_resumed`), and goes on only when it is resumed by its own id, which is the user's "
                      "word on that job.", observe)
        # A cancel by the draft job's own id stops the draft job alone: a corrected selection is a new run of both.
        self.assertIn("The same two ways hold for it: the resume is by its own id (a resume of the main job does not "
                      "resume it), and a corrected selection means cancelling the main job, which cancels both", observe)
        self.assertIn("Resuming the main job, as you do when it waits for its compute node, leaves that draft job paused "
                      "(the main job's record says so, code `draft_not_resumed`), and you do not resume it by its own "
                      "id: the main job writes the first implementation itself, and its import then ends the draft job.",
                      unattended)
        self.assertIn('"draft_not_resumed"', Path(execution.__file__).read_text())  # the code's name for that event
        # The pause is described where every host reads it, before the section that only an unattended one follows.
        self.assertLess(run.index("A job can pause in its freeze for its scope baseline"),
                        run.index("A job that paused for its scope baseline stays paused."))
        self.assertLess(unattended.index("waits for the queue"), unattended.index("stays paused"))

    def test_the_short_entry_takes_pair_and_the_cluster_settings(self):
        import inspect
        from nanolize import check_executor, execution, execution_server, mcp_server, pair
        text = (ROOT / "skills" / "nanolize" / "SKILL.md").read_text()
        front, entry = text.split("---")[1], " ".join(text.split())
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        unattended = run[run.index("## When the run is unattended"):run.index("## Finish")]
        # The four options are in the one-line description, each is explained, and the entry says what each passes.
        for option in ("[pair=on|off]", "[account=NAME]", "[partition=NAME]", "[qos=NAME]", "[gpu_partition=NAME]",
                       "[gpu_qos=NAME]"):
            self.assertIn(option, front)
        for said in ("- `pair=on|off` (default `off`)",
                     "Without the option, as with `off`, the run is one job: on a cluster too, whatever the size of the "
                     "selection.",
                     "No scheduler installed (none of `sbatch`, `squeue`, `scancel`, `sinfo`): both jobs run on this "
                     "machine, always (a local pair).",
                     "- `account=NAME`, `partition=NAME`, `qos=NAME`: the scheduler account, partition and QOS",
                     "What the user gives is used as it is, and each one they leave out you find yourself",
                     "- `gpu_partition=NAME`, `gpu_qos=NAME`: the partition and the QOS of the batches that need GPUs",
                     'They become `"gpu_partition"` and `"gpu_qos"` of the `check_executor`, used as given, whatever their '
                     "names say they are for",
                     "settles from `account=`, `partition=`, `qos=`, `gpu_partition=`, `gpu_qos=` and what you find",
                     'With either kind of agent, `start_execution_review` also gets `pair="on"` or `pair="off"` only '
                     "with that option, and nothing for it without",
                     "the `check_executor` that step 9 of stage 01 settles"):
            self.assertIn(said, entry)
        for name in ("docs/manual.md", "docs/manual.zh-CN.md"):
            for option in ("`pair=on`", "`account=NAME`", "`partition=NAME`", "`qos=NAME`", "`gpu_partition=NAME`",
                           "`gpu_qos=NAME`", "`pair=on|off`"):
                self.assertIn(option, (ROOT / name).read_text(), name)
        # What the skills pass is what the tool takes: its two arguments, the switch's values, the executor's keys.
        self.assertLessEqual({"pair", "check_executor"}, set(inspect.signature(mcp_server.start_execution_review).parameters))
        self.assertEqual(pair.SETTINGS, ("on", "off"))
        self.assertEqual(check_executor.normalize({"kind": "auto", "account": "a", "partition": "p", "qos": "q",
                                                   "queue_timeout": 1800})["queue_timeout"], 1800)
        self.assertEqual(check_executor.normalize({"kind": "local"}), {"kind": "local"})
        named = check_executor.normalize({"kind": "auto", "gpu_partition": "gpu", "gpu_qos": "interactive"})
        self.assertEqual((named["gpu_partition"], named["gpu_qos"]), ("gpu", "interactive"))  # as given, whatever the name
        # The settings are found before the review, by reading and by asking the scheduler about the request a
        # batch makes (its memory and its longest time are the code's), and nothing is submitted for it. How they
        # are found is on a page of the skill's own, which the step names.
        self.assertIn("[settling the scheduler's values](references/scheduler.md)", run)
        steps = run  # the step and the stages: what is asserted of the run skill itself
        run = run + " " + " ".join((ROOT / "skills" / "nanolize-run" / "references" / "scheduler.md").read_text().split())
        for said in ("9. **Where the job's checks run.**",
                     "skip this and pass no `check_executor`",
                     "What the user gave (`account=`, `partition=`, `qos=`, `gpu_partition=` or `gpu_qos=` of `$nanolize`, "
                     "or in their own words) is used as it is and never replaced.",
                     "- **QOS**: one the user named (`qos=`, `gpu_qos=`) is used as given, whatever its name says it is for.",
                     "Where even that one is more than an hour away, ask the QOS you left out for its name as well "
                     "(interactive work, a free tier), each that the account may use",
                     "Say in the summary which QOS you used, which you passed over, and the start each named.",
                     "Submit, start and cancel nothing on the scheduler yourself.",
                     "`sbatch --test-only --account=A --partition=P --qos=Q --nodes=1 --ntasks=1 --mem=%dM --time=%d "
                     "--wrap=true`" % (check_executor.DEFAULT_MEMORY_MB, check_executor.MAX_BATCH_MINUTES),
                     "a time limit under %d minutes, the most one batch asks for" % check_executor.MAX_BATCH_MINUTES,
                     "one without a limit comes last",
                     "is the user's to say: ask. In an unattended run leave that key out",
                     '`check_executor={"kind": "auto", "account": ..., "partition": ..., "qos": ..., '
                     '"queue_timeout": 1800}`',
                     "Pass the `check_executor` of stage 01's step 9, and none where that step settled none."):
            self.assertIn(said, run)
        for said in ("9. **Where the job's checks run.**", "skip this and pass no `check_executor`",
                     "Submit, start and cancel nothing on the scheduler yourself.", '"queue_timeout": 1800}`'):
            self.assertIn(said, steps)  # what the step keeps: when it applies, the one prohibition, the result
        # Where the memory a batch asks for is changed: the executor's own key, and the default is the code's.
        self.assertIn("Every batch asks the scheduler for %d MB of memory" % check_executor.DEFAULT_MEMORY_MB, run)
        self.assertIn('The one place to change that is `"memory_mb": N` in this same `check_executor`', run)
        self.assertEqual(check_executor.normalize({"kind": "auto", "memory_mb": 2048})["memory_mb"], 2048)
        # A later batch waits LATER_QUEUE_FACTOR times the first one's limit: with 1800 seconds, five hours.
        self.assertEqual(1800 * check_executor.LATER_QUEUE_FACTOR, 5 * 3600)
        self.assertIn("a later batch may wait ten times as long, five hours", run)
        # A client that cannot submit keeps the checks here, said to the job: left to itself a large selection
        # would be two jobs (what decides that only lists partitions), and its main job would wait for a node.
        self.assertIn('Pass `check_executor={"kind": "local"}`: the job\'s checks then run on this machine and the run '
                      "is one job.", run)
        self.assertEqual(pair.executor({pair.KEY: {"role": "main"}}, {"kind": "auto"})["kind"], "slurm")
        self.assertIn("**A cluster setting you could not settle is left out**", unattended)
        # Two jobs are asked for only when the user did. The code's refusals of pair on all say those two words,
        # which is what the skill has the host look for: a tool puts the kind of error, and at a Submit one more
        # sentence, in front of them. An attended run asks; an unattended one becomes one job and says why.
        refusals = re.findall(r'ValueError\("(pair [^"]*)', Path(execution.__file__).read_text())
        self.assertGreaterEqual(len(refusals), 6)
        for message in refusals:
            self.assertTrue(message.startswith("pair on "), message)
        self.assertIn('"The review refused this submission: "', Path(execution_server.__file__).read_text())
        for said in ('pass `pair="on"` or `pair="off"` only when the user asked for it (`pair=on|off` of `$nanolize`, '
                     "or in their own words)",
                     "The tool's error then says `pair on` and the reason.",
                     "One of these refusals is yours to settle, attended or not: checks of selected capabilities that "
                     "declare GPUs.",
                     "For the others tell the user the reason and ask whether the run should be one job",
                     "A Submit the user pressed shows on the page only as a failed submission"):
            self.assertIn(said, run)
        self.assertIn("Invalid selection; reload the current review", Path(execution_server.__file__).read_text())
        # The refusal for checks that declare GPUs counts the checks of selected capabilities alone and says what
        # settles it, which is what the skill has the host do before it submits the pair again.
        self.assertIn(" of the selected capabilities (or of the owner's own) declare GPUs, which this \"",
                      Path(execution.__file__).read_text())
        for said in ('**A refused `pair="on"` becomes one job.**',
                     "One refusal is settled first, and the pair submitted again: checks of selected capabilities "
                     "that declare GPUs on a machine without one",
                     'start the review again with `pair="off"`',
                     "Put the error into `issues.md` and into your final summary"):
            self.assertIn(said, unattended)
        # A run is one job unless its owner says on: the switch's None is off. Where no scheduler is installed the
        # two jobs are made on this machine, a local pair, and the texts say so in the code's own names: the
        # commands that make a scheduler installed, the event's codes, the two ways sessions are kept apart.
        self.assertIsNone(pair.setting(None))
        self.assertEqual(check_executor.SLURM_COMMANDS, ("sbatch", "squeue", "scancel", "sinfo"))
        self.assertEqual([execution.local_pair_said({pair.PLACE: pair.HERE, pair.PROCESSES: way})[1]
                          for way in (pair.ISOLATED, pair.BY_INSTRUCTION)],
                         [["local_pair", "processes_isolated"], ["local_pair", "processes_by_instruction"]])
        for said in ("A run is one job unless the user asked for two",
                     "and nothing otherwise, which is one job, on a cluster too and whatever the size of the selection",
                     "Where no scheduler is installed where the nanolize server runs (none of `sbatch`, `squeue`, "
                     "`scancel`, `sinfo`), the two jobs are made on this machine all the same, always: a local pair.",
                     "where `detail.commands` finds none of the four, the pair is local; where it finds some and "
                     '`detail.reachable` is not true, `pair="on"` is refused.',
                     "**A local pair runs both jobs on this machine.**",
                     "(codes `local_pair` and `processes_isolated` or `processes_by_instruction`)",
                     "`isolated`: every session of both jobs",
                     "`by_instruction`: the machine gives none",
                     "it never pauses for a compute node, and no resume moves its checks anywhere",
                     "For a local pair name `result.pair`"):
            self.assertIn(said, steps)
        with self.assertRaisesRegex(ValueError, "left out: one job"):
            pair.setting("auto")
        for text in (entry, steps):  # the earlier default, of which no text a host reads speaks any more
            for gone in ("20,000", "a large selection", "the job decides by itself"):
                self.assertNotIn(gone, text)
        for name, said in (("docs/manual.md", "| `pair=` | `on`, `off` | `off`: one job |"),
                           ("docs/manual.zh-CN.md", "| `pair=` | `on` / `off` | `off`：一个 job |")):
            self.assertIn(said, (ROOT / name).read_text(encoding="utf-8"), name)
        # The tool says the same of its own argument, and the doctor of a machine without a scheduler.
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        self.assertIn('null (the default) and "off" are one job', described)
        self.assertIn("Where none of the scheduler's commands is on this server's PATH, both jobs run on this machine (a "
                      "local pair)", described)
        self.assertIn("none of the scheduler's commands sbatch, squeue, scancel, sinfo is on this server's PATH",
                      execution.local_pair_said({pair.PLACE: pair.HERE, pair.PROCESSES: pair.BY_INSTRUCTION})[0])
        # What the skill says of the machine and of a stopped run is the code's: the two sizes a pair is warned
        # of, the signals after which a run is started once more, and what the result of a local pair holds.
        import signal
        from nanolize.job_tools import pair as pair_tools
        self.assertEqual((pair.CORES, pair.MEMORY_GB), (8, 32))
        self.assertIn("fewer than 8 cores or less than 32 GB", steps)
        self.assertEqual(check_executor.STOPPING_SIGNALS, (signal.SIGTERM, signal.SIGKILL))
        self.assertIn("that ends as a process stopped by TERM or KILL does is started once more before it counts", steps)
        made = inspect.getsource(pair_tools.local_result)
        events = " ".join((ROOT / "skills" / "nanolize-run" / "references" / "events-and-results.md").read_text().split())
        for field in ("place", "processes", "draft_job_id", "beside_draft", "second_runs", "session_commands", "warnings"):
            self.assertIn('"' + field + '"', made, field)
            self.assertIn("`" + field + "`", events[events.index("- `pair`, in the result of a local pair's main job"):], field)
        for code in ("session_not_isolated", "check_rerun_after_signal", "beside_draft_job", "session_commands_read"):
            self.assertIn("`" + code + "`", events, code)
        # Codex runners have no list of paths to hide: the entry has the host say what their sessions can read.
        self.assertIn("With `codex` there is no settings file and no list of paths to hide", entry)
        self.assertIn("**With Codex runners, say what the sessions could read.**", unattended)
        self.assertNotIn("20,000", described)

    def test_the_documents_state_a_live_jobs_time_limits_as_the_code_tiers_them(self):
        # The skill, both manuals and docs/reliable-workflows.md gave a live job 7,200 seconds and one runner
        # call 3,600, which is no tier of execution.BUDGET_TIERS: a job of 60,000 tokens gets 12 h and 2 h.
        from nanolize import execution
        english = ["%d h and %d h " % (job // 3600, runner // 3600) + ("below " + format(below, ",") if below else "above")
                   for below, job, runner in execution.BUDGET_TIERS]
        chinese = [("低于 " + format(below, ",") + " 时" if below else "更大时") + "为 %d 小时和 %d 小时" % (job // 3600, runner // 3600)
                   for below, job, runner in execution.BUDGET_TIERS]
        self.assertEqual(english[0], "4 h and 1 h below 50,000")  # the form the documents use, from the code's numbers
        for name, tiers in (("skills/simplify-code/SKILL.md", english), ("docs/manual.md", english),
                            ("docs/reliable-workflows.md", english), ("docs/graph-rewrite.md", english),
                            ("docs/manual.zh-CN.md", chinese)):
            text = " ".join((ROOT / name).read_text().split())
            for tier in tiers:
                self.assertTrue(tier in text, name + " does not say: " + tier)  # (the message without the document)

    def test_the_fixed_time_limits_are_stated_only_as_standalone_repairs(self):
        # 7,200 and 3,600 seconds are what standalone verification and report repair get (repair_cli), and the
        # two places that say so are right. No sentence may give the first to anything else.
        import argparse
        from nanolize import repair_cli
        parser = argparse.ArgumentParser()
        repair_cli.add_repair_arguments(parser)
        defaults = parser.parse_args([])
        job, runner = (format(round(value), ",") for value in (defaults.job_timeout, defaults.runner_timeout))
        self.assertEqual((job, runner), ("7,200", "3,600"))
        texts = {name: " ".join((ROOT / name).read_text().split())
                 for name in ("skills/simplify-code/SKILL.md", "docs/manual.md", "docs/manual.zh-CN.md",
                              "docs/reliable-workflows.md", "docs/post-nanolize-reports.md")}
        for name, said in (
                ("docs/reliable-workflows.md",
                 "the repair deadline is %s seconds and each runner invocation is limited to %s seconds" % (job, runner)),
                ("docs/post-nanolize-reports.md",
                 "`--job-timeout` (default %s seconds) and `--runner-timeout` (default %s seconds)" % (job, runner))):
            self.assertTrue(said in texts[name], name + " does not say: " + said)
        for name, text in texts.items():
            stated = [sentence for sentence in re.split(r"(?<=\.)\s+|(?<=。)", text) if job in sentence]
            self.assertTrue(stated, name)
            for sentence in stated:
                self.assertRegex(sentence, "[Ss]tandalone|独立|repair deadline|repair controls", name)

    def test_both_run_skills_refuse_to_replace_missing_mcp_tools_with_a_sandboxed_cli(self):
        for name in ("nanolize", "nanolize-run"):
            text = (ROOT / "skills" / name / "SKILL.md").read_text()
            self.assertIn("## Prerequisite: the nanolize MCP tools", text, name)
            self.assertIn("Do not substitute the `nanolize`\nCLI from a sandboxed shell", text, name)



class ScopeCheckTextTests(unittest.TestCase):
    """What the run skill tells its host to read in a plan's scope check is what the plan tool answers.

    The sample project of the structure-index fixture is planned as the skill says a draft is planned: the
    first manifest, not converted, with a plan file and the state root whose store holds the index. The
    manifest draws the boundaries wrongly on purpose, in the ways the skill names. No case runs the tool."""

    CAPABILITIES = [
        {"id": "shapes", "label": "Shapes", "required": True,
         "paths": ["shapes/__init__.py", "shapes/base.py", "shapes/circle.py", "shapes/registry.py"]},
        {"id": "square", "label": "Squares", "parent": "shapes", "paths": ["shapes/square.py", "shapes/units.py"]},
        {"id": "plugins", "label": "Built-in registration", "parent": "shapes", "paths": ["shapes/plugins"]},
        {"id": "render", "label": "Rendering", "parent": "shapes", "required": True, "paths": ["shapes/render.py"]},
        {"id": "draw", "label": "Text output", "parent": "shapes", "paths": ["shapes/draw.py"]},
        {"id": "report", "label": "Report command", "parent": "shapes", "required": True, "paths": ["tools/report.py"]},
        {"id": "native", "label": "Native helper", "parent": "shapes", "paths": ["shapes/native", "scripts/build.sh"]},
    ]

    @classmethod
    def setUpClass(cls):
        import subprocess
        import sys
        import tempfile
        import code_index_fixture as fixture
        from nanolize import mcp_server
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-scope-texts-")
        cls.addClassCleanup(cls.directory.cleanup)
        base = Path(cls.directory.name)
        cls.root, cls.state, cls.notes = base / "project", base / "state", base / "notes"
        fixture.project(cls.root)
        # A configuration file beside the source of a capability the core leaves out, named by a kept test.
        # No source file is added or changed: the recorded index stays the index of this tree's source.
        (cls.root / "shapes" / "plugins" / "presets.yaml").write_text("circle: 1\n")
        with (cls.root / "tests" / "test_shapes.py").open("a") as stream:
            stream.write('\n\nPRESETS = "plugins/presets.yaml"\n')
        for arguments in (("add", "--all"), ("commit", "--quiet", "--amend", "--no-edit")):
            subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c",
                            "commit.gpgsign=false", *arguments], cwd=cls.root, check=True, capture_output=True)
        # The store as step 2 of the skill leaves it: the entry a build makes for this tree, with its receipt.
        # The bind and the scope check read no other.
        fixture.stored(cls.state, cls.root)
        cls.notes.mkdir()
        cls.suite = {"name": "suite", "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_shapes.py"],
                     "capabilities": ["shapes"], "compare": "exit"}
        cls.tool = staticmethod(mcp_server.plan_capabilities)
        cls.answer = cls.planned("plan-draft", cls.CAPABILITIES, state_root=str(cls.state))
        cls.check = cls.answer["scope_check"]
        skill = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        cls.skill = skill
        # Where the skill describes the check of the draft: the names of an answer's parts are looked for there.
        cls.described = skill[skill.index("**Check the draft before you convert it.**"):skill.index("4. **Give the author the graph")]

    @classmethod
    def planned(cls, name, capabilities, **arguments):
        """The answer of the plan tool for a manifest of ``capabilities``, written and planned as the skill says."""
        manifest = {"schema_version": 1, "name": "Shapes", "goal": "Keep the shapes a user asks for",
                    "capabilities": capabilities, "checks": [cls.suite], **arguments.pop("parts", {})}
        (cls.notes / (name + "-manifest.json")).write_text(json.dumps(manifest))
        return cls.tool(str(cls.root), manifest_path=str(cls.notes / (name + "-manifest.json")),
                        plan_output=str(cls.notes / (name + ".json")), **arguments)

    def test_the_answer_of_a_draft_plan_holds_what_the_skill_tells_the_host_to_read(self):
        from nanolize import scope_check
        check = self.check
        self.assertEqual(check["index"], "read")
        self.assertNotIn("without_index", check)
        self.assertEqual(sorted(check["counts"]), sorted(scope_check.CLASSES))
        self.assertEqual(check["left_out"], [])
        # The whole report lies in the state root, in the directory the skill names, and not beside the plan.
        self.assertEqual(Path(check["path"]).parent, Path(self.state).resolve() / "scope-checks")
        self.assertEqual(list(self.notes.glob("*.scope-check.json")), [])
        whole = json.loads(Path(check["path"]).read_text())
        self.assertEqual(sorted(name for name in whole if name in scope_check.CLASSES), sorted(scope_check.CLASSES))
        # The four classes the host corrects, with the fields the skill names.
        [use] = check["kept_uses_removed"]
        self.assertEqual((use["source"], use["target"]), ("shapes/render.py", "shapes/draw.py"))
        self.assertTrue(all(isinstance(site["line"], int) for site in use["sites"]))
        [whole_import] = check["init_imports_removed_module"]
        self.assertEqual((whole_import["source"], whole_import["target"]), ("shapes/__init__.py", "shapes/plugins/__init__.py"))
        [runs] = check["runs_at_import"]
        self.assertEqual((runs["source"], runs["target"], runs["registrations"]),
                         ("shapes/__init__.py", "shapes/plugins/__init__.py", 2))
        [undeclared] = check["undeclared_dependencies"]
        self.assertEqual((undeclared["from"], undeclared["to"]), ("report", "render"))
        [resource] = check["unreachable_resources"]["files"]
        self.assertEqual(resource["path"], "shapes/plugins/presets.yaml")
        self.assertEqual([(use["file"], use["kind"]) for use in resource["named_by"]], [("tests/test_shapes.py", "test")])
        # Each of them comes with words on what to do; the skill's remedies name the same two manifest fields.
        for name in ("kept_uses_removed", "init_imports_removed_module", "runs_at_import", "undeclared_dependencies",
                     "unreachable_resources"):
            self.assertTrue(check["remedies"][name].strip(), name)
        self.assertIn("depends_on", check["remedies"]["undeclared_dependencies"])
        self.assertIn("carry", check["remedies"]["unreachable_resources"])
        for field in ("source", "target", "sites", "registrations", "from", "to", "named_by", "path", "scope_check.index"):
            self.assertIn("`" + field + "`", self.described, field)
        # What a draft shows by its nature, as the skill says: it is not bound yet, it declares no interface,
        # no review has made the audits, and the plan's notice says that it is not converted.
        self.assertIs(check["bind_missing"]["holds"], True)
        self.assertEqual(check["counts"]["interface_gaps"]["symbols"], 0)
        self.assertEqual((check["counts"]["readiness"]["status"], whole["readiness"]["status"]), ("not_run", "not_run"))
        self.assertIn("no external contract", self.answer["notice"])
        # A class that holds nothing is in the counts alone: the answer lists findings, the file has every class.
        for name in ("interface_gaps", "hints", "readiness"):
            self.assertNotIn(name, check, name)
        self.assertIn("a class that holds nothing is in `counts` alone", self.skill)
        # Hints are listed apart and are no part of what refuses.
        self.assertNotIn("hints", scope_check.BLOCKING)

    def test_a_plan_without_an_index_says_none_and_names_the_classes_that_cost(self):
        from nanolize import scope_check, understanding
        # Why the manifest could not be bound is the bind's own answer, in the bind's words, wherever a bind
        # could be asked: `index_missing` for a state root without an index. `no_index` is the check's own word
        # for a plan that named no state root, where nothing was asked.
        for name, arguments, state in (("no-state-root", {}, "no_index"),
                                       ("empty-store", {"state_root": str(self.notes)}, "index_missing")):
            check = self.planned(name, self.CAPABILITIES, **arguments)["scope_check"]
            self.assertEqual(check["index"], "none", name)
            self.assertEqual(check["without_index"], {"missing": list(scope_check.INDEX_ONLY),
                                                      "reduced": list(scope_check.INDEX_REDUCED)}, name)
            self.assertEqual(check["counts"]["runs_at_import"]["imports"], 0, name)
            # The import table still has the use and the whole-module import; nothing is there to bind to.
            self.assertEqual((check["counts"]["kept_uses_removed"]["pairs"], check["counts"]["init_imports_removed_module"]),
                             (1, {"imports": 1}), name)
            # In the answer by its count; why it does not hold is in the file, as the skill says: the state, a
            # code, and nothing else. A plan that named no state root has no file, and its answer says so.
            self.assertIs(check["counts"]["bind_missing"]["holds"], False, name)
            self.assertNotIn("bind_missing", check, name)
            if not arguments:
                self.assertEqual((check["not_written"], "path" in check), (scope_check.NO_STATE_ROOT, False))
                whole = scope_check.check_scope(self.root, json.loads((self.notes / (name + ".json")).read_text()))
            else:
                self.assertNotIn("not_written", check)
                self.assertEqual(Path(check["path"]).parent, self.notes.resolve() / "scope-checks")
                whole = json.loads(Path(check["path"]).read_text())
            self.assertEqual(whole["bind_missing"], {"holds": False, "state": state}, name)
            # The line a review page gets of such a check says what it was made from, as the guide says.
            self.assertIn("from the import table alone (no structure index: none)", scope_check.summary(whole), name)
        self.assertIn("index_missing", understanding.NEXT_STEPS)
        self.assertNotIn("no_index", understanding.NEXT_STEPS)
        skill, guide = self.skill, " ".join((ROOT / "docs" / "structure-index.md").read_text().split())
        for said in ("the report file says in `bind_missing.state` why: `bound`, or the reason a bind would give for "
                     "leaving this manifest unbound, by the code of the bind's own answer "
                     "(`index_missing` where the state root holds no index, `index_not_current`, `no_checks`, "
                     "`source_untracked` and the others)",
                     "The report keeps the code alone; the `detail` that goes with it is in the answer of the bind you "
                     "just made",
                     "A plan that was made without `state_root` has no report file (`not_written`), and its state is "
                     "`no_index`: nothing was asked",
                     "`manifest_refused` says that the manifest is one a bind refuses to read; the bind itself says why"):
            self.assertIn(said, skill)
        for said in ("`index_missing` for a state directory without an index",
                     "`no_index`, where the check had nothing to ask about (a plan made without a state directory, a "
                     "Submit of a review that had read no index)",
                     "`none`: there is none to read"):
            self.assertIn(said, guide)
        # No document names a state the check cannot say.
        for gone in ("`source_refused`", "none that is current", "usually says `none`"):
            self.assertNotIn(gone, skill + guide, gone)

    def test_a_stored_index_that_cannot_be_used_is_named_by_the_binds_reason_in_both_fields(self):
        # A source file changed since step 2 built the index, and the change is committed: the store holds an
        # index, and it is not this tree's. The check says so in the bind's word, where the documents said `none`.
        import shutil
        import subprocess
        import tempfile
        import code_index_fixture as fixture
        from nanolize import mcp_server, scope_check, understanding
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-scope-texts-")))
        root, state = base / "project", base / "state"
        shutil.copytree(self.root, root, symlinks=True)
        fixture.stored(state, root)
        with (root / "shapes" / "draw.py").open("a") as stream:
            stream.write("\n\nWIDTH = 80\n")
        subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c",
                        "commit.gpgsign=false", "commit", "--quiet", "--all", "--message", "A change of the source"],
                       cwd=root, check=True, capture_output=True)
        manifest = {"schema_version": 1, "name": "Shapes", "goal": "Keep the shapes a user asks for",
                    "capabilities": self.CAPABILITIES, "checks": [self.suite]}
        (base / "manifest.json").write_text(json.dumps(manifest))
        check = mcp_server.plan_capabilities(str(root), manifest_path=str(base / "manifest.json"),
                                             plan_output=str(base / "plan.json"), state_root=str(state))["scope_check"]
        whole = json.loads(Path(check["path"]).read_text())
        self.assertEqual((check["index"], whole["bind_missing"]["state"]), ("index_not_current", "index_not_current"))
        self.assertEqual(check["without_index"]["missing"], list(scope_check.INDEX_ONLY))
        self.assertIn("(no structure index: index_not_current)", scope_check.summary(whole))
        # It is the answer a bind gives for this state root, and its next step is the skill's: build again.
        answer = understanding.bind_understanding(root, manifest, state_root=state)
        self.assertEqual((answer["status"], answer["reason"]), ("unbound", "index_not_current"))
        self.assertIn("build_code_index", answer["next_step"])
        self.assertIn("Where step 2 did build an index, build it again once and plan the draft again", self.skill)
        # Every word `index` can say is one the guide names where it describes a check without an index: read,
        # none, and the bind's reasons of an index, by the bind's own list.
        self.assertEqual(scope_check.INDEX_STATES, (
            "read", "none", "index_missing", "index_unreadable", "index_version_mismatch", "index_not_current",
            "index_empty", "index_too_large"))
        self.assertEqual(set(scope_check.INDEX_STATES) - {"read", "none"},
                         {reason for reason in understanding.NEXT_STEPS if reason.startswith("index_")})
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text().split())
        described = guide[guide.index("**Without an index.**"):guide.index("**At delivery.**")]
        for word in scope_check.INDEX_STATES:
            if word != "read":
                self.assertIn("`" + word + "`", described, word)

    def test_what_only_a_bind_itself_finds_leaves_the_class_holding_as_the_documents_say(self):
        # The class asks the bind's question without making the block. More related pairs than a manifest holds
        # are found only when the block is made: the bind answers unbound, and the class still holds.
        from unittest.mock import patch
        from nanolize import understanding
        manifest = json.loads((self.notes / "plan-draft-manifest.json").read_text())
        with patch.object(understanding, "MAX_BOUND_RELATIONS", 1):
            check = self.planned("plan-many-pairs", self.CAPABILITIES, state_root=str(self.state))["scope_check"]
            answer = understanding.bind_understanding(self.root, manifest, state_root=self.state)
        self.assertEqual((check["index"], check["bind_missing"]), ("read", {"holds": True, "state": "unbound"}))
        self.assertEqual((answer["status"], answer["reason"]), ("unbound", "index_too_large"))
        guide = " ".join((ROOT / "docs" / "structure-index.md").read_text().split())
        self.assertIn("more related pairs of capabilities than a manifest holds (`index_too_large`), or rows of nodes "
                      "and edges this version cannot read (`index_unreadable`). The class then holds although the bind "
                      "answers `unbound`", guide)
        self.assertIn("One exception: an index that only a bind reads far enough to refuse, `index_unreadable` or "
                      "`index_too_large` in the bind's answer. The class then holds", self.skill)

    def test_the_corrections_the_skill_names_take_the_findings_away_and_a_second_draft_shows_what_they_uncover(self):
        def numbers(counts):
            return (counts["kept_uses_removed"]["pairs"], counts["init_imports_removed_module"]["imports"],
                    counts["runs_at_import"]["imports"], counts["undeclared_dependencies"]["pairs"])

        self.assertEqual(numbers(self.check["counts"]), (1, 1, 1, 1))
        corrected = json.loads(json.dumps(self.CAPABILITIES))
        by_id = {item["id"]: item for item in corrected}
        by_id["render"]["depends_on"] = ["draw"]    # keep the capability that owns the file the kept code uses
        by_id["report"]["depends_on"] = ["render"]  # declare the dependency
        by_id["plugins"]["required"] = True         # keep the module whose import registers what kept code looks up
        second = self.planned("plan-draft-2", corrected, state_root=str(self.state))["scope_check"]
        # The three findings are gone. Keeping the registering module brought its own references into the
        # scope: it uses a file that is still left out, and the core references it without declaring so. This
        # is why the skill has a corrected draft planned once more.
        self.assertEqual(numbers(second["counts"]), (1, 0, 0, 1))
        self.assertEqual([(item["source"], item["target"]) for item in second["kept_uses_removed"]],
                         [("shapes/plugins/builtin.py", "shapes/square.py")])
        self.assertEqual([(item["from"], item["to"]) for item in second["undeclared_dependencies"]], [("shapes", "plugins")])
        self.assertIn("After a correction, plan the draft once more under a new name (`plan-draft-2.json`) and read its "
                      "report", self.skill)
        by_id["plugins"]["depends_on"] = ["square"]
        by_id["shapes"]["depends_on"] = ["plugins"]
        third = self.planned("plan-draft-3", corrected, state_root=str(self.state))["scope_check"]
        self.assertEqual(numbers(third["counts"]), (0, 0, 0, 0))
        # A file that a kept test names and that the manifest carries is in every candidate.
        self.assertEqual((self.check["counts"]["unreachable_resources"]["files"],
                          self.check["counts"]["unreachable_resources"]["named"]), (1, 1))
        carried = self.planned("plan-draft-4", self.CAPABILITIES, state_root=str(self.state),
                               parts={"carry": ["shapes/plugins/presets.yaml"]})["scope_check"]["counts"]
        self.assertEqual((carried["unreachable_resources"]["files"], carried["unreachable_resources"]["named"]), (0, 0))

    def test_the_refusal_the_reason_and_the_drift_read_as_the_documents_say(self):
        from nanolize import scope_check
        report = json.loads(Path(self.check["path"]).read_text())
        with self.assertRaises(scope_check.ScopeBlocked) as caught:
            scope_check.decide(report, scope_check.BLOCK)
        said = str(caught.exception)
        for words in ("The scope check refuses this selection", "(kept_uses_removed)", "(bind_missing)",
                      "Correct the manifest", "a written reason (scope_reason)"):
            self.assertIn(words, said)
        # The refusal's own text names no file; the findings, which do, are the owner's.
        self.assertNotIn("shapes/", said + json.dumps(caught.exception.public))
        self.assertIn("shapes/render.py -> shapes/draw.py", "; ".join(caught.exception.details))
        self.assertEqual(caught.exception.public["blocking"], list(scope_check.BLOCKING))
        self.assertEqual(scope_check.decide(report, scope_check.BLOCK, "The owner said that rendering may lose its "
                                                                         "text output.")["decision"], "waived")
        self.assertEqual(scope_check.decide(report, scope_check.REPORT)["decision"], "reported")
        with self.assertRaises(ValueError):
            scope_check.decide(report, scope_check.BLOCK, " ")  # a reason that says nothing is none
        # A delivery that holds a left-out file again: counted by the capability that owns it.
        plan = json.loads((self.notes / "plan-draft.json").read_text())
        self.assertEqual(scope_check.scope_drift(plan, ["shapes/render.py", "shapes/draw.py"]),
                         {"files": ["shapes/draw.py"], "capabilities": {"draw": 1}})
        self.assertIsNone(scope_check.scope_drift(plan, ["shapes/render.py"]))


class FollowUpTextTests(unittest.TestCase):
    """Sentences of the skills, the guide, the server's instructions and the workflow table, each held to
    the code it speaks of. (What the code does is tested where it is: test_scope_followups,
    test_structure_index_state.)"""

    @classmethod
    def setUpClass(cls):
        flat = lambda *parts: " ".join(ROOT.joinpath(*parts).read_text(encoding="utf-8").split())
        cls.skill = flat("skills", "nanolize-run", "SKILL.md")
        cls.entry = flat("skills", "nanolize", "SKILL.md")
        cls.guide = flat("docs", "structure-index.md")

    def test_the_servers_instructions_the_bind_tool_and_the_workflow_name_the_draft_plan(self):
        from nanolize import mcp_server, prompts
        told = prompts.text("host.mcp_instructions")
        # In the order of the stage: the index and the manifest, the draft plan, the conversion, the bind.
        marks = ["read the registrations the build returns before making a module optional.",
                 "Plan the first manifest once as a draft, with state_root (without it where the user turned the "
                 "structure index off, so that no earlier run's index is read), and correct what its scope_check names "
                 "before the contract conversion.",
                 "After the contract conversion and its commit, and before the plan that is reviewed, call bind_understanding"]
        places = [told.index(mark) for mark in marks]
        self.assertEqual(places, sorted(places))
        self.assertEqual(" ".join(marks), told[places[0]:places[2] + len(marks[2])])
        self.assertNotIn("and before plan_capabilities, call bind_understanding", told)
        described = " ".join(mcp_server.bind_understanding.__doc__.split())
        self.assertIn("after the contract conversion and the commit of the files it recovered, and before the plan that is "
                      "reviewed", described)
        self.assertNotIn("immediately before plan_capabilities", described)
        # What the instructions name is what the plan tool takes and answers.
        import inspect
        self.assertIn("state_root", inspect.signature(mcp_server.plan_capabilities).parameters)
        self.assertIn("scope_check, beside the plan", mcp_server.plan_capabilities.__doc__)
        # The first stage of the workflow lists the plan tool, between the build and the conversion, and says why.
        stages = json.loads((ROOT / "src" / "nanolize" / "assets" / "workflow.json").read_text(encoding="utf-8"))["stages"]
        discover, scope = stages[0], stages[1]
        tools = discover["tools"]
        self.assertLess(tools.index("build_code_index"), tools.index("plan_capabilities"))
        self.assertLess(tools.index("plan_capabilities"), tools.index("propose_contract"))
        self.assertIn("Plan the first manifest once as a draft and correct what its scope check names.", discover["condition"])
        self.assertIn("第一版清单先按草稿规划一次，改掉范围核对指出的问题。", discover["condition_zh"])
        self.assertIn("plan_capabilities", scope["tools"])  # the plan that is reviewed stays where it was

    def test_a_run_with_the_index_off_plans_without_the_state_directory_and_takes_a_state_root_without_an_index(self):
        for said in ("then call neither `build_code_index` nor `bind_understanding`, and plan both times without "
                     "`state_root` (steps 3 and 5)",
                     "without it `index` says `none` and `bind_missing` cannot hold, also where the state root still holds "
                     "the index of an earlier run of this repository",
                     "The review of stage 02 is given the state root and reads its store by itself, and it has no word for "
                     "an index that is turned off",
                     "With `index=off` leave `state_root` out of this call and out of the plan of step 5",
                     "When the user turned the structure index off (`index=off`) and that `state/` already holds a "
                     "`code-index` directory of an earlier run, take a working root of this run's own beside it"):
            self.assertIn(said, self.skill)
        self.assertIn("leave `state_root` out of both plan calls then, so that no index is read and `bind_missing` cannot "
                      "hold (the working root is new, so the review of stage 02 finds no earlier run's index in its state "
                      "root either)", self.entry)
        for said in ("A run with the index off therefore plans without `state_root` (the check of a plan then reads no "
                     "index: `index` is `none` and the class cannot hold) and takes a state directory that holds no "
                     "earlier index",
                     "A plan that is given no state directory reads no index, whatever a store holds: that is how a run "
                     "with `index=off` plans",
                     # What a bind refuses beyond the question: the two things bindable's own words name for an
                     # index (the third, a knowledge library, makes the bind raise and never makes the class hold).
                     "a bind refuses two things only where it reads further than the question does: more related "
                     "pairs of capabilities than a manifest holds (`index_too_large`), or rows of nodes and edges this "
                     "version cannot read (`index_unreadable`)"):
            self.assertIn(said, self.guide)
        # The store's directory is the tool's name for it, and the state the skill names is the check's.
        from nanolize import codegraph_tool, scope_check, understanding
        self.assertEqual(codegraph_tool.STORE, "code-index")
        for word in ("index_unreadable", "index_too_large"):
            self.assertIn(word, understanding.bindable.__doc__)
        self.assertIn('"state": "no_index"', Path(scope_check.__file__).read_text())
        # No document says any more that the class is judged by three conditions of the check's own.
        for path in DOCUMENTS:
            if path.name != "prompts.md":
                said = " ".join(path.read_text(encoding="utf-8").split())
                for gone in ("judges by those three things alone", "judged by its three conditions alone",
                             "`source_refused` where that has no code of its own"):
                    self.assertNotIn(gone, said, str(path.relative_to(ROOT)))

    def test_a_refused_selection_is_said_to_need_nothing_new_where_the_capability_is_selected_back(self):
        from nanolize import mcp_server, scope_check
        scope = self.skill[self.skill.index("## Stage 02"):self.skill.index("## Stages 03")]
        unattended = self.skill[self.skill.index("## When the run is unattended"):self.skill.index("## Finish")]
        self.assertIn("a Submit is checked for the selection it sends, so selecting that capability back on the page needs "
                      "no new manifest and no new review. Making it required, or a dependency of the capability that uses "
                      "it, is a change of the manifest and ends the review, as above", scope)
        self.assertIn("submit again with that capability in `locked`, which changes no manifest and needs no new review",
                      unattended)
        self.assertIn("such a refusal is lifted by a selection that keeps the capability a finding names (`locked`, on the "
                      "same review) or corrected in the manifest", self.entry)
        self.assertIn("selecting that capability back on the page of the same review (or pinning it, `locked`, in a "
                      "submission without the page) needs no new manifest and no new review. Correcting the manifest "
                      "instead (the capability made required or a dependency, a file moved, a bind) ends the review",
                      self.guide)
        import inspect
        self.assertIn("locked", inspect.signature(mcp_server.submit_execution_review).parameters)
        described = " ".join(mcp_server.submit_execution_review.__doc__.split())
        self.assertIn("one that keeps the capability a kept_uses_removed finding names (pin it with locked) is not refused "
                      "for that finding, on this same review", described)
        self.assertNotIn("The remedy is a corrected manifest and a new review", described)
        self.assertNotIn("The first two change the manifest", scope_check.REMEDIES["kept_uses_removed"])

    def test_the_two_counts_of_undeclared_references_are_told_apart(self):
        from nanolize import scope_check
        self.assertIn("undeclared_dependencies", scope_check.CLASSES)
        check = self.guide[self.guide.index("## The scope check"):self.guide.index("## What the pages show")]
        for said in ("**Two numbers that are not one.** `undeclared_dependencies` is not the `undeclared_pairs` of the "
                     "bind's report",
                     "the bind has no selection: it lists pairs of all capabilities of the manifest, and only where the "
                     "index holds a fact edge between their files",
                     "the check lists pairs of the capabilities that the planned selection keeps, where a fact edge or a "
                     "row of the import table leads from a file of the first to a file of the second",
                     "A reference into a carried file is left out",
                     "Neither number is an error of the other"):
            self.assertIn(said, check)
        self.assertIn("(The scope check's `undeclared_dependencies` is another count: [the scope check](#the-scope-check) "
                      "says how the two differ.)", self.guide)
        self.assertIn("Its number is not the one of the scope check's `undeclared_dependencies`, because the two count "
                      "different things: the bind lists pairs of all capabilities of the manifest, whatever is selected, "
                      "from the index's fact relations alone, while the check lists pairs of the capabilities the planned "
                      "selection keeps, from those relations and from nanolize's own import table as well", self.skill)

    def test_a_manifest_the_user_supplied_is_reported_on_and_not_corrected(self):
        described = self.skill[self.skill.index("**Check the draft before you convert it.**"):self.skill.index("4. **Give the author the graph")]
        for said in ("**A manifest the user supplied is not corrected.**",
                     "a supplied manifest is preserved, and that rule stands above every correction this skill names for "
                     "the scope check and for the bind's lists (this step, step 5, stage 02 and the unattended section)",
                     "Plan the draft and read its report all the same, and change nothing",
                     "in an attended run tell the user the findings, class by class with their counts and the first "
                     "entries, and ask whether they want to change the manifest themselves before you go on",
                     "in an unattended run write into `issues.md` the classes that hold something with their counts, and "
                     "where the whole report lies (`scope_check.path`), and go on with the manifest as it was given",
                     "No entry of a finding goes into `issues.md`: the file lies where a session of the job can read it, "
                     "and a finding names files, lines and names of the original",
                     "The conversion of step 4 and the bind of step 5 write new files and leave the supplied one as it is"):
            self.assertIn(said, described)
        # The rule it names is the third skill's, which this skill says still applies.
        simplify = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text(encoding="utf-8").split())
        self.assertIn("Preserve supplied manifests and frozen records", simplify)
        self.assertIn("Every rule in that skill still applies", self.skill)

    def test_an_untracked_file_is_the_one_reason_that_no_text_goes_on_from(self):
        # A file that is no test, is in no commit and that no rule ignores stops every job when its workspace
        # is made, with a bound manifest or an unbound one (tests/test_bound_job.py drives both). So the bind's
        # next step for it offers no "go on", and every text that says "go on without the index" names the
        # exception in the same words: the build's next step, the two tools' descriptions, the server's
        # instructions, the three skills, the reference page and the guide.
        from nanolize import codegraph_tool, mcp_server, prompts, understanding
        steps = understanding.NEXT_STEPS
        # (Three more reasons offer no "go on" either: what makes a snapshot incomplete refuses the review too,
        # a submodule among the files that are no tests does, and no review starts without a commit.)
        self.assertEqual([reason for reason, step in steps.items() if "plan it unbound" not in step],
                         ["source_incomplete", "source_not_committed", "source_submodule", "source_untracked"])
        self.assertIn("A job does not start with such a file in the checkout either: it stops when its workspace is made",
                      steps["source_untracked"])
        self.assertIn("Where source_reason is source_untracked, such a file has to be cleared before the run goes on at "
                      "all", codegraph_tool.SOURCE_NEXT_STEP)
        flat = lambda text: " ".join(text.split())
        # Whose file it is, and who clears it: the bind's step is an order to its caller, so every text that
        # names it says that a file of the user's is the user's to commit, remove or ignore.
        self.assertIn("One reason has to be cleared before the run goes on at all: source_untracked, a file that is no "
                      "test, is in no commit and is not ignored. No job starts beside such a file, with a bound manifest "
                      "or an unbound one, so it is cleared first and the manifest bound again: a file the caller's own "
                      "run left is removed by the caller, and any other is the user's to commit, remove or have Git "
                      "ignore (next_step names those three ways).", flat(mcp_server.bind_understanding.__doc__))
        self.assertIn("And one has to be cleared before the run goes on at all: source_not_clean with source_reason "
                      "source_untracked for a file that is not the caller's to remove, because no job starts beside a "
                      "file that is no test, is in no commit and is not ignored", flat(mcp_server.build_code_index.__doc__))
        self.assertIn("An unavailable index or an unbound manifest is no error: go on without it and say so. One reason "
                      "has to be cleared before the run goes on at all, source_untracked (of an unbound answer, or the "
                      "source_reason of an unavailable one): no job starts beside a file that is no test, is in no commit "
                      "and is not ignored", prompts.text("host.mcp_instructions"))
        unattended = self.skill[self.skill.index("## When the run is unattended"):self.skill.index("## Finish")]
        for said in (
                # Step 2: the build's answer.
                "One kind of difference does not let the run go on at all, with an index or without: `source_untracked` "
                "for a file of the user's, one that is no test, is in no commit and that no rule ignores. No job starts "
                "beside such a file (it stops when its workspace is made, without naming the file), so it has to be "
                "cleared first.",
                "In an attended run name the file to the user and wait until they have committed it, removed it or had "
                "Git ignore it, then call again; in an unattended run end the run at stage 01 with the file's name as "
                "the reason. With `index=require` nothing changes: the run stops there as for any reason.",
                # Step 5: the bind's answer.
                "With `index=require` stop instead, as in step 2. Follow `next_step`: it lets the run go on so for every "
                "reason but two kinds. One is an answer whose `next_step` says that a review of the checkout is refused "
                "for the same reason (`source_incomplete`, `source_submodule`, `source_not_committed`, as in step 2)",
                "The other is `source_untracked` for a file that is not yours to remove",
                # Step 2, for the reasons whose next step does not go on: said by the step, not by the reason's name.
                "Where it says that a review of the checkout is refused for the same reason, the run does not go on: "
                "always for `source_incomplete` (nanolize could not take every file of the folder as it is), "
                "`source_submodule` and `source_not_committed`, and for `source_symlink` where the link leads nowhere "
                "and every selection uses it.",
                "No job starts beside it, with a bound manifest or an unbound one, so it has to be cleared first, as "
                "step 2 says",
                "The answer's `next_step` names the same three ways as an order to its caller: with a file of the "
                "user's they are the user's to take.",
                # With the index off neither tool is called: nothing reports the file, and the texts say so.
                "(With `index=off` neither tool is called, so nothing reports such a file: a job beside it stops "
                "when its workspace is made.)"):
            self.assertIn(said, self.skill)
        for said in ("Four things end the run there, with the reason. `index=require`. With `index=on` as well, the "
                     "reason `source_untracked` for a file that is not your own leftover (`source_reason` of an "
                     "`unavailable` answer, `reason` of an `unbound` one): no job starts beside a file that is no test, "
                     "is in no commit and that no rule ignores",
                     "And a supplied manifest that carries an earlier version's block and gets no bound copy (stage 01, "
                     "step 3): no plan reads it, with an index or without."):
            self.assertIn(said, unattended)
        self.assertNotIn("Only `index=require` ends the run there", unattended)
        # What the skill says of those reasons is what the two tools' next steps say.
        self.assertEqual([reason for reason, step in steps.items() if "there is no going on unbound" in step],
                         ["source_incomplete", "source_not_committed", "source_submodule"])
        self.assertIn("A review of this checkout is refused for the same reason, so the run does not go on without the "
                      "structure index", codegraph_tool.INCOMPLETE_NEXT_STEP)
        self.assertTrue(codegraph_tool.REVIEW_REFUSED.startswith("A review of this checkout is refused whatever is selected"))
        self.assertIn('A `ready` answer can carry the same news among its `warnings` ("A review of this checkout is refused '
                      'whatever is selected ...", for a link among the tests that leads nowhere): act on it the same way.',
                      self.skill)
        self.assertIn("An answer whose `next_step` says that a review of the checkout is refused for the same reason "
                      "(`source_incomplete`, `source_submodule`, `source_not_committed`, a link that leads nowhere).",
                      unattended)
        self.assertIn("One reason is not gone on from, with `on` as with `require`: a file in the folder that is no test, "
                      "is in no commit and that no rule ignores (`source_untracked`) has to be cleared first, because no "
                      "job starts beside it", self.entry)
        self.assertIn("With `off` nothing reports such a file: a job beside it stops when its workspace is made.", self.entry)
        reference = flat((ROOT / "skills" / "simplify-code" / "references" / "structure-index.md").read_text(encoding="utf-8"))
        for said in ("One kind of difference has to be cleared before you go on at all: `source_reason` `source_untracked` "
                     "for a file of the user's (no test, in no commit, ignored by no rule). No job starts beside such a "
                     "file, with an index or without",
                     "Every reason lets you go on so but `source_untracked`: no job starts beside a file that is no test, "
                     "is in no commit and that no rule ignores, bound or unbound, so that file is cleared first and the "
                     "manifest bound again. A file your own run left you remove; any other is the user's to commit, "
                     "remove or have Git ignore (the three ways the answer's `next_step` names)."):
            self.assertIn(said, reference)
        simplify = flat((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text(encoding="utf-8"))
        self.assertIn("(One reason is cleared first instead, `source_untracked`: no job starts beside a file that is no "
                      "test, is in no commit and that no rule ignores.)", simplify)
        for said in ("Every one of them but `source_untracked`, `source_incomplete`, `source_submodule` and "
                     "`source_not_committed` lets the run go on unbound",
                     "One cause is not gone on from: a file in the folder that is no test, is in no commit and that no "
                     "rule ignores is cleared first, because no job starts beside it",
                     "(The one exception is in the row of `source_not_clean` below.)"):
            self.assertIn(said, self.guide)
        self.assertIn("One cause is cleared first instead of being gone on from: a file in the folder that is no test, is "
                      "in no commit and that no rule ignores, because no job starts beside it.",
                      flat((ROOT / "docs/manual.md").read_text(encoding="utf-8")))
        self.assertIn("只有一种情况不能这样继续：文件夹里有既不是测试、也没有提交、又没有被忽略规则排除的文件时，要先把它处理掉（提交、删除或让 Git 忽略），"
                      "因为有这样的文件在，任何作业都启动不了。", (ROOT / "docs/manual.zh-CN.md").read_text(encoding="utf-8"))

    def test_the_skill_says_what_else_a_build_answers_and_which_record_nests_the_report(self):
        import inspect
        from nanolize import codegraph_tool, mcp_server, scope_check
        # A ready answer's warnings and an unavailable answer's detail are passed on: the skill names what the
        # code puts there, and whose environment TMPDIR is.
        source = inspect.getsource(codegraph_tool)
        for written in ("codegraph wrote into its home directory", "No file of these languages gave a symbol",
                        "Left out of the copy that was indexed", "codegraph could not lock its database in",
                        "No directory on a local disk to build in: set TMPDIR to one"):
            self.assertIn(written, source)
        from nanolize import run_dashboard
        self.assertEqual(run_dashboard.MAX_SUMMARY, 600)  # what a stage summary holds: a longer one is refused
        for said in ("A `ready` answer can also carry `warnings`: what the tool wrote into its home directory, languages "
                     "that gave no symbol, files left out of the copy that was indexed, a directory that was no local "
                     "disk to the tool. Say them to the user, and put them into the stage summary shortened to what a "
                     "summary holds (600 characters); in an unattended run write them whole into `issues.md`.",
                     "Give the user the answer's `detail` as well, for every reason and not for `source_not_clean` alone: "
                     "for some it is the only place that says what helps. For `no_local_disk` it says that `TMPDIR` is to "
                     "name a directory on a local disk; that variable is of the environment the nanolize server was "
                     "started in, as step 9 says of `SLURM_CONF`, so you cannot set it for a call: say it to the user.",
                     "A summary holds 600 characters: put `detail` there shortened to what fits beside the `reason`, give "
                     "the user the rest in the conversation, and write it whole into `issues.md` in an unattended run."):
            self.assertIn(said, self.skill)
        # The step that says "no environment variable" says whose it is not: the one above is the server's.
        self.assertNotIn("no environment variable to set", self.skill)
        described = " ".join(mcp_server.build_code_index.__doc__.split())
        self.assertIn("Pass on what else an answer says: the warnings of a ready one", described)
        self.assertIn("and the detail of an unavailable one", described)
        # The file of a plan's report is the report itself. The review's record and the job's hold it under
        # "report", the job's beside what the Submit decided: the review writes {"mode", "report"}, and a real
        # job's record is read key by key in tests/test_structure_index_state.py (JobRecordTests).
        from nanolize import execution_server
        self.assertIn('write_json(directory / scope.JOB_RECORD, {"mode": scope_check, "report": checked})',
                      inspect.getsource(execution_server))
        self.assertEqual(scope_check.JOB_RECORD, "scope-check.json")
        decided = scope_check.decide({"operation": "scope_check"}, scope_check.REPORT)
        self.assertEqual(set(decided), {"mode", "blocking", "decision"})
        self.assertEqual(set(scope_check.decide({"operation": "scope_check"}, scope_check.REPORT, "meant")),
                         {"mode", "blocking", "decision", "reason"})
        for said in ("These two files do not have the shape of the file of a plan's report. That one (the file "
                     "`scope_check.path` names in a plan's answer, in `scope-checks/` of the state root) is the report "
                     "itself, with each class at its top level.",
                     "The review's record holds the report under `report`, beside `mode`; the job's holds it under "
                     "`report` too, beside `mode`, `blocking`, `decision` and, where one was given, `reason`. So read a "
                     "class there as `report.<class>`",
                     "The findings are in the job's own `scope-check.json` (under `report` there, as stage 02 says)"):
            self.assertIn(said, self.skill)
        for said in ("The whole report, each class at the file's top level.",
                     "The `mode` and, under `report`, the report of the default selection, with `readiness`: a class is "
                     "`report.<class>` in this file.",
                     "Under `report`, the report of the submitted selection with the audits of the jobs it starts; beside "
                     "it the `mode`, `blocking`, the `decision`"):
            self.assertIn(said, self.guide)

    def test_a_supplied_manifest_with_an_earlier_versions_block_is_read_by_the_bind_alone(self):
        # What the skill says of such a manifest is what the three operations do with it: the plan and the
        # conversion refuse it, the bind writes a new manifest with a new block and leaves what it was given,
        # and that manifest is planned, converted and bound again like any other.
        import copy
        import tempfile
        import understanding_fixture as shapes
        from nanolize import graph_contract
        from nanolize.capabilities import plan_capabilities
        from nanolize.understanding import bind_understanding
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-earlier-block-")))
        root, index, _ = shapes.checkout(base)
        supplied = {**shapes.manifest(), "understanding": {"schema_version": 1, "provider": "graphify"}}
        given = copy.deepcopy(supplied)
        earlier = "This was written by an earlier version of nanolize"
        with self.assertRaisesRegex(ValueError, earlier):
            plan_capabilities(root, supplied)
        with self.assertRaisesRegex(ValueError, earlier):
            graph_contract.convert(root, supplied, recover=False)
        bound = bind_understanding(root, supplied, index)
        self.assertEqual((bound["status"], supplied), ("bound", given))
        block = bound["manifest"]["understanding"]
        self.assertEqual((block["schema_version"], block["provider"]), (2, "codegraph"))
        self.assertEqual({key: value for key, value in bound["manifest"].items() if key != "understanding"},
                         {key: value for key, value in supplied.items() if key != "understanding"})
        plan_capabilities(root, bound["manifest"])
        converted, _ = graph_contract.convert(root, bound["manifest"], recover=False)
        self.assertEqual(bind_understanding(root, converted, index)["status"], "bound")
        # A manifest whose knowledge library was built for the earlier block is refused by the bind itself,
        # where it declares no external contract; with one the library is derived again and the bind goes on.
        library = {"source_binding": {"graph_sha256": "a" * 64}}
        with self.assertRaisesRegex(ValueError, "knowledge was built for another understanding block"):
            bind_understanding(root, {**supplied, "knowledge": library}, index)
        external = copy.deepcopy({**supplied, "knowledge": library})
        for node in external["capabilities"]:
            node["surface"], node["interface"] = "internal", []
        rebound = bind_understanding(root, external, index)
        self.assertEqual((rebound["status"], "knowledge" in rebound["manifest"]), ("bound", False))
        described = self.skill[self.skill.index("**A manifest the user supplied is not corrected.**"):
                               self.skill.index("4. **Give the author the graph")]
        for said in ("One supplied manifest cannot be planned as it is: one that still carries the `understanding` block "
                     "of an earlier version of nanolize (`schema_version` 1).",
                     "The draft plan refuses it, and so does the conversion of step 4, with an error that says `" + earlier
                     + "`; what that error asks for, taking the block out, is a change of the supplied manifest and not "
                     "yours to make.",
                     "The bind is open to you, because it corrects nothing: with an index from step 2, call "
                     "`bind_understanding` on the supplied manifest now, before the draft",
                     "It reads such a manifest, writes a new manifest file in which a new block stands in the earlier "
                     "one's place, and leaves the supplied file as it is.",
                     "plan the draft from it (its `bind_missing` does not hold, since it is bound), convert it in step 4, "
                     "and bind the converted manifest once more in step 5, as for any manifest",
                     "with `index=off` or without an index from step 2 there is nothing to bind to, and a bind can answer "
                     "`unbound` or refuse the manifest itself (one without an external contract whose knowledge library "
                     "was built for the earlier block). Tell the user that the manifest carries an earlier version's block, which this version "
                     "cannot plan, and stop; an unattended run ends at stage 01 with that as the reason."):
            self.assertIn(said, described)
        self.assertIn("A bind is the one operation that reads a manifest with the old block: it writes a new manifest "
                      "file in which the new block stands in the old one's place and leaves the file it was given as it "
                      "is (a plan and a contract conversion of that manifest refuse it; a manifest without an external "
                      "contract whose knowledge library was built for the old block is refused by the bind as well",
                      self.guide)

    def test_every_author_of_a_job_that_removes_a_capability_is_told_not_to_write_one_back(self):
        # The sentence stood only in the not-lent note, which a call reads in a bound job and only where its
        # lent code refers to a file it is not lent. The contract's goal is read by every author of a job whose
        # selection removes a capability, with a bound manifest or an unbound one; a selection that removes
        # nothing keeps the manifest's own goal, and has nothing to be told.
        import tempfile
        import understanding_fixture as shapes
        from nanolize import prompts, rewrite
        from nanolize.capabilities import plan_capabilities
        from nanolize.understanding import bind_understanding
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-removed-goal-")))
        root, index, _ = shapes.checkout(base)
        told = ("Do not write back a capability of the original that is not listed here: the selection left it out on "
                "purpose, so write none of what it implemented, in a first implementation or in a repair, also where a "
                "failed check or an original file you are lent seems to need it.")
        self.assertTrue(prompts.text("author.contract.goal").endswith(told))
        for label, manifest in (("unbound", shapes.manifest()),
                                ("bound", bind_understanding(root, shapes.manifest(), index)["manifest"])):
            with self.subTest(manifest=label):
                selected = plan_capabilities(root, manifest)
                self.assertTrue(selected["selection"]["removed"])
                body = rewrite.contract(selected)
                self.assertEqual(body["goal"], prompts.text("author.contract.goal"))
                self.assertFalse({node["id"] for node in body["capabilities"]} & set(selected["selection"]["removed"]))
                whole = plan_capabilities(root, manifest, excluded=[])
                self.assertEqual(whole["selection"]["removed"], [])
                self.assertEqual(rewrite.contract(whole)["goal"], manifest["goal"])
        # The note of a bound job's call still says it of the files it names.
        self.assertIn("Where it is left out, do not write back what it implements.",
                      prompts.text("author.source_reference.not_lent"))

    def test_a_review_is_served_on_this_machine_unless_public_is_asked_for_and_every_text_says_so(self):
        import inspect
        from nanolize import mcp_server, prompts
        self.assertIs(inspect.signature(mcp_server.start_execution_review).parameters["public"].default, False)
        told = prompts.text("host.mcp_instructions")
        for said in ("For feature selection, start_execution_review serves a live page with Submit, by default on this "
                     "machine alone (public=False, 127.0.0.1); pass public=True only when the user asks for a public "
                     "page.",
                     "start_execution_review starts an owner-authorized review service (public only with public=True);"):
            self.assertIn(said, told)
        self.assertIn("Default to `public=False` (loopback), which is also the tool's default", self.skill)
        scope = json.loads((ROOT / "src" / "nanolize" / "assets" / "workflow.json").read_text(encoding="utf-8"))["stages"][1]
        self.assertIn("The live review is served on this machine alone by default, with a working Submit; with "
                      "`public=True` it is public and needs no ChatGPT sign-in.", scope["condition"])
        self.assertIn("实时审阅默认只在本机提供，带可执行的 Submit；加上 `public=True` 才公开", scope["condition_zh"])
        reference = " ".join((ROOT / "skills" / "simplify-code" / "references" / "structure-index.md").read_text(encoding="utf-8").split())
        self.assertIn("An owner-configured live review serves its Submit page on this machine alone by default "
                      "(`public=False`, `127.0.0.1`); with `public=True` it publishes a public Submit page", reference)
        # Every document, without what is generated from the two sources above (the prompt documents and the
        # workflow tables, which their own tests hold to those sources).
        table = re.compile(r"<!-- NANOLIZE_WORKFLOW:start -->.*?<!-- NANOLIZE_WORKFLOW:end -->", re.S)
        every = [told, scope["condition"], scope["condition_zh"], reference,
                 *(table.sub("", path.read_text(encoding="utf-8")) for path in DOCUMENTS if path.name != "prompts.md")]
        for text in every:
            text = " ".join(text.split())
            for gone in ("defaults to a public live page", "The default live review is public", "默认实时审阅公开可访问",
                         "Default owner-configured live reviews publish a public", "默认公开审阅",
                         "defaults to the public browser review", "默认使用公开浏览器审阅",
                         "uses the public live review above", "使用前面的公开实时审阅"):
                self.assertNotIn(gone, text)
        readme = " ".join((ROOT / "docs/manual.md").read_text(encoding="utf-8").split())
        self.assertIn("The MCP `start_execution_review` tool serves the browser review on this machine unless `public=True` "
                      "asks for a public one", readme)
        self.assertIn("MCP 的 `start_execution_review` 默认只在本机提供浏览器审阅，加上 `public=True` 才公开",
                      (ROOT / "docs/manual.zh-CN.md").read_text(encoding="utf-8"))

    def test_the_documents_say_on_which_platforms_the_pinned_bundle_was_run(self):
        # Four archives are pinned; the documents say which of them were ever started, and that the check
        # script comes before a platform's first use as well as before the pin moves.
        from nanolize import codegraph_tool
        raw = (ROOT / "docs" / "structure-index.md").read_text(encoding="utf-8")
        table = raw[raw.index("| Platform | Was the pinned bundle run there? |"):].split("\n\n")[0].splitlines()[2:]
        rows = {cell.strip(): line for line in table for cell in line.split("|")[1].replace("`", "").split(",")}
        self.assertEqual(set(rows), set(codegraph_tool.PACKAGES))
        self.assertIn("Yes: the installation, and builds of the index on real projects.", rows["linux-arm64"])
        self.assertIn("By the manually started check of the pinned tool: a job of the repository's CI that somebody starts "
                      "by hand (`.github/workflows/codegraph-check.yml`)", rows["linux-x64"])
        self.assertIn("It was started once for this pin, on a hosted machine, and passed.", rows["linux-x64"])
        self.assertEqual(rows["darwin-arm64"], rows["darwin-x64"])
        self.assertIn("By the same check, once on each for this pin, on hosted machines; both passed.", rows["darwin-arm64"])
        self.assertIn("No real project was indexed on macOS.", rows["darwin-arm64"])
        for said in ("So run the check script before the first use of a platform on which the bundle was not run, as "
                     "well as before the pin moves to a new release, on each platform whose archive is listed: `python "
                     "scripts/verify_codegraph_integration.py --output /path/to/new-directory`",
                     "and start the manually started check of the pinned tool for Linux x86-64"):
            self.assertIn(said, self.guide)
        readme = " ".join((ROOT / "docs/manual.md").read_text(encoding="utf-8").split())
        self.assertIn("it is run by hand [before the pin moves](structure-index.md#how-the-pin-is-moved) and before a "
                      "platform's first use", readme)
        self.assertIn("The pinned bundle was run on Linux arm64 (the installation, and builds on real projects); on Linux "
                      "x86-64 and on macOS (arm64 and x86-64) it was run by the manually started check of the pinned tool "
                      "(a CI job that is started by hand), once on each for this pin, and on no real project", readme)
        chinese = (ROOT / "docs/manual.zh-CN.md").read_text(encoding="utf-8")
        for said in ("和某个平台第一次使用之前手工运行", "在 Linux arm64 上实际运行过（安装，以及在真实项目上建索引）",
                     "在 Linux x86-64 和 macOS（arm64 和 x86-64）上由“手动启动的固定工具核对”（一个要人手动启动的 CI 作业）各运行过一次",
                     "没有在真实项目上运行过"):
            self.assertIn(said, chinese)
        script = " ".join((ROOT / "scripts" / "verify_codegraph_integration.py").read_text(encoding="utf-8").split())
        self.assertIn("and before the first use of a platform on which the pinned bundle was not run", script)


class HostPreparationTextTests(unittest.TestCase):
    """What the skills tell a host about the input branch, a repository without tests, the test environment,
    the trial before the review, what is carried, the scheduler and a job's records, each held to the code by
    calling it: a tool's parameters and defaults, what a function answers for a small repository, the words of a
    refusal. (A sentence that is only searched for in a source file stays true to itself while the code moves
    on: within hours of the first version of these tests the conversion stopped writing on a user's branch and
    the environment tool got its modes, and every pin still passed.)"""

    @classmethod
    def setUpClass(cls):
        import subprocess
        import tempfile
        flat = lambda *parts: " ".join(ROOT.joinpath(*parts).read_text(encoding="utf-8").split())
        cls.skill = flat("skills", "nanolize-run", "SKILL.md")
        cls.entry = flat("skills", "nanolize", "SKILL.md")
        cls.simplify = flat("skills", "simplify-code", "SKILL.md")
        cls.readme = flat("docs/manual.md")
        cls.chinese = flat("docs/manual.zh-CN.md")
        # A small project on a branch of its user's: two capabilities, no tests.
        cls.directory = tempfile.TemporaryDirectory(prefix="nanolize-host-texts-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Path(cls.directory.name).resolve()
        cls.root = cls.base / "project"
        (cls.root / "pkg").mkdir(parents=True)
        (cls.root / "pkg" / "__init__.py").write_text("")
        (cls.root / "pkg" / "core.py").write_text("def add(a, b):\n    return a + b\n")
        (cls.root / "pkg" / "extra.py").write_text(
            "def twice(a):\n    return a * 2\n\n\ndef route(path='/get_worker_address'):\n    return path\n")
        (cls.root / "pyproject.toml").write_text(
            '[project]\nname = "pkg"\ndependencies = ["requests"]\n[project.optional-dependencies]\ngpu = ["torch"]\n')
        cls.git(cls.root, "init", "--quiet", "--initial-branch=main")
        cls.git(cls.root, "add", "--all")
        cls.git(cls.root, "commit", "--quiet", "-m", "A project without tests")
        cls.manifest = {"schema_version": 1, "name": "pkg", "goal": "Keep adding", "checks": [], "capabilities": [
            {"id": "core", "label": "Adding", "required": True, "paths": ["pkg/__init__.py", "pkg/core.py"],
             "surface": "internal", "interface": []},
            {"id": "extra", "label": "Doubling", "paths": ["pkg/extra.py"], "surface": "internal", "interface": []}]}

    @staticmethod
    def git(root, *arguments):
        import subprocess
        done = subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c",
                               "commit.gpgsign=false", *arguments], cwd=root, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    @staticmethod
    def page(name):
        """A reference page of the run skill, as it is written."""
        return (ROOT / "skills" / "nanolize-run" / "references" / name).read_text(encoding="utf-8")

    def blocks(self, heading):
        """The indented blocks of the section ``heading`` of the page on what a host writes, each as JSON
        (a block that shows fields of a manifest is read as the object that holds them)."""
        page = self.page("owner-checks.md")
        section = page[page.index("## " + heading):]
        section = section[:section.index("\n## ", 1)] if "\n## " in section[1:] else section
        found = []
        for block in re.findall(r"\n\n((?:    .+\n)+)", section):
            text = "\n".join(line[4:] for line in block.splitlines())
            found.append(json.loads(text if text.lstrip().startswith("[") else "{" + text + "}"))
        return found

    @staticmethod
    def one_leaf(files, inventory, **manifest):
        """The plan of a selection of one capability, ``core``, that owns ``files``, with the plan's ``inventory``
        ({file: its lines}) and what the manifest holds beside its checks: as much of a plan as the functions
        read that say for which leaves a job designs, and in which language. The capability is external by its
        host's declaration, with an entry in words: the manifest declares a contract, which is the kind of
        manifest whose Submit is asked what its test design lacks (execution.submission_refusals)."""
        declared = [{"id": "core", "surface": "external", "interface": ["What the capability does, in words."]}]
        return {"manifest": {"checks": [], "capabilities": declared, **manifest}, "checks": {"retained": []},
                "inventory": {name: {"lines": lines} for name, lines in inventory.items()},
                "capabilities": [{"id": "core", "files": files}], "selection": {"kept": ["core"]}}

    @classmethod
    def compiled_plans(cls):
        """({language: the plan of one leaf of its source that the job has a build shell for}, {language: the
        same leaf without one}), for C and C++, Rust and Go. A Rust crate and a Go module have their shell by
        the package file at the project's top, which the plan lists; for C and C++ the manifest names it."""
        shelled = {"rust": cls.one_leaf(["src/lib.rs"], {"Cargo.toml": 5, "src/lib.rs": 50}),
                   "go": cls.one_leaf(["uuid.go"], {"go.mod": 3, "uuid.go": 50}),
                   "cpp": cls.one_leaf(["src/a.c"], {"src/a.c": 50},
                                       build_shells={"cpp": {"kind": "sources", "sources": ["src/a.c"]}})}
        bare = {"rust": cls.one_leaf(["src/lib.rs"], {"src/lib.rs": 50}), "go": cls.one_leaf(["uuid.go"], {"uuid.go": 50}),
                "cpp": cls.one_leaf(["src/a.c"], {"src/a.c": 50})}
        return shelled, bare

    def test_the_input_branch_takes_every_commit_and_the_users_branch_and_checkout_stay_as_they_were(self):
        import inspect
        from nanolize import graph_contract, input_branch, mcp_server
        state = self.base / "state"
        before = (self.git(self.root, "rev-parse", "HEAD"), self.git(self.root, "status", "--porcelain", "--ignored"))
        opened = input_branch.input_branch(self.root, state)
        # The skill's first call of stage 01, and what it answers: a branch of nanolize's own, in a worktree under
        # the state root, whose path is the repository of the run. A second call answers the same worktree.
        self.assertEqual(list(inspect.signature(mcp_server.open_input_branch).parameters), ["path", "state_root", "commit", "message"])
        self.assertIn("call `open_input_branch(path=<the user's folder>, state_root=<the state root>)`: it makes the branch "
                      "`nanolize/input-<id>` from the commit that is checked out, in a second worktree of the repository "
                      "under the state root, and answers that worktree's `path`. **That `path` is the repository of every "
                      "later call and command of this run**", self.skill)
        self.assertEqual(opened["status"], "created")
        self.assertRegex(opened["branch"], r"^nanolize/input-[0-9a-f]{8}$")
        self.assertTrue(input_branch.is_input(opened["branch"]))
        self.assertTrue(Path(opened["path"]).is_relative_to(state / "input"))
        self.assertEqual((opened["base_branch"], opened["base_commit"]), ("main", before[0]))
        again = input_branch.input_branch(self.root, state)
        self.assertEqual((again["status"], again["path"]), ("existing", opened["path"]))
        self.assertIn("A second call answers the same worktree (`status` `existing`)", self.skill)
        # A test file the user asked for is written in the worktree and committed there with the same tool; the
        # same call on the user's own branch is refused.
        worktree = Path(opened["path"])
        (worktree / "tests").mkdir()
        (worktree / "tests" / "test_core.py").write_text("from pkg.core import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n")
        done = input_branch.input_branch(worktree, commit=["tests/test_core.py"], message="Add a test the user asked for")
        self.assertEqual((done["status"], done["commit"]["committed"], done["commit"]["branch"]),
                         ("current", ["tests/test_core.py"], opened["branch"]))
        self.assertIn(done["commit"]["commit_identity"], ("owner", "nanolize", "mixed"))
        for value in ("`owner`", "`nanolize`", "`mixed`", "`commit_author`", "`commit_committer`"):
            self.assertIn(value, self.skill)
        with self.assertRaisesRegex(ValueError, "nanolize commits only on an input branch of its own"):
            input_branch.commit_files(self.root, ["pkg/core.py"])
        self.assertIn("it commits exactly those files on the input branch, and refuses on any other branch", self.skill)
        # Nothing of the user's changed: not the commit of their branch, not a file of their checkout.
        self.assertEqual((self.git(self.root, "rev-parse", "main"), self.git(self.root, "status", "--porcelain", "--ignored")), before)
        self.assertIn("nanolize writes nothing into the user's checkout and commits nothing on their branch", self.skill)
        # After the run the user finds the files as the Finish section and the README say: by the branch's log,
        # and by a checkout of the paths from it.
        self.assertEqual(self.git(self.root, "log", "--format=%s", "main.." + opened["branch"]), "Add a test the user asked for")
        for said in ("`git log nanolize/input-<id>` shows the commits, `git checkout nanolize/input-<id> -- <paths>` takes "
                     "the files into their checkout", "Their own branch has no new commit."):
            self.assertIn(said, self.skill)
        self.assertIn("(`git log nanolize/input-<id>`, `git checkout nanolize/input-<id> -- tests`)", self.readme)
        self.assertIn("（`git log nanolize/input-<id>`、`git checkout nanolize/input-<id> -- tests`）", self.chinese)
        clone = self.base / "clone"
        self.git(self.base, "clone", "--quiet", "--branch", "main", str(self.root), str(clone))
        self.git(clone, "checkout", "origin/" + opened["branch"], "--", "tests")
        self.assertTrue((clone / "tests" / "test_core.py").is_file())
        # A checkout that differs from its commit gets no input branch: the tool names the files, and the host stops.
        (self.root / "pkg" / "core.py").write_text("def add(a, b):\n    return b + a\n")
        try:
            with self.assertRaisesRegex(ValueError, r"Tracked files of the checkout differ from its commit \(pkg/core.py\)"):
                input_branch.open_input(self.root, self.base / "other-state")
        finally:
            self.git(self.root, "checkout", "--", "pkg/core.py")
        self.assertIn("The call is refused, with nothing made, where a tracked file of the user's folder differs from its "
                      "commit or a source, test or dependency file there is in no commit", self.skill)
        # A conversion on the user's branch recovers nothing and says which tool to call: the skill tells the host
        # never to go on with such a manifest.
        self.assertIn("open_input_branch", graph_contract.OWNER_BRANCH % "main")
        self.assertIn("Do not go on with that manifest: convert again with the `path` of the input worktree", self.skill)
        for said in ("`open_input_branch(path=<folder>, state_root=<the state root>)` is the first call of stage 01",):
            self.assertIn(said, self.entry)
        self.assertIn("`nanolize input-branch ORIGINAL --state-root STATE` (MCP: `open_input_branch`)", self.simplify)

    def test_proposed_names_the_receipts_input_branch_and_the_end_of_the_worktree_are_what_the_code_gives(self):
        import inspect
        from nanolize import capabilities, execution, graph_contract, input_branch, mcp_server, run_reset
        from nanolize.operations import OPERATIONS
        owned = " ".join(self.page("owner-checks.md").split())
        # A run's working root as the skill lays it out, so that a reset finds what the run made.
        working = self.base / "nanolize-runs" / self.root.name
        (working / "notes").mkdir(parents=True)
        opened = input_branch.input_branch(self.root, working / "state")
        worktree = Path(opened["path"])
        # Nothing shows what this package's users rely on (no test, no __all__): the conversion proposes the names
        # its modules define and writes none of them; asked to accept them, it marks the capabilities.
        self.assertIn("accept_proposed", inspect.signature(mcp_server.propose_contract).parameters)
        manifest = {**self.manifest, "capabilities": [{key: value for key, value in node.items()
                                                       if key not in ("surface", "interface")}
                                                      for node in self.manifest["capabilities"]]}
        (working / "notes" / "manifest.json").write_text(json.dumps(manifest))

        def converted(name, **given):
            report = mcp_server.propose_contract(str(worktree), manifest_path=str(working / "notes" / "manifest.json"),
                                                 output_path=str(working / "notes" / name), **given)
            return report, json.loads((working / "notes" / name).read_text())
        report, plain = converted("contract.json")
        proposal = report["proposed_without_evidence"]
        self.assertEqual({key: proposal[key] for key in ("packages", "entries", "left_out", "accepted")},
                         {"packages": ["pkg"], "entries": 3, "left_out": 0, "accepted": False})
        self.assertEqual(sorted(proposal["capabilities"]), ["core", "extra"])
        self.assertIn("Helper functions may be among them", proposal["note"])
        self.assertEqual({node.get("surface") for node in plain["capabilities"]}, {"internal"})
        config = {"check_validation": None, "runner_argv": ["codex", "exec", "-"]}
        refused = execution.submission_refusals(config, capabilities.plan_capabilities(worktree, plain, scope_preset="all"))
        self.assertIn("proposed_without_evidence", " ".join(refused))  # the refusal names where the names are
        self.assertEqual((proposal["accepted_capabilities"], proposal["accepted_entries"]), ([], 0))
        report, accepted = converted("contract-accepted.json", accept_proposed=True)
        told = report["proposed_without_evidence"]
        self.assertEqual((told["accepted"], told["accepted_capabilities"], told["accepted_entries"]),
                         (True, ["core", "extra"], 3))
        self.assertEqual([(node["surface"], node["interface_proposed"]) for node in accepted["capabilities"]],
                         [("external", True)] * 2)
        # The manifest the conversion wrote takes the proposal as well as the one it started from.
        again = mcp_server.propose_contract(str(worktree), manifest_path=str(working / "notes" / "contract.json"),
                                            output_path=str(working / "notes" / "contract-accepted-2.json"),
                                            accept_proposed=True)["proposed_without_evidence"]
        self.assertEqual((again["accepted"], again["accepted_entries"]), (True, 3))
        plan = capabilities.plan_capabilities(worktree, accepted, scope_preset="all")
        self.assertEqual(graph_contract.proposed_contracts(plan), ["core", "extra"])
        self.assertIn("is a proposal without evidence (interface_proposed)", graph_contract.notice(plan))
        # The notice names every such capability, also one the opening selection leaves out, and says which.
        self.assertIn("core, extra (of which the selection this plan opens with leaves out extra)",
                      graph_contract.notice(capabilities.plan_capabilities(worktree, accepted)))
        for said in ("from either manifest, which marks those capabilities `interface_proposed`; in that report `accepted` "
                     "is true only where entries were written (`\"accepted_capabilities\"`, `accepted_entries`)",
                     "no name of the listed `packages` got an entry by evidence"):
            self.assertIn(said, self.skill)
        for said in ("also those the opening selection leaves out (said apart: a user who selects all features submits them)",
                     "names of `setup.py`, test modules, `docs/conf.py`, examples and scripts never are",
                     "With `entries` 0 and `left_out` above 0 the project has more capabilities than the proposal has room "
                     "for"):
            self.assertIn(said, owned)
        # What is private beside a job that runs from the worktree: the folder its user started in and the
        # repository's Git directory.
        from nanolize import codex_boundary
        private = codex_boundary.private_paths({"root": str(worktree)})
        self.assertLessEqual({str(self.root), str(self.root / ".git")}, set(private))
        self.assertIn("The folder the user started in and the repository's Git directory are private to the job, as the "
                      "worktree is: no author's session reads them and no check sees them.", self.skill)
        # A state inside the repository is refused, with the place to use.
        with self.assertRaisesRegex(ValueError, "The state directory must be outside the repository"):
            input_branch.input_branch(self.root, self.root / "state")
        self.assertFalse((self.root / "state").exists())
        self.assertIn("The state has to lie outside the repository, not only outside the folder", self.entry)
        # As the skill starts the review of a repository without tests (check_validation with a test_template):
        # the accepted names are leaves the design writes tests for. A review without a leaf test policy would
        # design none, and with no check either its Submit is refused for that (review G-17).
        import sys
        from nanolize.leaf_test_validity import validate_policy
        designing = validate_policy({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                                "--junitxml={junit_path}"], "env": {}}})
        self.assertEqual(execution.submission_refusals({**config, "check_validation": designing}, plan), [])
        for policy in (None, validate_policy({"design": False})):
            self.assertIn("because the review has no leaf test policy or its policy turns the test design off",
                          " ".join(execution.submission_refusals({**config, "check_validation": policy}, plan)))
        self.assertIn("among them one without a check in a review without a leaf test policy or with the design off",
                      self.skill)
        self.assertIn("no test is designed for it, because the review has no leaf test policy",
                      " ".join(execution.submission_refusals(config, plan)))
        self.assertEqual(graph_contract.MAX_PROPOSED_ENTRIES, 400)
        for said in ("Otherwise accept the list: `propose_contract` again with `accept_proposed=true` and a new "
                     "`output_path`, from either manifest",
                     "An unattended run accepts it without asking where the repository has no tests and nothing shows a "
                     "public surface, and says in the result that the contract was proposed without evidence and that "
                     "helper functions may have entered it."):
            self.assertIn(said, self.skill)
        for said in ("`packages`, `capabilities`, `entries` (how many), `left_out` (how many more for want of room; 400 are "
                     "listed at most), `accepted`, `accepted_capabilities`, `accepted_entries` and a `note`",
                     'Its capabilities are external and carry `"interface_proposed": true`',
                     "Never accept the list only to get past a refused Submit while a narrower documented API is at hand."):
            self.assertIn(said, owned)
        # What the receipt of a review says of the input branch is what this function answers for the worktree,
        # and nothing for a folder that is on no input branch.
        (worktree / "tests").mkdir()
        (worktree / "tests" / "test_extra.py").write_text("from pkg.extra import twice\n\n\ndef test_twice():\n    assert twice(2) == 4\n")
        input_branch.input_branch(worktree, commit=["tests/test_extra.py"], message="Add a test")
        described = input_branch.describe(worktree)
        self.assertEqual({key: described[key] for key in ("branch", "base_branch", "commits", "files", "files_total")},
                         {"branch": opened["branch"], "base_branch": "main", "commits": 1, "files": ["tests/test_extra.py"],
                          "files_total": 1})
        self.assertEqual((input_branch.MAX_FILES_TOLD, input_branch.describe(self.root)), (200, None))
        self.assertIn("input_branch in the receipt, when present", " ".join(mcp_server.start_execution_review.__doc__.split()))
        for name in ("`branch`", "`worktree`", "`head`", "`base_commit`", "`base_branch`", "`repository`", "`commits`",
                     "`files`", "`files_total`"):
            self.assertIn(name, self.skill[self.skill.index("- `input_branch`: the review runs from"):][:500], name)
        self.assertIn("Where it is absent although you opened an input branch, the review was started on the wrong path",
                      self.skill)
        # A reset of the repository would delete the input branch with the tests on it, and names the commit it
        # is at (review G-11); the close keeps it. give_up is for a run that was given up (review G-8).
        self.assertEqual([(item["branch"], item["commit"]) for item in run_reset.plan_reset(self.root)["input_branches"]],
                         [(opened["branch"], described["head"])])
        self.assertEqual(list(inspect.signature(mcp_server.close_input_branch).parameters),
                         ["path", "state_root", "delete_branch", "force", "give_up"])
        self.assertEqual([parameter.default for parameter in
                          inspect.signature(mcp_server.close_input_branch).parameters.values()][2:], [False, False, False])
        self.assertTrue(OPERATIONS["close_input_branch"]["annotations"]["destructiveHint"])
        (worktree / "scratch.txt").write_text("in no commit\n")
        with self.assertRaisesRegex(ValueError, r"holds changes or files that are in no commit \(scratch.txt\)"):
            input_branch.close_input(worktree)
        (worktree / "scratch.txt").unlink()
        closed = input_branch.close_input(worktree)
        self.assertEqual((closed["status"], closed["worktree_removed"], closed["branch_deleted"], worktree.exists()),
                         ("closed", True, False, False))
        # After the close a reset still finds the run's branch, with the commit it is at.
        self.assertEqual([(item["branch"], item["commit"]) for item in run_reset.plan_reset(self.root)["input_branches"]],
                         [(opened["branch"], described["head"])])
        self.assertIn("in_use", mcp_server.open_input_branch.__doc__)
        self.assertEqual(self.git(self.root, "log", "--format=%s", "main.." + opened["branch"]), "Add a test")
        for said in ("`close_input_branch(path=<the worktree>)` removes the input worktree and keeps the branch, with what "
                     "was committed on it.",
                     "Call it when the user asks for the worktree to go, or asks you to stop the run's page and review, "
                     "after `stop_execution_review`; otherwise leave it, and say in your summary that it is still there "
                     "and which call removes it.",
                     "Pass `delete_branch=True` only when the user asked for the branch to go, `force=True` only when "
                     "they said that what lies uncommitted in the worktree may be deleted, and `give_up=True` only when "
                     "they said that the run is given up: it lets go of a job that has ended and could still be resumed, "
                     "never of one that runs or has resources to release.",
                     "A reset of the repository (`nanolize reset`) is another matter: it removes the run's input worktrees "
                     "and input branches with the test files committed on them",
                     "Its dry run and its result name each branch with the commit it was at and, where no other branch "
                     "holds that commit, the command that brings it back",
                     "where the answer has `in_use`, a job runs from it, and a `commit` there is refused until the job has "
                     "ended"):
            self.assertIn(said, self.skill)
        self.assertIn("--close removes the worktree and keeps the branch", self.readme)
        self.assertIn("加 --close 移除工作树、保留分支", self.chinese)

    def test_a_repository_without_tests_stops_no_run_and_its_refusals_are_those_the_code_gives(self):
        import sys
        from nanolize import capabilities, execution, leaf_test_validity, test_environment
        # The prerequisite is committed source: a host that read "source and tests committed" stopped before stage 01.
        for name, text in (("entry", self.entry), ("run", self.skill), ("README", self.readme)):
            self.assertNotIn("source and tests committed", text, name)
        self.assertNotIn("源码与测试已提交", self.chinese)
        self.assertIn("It must be a Git checkout with its source committed, and its tests where it has any, and no "
                      "uncommitted changes.", self.entry)
        self.assertIn("A folder without tests is none of these and no reason to stop or to ask, with `unattended=on` "
                      "or without", self.entry)
        self.assertIn("**A repository without tests** is no reason to stop or to ask, attended or not", self.skill)
        # The job designs the tests by itself, and the proposal adds pytest where the repository declares no test
        # dependency: the host adds nothing and writes no test file.
        policy = leaf_test_validity.validate_policy({"strict": False})
        self.assertIs(policy["design"], True)
        proposal = test_environment.propose_test_environment(self.root)
        self.assertIn("pytest", proposal["suggested_requirements"])
        self.assertTrue(any("pytest" in note for note in proposal["notes"]))
        self.assertIn("The environment holds the project's runtime dependencies and `pytest`, which the proposal adds by "
                      "itself then (its `notes` say so)", self.skill)
        self.assertIn("*You write no test file.* A small check of your own is a command in the manifest", self.skill)
        # What a Submit of such a repository is refused for, as the paragraph says it: a selection whose
        # capabilities are all internal and that keeps no check, and a review without a command for a designed
        # test file. With public entries and a template nothing is refused.
        config = {"check_validation": policy, "runner_argv": ["codex", "exec", "-"]}
        internal = capabilities.plan_capabilities(self.root, self.manifest, scope_preset="all")
        told = execution.submission_refusals(config, internal)
        self.assertEqual(len(told), 2)
        self.assertIn("so give check_validation test_template", told[0])
        self.assertIn("Nothing would verify a rewrite of this selection: it retains no check", told[1])
        external = json.loads(json.dumps(self.manifest))
        external["capabilities"][0].update(surface="external", interface=["Public callable pkg.core.add(a, b)"])
        entries = capabilities.plan_capabilities(self.root, external, scope_preset="all")
        self.assertEqual(len(execution.submission_refusals(config, entries)), 1)
        template = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "env": {}}
        configured = {**config, "check_validation": leaf_test_validity.validate_policy({"strict": False, "test_template": template})}
        self.assertEqual(execution.submission_refusals(configured, entries), [])
        for said in ("Where nothing does, its report proposes the public names of the package "
                     "(`\"proposed_without_evidence\"`): step 4 says when you write the documented entries yourself and "
                     "when you accept the list. A selection with no check and no external leaf could verify nothing: its "
                     "Submit is refused.",
                     "a Submit without it is refused. The review's receipt says both refusals when it starts "
                     "(`submit_refusals`, stage 02)",
                     "Missing tests are no such need: the job designs them",
                     "A repository without tests needs none and is no reason to stop"):
            self.assertIn(said, self.skill)
        self.assertIn("ask before adding characterization checks, which go to the input branch as well and which a folder "
                      "without tests does not call for", self.entry)
        self.assertIn("write no test file for such a job, also where the repository has no tests at all", self.simplify)

    def test_what_step_6_says_of_the_designed_tests_of_a_node_project_is_what_a_job_does(self):
        import sys
        import tempfile
        from nanolize import ecosystems, execution, leaf_test_design, node_environment
        from nanolize.leaf_test_validity import validate_policy
        # Before, step 6 said "A Node project's designed tests are vitest files" and had the host pass vitest's
        # template "where no retained check starts vitest": in a project of Jest that template stood before the
        # command the job takes from the Jest check and named a runner that is not installed, in a project with
        # neither runner it promised tests nobody could design, and with a Python file in the selection the
        # review it described was refused.
        for gone in ("A Node project's designed tests are vitest files", "Where no retained check starts vitest, pass one"):
            self.assertNotIn(gone, self.skill)
        node = ecosystems.get(ecosystems.NODE)
        vitest, jest = ({**form, "argv": list(form["argv"])} for form in (node.designed_test, node.designed_alternatives[0]))
        self.assertEqual((vitest["runner"], jest["runner"]), ("vitest", "jest"))
        # The two templates are written as the table of ecosystems has them, once: the command a job takes from a
        # retained check ends in the same words, which the passage says instead of writing each a second time.
        for form in (vitest, jest):
            self.assertEqual(self.skill.count('"argv": ' + json.dumps(form["argv"])), 1, form["runner"])
            self.assertNotIn("`" + " ".join(form["argv"]) + "`", self.skill, form["runner"])
        self.assertIn("then the runner's own words as the templates below have them, with that check's `env` and timeout",
                      self.skill)
        with tempfile.TemporaryDirectory() as directory:
            installed = Path(directory).resolve() / "node_modules"
            (installed / "jest" / "bin").mkdir(parents=True)
            (installed / "jest" / "bin" / "jest.js").write_text("")
            lent = [{"path": "node_modules", "directory": str(installed)}]
            table = node_environment.RUNNERS["jest"]  # the check a receipt proposes for a test script that starts Jest
            check = {"name": "jest", "argv": ["node", table["entry"], *table["once"], *table["report"]],
                     "env": {"PATH": "/env/bin"}, "timeout": 600}
            nodes = [{"id": "core", "files": ["src/core.js"]}, {"id": "tool", "files": ["scripts/build.py"]}]
            plan = {"manifest": {"checks": [check], "dependency_directories": lent}, "checks": {"retained": [{"name": "jest"}]},
                    "capabilities": nodes, "selection": {"kept": ["core"]}}
            config = {"runner_argv": ["codex", "exec", "-"]}
            # "needs no `test_template`, and you pass none": the job's command is Jest's, with the check's env and
            # timeout, and its runner is there. A template of the host's stands in its place, and vitest's names a
            # runner that is not installed: the design step then ends before a designer is asked.
            taken = execution._test_template(plan)
            self.assertEqual((taken["argv"], taken["env"], taken["timeout"]), (jest["argv"], {"PATH": "/env/bin"}, 600))
            self.assertIsNone(leaf_test_design.runner_absent(taken, directory, lent))
            given = validate_policy({"test_template": {"argv": vitest["argv"], "env": {}}})
            self.assertEqual(execution._test_template(plan, given)["argv"], vitest["argv"])
            absent = leaf_test_design.runner_absent(execution._test_template(plan, given), directory, lent)
            self.assertEqual((absent["runner"], leaf_test_design.RUNNER_ABSENT), ("vitest", "test_runner_not_installed"))
            # Jest's template, where no retained check starts a runner: taken as a command for Jest files.
            own = validate_policy({"test_template": {"argv": jest["argv"], "env": {}}})
            bare = {**plan, "manifest": {"checks": [], "dependency_directories": lent}, "checks": {"retained": []}}
            self.assertEqual(leaf_test_design.form_of(execution._test_template(bare, own))["runner"], "jest")
            self.assertIsNone(leaf_test_design.runner_absent(execution._test_template(bare, own), directory, lent))
            # "Without a command the Submit is not refused."
            self.assertIsNone(execution._test_template(bare))
            self.assertIsNone(execution._unconfigured_leaf_steps(config, bare, validate_policy({"strict": False})))
            # A capability of Python source alone in the selection (a build script kept as a capability of its
            # own). A leaf is asked for tests of its own language: the script's capability for pytest files, and
            # for the want of a pytest command the Submit is refused in the words of pytest's form; the leaf of
            # modules keeps the Jest check's command beside the one command, and its modules are knocked out.
            # Each template asks the leaves of its own language: Jest's the leaf of modules alone, pytest's the
            # script's capability, beside which the leaf of modules is asked with the command of its check.
            # (Before the design went leaf by leaf such a selection was a Python job: no command from the Jest
            # check, no module knocked out, and with pytest's template the script's capability alone was asked.)
            from nanolize.leaf_test_validity import es_knocked, leaf_languages
            plain = validate_policy({"strict": False})
            mixed = {**plan, "selection": {"kept": ["core", "tool"]}}
            self.assertEqual(leaf_languages(mixed), {"core": "node", "tool": "python"})
            self.assertIsNone(execution._test_template(mixed))
            refusal = execution._unconfigured_leaf_steps(config, mixed, plain)
            self.assertIn("the selection retains no pytest check, so give check_validation test_template", refusal)
            self.assertIsNone(execution._unconfigured_leaf_steps(config, mixed, own))
            self.assertEqual(execution._asked_by_design(mixed, own), {"core"})
            python = validate_policy({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                                 "--junitxml={junit_path}"], "env": {}}})
            self.assertIsNone(execution._unconfigured_leaf_steps(config, mixed, python))
            self.assertEqual(execution._asked_by_design(mixed, python), {"core", "tool"})
            beside = execution._own_templates(mixed, python)["core"]
            self.assertEqual((beside["argv"], beside["env"], beside["timeout"]), (jest["argv"], {"PATH": "/env/bin"}, 600))
            inventory = {"inventory": ["scripts/build.py", "src/core.js"]}
            self.assertEqual((es_knocked({**plan, **inventory}), es_knocked({**mixed, **inventory})), (True, True))
            self.assertEqual((es_knocked({**mixed, **inventory}, "core"), es_knocked({**mixed, **inventory}, "tool")),
                             (True, False))
            # The script beside the modules of one leaf, under a tenth of the leaf's own source: the leaf stays
            # one of modules and takes the Jest check's command, so nothing is refused and there is nothing to
            # pass. (Before, this selection too was refused for a pytest command.)
            script = {**plan, "capabilities": [{"id": "core", "files": ["src/core.js", "scripts/gen.py"]}],
                      "inventory": {"src/core.js": {"lines": 200}, "scripts/gen.py": {"lines": 10}}}
            self.assertEqual(leaf_languages(script), {"core": "node"})
            self.assertIsNone(execution._unconfigured_leaf_steps(config, script, plain))
            self.assertEqual(execution._asked_by_design(script, plain), {"core"})
            self.assertTrue(es_knocked(script, "core"))
            # A tenth or more of it Python: the leaf is Python's and the Submit is refused as above. With the
            # project's own template it is not refused, and that leaf gets no designer.
            tenth = {**script, "inventory": {"src/core.js": {"lines": 90}, "scripts/gen.py": {"lines": 10}}}
            self.assertEqual(leaf_languages(tenth), {"core": "python"})
            self.assertIn("so give check_validation test_template", execution._unconfigured_leaf_steps(config, tenth, plain))
            self.assertIsNone(execution._unconfigured_leaf_steps(config, tenth, own))
            self.assertEqual(execution._asked_by_design(tenth, own), set())
            # And where no retained check starts either runner the leaf with the script gets no command of its
            # own: refused as above, and asked with the project's own template where the host passes it.
            lone = {**script, "manifest": {"checks": [], "dependency_directories": lent}, "checks": {"retained": []}}
            self.assertIn("so give check_validation test_template", execution._unconfigured_leaf_steps(config, lone, plain))
            self.assertIsNone(execution._unconfigured_leaf_steps(config, lone, own))
            self.assertEqual(execution._asked_by_design(lone, own), {"core"})
            # "A Node environment holds what the lock file names": it takes no addition.
            with self.assertRaisesRegex(ValueError, "takes no addition"):
                node_environment.request(directory, Path(directory) / "env", "add", None, None, None, 60, None, None)
        for said in ("That command and its fallback are for a selection with Python source. A leaf is asked for test files of "
                     "its own language.",
                     "its designed tests are vitest files or Jest files. The job takes the command for one of them from the "
                     "first retained check, in the manifest's order, that starts vitest or Jest",
                     "So a manifest that keeps a check of the receipt's vitest or Jest form needs no `test_template`, and you "
                     "pass none, unless the trial of step 11 asks for one",
                     "(`designed_tests`): a template of yours stands in the place of the job's command, and vitest's form in "
                     "a project of Jest names a runner that is not installed.",
                     # What the trial says of a template of the host's is said where the trial is, in step 11.
                     "where you give `check_validation` a `test_template`, the job runs its designed files with yours, and "
                     "the answer says nothing of it",
                     "Where no retained check starts either runner (the project has no tests, or another runner or a script "
                     "of its own runs them), pass the template of the runner that is installed",
                     "where the file is missing its design ends before a designer is asked (`test_runner_not_installed`), "
                     "which nothing says before the Submit",
                     "Where neither runner is installed, no test can be designed for this project's leaves of TypeScript "
                     "and JavaScript source, and nothing of the run "
                     "adds a runner: a Node environment holds what the lock file names, and no recipe installs dependencies. "
                     "Pass no `test_template` then, and tell the user before the Submit",
                     "Without a command the Submit is not refused, unless a capability the selection keeps owns a Python "
                     "file (the next paragraph): the review's readiness says `design_not_available`",
                     # Both at once (no runner, and a kept Python file): before, two sentences said "not refused"
                     # where the job refuses, and the third named a template of a runner that is not there.
                     "Where such a project has neither runner installed, it has no template of its own to pass: pass "
                     "pytest's (only the capabilities with Python source then get a designer) or, where the selection "
                     "retains a check and performance acceptance is off, turn the design off (`check_validation` with "
                     "`design` false), and say which.",
                     # A kept Python file, as the assertions above have it leaf by leaf.
                     "each leaf is still asked for tests of its own language, and the modules of a leaf of TypeScript or "
                     "JavaScript source are knocked out as they are in a Node project.",
                     "A leaf of TypeScript or JavaScript modules with a Python script beside them stays such a leaf while "
                     "Python is less than a tenth of its own source. Where a retained check starts vitest or Jest, the job "
                     "takes that check's command for the leaves of such source, beside its one command for pytest files.",
                     "A capability with a Python file that gets no such command of its own is asked for pytest files, for "
                     "example one that is Python's by its own source (the script alone, or Python for a tenth or more of "
                     "it), and any one where no retained check starts either runner. For it, without a retained pytest "
                     "check and without a `test_template`, the Submit is refused (`submit_refusals`, in the words of "
                     "pytest's form).",
                     "A `test_template` is the job's one command, and it asks the leaves of its own language alone: "
                     "pytest's the capabilities with Python source (the leaves of TypeScript and JavaScript source keep "
                     "the command of their retained check beside it), vitest's or Jest's the TypeScript and JavaScript "
                     "ones.",
                     # Both ways on from the refusal, each with its condition: with pytest's template the leaf of
                     # modules keeps its check's command (both asked, above), with the project's own the script's
                     # capability gets no designer.
                     "So where the Submit of a TypeScript or JavaScript project is refused for such a script, pass "
                     "pytest's template where a retained check starts vitest or Jest and the test environment has a "
                     "python with pytest: each kind of leaf then gets its designer. Else pass the template of the "
                     "project's own runner, vitest's or Jest's as above, also where a retained check starts it: the "
                     "Submit is then not refused, and the capability that is Python's gets no designer and counts by the "
                     "checks the manifest maps to it.",
                     "and that a selection without that capability is not refused and needs no template, which is the "
                     "user's choice on the page.",
                     "for a Node project the vitest or Jest that the project itself depends on. A Node project that depends "
                     "on neither gets no designed test for its leaves of TypeScript and JavaScript source: go on all the same",
                     # The item of the section on a repository without tests says of which selection that holds and
                     # leaves the choice of the template to step 6, which has all three cases.
                     "That is a selection with Python source. One of TypeScript or JavaScript source alone is not refused "
                     "for the template, and step 6 says which to pass."):
            self.assertIn(said, self.skill)
        for said in ("the job designs its tests where a test runner for them is installed or, for C, C++, Rust and Go source, "
                     "where it has a build shell, and you write none",
                     "who run vitest or Jest with it",
                     "and you write none ([nanolize-run](../nanolize-run/SKILL.md), **A repository without tests**, says "
                     "which runner, and which step tells when the manifest names a build shell)."):
            self.assertIn(said, self.entry)
        # The commands no longer stand above as lines, so nothing points at a form "above": the template follows
        # its sentence, and the paragraph on a kept Python file points to the templates.
        for said in ("pass the template of the runner that is installed: for vitest `check_validation=",
                     "pass the template of the project's own runner, vitest's or Jest's as above, also where a retained "
                     "check starts it"):
            self.assertIn(said, self.skill)
        for gone in ("in its form above", "vitest's or Jest's in the form above"):
            self.assertNotIn(gone, self.skill)

    def test_a_job_also_designs_for_a_compiled_leaf_whose_tests_are_valid_only_without_knockout_evidence(self):
        import tempfile
        from unittest.mock import patch
        from nanolize import execution, leaf_test_design, leaf_test_validity
        # For which leaves a job designs is said in one wording in the four texts a host reads it in: the selected
        # leaves still without a valid test, and the leaves of C, C++, Rust and Go source that it has a build
        # shell for and whose tests are valid only without knockout evidence. Before, the page on capabilities
        # and step 6 named the first kind alone, so a host that read them concluded that a Go, Rust or C project
        # whose own checks pass gets no design step, and it gets one; the workflow's row said "whose checks have
        # no knockout evidence", and step 0 described such a leaf without those words.
        unevidenced = "whose tests are valid only without knockout evidence"
        means = ("own checks pass, and no knockout of its code can be shown under them, or only the weaker one, of a "
                 "product that a preparation builds")
        page = " ".join((ROOT / "skills" / "simplify-code" / "references" / "capabilities.md").read_text(
            encoding="utf-8").split())
        row = next(stage for stage in json.loads((ROOT / "src" / "nanolize" / "assets" / "workflow.json").read_text(
            encoding="utf-8"))["stages"] if stage["id"] == "freeze")
        step_0 = self.skill[self.skill.index(" **Designed tests for C/C++, Rust and Go.** Once the job has a build shell"):
                            self.skill.index(" 1. `discover_evidence(path, store_dir=")]
        step_6 = self.skill[self.skill.index(" 6. **Leaf tests (on by default).**"):
                            self.skill.index(" 7. `task_doctor` for explicit prerequisites.")]
        for name, text, said in (
                ("the page", page,
                 "a build shell for it), and for the leaves of C, C++, Rust and Go source that it has a build shell for "
                 "and " + unevidenced + " (the leaf's " + means + ": such a leaf gets a designer once, and its own "
                 "checks keep counting; the same policy turns this design off too), keeping only valid ones"),
                ("step 6", step_6,
                 "While freezing, each job designs tests for selected leaves still without a valid test, and for the "
                 "leaves of C, C++, Rust and Go source that it has a build shell for and " + unevidenced + " (step 0 "
                 "says which leaves those are and what their design costs), committing the accepted ones on its own "
                 "branch"),
                ("step 0", step_0,
                 "a leaf of these languages " + unevidenced + " (its " + means + ") gets a designer once. So the "
                 "freeze of such a job has a design step"),
                ("the workflow's row", row["condition"],
                 "the job designs tests for selected leaves without a valid one (and, for leaves of C/C++, Rust and "
                 "Go source it has a build shell for, for those " + unevidenced + ") and captures the baseline again "
                 "with them")):
            self.assertIn(said, text, name)
        # The row is what the workflow's tables print, in the skill and in both manuals, in both languages.
        self.assertIn("叶节点中测试有效但没有敲除证据的那些）设计测试", row["condition_zh"])
        for text, cell in ((self.simplify, row["condition"]), (self.readme, row["condition"]),
                           (self.chinese, row["condition_zh"])):
            self.assertIn("| " + cell + " |", text)
        for text in (page, self.skill, self.simplify, self.readme, row["condition"]):
            self.assertNotIn("whose checks have no knockout evidence", text)
        self.assertNotIn("检查缺少敲除证据", row["condition_zh"] + self.chinese)
        # On the page two things stood wider than the function that names the targets. The policy `design` stood
        # inside the parenthesis of the first kind alone, and it turns both kinds off. And "has a build shell for"
        # stood without the pointer step 6 has: the shell is needed and is not enough, a designer of the leaf's
        # language has to be started, and the trial before the review says for which leaves one is.
        self.assertNotIn("and its own checks keep counting), keeping only", page)
        enough = ("The shell is needed and is not enough for a designer of a leaf's language to be started: the trial "
                  "before the review says for which leaves one is ([nanolize-run](../../nanolize-run/SKILL.md), stage 01, "
                  "step 11: `designed_tests.compiled`).")
        self.assertEqual(page.count(enough), 1)
        self.assertTrue(ROOT.joinpath("skills", "simplify-code", "references", "../../nanolize-run/SKILL.md").is_file())
        self.assertIn("`designed_tests.compiled` (only where the selection holds leaves of C, C++, Rust or Go source): for "
                      "each such language its `leaves` and whether a job will design for them.",
                      self.skill[self.skill.index(" 11. **Try the checks before the review.**"):self.skill.index("## Stage 02")])
        # What the step costs is said where it was, in step 0 alone.
        self.assertEqual((step_0.count("google/uuid: 35 minutes"), self.skill.count("google/uuid"), page.count("google/uuid")),
                         (1, 1, 0))
        # The function that says whom a design call gives a designer, asked with the smallest baseline record
        # it takes: the leaf has its valid tests, and one of the two findings names it. "No knockout of its code
        # can be shown under them" is the first finding, "only the weaker one" the second.
        self.assertEqual(execution.UNEVIDENCED_FINDINGS,
                         ("selected_leaf_knockout_not_assessable", "selected_leaf_validated_by_withheld_product"))
        shelled, bare = self.compiled_plans()
        design = {"check_validation": leaf_test_validity.validate_policy({"strict": False})}

        def valid(*findings):
            return {"missing": [], "why_missing": {}, "valid": ["core"],
                    "warnings": [{"code": code, "capabilities": ["core"], "detail": "."} for code in findings]}

        def targets(plan, coverage, config=design):
            known = {**plan, "manifest": {**plan["manifest"], "knowledge": {}}}  # a job designs with a knowledge library
            found = execution.design_targets(config, directory, known, {"leaf_coverage": coverage})
            return found and (found["missing"], found["unassessed"])
        with tempfile.TemporaryDirectory() as directory:
            for language in sorted(shelled):
                for finding in execution.UNEVIDENCED_FINDINGS:
                    with self.subTest(language=language, finding=finding):
                        # With a build shell such a leaf is a target although it has its valid tests; without
                        # one it is what it was, a leaf that has them.
                        self.assertEqual(targets(shelled[language], valid(finding)), (["core"], ["core"]))
                        self.assertEqual(targets(bare[language], valid(finding)), ([], []))
            go = shelled["go"]
            # Not a leaf whose tests a knockout of its code made valid, and not a Python leaf in that state.
            self.assertEqual(targets(go, valid()), ([], []))
            python = self.one_leaf(["pkg/core.py"], {"pkg/core.py": 50})
            self.assertEqual(targets(python, valid(execution.UNEVIDENCED_FINDINGS[0])), ([], []))
            # "Still without a valid test" is the other kind of target, of any language.
            lacking = {"missing": ["core"], "why_missing": {"core": ["no_check"]}, "valid": [], "warnings": []}
            self.assertEqual((targets(go, lacking), targets(python, lacking)), ((["core"], []), (["core"], [])))
            # "`"design": false` in the policy turns the design off": no leaf is a target then.
            self.assertIn("`\"design\": false` in the policy turns the design off", step_6)
            off = {"check_validation": leaf_test_validity.validate_policy({"strict": False, "design": False})}
            self.assertIsNone(targets(go, valid(execution.UNEVIDENCED_FINDINGS[0]), off))
            self.assertIsNone(targets(go, lacking, off))  # "the same policy turns this design off too": both kinds
            # "The shell is needed and is not enough": the function asks for which leaves a designer of their
            # language is started. Where none is started for the leaf that has its shell, it is no target of
            # the second kind; a leaf without a valid test stays a target of the first.
            with patch.object(leaf_test_design, "compiled_started", lambda plan, tree=None: {}):
                self.assertEqual((targets(go, valid(execution.UNEVIDENCED_FINDINGS[0])), targets(go, lacking)),
                                 (([], []), (["core"], [])))
            # "Gets a designer once": a leaf an earlier design call of the job gave one is not asked again for this.
            (Path(directory) / "designed-tests.json").write_text(json.dumps(
                {"schema_version": 1, "leaves": ["core"], "accepted": [], "rejected": [], "runner_failures": []}))
            self.assertEqual(targets(go, valid(execution.UNEVIDENCED_FINDINGS[0])), ([], []))

    def test_a_leaf_with_a_python_script_beside_rust_or_go_source_is_a_python_leaf_until_the_manifest_names_the_shell(self):
        import sys
        from nanolize import execution, execution_readiness, leaf_test_design, leaf_test_validity
        # Steps 0 and 3 said that for Rust and Go nothing is to be declared where Cargo.toml or go.mod stands at the
        # project's top, and step 0 gave three cases in which the manifest names the shell all the same. The
        # fourth stood on the page of build shells alone: a leaf that owns a Python script beside its Rust or Go
        # source is a Python leaf until the manifest names the shell. And where a review refuses the Submit for
        # such a leaf, step 6 offered pytest's template alone, with which the leaf gets pytest files and nothing
        # of Rust or Go. Now the three steps and the page say one rule, and step 6 gives both ways on with what
        # each gives.
        rule = ("A leaf that owns a Python script beside its Rust or Go source is a Python leaf, as it always was, until "
                "the manifest names the shell")
        read = "the shell that is read from `Cargo.toml` or `go.mod` does not count for that."
        gives = ("Naming the shell, and not a pytest `test_template`, is what has a job design files of Rust or Go for "
                 "such a leaf and knock that code out under them, where Python is less than a tenth of the leaf's own "
                 "source (with a tenth or more it stays a Python leaf, whatever the manifest names).")
        page = " ".join(self.page("build-shells.md").split())
        places = {"step 0": (" **Designed tests for C/C++, Rust and Go.** Once the job has a build shell",
                             " 1. `discover_evidence(path, store_dir="),
                  "step 3": (" 3. Author the capability manifest following", " 4. **Give the author the graph"),
                  "step 6": (" 6. **Leaf tests (on by default).**", " 7. `task_doctor` for explicit prerequisites.")}
        texts = {name: self.skill[self.skill.index(begins):self.skill.index(ends)] for name, (begins, ends) in places.items()}
        texts["the page"] = page[page.index("## Rust and Go: an entry only where the tree does not say it"):
                                 page.index("## Try it before Submit")]
        for name, text in texts.items():
            for said in (rule, read, gives):
                self.assertEqual(text.count(said), 1, (name, said))
        for name, said in (
                ("step 0", "or where a leaf of Rust or Go source also owns a Python script (step 3 says for which crate the "
                 "manifest takes the entry). " + rule + ": " + read + " " + gives + " The designed files are built and run with"),
                ("step 3", "for Rust and Go it is read from `Cargo.toml` or `go.mod` at the project's top where the manifest "
                 "names none. The manifest has to name it for a leaf of Rust or Go source that also owns a Python script. "
                 + rule + ": " + read + " " + gives + " Step 0 says when else the manifest names it."),
                ("step 6", "or one for whose other language the manifest names no build shell. Give the `test_template` then, "
                 "in pytest's form above: the tests designed for that capability are pytest files, and nothing of its other "
                 "language is designed for it or knocked out in that code, which no note of the review says. For a "
                 "capability of the second kind the other way on is to name the build shell in the manifest (step 3), "
                 "plan again and start a new review: the capability is then a leaf of its other language, asked for files "
                 "of that language. " + rule + ": " + read + " " + gives + " Where the job has no build "
                 "shell for a leaf of C, C++, Rust or Go source"),
                ("the page", rule + " here: " + read + " " + gives)):
            self.assertIn(said, texts[name], name)
        # Step 0 no longer says "only where" of three cases, and step 6 no longer ends on the template alone.
        self.assertNotIn("or where the crate is to be built with features (`\"features\": [...]`). The designed files",
                         self.skill)
        self.assertNotIn("the tests designed for that capability are pytest files. Where the job has no build shell",
                         self.skill)
        # The rule, asked of the function that says which language a leaf is of, for Rust and for Go: a script of
        # Python under a tenth of the leaf's own source, beside a package file at the project's top.
        validate = leaf_test_validity.validate_policy
        policy = validate({"strict": False})
        pytest = validate({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                                             "env": {}}})
        codex = {"runner_argv": ["codex", "exec", "-"]}
        for language, (source, package, shell) in {
                "rust": ("src/lib.rs", "Cargo.toml", {"rust": {"crate": "core", "path": "."}}),
                "go": ("uuid.go", "go.mod", {"go": {"module": "example.com/uuid", "path": "."}})}.items():
            with self.subTest(language=language):
                files, lines = [source, "tools/gen.py"], {package: 5, source: 200, "tools/gen.py": 10}
                unnamed, named = self.one_leaf(files, lines), self.one_leaf(files, lines, build_shells=shell)
                tenth = self.one_leaf(files, {**lines, source: 90}, build_shells=shell)
                # "The shell that is read from Cargo.toml or go.mod does not count for that": the plan has that
                # shell, and the leaf is Python's all the same; named, it is the language's; with a tenth or more
                # of Python it stays Python's, whatever the manifest names.
                self.assertEqual(leaf_test_validity.build_shells(unnamed), {language: True})
                self.assertEqual([leaf_test_validity.leaf_languages(one)["core"] for one in (unnamed, named, tenth)],
                                 ["python", language, "python"])
                # "Naming the shell ... is what has a job design files of Rust or Go for such a leaf": a designer
                # of the language is started for the named leaf alone, and its Submit lacks nothing.
                self.assertEqual([sorted(leaf_test_design.compiled_started(one)) for one in (unnamed, named, tenth)],
                                 [[], ["core"], []])
                self.assertEqual(execution.submission_refusals({**codex, "check_validation": policy}, named), [])
                # "... and not a pytest `test_template`": without a pytest command the Submit of the unnamed leaf
                # is refused; with pytest's template it is not, the leaf is asked for pytest files, and no designer
                # of Rust or Go is started for it. "Which no note of the review says": the note on a missing build
                # shell names leaves that are the language's, and this one is Python's.
                for one in (unnamed, tenth):
                    refused = execution.submission_refusals({**codex, "check_validation": policy}, one)
                    self.assertEqual(len(refused), 1)
                    self.assertIn("the selection retains no pytest check, so give check_validation test_template", refused[0])
                    self.assertEqual(execution.submission_refusals({**codex, "check_validation": pytest}, one), [])
                    self.assertEqual((execution._asked_by_design(one, pytest), execution._apart(one, pytest)), ({"core"}, frozenset()))
                    self.assertEqual(execution_readiness._unshelled(one), [])
                self.assertEqual(execution._apart(named, pytest), {"core"})

    def test_the_manifest_takes_a_named_shell_only_for_a_crate_with_a_library_and_for_the_module_of_its_go_mod(self):
        import sys
        import tempfile
        from nanolize import capabilities, compiled, execution, execution_readiness, leaf_test_validity
        # Steps 0, 3 and 6 tell a host to name `build_shells.rust` for a leaf of Rust source that owns a Python
        # script, and none of them said for which crate the manifest takes the entry: the page of build shells
        # alone did, and the steps send a host there for C and C++. A crate that is a program alone, a procedural
        # macro, or a library of the kind cdylib or staticlib alone has no library that a designed file's program
        # can be built against: an entry for it is refused when the manifest is planned, and the job reads no
        # shell from its Cargo.toml either. The Rust extension of a Python package is the commonest such crate.
        # The condition now stands once, in step 3, where the manifest is written; step 0 points to it, as
        # step 6 did.
        places = {"step 0": (" **Designed tests for C/C++, Rust and Go.** Once the job has a build shell",
                             " 1. `discover_evidence(path, store_dir="),
                  "step 3": (" 3. Author the capability manifest following", " 4. **Give the author the graph"),
                  "step 6": (" 6. **Leaf tests (on by default).**", " 7. `task_doctor` for explicit prerequisites.")}
        texts = {name: self.skill[self.skill.index(begins):self.skill.index(ends)] for name, (begins, ends) in places.items()}
        takes = "The manifest takes `build_shells.rust` only for a crate with a library that a Rust program can be built against"
        self.assertIn("Step 0 says when else the manifest names it. " + takes + " (`src/lib.rs` or its `[lib]` path, of the "
                      "kind `lib` or `rlib`): an entry for a crate that is a program alone, a procedural macro, or a library "
                      "of the kind `cdylib` or `staticlib` alone (the Rust extension of a Python package that builds only a "
                      "`cdylib` is one) is refused with the manifest, the job reads no shell from such a crate's `Cargo.toml` "
                      "either, and its leaves stay what they are without a shell. `build_shells.go` is refused where the "
                      "directory it names has no `go.mod` of the module it names. [Build shells](references/build-shells.md) "
                      "has both entries, under **Rust and Go**. For a Rust project, carry the crate's `Cargo.toml`",
                      texts["step 3"])
        self.assertEqual((self.skill.count(takes), texts["step 3"].count(takes)), (1, 1))  # once, where the manifest is written
        self.assertIn("also owns a Python script (step 3 says for which crate the manifest takes the entry). A leaf that owns",
                      texts["step 0"])
        self.assertIn("name the build shell in the manifest (step 3), plan again and start a new review", texts["step 6"])
        page = " ".join(self.page("build-shells.md").split())
        section = page[page.index("## Rust and Go: an entry only where the tree does not say it"):page.index("## Try it before Submit")]
        self.assertIn("The crate must have a library that a Rust program can be built against (`src/lib.rs` or its `[lib]` "
                      "path, of the kind `lib` or `rlib`): an entry for a crate that is a program alone, a procedural macro, "
                      "a `cdylib` or a `staticlib` is refused", section)
        # The manifest's own validation, asked with a tree as a plan asks it, of an entry for each kind of crate.
        package, library = '[package]\nname = "core"\nversion = "0.1.0"\n', "pub fn one() -> i32 { 1 }\n"
        crates = {
            "a library": ({"Cargo.toml": package, "src/lib.rs": library}, None),
            "a cdylib and an rlib": ({"Cargo.toml": package + '\n[lib]\ncrate-type = ["cdylib", "rlib"]\n', "src/lib.rs": library}, None),
            "a cdylib alone": ({"Cargo.toml": package + '\n[lib]\ncrate-type = ["cdylib"]\n', "src/lib.rs": library},
                               "its library is of the kind cdylib, which no Rust program is built against"),
            "a staticlib alone": ({"Cargo.toml": package + '\n[lib]\ncrate-type = ["staticlib"]\n', "src/lib.rs": library},
                                  "its library is of the kind staticlib, which no Rust program is built against"),
            "a program alone": ({"Cargo.toml": package, "src/main.rs": "fn main() {}\n"}, "it has no library (no src/lib.rs)"),
            "a procedural macro": ({"Cargo.toml": package + "\n[lib]\nproc-macro = true\n", "src/lib.rs": ""},
                                   "it is a procedural macro")}
        named, shell = {"rust": {"crate": "core", "path": "."}}, {"crate": "core", "path": ".", "features": []}

        def tree(base, name, files):
            root = base / name.replace(" ", "-")
            for path, text in files.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
            return root
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            for name, (files, why) in crates.items():
                with self.subTest(crate=name):
                    root = tree(base, name, files)
                    if why is None:  # taken, and the job reads the same shell from the crate's own file
                        self.assertEqual(capabilities._build_shells(named, root), {"rust": shell})
                        self.assertEqual(compiled.shell_of({}, "rust", root), shell)
                        continue
                    with self.assertRaises(ValueError) as refused:
                        capabilities._build_shells(named, root)
                    self.assertEqual(str(refused.exception), "Manifest build_shells.rust: the rust build shell names the crate "
                                     "core, and no designed file can be built against it: " + why)
                    self.assertIsNone(compiled.shell_of({}, "rust", root))  # "reads no shell from such a crate's Cargo.toml either"
            # "Its leaves stay what they are without a shell": the review's note names the leaf of the crate that
            # builds only a cdylib, and a job asks it with a pytest command alone, for pytest files.
            root = base / "a-cdylib-alone"
            plan = {"manifest": {"checks": []}, "checks": {"retained": []},
                    "inventory": {"Cargo.toml": {"lines": 5}, "src/lib.rs": {"lines": 50}},
                    "capabilities": [{"id": "core", "files": ["src/lib.rs"]}], "selection": {"kept": ["core"]}}
            validate = leaf_test_validity.validate_policy
            pytest = validate({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                          "--junitxml={junit_path}"], "env": {}}})
            self.assertEqual([(note["code"], note["capabilities"]) for note in execution_readiness._unshelled(plan, root)],
                             [("build_shell_missing", ["core"])])
            self.assertEqual([sorted(execution._asked_by_design(plan, policy, root)) for policy in (validate({"strict": False}), pytest)],
                             [[], ["core"]])
            # A Go entry: taken for the module its go.mod names, refused for another module and for a directory
            # without a go.mod.
            module = tree(base, "module", {"go.mod": "module example.test/calc\n\ngo 1.21\n", "calc/add.go": "package calc\n"})
            entry = {"module": "example.test/calc", "path": "."}
            self.assertEqual(capabilities._build_shells({"go": entry}, module), {"go": entry})
            for other in ({"module": "example.test/other", "path": "."}, {"module": "example.test/calc", "path": "calc"}):
                with self.assertRaisesRegex(ValueError, "^Manifest build_shells.go: "):
                    capabilities._build_shells({"go": other}, module)

    def test_a_node_project_without_a_runner_gets_no_designed_test_for_its_typescript_and_javascript_leaves(self):
        from nanolize import execution, leaf_test_validity
        # Two sentences said of a Node project in which neither vitest nor Jest is installed that it "gets no
        # designed test" and that "the job designs no test for this project", and had the host tell the user so.
        # That is true of its leaves of TypeScript and JavaScript source. A leaf of C, C++, Rust or Go source that
        # the job has a build shell for (a native add-on with a declared shell, a crate at the project's top) is
        # asked for files of its own language all the same, so both sentences speak of those leaves now.
        for said in ("for a Node project the vitest or Jest that the project itself depends on. A Node project that depends "
                     "on neither gets no designed test for its leaves of TypeScript and JavaScript source: go on all the "
                     "same, with the commands you write as their only checks, and tell the user before the Submit, as step "
                     "6 says.",
                     "Where neither runner is installed, no test can be designed for this project's leaves of TypeScript "
                     "and JavaScript source, and nothing of the run adds a runner: a Node environment holds what the lock "
                     "file names, and no recipe installs dependencies. Pass no `test_template` then, and tell the user "
                     "before the Submit (in an unattended run in `issues.md` and the summaries) that the job designs no "
                     "test for those leaves, that the manifest's checks are all that verifies their rewrite, and what "
                     "`untested=` does with a selected leaf that no check covers (step 11)."):
            self.assertIn(said, self.skill)
        for gone in ("gets no designed test: go on all the same", "no test can be designed for this project, and",
                     "the job designs no test for this project"):
            self.assertNotIn(gone, self.skill)
        # Asked of the code: a project of JavaScript modules with a native add-on whose build shell the manifest
        # names, and one with a crate at its top. No retained check starts a runner and the host passes no
        # command, so the leaf of modules gets no designer, and the leaf of compiled source is asked.
        policy = leaf_test_validity.validate_policy({"strict": False})

        def project(source, **manifest):
            return {"manifest": {"checks": [], **manifest}, "checks": {"retained": []},
                    "inventory": {"src/core.js": {"lines": 50}, source: {"lines": 50}, "Cargo.toml": {"lines": 5}},
                    "capabilities": [{"id": "core", "files": ["src/core.js"]}, {"id": "native", "files": [source]}],
                    "selection": {"kept": ["core", "native"]}}
        for language, plan in (("cpp", project("native/a.c", build_shells={"cpp": {"kind": "sources", "sources": ["native/a.c"]}})),
                               ("rust", project("src/lib.rs"))):
            with self.subTest(language=language):
                self.assertEqual(leaf_test_validity.leaf_languages(plan), {"core": "node", "native": language})
                self.assertIsNone(execution._test_template(plan))
                self.assertEqual(execution._asked_by_design(plan, policy), {"native"})
                self.assertEqual(execution._asked_by_design({**plan, "selection": {"kept": ["core"]}}, policy), frozenset())

    def test_the_example_of_a_capability_that_is_python_for_a_tenth_or_more_is_one_by_the_table_of_languages(self):
        from nanolize import languages, leaf_test_validity
        # Step 6 says which capability a review of a selection with compiled leaves still asks a pytest command
        # for: one that is Python for a tenth or more of its own source, or one for whose other language the
        # manifest names no build shell. Its example of the first was "a back end of CUDA files with one generator
        # script". CUDA files are C++ source by the table of languages, so such a back end is Python's only by the
        # second reason, and a C++ leaf once the manifest names the shell. The example is now one of the first.
        said = ("a capability whose own source, as far as nanolize reads it as source of a language, is Python for a "
                "tenth or more (a Python package with a small C extension beside its modules), or one for whose other "
                "language the manifest names no build shell.")
        self.assertIn(said, self.skill)
        self.assertNotIn("CUDA files with one generator script", self.skill)
        shell = {"cpp": {"kind": "sources", "sources": ["**/*.c", "**/*.cu"]}}
        package = (["pkg/api.py", "pkg/_speedups.c"], {"pkg/api.py": 400, "pkg/_speedups.c": 100})
        cuda = (["backend/kernel.cu", "backend/kernel.cuh", "backend/gen.py"],
                {"backend/kernel.cu": 450, "backend/kernel.cuh": 50, "backend/gen.py": 20})
        # The package is Python's with the shell named and without it: a tenth or more of its own source is Python.
        self.assertEqual([leaf_test_validity.leaf_languages(self.one_leaf(*package, **manifest))["core"]
                          for manifest in ({}, {"build_shells": shell})], ["python", "python"])
        # The back end of CUDA files is read as C++ source, and is Python's only while no shell is named.
        self.assertEqual([languages.of_path(name) for name in cuda[0]], ["cpp", "cpp", "python"])
        self.assertEqual(languages.leaf_language(*cuda), "cpp")
        self.assertEqual([leaf_test_validity.leaf_languages(self.one_leaf(*cuda, **manifest))["core"]
                          for manifest in ({}, {"build_shells": shell})], ["python", "cpp"])

    def test_the_tool_that_designs_by_hand_designs_for_the_leaves_without_a_valid_test_alone(self):
        import sys
        import tempfile
        from unittest.mock import patch
        from nanolize import execution, leaf_test_design, leaf_test_validity, mcp_server
        # The page on capabilities says for which two kinds of leaves a job designs while it freezes: those without
        # a valid test, and those of C, C++, Rust and Go source whose tests are valid only without knockout
        # evidence. Two sentences on it said "`design_leaf_tests` does the same by hand". The tool that designs by
        # hand takes its targets from the leaves the coverage leaves without a valid test and from nowhere else:
        # a leaf of the second kind is a target of the job's step and none of the tool's, which answers
        # "no_targets" for a project all of whose leaves are such.
        page = " ".join((ROOT / "skills" / "simplify-code" / "references" / "capabilities.md").read_text(
            encoding="utf-8").split())
        self.assertIn("`design_leaf_tests` does the same by hand for the first kind alone, the selected leaves without a "
                      "valid test, on a new `nanolize/contracts-<id>` branch (ask the user first;", page)
        self.assertNotIn("does the same by hand, on a new", page)
        self.assertIn("Design structured tests for selected leaves that have no valid test.", mcp_server.design_leaf_tests.__doc__)
        with tempfile.TemporaryDirectory() as directory:
            # The smallest repository with a leaf of Go source that the job has a build shell for: a module file at
            # its top and one source file, with one check that the manifest maps to the leaf.
            base = Path(directory).resolve()
            root, job = base / "calc", base / "job"
            (root / "calc").mkdir(parents=True)
            job.mkdir()
            (root / "go.mod").write_text("module example.test/calc\n\ngo 1.21\n")
            (root / "calc" / "add.go").write_text("package calc\n\nfunc Add(a, b int) int { return a + b }\n")
            self.git(root, "init", "--quiet", "--initial-branch=main")
            self.git(root, "add", "--all")
            self.git(root, "commit", "--quiet", "-m", "A module with one leaf")
            manifest = {"schema_version": 1, "name": "calc", "goal": "Keep adding",
                        "capabilities": [{"id": "add", "label": "Adding", "required": True, "paths": ["calc/add.go"]}],
                        "checks": [{"name": "adds", "capabilities": ["add"], "argv": [sys.executable, "-B", "-c", "pass"]}]}
            template = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "env": {}}

            def by_hand(coverage, state):
                """(the targets the tool hands to its design, the plan it made, its report) where the leaf
                coverage of the original is ``coverage``. The tool's own steps but for three stand-ins: the
                checks are not run, no designer is started, and the tree is not asked which leaves it can
                build for (what a leaf is asked with is no part of whom the tool designs for)."""
                seen = {}

                def designed(tree, commit, plan, targets, *arguments, **options):
                    seen.update(targets=list(targets), plan=plan)
                    return [], [], [], commit
                with patch.object(leaf_test_design, "_assess", lambda *arguments, **options: {}), \
                        patch.object(leaf_test_design, "leaf_coverage", lambda plan, baseline: coverage), \
                        patch.object(leaf_test_design, "compiled_designs", lambda plan, tree: {}), \
                        patch.object(leaf_test_design, "design_tests", designed):
                    report = leaf_test_design.design_leaf_tests(
                        root, manifest, test_template=template, state_root=base / state,
                        designer_argv=[sys.executable, "-B", "runner.py", "{result_path}"], allow_execution=True)
                return seen["targets"], seen["plan"], report

            def by_the_job(plan, coverage):
                known = {**plan, "manifest": {**plan["manifest"], "knowledge": {}}}  # a job designs with a knowledge library
                found = execution.design_targets({"check_validation": leaf_test_validity.validate_policy({"strict": False})},
                                                 job, known, {"leaf_coverage": coverage})
                return found["missing"], found["unassessed"]
            # The leaf has its valid tests, and no knockout of its code made them valid.
            unevidenced = {"missing": [], "why_missing": {}, "valid": ["add"], "warnings": [
                {"code": execution.UNEVIDENCED_FINDINGS[0], "capabilities": ["add"], "detail": "."}]}
            targets, plan, report = by_hand(unevidenced, "state-valid")
            self.assertEqual(sorted(leaf_test_design.compiled_started(plan)), ["add"])  # the job has a build shell for it
            self.assertEqual(by_the_job(plan, unevidenced), (["add"], ["add"]))
            self.assertEqual((targets, report["targets"], report["status"]), ([], [], "no_targets"))
            # The leaf has no valid test: a target of both.
            lacking = {"missing": ["add"], "why_missing": {"add": ["no_check"]}, "valid": [], "warnings": []}
            targets, plan, report = by_hand(lacking, "state-lacking")
            self.assertEqual(by_the_job(plan, lacking), (["add"], []))
            self.assertEqual((targets, report["targets"], report["status"]), (["add"], ["add"], "blocked"))

    def test_a_capability_of_a_language_no_job_designs_in_is_asked_for_pytest_files_where_the_one_command_is_pytest_s(self):
        import sys
        from nanolize import ecosystems, execution, execution_readiness, languages, leaf_test_design
        from nanolize.leaf_test_validity import validate_policy
        # Step 6 ended "for source of any other language nothing is designed, whatever the policy says". Nothing
        # of its own language is. But a capability whose source is of no language a job designs tests in is
        # asked by a design of pytest files, as it always was: where the job's one command for a designed test
        # file is pytest's, a designer writes pytest files for it. It gets no designer where the job has no
        # such command, or where the one command is vitest's or Jest's, and the review's note then names it.
        step_6 = self.skill[self.skill.index(" 6. **Leaf tests (on by default).**"):
                            self.skill.index(" 7. `task_doctor` for explicit prerequisites.")]
        self.assertIn("; for source of any other language nothing of its own language is designed, whatever the policy "
                      "says: a capability of such source is asked for pytest files where the job's one command for a "
                      "designed test file is pytest's (a retained pytest check, or a `test_template` in pytest's form), as "
                      "it always was, and gets no designer where the job has no such command or where that command is "
                      "vitest's or Jest's, which the review's readiness then says (`design_not_available`). 7. ",
                      step_6 + " 7. ")
        self.assertNotIn("nothing is designed, whatever the policy says", self.skill)
        files = ["src/main/java/App.java"]
        # "Source of any other language": of no language of the table, and of no ecosystem a job designs tests for.
        self.assertEqual((languages.of_path(files[0]), leaf_test_design.kind_of(files), ecosystems.designable(files)),
                         (None, None, False))
        # The function that says which design asks a capability: one of pytest files, and no other.
        self.assertEqual((leaf_test_design.asked(files, ecosystems.PYTHON), leaf_test_design.asked(files, ecosystems.NODE)),
                         (True, False))

        def plan(nodes, checks=()):
            return {"manifest": {"checks": list(checks)}, "checks": {"retained": [{"name": check["name"]} for check in checks]},
                    "inventory": {name: {"lines": 50} for node in nodes for name in node["files"]},
                    "capabilities": nodes, "selection": {"kept": [node["id"] for node in nodes]}}
        plain = validate_policy({"strict": False})
        pytest = validate_policy({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                             "--junitxml={junit_path}"], "env": {}}})
        jest = validate_policy({"test_template": {
            "argv": list(ecosystems.get(ecosystems.NODE).designed_alternatives[0]["argv"]), "env": {}}})
        alone = plan([{"id": "app", "files": files}])
        retained = plan([{"id": "app", "files": files}], [
            {"name": "suite", "argv": [sys.executable, "-m", "pytest", "tests"], "capabilities": ["app"]}])
        beside = plan([{"id": "web", "files": ["src/web.ts"]}, {"id": "app", "files": files}])
        # Whom the design of a job asks. With a pytest command, the owner's or a retained pytest check's: the
        # capability. Without a command, and with Jest's: nobody of this selection.
        self.assertEqual(leaf_test_design.designed_for(execution._test_template(retained)), ecosystems.PYTHON)
        self.assertEqual([sorted(execution._asked_by_design(one, policy)) for one, policy in (
            (alone, pytest), (retained, plain), (alone, plain), (alone, jest))], [["app"], ["app"], [], []])
        # Beside a leaf of TypeScript source: pytest's command asks the capability and not the leaf, Jest's the leaf
        # and not the capability.
        self.assertEqual([sorted(execution._asked_by_design(beside, policy)) for policy in (pytest, jest, plain)],
                         [["app"], ["web"], []])
        # "Which the review's readiness then says": where it gets no designer, the note names it.
        for one, policy, named in ((alone, plain, ["app"]), (alone, jest, ["app"]), (beside, jest, ["app"]),
                                   (beside, plain, ["app", "web"])):
            self.assertEqual([(note["code"], note["capabilities"]) for note in execution_readiness._undesigned(one, policy)],
                             [("design_not_available", named)])

    def test_a_leaf_of_a_compiled_language_is_designed_for_with_a_build_shell_and_the_one_command_can_be_jests(self):
        import sys
        from nanolize import ecosystems, execution, languages, leaf_test_design, leaf_test_validity, node_environment
        # Where the skills say when a job designs the tests of a project without any, they said "where it has a
        # test runner for them". For a leaf of C, C++, Rust or Go source that is not the condition: it is asked
        # for files of its own language where the job has a build shell for it, with a command of that language
        # and not with the job's one command for a designed test file. Without a shell nothing of its own
        # language is designed for it: it is asked for pytest files where the job has a pytest command, and by
        # nobody where it has none.
        compiled = sorted(name for name in languages.LANGUAGES
                          if any(languages.generator(name, kind) == "compiled" for kind in languages.KINDS))
        self.assertEqual(compiled, ["cpp", "go", "rust"])  # the languages the sentences name: C and C++ are one entry

        plan = self.one_leaf
        validate = leaf_test_validity.validate_policy
        codex, other, policy = {"runner_argv": ["codex", "exec", "-"]}, {"runner_argv": ["an-agent", "-p"]}, validate({"strict": False})
        pytest = validate({"test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                                             "env": {}}})
        shelled, bare = self.compiled_plans()

        def refused(runner, plan):
            """The sentences a Submit of ``plan`` is refused with under the job's ``runner`` and the default leaf
            test policy, asked as a review asks it for the selection it opens with. What the test design lacks
            is asked of a manifest that declares a contract alone, and the plans here declare one (one_leaf)."""
            return execution.submission_refusals({**runner, "check_validation": policy}, plan)
        for language in compiled:
            with self.subTest(language=language):
                with_shell, without = shelled[language], bare[language]
                self.assertEqual(leaf_test_validity.leaf_languages(without), {"core": language})
                self.assertEqual((leaf_test_validity.build_shells(with_shell), leaf_test_validity.build_shells(without)),
                                 ({language: True}, {}))
                # With a shell: a designer of its language is started, and the leaf is asked with a command of
                # its own whatever the job's one command is (none here, or pytest's). The designers' runner is
                # what the Submit of a manifest with a contract can lack, with the sentence that says what they
                # are needed for. A manifest without a contract is not asked that question: its Submit is
                # refused for another want, or not at all.
                self.assertEqual({leaf: record[0] for leaf, record in leaf_test_design.compiled_started(with_shell).items()},
                                 {"core": language})
                self.assertIsNone(execution._test_template(with_shell))  # the premise: these plans have no ONE command
                self.assertEqual((execution._apart(with_shell, policy), execution._apart(with_shell, pytest),
                                  execution._asked_by_design(with_shell, policy)), ({"core"}, {"core"}, {"core"}))
                self.assertEqual(refused(codex, with_shell), [])
                lacking = refused(other, with_shell)
                self.assertEqual(len(lacking), 1)
                self.assertIn("the test designers have no runner", lacking[0])
                self.assertIn("The designers are needed for the selection's 1 capabilities of", lacking[0])
                undeclared = {**with_shell, "manifest": {key: value for key, value in with_shell["manifest"].items()
                                                         if key != "capabilities"}}
                self.assertIn("the test designers have no runner", execution._unconfigured_leaf_steps(other, undeclared, policy))
                self.assertFalse([sentence for sentence in refused(other, undeclared)
                                  if "the test designers have no runner" in sentence])
                # Without one: no designer of its language and no command of its own, nothing is missing for
                # it at the Submit, and it is asked only by a pytest command, for pytest files.
                self.assertEqual((leaf_test_design.compiled_started(without), execution._apart(without, policy),
                                  execution._apart(without, pytest)), ({}, set(), set()))
                self.assertEqual((execution._asked_by_design(without, policy), execution._asked_by_design(without, pytest)),
                                 (set(), {"core"}))
                self.assertEqual(refused(other, without), [])
        # "A leaf of ... source": the language is the leaf's, by the source it alone owns. A script of Python beside
        # Rust source, under a tenth of it, leaves the leaf Rust's only where the manifest names the shell; with the
        # shell read from Cargo.toml alone, or with a tenth or more of Python, the leaf is Python's and is asked
        # for pytest files, and the Submit of its manifest, which declares a contract, is refused for the want of
        # a pytest command.
        mixed = {"Cargo.toml": 5, "src/lib.rs": 200, "tools/gen.py": 10}
        named = plan(["src/lib.rs", "tools/gen.py"], mixed, build_shells={"rust": {"crate": "core", "path": "."}})
        unnamed = plan(["src/lib.rs", "tools/gen.py"], mixed)
        tenth = plan(["src/lib.rs", "tools/gen.py"], {**mixed, "src/lib.rs": 90}, build_shells={"rust": {"crate": "core", "path": "."}})
        self.assertEqual([leaf_test_validity.leaf_languages(one)["core"] for one in (named, unnamed, tenth)],
                         ["rust", "python", "python"])
        self.assertEqual([sorted(leaf_test_design.compiled_started(one)) for one in (named, unnamed, tenth)], [["core"], [], []])
        self.assertEqual(refused(codex, named), [])
        for one in (unnamed, tenth):
            wanted = refused(codex, one)
            self.assertEqual(len(wanted), 1)
            self.assertIn("the selection retains no pytest check, so give check_validation test_template", wanted[0])
        for said in ("as step 6 says. A leaf of C, C++, Rust or Go source that the job has a build shell for takes no test "
                     "runner: the job designs tests of its own language for it (step 6, which also says what a leaf of "
                     "such source is asked for without a shell; step 0 says, under **Designed tests for C/C++, Rust and Go**, when the "
                     "manifest names the shell, and that the toolchain stands in the `env` of the first retained check "
                     "that the manifest maps to a leaf of that language, which in a repository without tests is a "
                     "command of yours).",
                     "every other test is the job's to design, where it has a test runner for them or, for C, C++, Rust "
                     "and Go source, a build shell (step 6).",
                     "Missing tests are no such need: the job designs them where it has a test runner for them or, for C, "
                     "C++, Rust and Go source, a build shell (step 6)."):
            self.assertIn(said, self.skill)
        # What a job does for such a leaf WITHOUT a build shell stands in one wording, as the assertions above have
        # it: nothing of its own language is designed for it, and a job that has a pytest command asks it for
        # pytest files, as it did before a job designed for these languages. Before, the page of build shells said
        # "the job designs nothing for those capabilities: they are verified by the project's own checks alone",
        # step 11 "a job designs no test and no benchmark for those leaves", and the section before stage 01 that
        # such a leaf "takes no test runner", with a shell or without.
        asks = "where the job has a pytest command it asks %s for pytest files, as before a job designed for these languages"
        shells = " ".join(self.page("build-shells.md").split())
        self.assertIn("Without it the job designs nothing of their own language for those capabilities (" + asks % "them"
                      + ", and else they are verified by the project's own checks alone), no knockout shows which check "
                      "watches which capability", shells)
        for said in ("As it stands a job designs no test and no benchmark of their own language for those leaves and knocks "
                     "nothing out under their checks (" + asks % "them" + "); correct it and try again before Submit.",
                     "nothing of its own language is designed for that leaf and nothing is knocked out in its code, and the "
                     "review's readiness says so and names the word of the manifest to write (`build_shell_missing`); "
                     + asks % "such a leaf" + "; for source of any other language nothing of its own language is designed"):
            self.assertIn(said, self.skill)
        for gone, text in (("the job designs nothing for those capabilities", shells),
                           ("designs no test and no benchmark for those leaves", self.skill),
                           ("source takes no test runner", self.skill),
                           # "Such a leaf" was the leaf the job has a shell for, in a clause on the leaf without one.
                           ("what such a leaf is asked for without a shell", self.skill)):
            self.assertNotIn(gone, text)
        # "The review's readiness says so": its note names such a leaf, in the same words.
        from nanolize import execution_readiness
        for language in compiled:
            noted = execution_readiness._unshelled(bare[language])
            self.assertEqual([(note["code"], note["capabilities"]) for note in noted], [("build_shell_missing", ["core"])])
            self.assertIn("No test file and no benchmark of their own language is designed for", noted[0]["detail"])
            self.assertEqual(execution_readiness._unshelled(shelled[language]), [])
            self.assertIn("of %s source (core)" % {"cpp": "C or C++", "rust": "Rust", "go": "Go"}[language], noted[0]["detail"])
        # Stage 02 quotes that note where it says what to do about each sentence of the review's receipt, and went
        # on "so nothing is designed for those leaves": the fourth place of the one wording, with the pytest case.
        stage_02 = self.skill[self.skill.index("## Stage 02"):self.skill.index("## Stages 03")]
        self.assertIn("\"No test file and no benchmark of their own language is designed for the selection's ... of C or C++ "
                      "(Rust, Go) source\": the job has no build shell for that language, so nothing of their own language "
                      "is designed for those leaves and nothing is knocked out in their code (" + asks % "them"
                      + "); write the `build_shells` entry the sentence names", stage_02)
        self.assertNotIn("so nothing is designed for those leaves", self.skill)
        # Two more places said "nothing is designed for its leaves" of a crate that gives the job no build shell:
        # step 0 of a workspace without a package of its own whose member the manifest does not name, the page of
        # a crate an entry is refused for. Both say "of their own language" now. Asked for the workspace, with
        # its tree: the plan alone takes the Cargo.toml at the top for a crate, the tree gives no shell, the
        # review's note names the leaf, a pytest command asks it and no command does not; with the member
        # named the manifest has its shell.
        self.assertIn("(name the member: without the entry nothing of their own language is designed for its leaves, and "
                      "the readiness says `build_shell_missing`)",
                      self.skill[self.skill.index(" **Designed tests for C/C++, Rust and Go.** Once the job has a build shell"):
                                 self.skill.index(" 1. `discover_evidence(path, store_dir=")])
        self.assertIn("an entry for a crate that is a program alone, a procedural macro, a `cdylib` or a `staticlib` is "
                      "refused, and nothing of their own language is designed for its leaves.", shells)
        for text in (self.skill, shells):
            self.assertNotIn("nothing is designed for its leaves", text)
        import tempfile
        from nanolize import capabilities
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "member" / "src").mkdir(parents=True)
            (root / "Cargo.toml").write_text('[workspace]\nmembers = ["member"]\n')
            (root / "member" / "Cargo.toml").write_text('[package]\nname = "core"\nversion = "0.1.0"\n')
            (root / "member" / "src" / "lib.rs").write_text("pub fn one() -> i32 { 1 }\n")
            member = {"manifest": {"checks": []}, "checks": {"retained": []},
                      "inventory": {"Cargo.toml": {"lines": 2}, "member/src/lib.rs": {"lines": 50}},
                      "capabilities": [{"id": "core", "files": ["member/src/lib.rs"]}], "selection": {"kept": ["core"]}}
            self.assertEqual((sorted(leaf_test_design.compiled_started(member)), leaf_test_design.compiled_served(member, root)),
                             (["core"], {}))
            self.assertEqual([(note["code"], note["capabilities"]) for note in execution_readiness._unshelled(member, root)],
                             [("build_shell_missing", ["core"])])
            self.assertEqual([sorted(execution._asked_by_design(member, one, root)) for one in (policy, pytest)], [[], ["core"]])
            self.assertEqual(capabilities._build_shells({"rust": {"crate": "core", "path": "member"}}, root),
                             {"rust": {"crate": "core", "path": "member", "features": []}})
        # The paragraph the sentence names stands in step 0 of stage 01, once, and is named once.
        self.assertEqual(self.skill.count("**Designed tests for C/C++, Rust and Go"), 2)
        opens, paragraph, closes = (self.skill.index(begins) for begins in (
            " 0. **Prepare the test environment.**", " **Designed tests for C/C++, Rust and Go.** Once the job has a build shell",
            " 1. `discover_evidence(path, store_dir="))
        self.assertTrue(opens < paragraph < closes)
        # The pointer says what the paragraph holds. Before, it said "step 0 says what else such a design needs",
        # and the paragraph has two of the things such a design needs: when the manifest names the shell, and
        # where the toolchain stands. For the toolchain it speaks of the project's own checks of that language,
        # which a repository without tests has none of: there a command of the host's that the manifest maps to
        # the leaf is that check. Asked of the code: the leaf's designed files take the environment and the time
        # limit of such a check, and have neither without one.
        self.assertNotIn("step 0 says what else such a design needs", self.skill)
        for said in ("write `build_shells.rust`", "for C and C++ the manifest's `build_shells.cpp`",
                     "The designed files are built and run with the `env` of the first retained check that the manifest "
                     "maps to a leaf of that language, or to a capability above one"):
            self.assertIn(said, self.skill[paragraph:closes])
        own = {"name": "builds", "argv": ["make", "-C", "src"], "env": {"PATH": "/toolchain/bin:/usr/bin"}, "timeout": 300,
               "capabilities": ["core"]}
        mapped = {**shelled["cpp"], "manifest": {**shelled["cpp"]["manifest"], "checks": [own]},
                  "checks": {"retained": [{"name": "builds"}]}}
        command = leaf_test_design.compiled_designs(mapped, None)["core"]["test"]
        self.assertEqual((command["env"], command["timeout"]), ({"PATH": "/toolchain/bin:/usr/bin"}, 300))
        self.assertFalse({"env", "timeout"} & set(leaf_test_design.compiled_designs(shelled["cpp"], None)["core"]["test"]))
        self.assertIn("where the project has a test runner the job designs for or, for C, C++, Rust and Go source, the job "
                      "has a build shell): write no test file for such a job", self.simplify)
        page = " ".join((ROOT / "skills" / "simplify-code" / "references" / "capabilities.md").read_text(
            encoding="utf-8").split())
        self.assertIn("a job designs structured tests for selected leaves still without a valid test (policy `design`, on by "
                      "default: pytest files for a leaf of Python source, vitest or Jest files for one of TypeScript or "
                      "JavaScript source, files of its own language for one of C, C++, Rust or Go source where the job has a "
                      "build shell for it)", page)
        self.assertIn("The template for one pytest file comes from a retained pytest check, the command for a vitest or Jest "
                      "file from a retained check that starts that runner.", page)
        self.assertNotIn("a job designs structured pytest tests", page)
        # Neither of these two texts of the other skill said what a build shell is or where a host writes one, and
        # the entry skill's pointer spoke of the runner alone. Each of the two now leads to the page of build
        # shells, by a link that resolves, and the entry skill to the section that names the step.
        pointer = ("A build shell is what the manifest's `build_shells` names (for Rust and Go the job reads one from the "
                   "package file at the project's top where the manifest names none): [build shells](%s) says when and "
                   "how to write it.")
        for name, text, link in (("simplify-code", self.simplify, "../nanolize-run/references/build-shells.md"),
                                 ("simplify-code/references", page, "../../nanolize-run/references/build-shells.md")):
            self.assertEqual((text.count(pointer % link), text.count("build-shells.md")), (1, 1), name)
            self.assertTrue(ROOT.joinpath("skills", name, link).is_file(), link)
        for said in ("## When one is needed", "## Rust and Go: an entry only where the tree does not say it"):
            self.assertIn(said, self.page("build-shells.md"))
        self.assertIn("**A repository without tests**, says which runner, and which step tells when the manifest names a "
                      "build shell).", self.entry)
        self.assertNotIn("says which runner)", self.entry)
        self.assertIn("step 0 says, under **Designed tests for C/C++, Rust and Go**, when the manifest names the shell",
                      self.skill[self.skill.index("**A repository without tests** is no reason to stop"):
                                 self.skill.index("## Open the page first")])
        # The policy that turns the design off is told in step 6, where the leaf tests are, not in step 9, where
        # the checks run: the sentence on a compiled project's design step named the wrong one.
        self.assertIn("`\"design\": false` in the leaf test policy (`check_validation`, step 6) turns the design off",
                      self.skill)
        self.assertNotIn("(`check_validation`, step 9)", self.skill)
        steps = {number: self.skill.index(begins) for number, begins in (
            (6, " 6. **Leaf tests (on by default).**"), (7, " 7. `task_doctor` for explicit prerequisites."),
            (9, " 9. **Where the job's checks run.**"), (10, " 10. **"))}
        self.assertEqual(sorted(steps.values()), [steps[number] for number in (6, 7, 9, 10)])  # in this order
        # "Step 0", "step 6" and "step 9" each mean one thing wherever the skill says them: the FIRST bold item of
        # that number in the whole skill is the step of stage 01. Looking for a step by its title alone finds it
        # wherever it stands, and would pass with a second numbered list before stage 01 that has a bold item 6,
        # which would make the "step 6" of the section on a repository without tests that list's.
        for number, begins in ((0, opens), (6, steps[6]), (9, steps[9])):
            self.assertEqual(self.skill.index(" %d. **" % number), begins, number)
        self.assertIn("`\"design\": false` in the policy turns", self.skill[steps[6]:steps[7]])
        self.assertNotIn("check_validation", self.skill[steps[9]:steps[10]])
        # And the job's one command for a designed test file can be Jest's as well as vitest's: the page of
        # events said "a designed pytest or vitest file". Asked of the code with a retained check that starts Jest.
        table = node_environment.RUNNERS["jest"]
        jest = {"manifest": {"checks": [{"name": "jest", "argv": ["node", table["entry"], *table["once"], *table["report"]]}]},
                "checks": {"retained": [{"name": "jest"}]}, "capabilities": [{"id": "core", "files": ["src/core.js"]}],
                "selection": {"kept": ["core"]}}
        self.assertEqual(leaf_test_design.form_of(execution._test_template(jest))["runner"], "jest")
        self.assertEqual(leaf_test_design.designed_runners(ecosystems.NODE), ["vitest", "jest"])
        events = " ".join(self.page("events-and-results.md").split())
        self.assertIn("Nothing says how to run a designed pytest, vitest or Jest file with the job's one command", events)
        self.assertNotIn("pytest or vitest file", events)

    def test_step_4_says_once_what_an_external_capability_without_a_check_needs(self):
        # The item on external_capabilities_without_check points to the last item of its list, which says through
        # which entries a designed test enters a capability. Before, it said in a sentence of its own what that
        # item says: such a capability is likely to end the job without a test, and the plan names it.
        # It says by the designed FILE what enters through those entries: a job with a pytest command asks a leaf
        # of C, C++, Rust or Go source without a build shell for pytest files, and those are held to the entries
        # like any pytest file. Before, the item said of every such capability that its tests are designed
        # "where it has a test runner for them (step 6), through the entries the last item of this list names".
        item = self.skill[self.skill.index("- `external_capabilities_without_check`: go on;"):]
        self.assertTrue(item.startswith(
            "- `external_capabilities_without_check`: go on; the job designs their tests while it freezes, where it has "
            "a test runner for them or, for C, C++, Rust and Go source, a build shell (step 6); a designed pytest, "
            "vitest or Jest file enters through the entries the last item of this list names, and a designed file of C, "
            "C++, Rust or Go through no entry. - "))
        self.assertNotIn("One whose entries give a test no way in", self.skill)
        # The last item comes after it and holds both forms, each with one example, and what the plan then says.
        last = item[:item.index("Report the result under the `manifest` step")]
        for said in ("`Public callable|class|name dotted.name`", "`Public name pkg.__version__`",
                     "`Export <name> of <path>`", "(`Export parse of src/index.ts`;",
                     "usually ends the job without a test; `plan_capabilities` says so in `notice`"):
            self.assertIn(said, last)
        # The item says of whom that does not hold, as the notice's list has it (graph_contract.words_only; the
        # test of the notice asks each case of the code): a leaf of C, C++, Rust or Go source whose own source the
        # job's build shell builds gets tests of its own language, which no entry lets in, and making it internal
        # would turn their design off. A leaf of such source without a build shell, and one whose source the shell
        # does not build, is asked for pytest files, has no name to enter by and is named: an entry, a check or a
        # shell that builds it is what it needs, and where no shell can be declared the first two. The shell is
        # the one the job reads in the repository. What stays unasked is said: the toolchain, and which files a
        # cmake shell builds. Before, the item ended with the sentence on an external capability whose entries
        # are sentences only, which says of a leaf the job designs tests of its own language for that it usually
        # ends the job without a test.
        after = ("or leave it internal. The notice does not name a leaf of C, C++, Rust or Go source whose own source "
                 "the job's build shell builds: the job designs tests of its own language for it (step 6; step 0 says "
                 "when the manifest names the shell and where the toolchain stands), and those enter by no entry. Leave "
                 "it external. The notice does not ask for the toolchain: where it is missing for the job, such a leaf "
                 "is asked for pytest files and is not named either. Whether a shell builds the leaf's own source is "
                 "asked of a `sources` shell alone: under a `cmake` shell every leaf of C or C++ source counts as "
                 "built, since which files that shell builds is known only once the tree is configured, and a build "
                 "shell of Rust or of Go takes every leaf of that language out of the list, whichever crate or module "
                 "holds its files. A leaf of such source without a build shell is named like any other, and so is a "
                 "leaf of C or C++ source none of whose source files a shell of the kind `sources` holds in its "
                 "patterns (a leaf of headers alone counts as built): where the job has a pytest command it asks such a "
                 "leaf for pytest files (step 6 for the leaf without a shell; the review's readiness names the other: "
                 "`knockout_units_missing`), which enter through the `Public` and `Program` entries alone. Declare a "
                 "build shell that builds its source (step 3) or give it a check or, where the job has a pytest "
                 "command, such an entry of a name its users reach from Python, after which the notice no longer names "
                 "it; where no shell can be declared (a Rust crate that builds only a `cdylib`), the check or that "
                 "entry is the way. A job without a pytest command asks nobody for tests of such a leaf: there an entry "
                 "takes it off the list and gives it no test, and the notice offers none where the plan shows no such "
                 "command (no retained check starts pytest, no selected capability holds Python source). A leaf that "
                 "owns a Python script beside its Rust or Go source is a Python leaf until the manifest names the shell "
                 "(step 6), and is named until then. The notice reads the shell as the job does where planning has the "
                 "repository: the manifest's entry, else the `Cargo.toml` or `go.mod` at the project's top, and where "
                 "that file gives the job no shell (such a crate, or a workspace without a package of its own) the leaf "
                 "is named. Report the result under the `manifest` step")
        self.assertIn(after, item)
        for gone in ("is not among them", "its tests are of its own language and enter by no entry"):
            self.assertNotIn(gone, self.skill)
        # What the sentences lean on stands where they say: step 6 has the pytest files in the same words. (The
        # two things the pointer to step 0 names are held to step 0's paragraph by the test of a compiled leaf's
        # design, above.)
        self.assertIn("where the job has a pytest command it asks such a leaf for pytest files, as before a job designed "
                      "for these languages", self.skill[self.skill.index(" 6. **Leaf tests (on by default).**"):])
        self.assertEqual(self.skill.count("(`Export "), 1)

    def test_the_environment_tool_is_asked_as_the_skill_says_and_refuses_what_the_skill_says_it_refuses(self):
        import inspect
        from nanolize import mcp_server, test_environment
        # Before: "drop ... heavy optional frameworks unless the checks you will map need them". In a repository
        # without tests the host maps no check, so that sentence took the project's own dependencies out.
        for gone in ("heavy optional frameworks", "unless the checks you will map need them", "a new directory (`test-env-2`)",
                     "refuses options of pip and local paths", "which you add to the requirements yourself"):
            self.assertNotIn(gone, self.skill)
        proposal = test_environment.propose_test_environment(self.root)
        for field in ("runtime_dependencies", "other_groups", "conditional_dependencies", "notes", "suggested_requirements"):
            self.assertIn(field, proposal)
            self.assertIn("`" + field + "`", self.skill, field)
        self.assertEqual((proposal["runtime_dependencies"], proposal["other_groups"], proposal["project"]["import_names"]),
                         (["requests"], {"extra:gpu": ["torch"]}, ["pkg"]))
        repairs = " ".join(self.page("test-environment.md").split())
        self.assertIn("its `project.import_names` are the modules that `prepare_test_environment` would have returned "
                      "as `isolation.target_modules`", repairs)
        for said in ("as [the test environment](references/test-environment.md) says: what is missing is added with "
                     "`mode=\"add\"`, in three rounds at most and within the 60 minutes; a GPU build comes from the "
                     "package index you name (`index_url`, `extra_index_urls`: any `https` index, which the receipt "
                     "records); code that a build compiles gets a preparation recipe, always",
                     "[The test environment](references/test-environment.md) has the command for the look and the rule "
                     "for an unattended run."):
            self.assertIn(said, self.skill)
        self.assertIn("the target's modules, for the checks' runtime audits (`project.import_names` of "
                      "`propose_test_environment(path)`, which only reads the repository)", self.skill)
        # The tool's own parameters and defaults: the answer after 30 seconds, the 60 minutes of an environment,
        # the three additions.
        tool = inspect.signature(mcp_server.prepare_test_environment).parameters
        self.assertEqual({name: tool[name].default for name in ("mode", "wait", "timeout", "index_url", "extra_index_urls")},
                         {"mode": "create", "wait": 30, "timeout": 3600, "index_url": None, "extra_index_urls": None})
        self.assertEqual((test_environment.MODES, test_environment.MAX_ADDITIONS, test_environment.DEFAULT_TIMEOUT),
                         (("create", "add", "status"), 3, 60 * 60))
        for said in ("The installation runs in the background, and the call answers after 30 seconds with `status` `ready`, "
                     "`failed` or `running`. While it is `running`, ask with `mode=\"status\"` and the same `path` and "
                     "`output_dir` (or with exactly the same arguments, which name the same installation)",
                     "never call again with another `timeout` or another list, which is refused as a second environment in "
                     "that directory",
                     "An environment's installations may take 60 minutes in all: that is the tool's own limit (`timeout`, set "
                     "when the environment is created; `allowed_seconds` of an answer says what the installer has), so "
                     "leave it as it is",
                     "No mode writes into the repository: the environment's directory lies outside it.",
                     "It takes none after a creation whose install step failed (pip installed nothing then: a mistyped "
                     "name is corrected in a new environment, not in an addition) and none after an installation that was "
                     "cut off",
                     "An addition is also refused when fewer than two minutes of the 60 are left: go on with the "
                     "environment as it is.",
                     "(the URL of a direct reference, `name @ https://...`, holds no credentials and no query either)",
                     "(`cuda_tag`; null says that the distribution states no build, as NVIDIA's own builds and builds from "
                     "source do not either: it is not \"without CUDA\")",
                     "`prepare_test_environment(path, <working root>/test-env, [<what is missing>], allow_execution=True, "
                     "mode=\"add\")`",
                     "An environment takes three additions, which are the three rounds of repair a run has",
                     "Never install into an environment with a shell",
                     "Any index is yours to name without asking, as long as its URL is `https` and holds no credentials, "
                     "no query and no `$`, backslash or quote",
                     "The receipt names each install step's index (`indexes`: the one you named, else the server's "
                     "`PIP_INDEX_URL`, else pip's default; one that only a pip configuration file names is not read).",
                     "needs a preparation recipe, always",
                     "When the three additions or the 60 minutes are spent, go on with the environment as it is"):
            self.assertIn(said, self.skill + " " + repairs)  # the step, and the page it names for the repairs
        # What the tool refuses, each before anything is made: an index that is not https or that carries a name or a
        # token, an option of pip among the requirements, a status or an addition where no environment is.
        made = self.base / "environment"

        def prepare(requirements=("pytest",), **given):
            return test_environment.prepare_test_environment(self.root, made, list(requirements), allow_execution=True, **given)
        for given, reason in (({"index_url": "http://packages.example/simple"}, "not_https"),
                              ({"index_url": "https://user:secret@packages.example/simple"}, "credentials_in_url"),
                              ({"extra_index_urls": ["https://packages.example/simple?token=1"]}, "query_or_fragment")):
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, "Refusing package index .*: " + reason):
                prepare(**given)
        for url in ("https://packages.example/simple/$HOME", "https://packages.example/simple'", "https://packages.example/a\\b"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "Refusing package index .*: unsafe_character"):
                prepare(index_url=url)
        with self.assertRaisesRegex(ValueError, "pip_option"):
            prepare(["--index-url=https://packages.example/simple"])
        # A direct reference holds no name, no password and no query (a token or a signature would stand there);
        # the fragment is the reference's own.
        for requirement, reason in (("wheel-x @ https://packages.example/x.whl?signature=1", "query_in_url"),
                                    ("wheel-x @ https://user:secret@packages.example/x.whl", "credentials_in_url")):
            with self.subTest(requirement=requirement), self.assertRaisesRegex(ValueError, "Refusing requirement .*: " + reason):
                prepare([requirement])
        self.assertIsNone(test_environment._unsafe_reason("wheel-x @ https://packages.example/x.whl#sha256=ab"))
        with self.assertRaisesRegex(ValueError, "holds no test environment"):
            test_environment.prepare_test_environment(self.root, made, mode="status")
        with self.assertRaisesRegex(ValueError, "mode add needs an environment"):
            prepare(mode="add")
        self.assertFalse(made.exists())
        # No mode writes into the repository: a status question for a directory in it is refused, as a creation is.
        with self.assertRaisesRegex(ValueError, "A test environment lies outside the target repository"):
            test_environment.prepare_test_environment(self.root, self.root / "environment", mode="status")
        with self.assertRaisesRegex(ValueError, "Create the test environment outside the target repository"):
            test_environment.prepare_test_environment(self.root, self.root / "environment", ["pytest"], allow_execution=True)
        # What takes no addition, by the tool's own refusals of environments in those states (their receipts are
        # written here; nothing is installed): a creation whose install step failed, an installation that was
        # cut off, the fourth addition, and one with less than two minutes left.
        done = {"name": "create_venv", "status": "passed", "duration_seconds": 5}

        def environment(name, **receipt):
            directory = self.base / ("environment-" + name)
            (directory / test_environment.PYTHON).parent.mkdir(parents=True)
            (directory / test_environment.PYTHON).write_text("")
            (directory / test_environment.RECEIPT).write_text(json.dumps({
                "schema_version": 1, "operation": "test_environment", "repository": str(self.root), **receipt}))
            return directory
        installed = {"name": "install_requirements", "status": "passed", "duration_seconds": 5}
        for name, receipt, said in (
                ("failed", {"status": "failed", "steps": [done, {**installed, "status": "failed"}]},
                 "installed none of its requirements .* create a new environment in a new directory with the corrected list"),
                ("cut", {"status": "failed", "reason": "preparation_interrupted", "steps": [done]},
                 "was cut off .* create a new environment in a new directory"),
                ("spent", {"status": "ready", "additions": 3, "steps": [done, installed]}, "has had its 3 additions"),
                ("late", {"status": "ready", "time_limit_seconds": 3600, "steps": [done, {**installed, "duration_seconds": 3500}]},
                 "too few for an addition")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, said):
                test_environment.prepare_test_environment(self.root, environment(name, **receipt), ["requests"],
                                                          allow_execution=True, mode="add", wait=0)
        self.assertEqual((test_environment.MIN_ADDITION_SECONDS, test_environment.PIP_DEFAULT_INDEX),
                         (120, "https://pypi.org/simple"))
        self.assertIn("preparation_interrupted", test_environment.CUT_OFF)
        # A stop ends the worker of an installation that still runs, and a build that states no CUDA has no tag.
        from nanolize import stop
        self.assertEqual(stop.WORKERS["nanolize.test_environment"], "environment_installer")
        self.assertIn("`stop_nanolize_processes`, which ends a running installation too: `failed`, `preparation_interrupted`",
                      repairs)
        [framework] = test_environment._accelerator_block(
            {"torch": {"version": "2.5.0a0+872d972e41.nv24.08", "requires": []}})["frameworks"]
        self.assertIsNone(framework["cuda_tag"])
        self.assertNotIn("always prepare it", self.entry)
        self.assertIn("Its installation runs in the background and may take 60 minutes in all; what is missing is added to "
                      "it, in three rounds at most, and any `https` package index is yours to name.", self.entry)
        self.assertIn("with a supplied interpreter the target's modules are `project.import_names` of "
                      "`propose_test_environment`", self.entry)
        for said in ("`mode=\"add\"` adds what a trial of the checks shows to be missing, three times at most",
                     "--mode add|status, --index-url, --extra-index-url, --wait"):
            self.assertIn(said, self.readme)

    def test_the_trial_is_called_and_read_as_the_tool_takes_and_answers_it(self):
        import inspect
        from nanolize import check_trial, mcp_server
        self.assertIn("trial", inspect.signature(mcp_server.capture_capability_baseline).parameters)
        # The call the skill writes names settings the trial takes, and its two limits are the ten minutes of
        # waiting and the fifteen of running that the skill gives.
        call = self.skill[self.skill.index("11. **Try the checks before the review.** Call `capture_capability_baseline("):]
        call = call[:call.index("})`") + 3]
        self.assertLessEqual(set(re.findall(r'"([a-z_]+)":', call)), check_trial.SETTINGS)
        self.assertEqual((check_trial.QUEUE_SECONDS, check_trial.RUN_SECONDS), (10 * 60, 15 * 60))
        for said in ("The trial waits at most 10 minutes for a node, which is all the waiting for a GPU a run does before "
                     "Submit, and its items run at most 15 minutes in all; the copy of the original and a scheduler that "
                     "leaves a submission unanswered come on top.",
                     "It holds nothing up: its `status` is `completed`, `partial` (some items say `not_tried`, and "
                     "`summary.not_tried_reasons` counts why) or `skipped` (nothing was tried).",
                     "All of it runs as the job's worker will run it: from a worker's environment, not from your shell's, "
                     "and with the original checkout and the state out of sight.",
                     "Read its `summary`, act on it and try again, one trial after each repair and three at most"):
            self.assertIn(said, self.skill)
        # What the page says a trial answers is what the code has: the modules of one probe, the item of those it
        # left out, the reasons of what was not tried, the checks of one trial, the wait of the empty batch.
        told = " ".join(self.page("events-and-results.md").split())
        self.assertEqual((check_trial.PROBE_MODULES, check_trial.REST, check_trial.MAX_SAMPLED, check_trial.GPU_LESS_WAIT),
                         (200, "+rest", 60, 60))
        for said in ("An import probe imports up to 200 modules of a capability", "`trial-import-<capability>+rest`",
                     "at most 60 probes and checks in all", "did not start it within a minute",
                     "`not_tried_reasons." + check_trial.NO_MODULE + "`", "`" + check_trial.NEEDS_GPU + "`"):
            self.assertIn(said, told)
        self.assertIn("`" + check_trial.NO_CASE + "` among the reasons for a check all of whose cases were skipped", self.skill)
        # The state root of a trial lies outside the repository, as a review's does: refused before anything is made.
        from nanolize import capabilities
        plan = capabilities.plan_capabilities(self.root, self.manifest, scope_preset="all")
        with self.assertRaisesRegex(ValueError, "Execution state must be outside the original repository"):
            check_trial.run(self.root, plan, allow_execution=True, settings={"state_root": str(self.root / "trial-state")})
        self.assertFalse((self.root / "trial-state").exists())
        # The counts a delivery's result holds of the trial are the ones the page lists.
        counted = check_trial.counts({"status": "partial", "where": {"kind": "local"}, "gpu_less_batch": {"status": "refused"},
                                      "summary": {"items": 3, "passed": 1, "failed": 1, "not_tried": 1}})
        listed = told[told.index("(`result.trial`: "):]
        self.assertEqual(re.findall(r"`([a-z_]+)`", listed[len("(`result.trial`: "):listed.index(")")]), list(counted))
        self.assertIn("(`result.trial` has its counts)", self.skill)
        # What a summary holds for a trial that found a module missing, cases skipped for a device, a partition that
        # takes no batch without a GPU and a check of 20 GB: the fields the skill tells the host to read.
        summary = check_trial.summarize([
            {"kind": "import_probe", "name": "trial-import-core", "outcome": "failed", "status": "failed", "capabilities": ["core"],
             "not_imported": [{"module": "pkg.core", "error": "ModuleNotFoundError", "missing": "torch", "message": "none"}]},
            {"kind": "check", "name": "tests", "outcome": "passed", "status": "passed", "peak_rss_mb": 20000.0,
             "duration_seconds": 3.0, "cases": {"skipped": 2}, "case_skips": [{"reason": "CUDA not available", "cases": 2}]},
            {"kind": "check", "name": "later", "outcome": "not_tried", "reason": check_trial.NO_NODE},
            {"kind": "check", "name": "empty", "outcome": "not_tried", "reason": check_trial.NO_CASE}], {"status": "refused"})
        self.assertEqual((summary["modules_not_imported"][0]["module"], summary["missing_modules"], summary["failed_items"]),
                         ("pkg.core", ["torch"], ["trial-import-core"]))
        self.assertEqual(summary["skipped_cases"], {"cases": 2, "checks": 1, "reasons": [{"reason": "CUDA not available", "cases": 2}]})
        self.assertEqual((summary["gpu_less_batch"], summary["batch_memory_mb"], summary["not_tried_reasons"]),
                         ("refused", 40960, {"no_node": 1, "no_case_ran": 1}))
        waited = check_trial.summarize([], {"status": "accepted", "started": False})
        self.assertEqual((waited["gpu_less_batch"], waited["gpu_less_batch_started"]), ("accepted", False))
        self.assertIn("`accepted` with `gpu_less_batch_started: false`", told)
        step = self.skill[self.skill.index("11. **Try the checks before the review.**"):self.skill.index("Finish with `status=\"done\"`")]
        for field in ("modules_not_imported", "missing_modules", "skipped_cases", "gpu_less_batch", "failed_items", "batch_memory_mb"):
            self.assertIn(field, summary)
            self.assertIn("`" + field + "`", step, field)
        # The memory of a batch is set from that number, and no longer never by the host.
        self.assertNotIn("Do not add it by yourself", self.skill)
        self.assertIn("or when the trial of step 11 measured more (`summary.batch_memory_mb` above 32768", self.skill)
        from nanolize import check_executor
        self.assertEqual(check_executor.DEFAULT_MEMORY_MB, 32768)
        self.assertEqual(check_executor.normalize({"kind": "auto", "memory_mb": summary["batch_memory_mb"]})["memory_mb"], 40960)

    def test_what_cannot_get_a_valid_test_is_carried_with_its_reason_and_the_result_says_so(self):
        from nanolize import capabilities
        from nanolize.job_tools import freeze
        # The three reasons a host knows before the review, and the owner's own; the default and its opposite.
        self.assertLessEqual({"owner_choice", "no_valid_test", "not_importable", "needs_gpu", "compiled_code"},
                             set(capabilities.CARRY_REASONS))
        self.assertEqual((capabilities.UNTESTED, capabilities.UNTESTED_DEFAULT), (("keep", "rewrite", "drop"), "keep"))
        for said in ("**What cannot be verified here is settled before the review, as `untested=` says.**",
                     'goes into the manifest as `"untested_capabilities": "keep"`, `"rewrite"` or `"drop"`; where they '
                     "said nothing, write nothing, which is `keep`",
                     '"reason": "not_importable" | "skipped_for_missing_package" | "cause_not_readable" | "needs_gpu" | '
                     '"all_cases_skipped" | "gpus_beyond_node" | "compiled_code"',
                     "Where every selected capability would be kept or dropped so, end the run at stage 01 with that as "
                     "the reason."):
            self.assertIn(said, self.skill)
        # A plan takes the declaration only where every file of the capability is carried, and names it apart from
        # the owner's choice, as the receipt and the result then do.
        declared = {**self.manifest, "carry": ["pkg/extra.py"], "carried_capabilities": [
            {"capability": "extra", "reason": "not_importable", "note": "torch is not installable here"}]}
        plan = capabilities.plan_capabilities(self.root, declared, scope_preset="all")
        self.assertEqual(capabilities.carried_report(plan, notes=True), {
            "files": 1, "capabilities": declared["carried_capabilities"], "without_valid_test": ["extra"], "by_choice": [],
            "files_without_reason": 0})
        with self.assertRaisesRegex(ValueError, "is not carried: 1 of its files are not under carry"):
            capabilities.plan_capabilities(self.root, {**declared, "carry": []}, scope_preset="all")
        self.assertEqual(capabilities.untested_policy(plan["manifest"]), "keep")  # nothing written: the default
        rewrite = capabilities.plan_capabilities(self.root, {**self.manifest, "untested_capabilities": "rewrite"}, scope_preset="all")
        self.assertEqual(capabilities.untested_policy(rewrite["manifest"]), "rewrite")
        # What a job says at its seal and in its result: the declared ones carried, the others rewritten.
        told = {"by_cause": {"environment": ["extra"]}, "advice": freeze.ADVICE + "."}  # by the declared reason
        self.assertEqual(freeze.untested_capabilities({**plan, "unverified_capabilities": []}, {"leaf_coverage": {"missing": ["core", "extra"]}}),
                         {"policy": "keep", "carried": ["extra"], "rewritten": ["core"], **told})
        # The files decide: a capability whose every file is under carry is carried whether or not the manifest
        # says why. And the probe of the carried modules has the states the page names.
        undeclared = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["pkg/extra.py"]}, scope_preset="all")
        self.assertEqual(freeze.untested_capabilities({**undeclared, "unverified_capabilities": []},
                                                      {"leaf_coverage": {"missing": ["core", "extra"]}}),
                         {"policy": "keep", "carried": ["extra"], "rewritten": ["core"]})
        self.assertEqual(freeze.untested_capabilities({**plan, "unverified_capabilities": []},
                                                      {"leaf_coverage": {"missing": ["core"], "exempted": ["extra"]}}),
                         {"policy": "keep", "carried": ["extra"], "rewritten": ["core"], "exempted": ["extra"], **told})
        from nanolize import check_trial
        probe = check_trial.carried_imports(undeclared, self.root, repository=self.root)
        self.assertLessEqual({"status", "imported", "not_imported", "not_imported_on_original", "not_compared", "not_probed"},
                             set(probe))
        self.assertEqual((probe["status"], check_trial.CARRIED_SECONDS), ("not_tried", 900))  # no check names an interpreter
        owned = " ".join(self.page("owner-checks.md").split())
        events = " ".join(self.page("events-and-results.md").split())
        for said in ("The exemption only keeps the job from stopping. The result still lists the capability: under "
                     "`untested_capabilities.carried` and `untested_capabilities.exempted`, and under "
                     "`carried_files.without_valid_test`.",
                     "a capability that owns files, all of them under `carry`, is carried whether or not the manifest says "
                     "why",
                     "only one that imports in the original counts against the delivery (`carried_files.import_probe`)"):
            self.assertIn(said, owned)
        for said in ("`import_probe.status` is `passed`, `failed`, `partial` (a carried module was not probed, or could not "
                     "be held against the original: `not_probed`, `not_compared`) or `not_tried`.",
                     "the result counts it under `carried_files.import_probe.not_imported_on_original`",
                     "and `exempted` (present only when a carried capability is exempted from needing a valid test: it is "
                     "under `carried` too)",
                     "or carried unchanged because every file of theirs is under the manifest's `carry`"):
            self.assertIn(said, events)
        # The page's example is a declaration the code reads, and the option is in the entry's usage line.
        example, left_out = self.blocks("Capabilities that are kept or left out")
        self.assertLessEqual({entry["reason"] for entry in example["carried_capabilities"]}, set(capabilities.CARRY_REASONS))
        self.assertLessEqual({entry["reason"] for entry in left_out["dropped_capabilities"]}, set(capabilities.DROP_REASONS))
        self.assertIn(example["untested_capabilities"], capabilities.UNTESTED)
        front = (ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split("---")[1]
        self.assertIn("[untested=keep|rewrite|drop]", front)
        self.assertIn("- `untested=keep|rewrite|drop` (default `keep`)", self.entry)

    def test_code_that_cannot_run_here_is_carried_for_the_scope_and_is_then_no_leaf_without_a_check(self):
        # A hosted run left a module selected that is compiled only for another architecture: no check of its
        # machine could enter it, the trial named nothing of it, and the skill had no word for it. The review's
        # audit was blocked for the leaf, and the job's first baseline was no usable oracle for that alone.
        import sys
        from nanolize import capabilities
        from nanolize.execution_readiness import audit_execution_readiness
        self.assertIn(
            "A selected capability whose code cannot run on this machine at all (it is built only for another processor "
            "architecture or another operating system: a module compiled only for `aarch64`, a platform's own source file) "
            "is carried before Submit, since no check here can cover it and the trial therefore names nothing of it: "
            'its files under `carry`, the capability in `"carried_capabilities"` with the reason `needed_by_scope` (the '
            "code that stays declares it) and among `locked`, which is the one reason under which a carried capability "
            "without a check is no selected leaf that lacks one.", self.skill)
        # The fixture without its surfaces (an internal capability needs no check of its own), core with a check.
        nodes = [{key: value for key, value in node.items() if key not in ("surface", "interface")}
                 for node in self.manifest["capabilities"]]
        manifest = {**self.manifest, "capabilities": nodes, "checks": [{
            "name": "adds", "capabilities": ["core"], "compare": "output",
            "argv": [sys.executable, "-c", "import pkg.core; print(pkg.core.add(1, 2))"]}]}

        def audit(manifest):
            found = audit_execution_readiness(self.root, capabilities.plan_capabilities(self.root, manifest, locked=["extra"]))
            return (found["status"], [(issue["code"], issue.get("capabilities")) for issue in found["issues"]],
                    found["coverage"]["exempted_source_leaves"])
        missing = ("blocked", [("selected_leaf_checks_missing", ["extra"])], [])
        self.assertEqual(audit(manifest), missing)  # left selected: a leaf that lacks a check
        carried = lambda reason: {**manifest, "carry": ["pkg/extra.py"], "carried_capabilities": [
            {"capability": "extra", "reason": reason, "note": "built only for another architecture"}]}
        self.assertEqual(audit(carried("needed_by_scope")), ("ready", [], ["extra"]))  # as the sentence says
        # The one reason: carried for want of a test, or by its owner's choice, it still wants its check.
        for reason in ("compiled_code", "owner_choice"):
            self.assertEqual(audit(carried(reason)), missing, reason)

    def test_a_baseline_that_only_lacks_a_check_of_a_selected_leaf_is_the_jobs_to_settle_not_the_hosts_to_correct(self):
        # The same run's host read the first capture's `baseline_unusable` as a fault of its manifest, cancelled the
        # job and submitted again. The job settles such a leaf itself before its seal, and the capture after that
        # is usable: nothing was to be corrected. The rule's sentence, held to what the audit, the settle and the
        # baseline's rule answer for each of its words.
        import sys
        import tempfile
        from nanolize import capabilities, execution, untested
        from nanolize.execution_readiness import audit_execution_readiness
        self.assertIn(
            "Do that once, and not at all for a `no_behavior_contract` whose only cause is selected leaves without a "
            "check (the job's `execution-readiness.json` holds no issue but `selected_leaf_checks_missing`) while the "
            "design is on and the option is not `rewrite`: the job settles those leaves by itself (not one you carried, "
            "which wants its exemption: step 11), so let it go on, and the capture after its settle, the last before its "
            "seal, is the one that counts.", self.skill)
        nodes = [{key: value for key, value in node.items() if key not in ("surface", "interface")}
                 for node in self.manifest["capabilities"]]
        reviewed = {**self.manifest, "capabilities": nodes, "checks": [{
            "name": "adds", "capabilities": ["core"], "compare": "output",
            "argv": [sys.executable, "-c", "import pkg.core; print(pkg.core.add(1, 2))"]}]}
        # Every check passed and the baseline holds no issue; its record of the modules the check loaded says
        # what the check needs, so that the settle can decide what nothing that stays needs.
        passed = {"issues": [], "checks": [{"name": "adds", "status": "passed", "runtime": {"modules": [
            {"name": "pkg.core", "origin": str(self.root / "pkg" / "core.py")}]}}]}

        def captured(plan):
            """(why a baseline of ``plan`` whose checks all passed is no usable oracle, or None; the audit's issues)."""
            audit = audit_execution_readiness(self.root, plan)
            with tempfile.TemporaryDirectory() as name:
                (Path(name) / "execution-readiness.json").write_text(json.dumps(audit))
                try:
                    execution._require_behavior_baseline({"job_dir": name}, passed, stable_output=True)
                except execution.BaselineUnusable as error:
                    return error.kind, [issue["code"] for issue in audit["issues"]]
            return None, [issue["code"] for issue in audit["issues"]]

        def settled(option):
            """The plan of the review with ``option``, and the plan the job has once it has settled it (None
            where it settles nothing)."""
            manifest = {**reviewed, **({"untested_capabilities": option} if option else {})}
            plan = capabilities.plan_capabilities(self.root, manifest, scope_preset="all")
            record = untested.decide(plan, passed, self.root)
            if record is None:
                return plan, None
            manifest, excluded = untested.apply(record, plan["manifest"], [])
            return plan, capabilities.plan_capabilities(self.root, manifest, scope_preset="all", excluded=excluded)
        for option, kept in ((None, True), ("drop", False), ("keep", True)):  # nothing written: keep, the default
            with self.subTest(option=option):
                plan, after = settled(option)
                # The first capture: the event's kind, and its only cause in the job's record.
                self.assertEqual(captured(plan), ("no_behavior_contract", ["selected_leaf_checks_missing"]))
                # The capture after the settle: the leaf is kept as the original's or left out, and nothing is wrong.
                self.assertEqual(("extra" in after["selection"]["kept"], captured(after)), (kept, (None, [])))
        # With `rewrite` the job settles nothing: the cause stays, and the rule above it applies.
        plan, after = settled("rewrite")
        self.assertEqual((after, captured(plan)), (None, ("no_behavior_contract", ["selected_leaf_checks_missing"])))
        # "Only cause": with no output comparison beside it, the settle does not make the baseline usable.
        bare = {**reviewed, "checks": [{**reviewed["checks"][0], "compare": "exit"}], "untested_capabilities": "keep"}
        plan = capabilities.plan_capabilities(self.root, bare, scope_preset="all")
        manifest, excluded = untested.apply(untested.decide(plan, passed, self.root), plan["manifest"], [])
        self.assertEqual(captured(capabilities.plan_capabilities(self.root, manifest, scope_preset="all", excluded=excluded)),
                         ("no_behavior_contract", ["behavior_output_contract_missing"]))

    def test_the_texts_state_carry_and_untested_as_the_conversion_and_the_plan_take_them(self):
        import inspect
        from nanolize import capabilities, graph_contract, mcp_server
        # The options and their defaults, in the entry's usage line and in its list; the earlier spelling is in no
        # text a host or a user reads.
        front = (ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split("---")[1]
        for option in ("[pair=on|off]", "[carry=auto|PATHS]", "[untested=keep|rewrite|drop]"):
            self.assertIn(option, front)
        for said in ("- `carry=auto`, paths, or both (default: nothing is kept by this option)",
                     "- `untested=keep|rewrite|drop` (default `keep`)",
                     '`propose_contract(..., carry=["auto", "<path>", ...], inputs=[<the paths the preparation recipes '
                     'declare as their "inputs">])`',
                     "A path that matches nothing is refused by the tool: show the user the refusal and work around "
                     "nothing",
                     "A path under `carry=` is never dropped and never rewritten, whatever `untested=` says.",
                     'The manifest gets `"untested_capabilities": "keep"`, `"rewrite"` or `"drop"` from `untested=`, and '
                     "nothing for it without the option, which is `keep`."):
            self.assertIn(said, self.entry)
        pages = [self.skill, self.entry, self.readme, self.chinese,
                 *(" ".join(self.page(name).split()) for name in ("owner-checks.md", "events-and-results.md",
                                                                   "scheduler.md", "test-environment.md"))]
        for text in pages:
            for gone in ("untested=carry", "carry|rewrite", "is carried, not rewritten"):
                self.assertNotIn(gone, text)
        self.assertEqual((capabilities.UNTESTED, capabilities.UNTESTED_DEFAULT), (("keep", "rewrite", "drop"), "keep"))
        self.assertEqual(capabilities.untested_policy({"untested_capabilities": "carry"}), "keep")  # a record of before
        # The conversion takes the list and the recipes' inputs, by those names, and answers what the skill reads.
        self.assertLessEqual({"carry", "inputs"}, set(inspect.signature(mcp_server.propose_contract).parameters))
        self.assertIn("`propose_contract(path, manifest_path, output_path, inputs=[...])`", self.skill)
        converted, report = graph_contract.convert(self.root, self.manifest, keep=["pkg/extra.py"], inputs=[])
        self.assertEqual((converted["carry"], converted["carried_capabilities"]),
                         (["pkg/extra.py"], [{"capability": "extra", "reason": "owner_choice", "note": "carry=pkg/extra.py"}]))
        self.assertLessEqual({"files", "tokens", "share_of_source", "by_reason"}, set(report["carried"]))
        self.assertEqual(report["carried"]["files"][0]["reason"], "owner_choice")
        _, plain = graph_contract.convert(self.root, self.manifest)  # without the option nothing is kept, and the list is there
        self.assertEqual((plain["carried"]["files"], plain["carry_candidates"]), ([], []))
        # One list of inputs for each recipe; the manifest says of each file why it is carried, and the report says
        # in sentences what the rule could not judge (here: two declared inputs that name nothing).
        by_recipe, told = graph_contract.convert(self.root, self.manifest, keep=["auto", "pkg/extra.py"],
                                                 inputs=[["setup.py", "pkg"], ["tools/gen.py"]])
        self.assertEqual(by_recipe["carry_reasons"], {"pkg/extra.py": "owner_choice"})
        self.assertEqual(len(told["carry_notes"]), 2)
        for said in ('give a list for each recipe (`inputs=[["setup.py", "pkg/ext"], ["tools/gen.py"]]`; a flat list is one '
                     "recipe's)",
                     '(`"carry_reasons"`: `data_table`, `owner_choice` or `kept_by_rule`)',
                     "Read `carry_notes` of the report and pass each sentence on",
                     "no code is then kept by a list or by the rule, and the files that are pure data tables are carried "
                     "as before (`carry=false` would turn that off; pass it only where the user asks for it)"):
            self.assertIn(said, self.skill)
        with self.assertRaisesRegex(ValueError, "carry names a path that matches no file of the original that can be "
                                                "carried: pkg/nope.py"):
            graph_contract.convert(self.root, self.manifest, keep=["pkg/nope.py"])
        for said in ('`carry=["auto"]`, `carry=["pkg/kernels/csrc", "pkg/fast_path.py"]`, or both in one list',
                     "their entries under `files` have a `reason` (`owner_choice` for a path, `kept_by_rule` for `auto`), "
                     "and beside `tokens` stand `share_of_source` (percent of the production source) and `by_reason`",
                     "- `carry_candidates`, in every report, with `carry=` or without: what else could be kept.",
                     "Each entry has `paths` (the exact text to type after `carry=`), `files`, `tokens`, `kind`, `by_rule`, "
                     "`capabilities` and `hint`.",
                     "A conversion that refuses with `carry names a path that matches no file of the original that can "
                     "be carried` wrote nothing.",
                     "an unattended run ends at stage 01 with the refusal as the reason"):
            self.assertIn(said, self.skill)
        from nanolize import keep_rule
        for kind in (keep_rule.DEVICE_KERNEL, keep_rule.COMPILED_CODE, keep_rule.PROCESSOR_KERNEL, keep_rule.HINTED,
                     graph_contract.DATA_TABLE):
            self.assertIn("`" + kind + "`", self.skill, kind)
        for suffix in keep_rule.DEVICE:  # the device suffixes the rule goes by, as the texts list them
            for text in (self.skill, self.entry, self.readme, self.chinese):
                self.assertIn("`" + suffix + "`", text, suffix)
        # What the host leaves out before the review is named in the manifest with a reason the plan takes: one
        # of the two groups that follow the option, never a required capability, never one that is carried.
        owned = " ".join(self.page("owner-checks.md").split())
        for reason, (group, _) in capabilities.REASONS.items():
            self.assertIn("`" + reason + "`", owned, reason)
            if group:
                self.assertIn("`" + group + "`", owned, group)
        [listed] = re.findall(r'- `drop`: leave the capability out of the selection and add '
                              r'`\{"capability": "<id>", "reason": ([^,]+), "note"', self.skill)
        self.assertEqual({reason.strip('" ') for reason in listed.split("|")},
                         set(capabilities.DROP_REASONS) - {"no_valid_test"})  # that one is a job's, at the end of its freeze
        dropped = {**self.manifest, "dropped_capabilities": [{"capability": "extra", "reason": "needs_gpu", "note": "no GPU"}]}
        plan = capabilities.plan_capabilities(self.root, dropped, scope_preset="all", excluded=["extra"])
        self.assertEqual(plan["dropped_capabilities"], [{"capability": "extra", "reason": "needs_gpu", "group": "hardware",
                                                         "when": "before_submit", "files": 1,
                                                         "tokens": plan["dropped_capabilities"][0]["tokens"]}])
        for bad, why in (({"capability": "core", "reason": "needs_gpu"}, "is required: every selection keeps it"),
                         ({"capability": "extra", "reason": "not_importable"},
                          "what the test environment is to blame for is kept, not dropped")):
            with self.assertRaisesRegex(ValueError, why):
                capabilities.plan_capabilities(self.root, {**self.manifest, "dropped_capabilities": [bad]}, scope_preset="all")
        # A path under carry is never dropped: the plan refuses the entry, and the skill has the host keep it.
        with self.assertRaisesRegex(ValueError, "a file of which carry names"):
            capabilities.plan_capabilities(self.root, {**dropped, "carry": ["pkg/extra.py"]}, scope_preset="all",
                                           excluded=["extra"])
        self.assertLessEqual({"excluded", "scope_preset"}, set(inspect.signature(mcp_server.submit_execution_review).parameters))
        self.assertLessEqual({"excluded", "scope_preset"}, set(inspect.signature(mcp_server.plan_capabilities).parameters))
        # The trial's summary has the two lists the rule acts on, by these names, and the job has the tool that
        # settles the rest before its seal.
        from nanolize import check_trial
        from nanolize.job_tools import freeze
        tried = check_trial.summarize([], {"status": "accepted", "started": False})
        for key in ("capabilities_all_cases_skipped", "capabilities_gpus_beyond"):
            self.assertEqual((tried[key], tried[key + "_count"]), ([], 0), key)
            self.assertIn("`summary." + key + "`", self.skill, key)
            self.assertIn(key, " ".join(mcp_server.capture_capability_baseline.__doc__.split()), key)
        for key in ("capabilities_skipped_for_environment", "capabilities_not_known"):  # what is the environment's, and what is not known
            self.assertEqual((tried[key], tried[key + "_count"]), ([], 0), key)
            self.assertIn("- `" + key + "` (each `{capability, ", self.skill, key)
            self.assertIn(key, " ".join(mcp_server.capture_capability_baseline.__doc__.split()), key)
        # Every reason of the test environment keeps a capability, and none of them can be given for a drop.
        environment = {reason for reason, (group, _) in capabilities.REASONS.items() if group == "environment"}
        self.assertLessEqual({"not_importable", "skipped_for_missing_package", "cause_not_readable", "gpu_not_in_time",
                              "check_stopped", "original_check_failed", "no_case_on_original"}, environment)
        self.assertFalse(environment & set(capabilities.DROP_REASONS))
        for reason in ("skipped_for_missing_package", "cause_not_readable", "gpu_not_in_time", "check_stopped"):
            self.assertIn("`" + reason + "`", self.skill, reason)
        self.assertEqual(capabilities.skipped_cause({"executed": 0, "skipped": 1}, [
            {"reason": "needs the accelerator vendor's package cupy for CUDA", "cases": 1}], 0), "skipped_for_missing_package")
        self.assertIn("(`skipped_for_missing_package`), also where the same sentence names a device", self.skill)
        self.assertTrue(callable(freeze.settle_untested))
        # What a check that stays needs is kept too, said by an event of its own; the stop rule waits for a later
        # candidate and takes its suggestion back; the name check counts apart what it cannot decide.
        from nanolize.job_tools import joins
        events_page = " ".join(self.page("events-and-results.md").split())
        self.assertIn('event_codes=["untested_capabilities_kept_for_checks"]', inspect.getsource(freeze))
        for text in (self.skill, events_page):
            self.assertIn("`untested_capabilities_kept_for_checks`", text)
        self.assertTrue(callable(freeze.build_told))
        for said in ("A failed preparation gets one author call: the scope's author is told where the build failed. Where "
                     "the build fails twice again on the candidate that follows, the job makes no further call for the "
                     "build alone",
                     "a build that passes later takes the suggestion back"):
            self.assertIn(said, self.skill)
        self.assertIn('"undecided"', inspect.getsource(joins.delivered))
        self.assertIn("`undecided` (names of modules that may bind a name in a way the reader does not follow", events_page)
        self.assertIn("| | `settle_untested` | Before the seal, once in a job: applies the owner's policy",
                      (ROOT / "docs" / "job-tools.md").read_text(encoding="utf-8"))
        # What a delivery lacks also names the files that are neither source nor tests; the name check may end
        # undecided; a job of another tool contract is refused at its resume; a single job says where it checks.
        from nanolize import delivery_lacks, execution, execution_server
        self.assertIn("other_files_gone", delivery_lacks.LISTS)
        for text in (self.skill, events_page, self.readme, self.chinese):
            self.assertIn("`other_files_gone`", text)
        for text in (self.skill, events_page):
            self.assertIn("`other_files_changed`", text)
        self.assertIn("`status` (`passed`; `undecided` where nothing is missing and a name could not be decided; `failed`; "
                      "or `not_checked`)", events_page)
        source = Path(execution.__file__).read_text(encoding="utf-8")
        for said, quoted in (("The job was submitted under another tool contract than this runtime's",
                              '("The job was submitted under another tool contract than this runtime\'s ...")'),
                             ("the check executor is set to this machine (kind local)",
                              '"the check executor is set to this machine (kind local)"')):
            self.assertIn(said, source)
            self.assertIn(quoted, self.skill)
        self.assertIn("dropped_but_selected", Path(execution_server.__file__).read_text(encoding="utf-8"))
        self.assertIn("`dropped_but_selected`", self.skill)
        self.assertIn("`check_stopped`", events_page + " ".join(self.page("owner-checks.md").split()))
        self.assertIn("**One consequence of `untested=drop`, to tell the user.**", self.entry)
        for said in ("The review then opens with it unticked, whatever preset it shows, marked \"Not in this edition\", and "
                     "a Submit that names no selection of its own leaves it out.",
                     "Give its id among `excluded` all the same: to the plan of step 5 (beside the preset), so that the "
                     "plan and a second trial are of the edition that will be made, and, in an unattended run, to "
                     "`submit_execution_review`.",
                     "A plan refuses an entry that names a required capability, one that `\"carried_capabilities\"` names, "
                     "or one with a file under the manifest's `carry`",
                     "So three kinds are kept instead, as under `keep` and with the same reason: a required capability; a "
                     "capability with a file under `carry`",
                     # What the trial knows, and what it does not: its two lists, by the names its summary has.
                     "- `capabilities_all_cases_skipped` and `capabilities_gpus_beyond` (each with its `_count`)",
                     "A capability of which the trial knows nothing certain (it saw only some of its checks, its batch "
                     "did not start in time, its cases were skipped for a reason you cannot read) is not dropped on the "
                     "trial's word",
                     "- `capabilities_skipped_for_environment` (each `{capability, reason}`)",
                     "- `capabilities_not_known` (each `{capability, checks, tried}`)",
                     "Never drop these. Repair the environment first (install the package the skipped cases name) and "
                     "try again",
                     "Not known from this trial: leave it selected, or run its other checks before you decide; never "
                     "leave it out on the trial's word.",
                     "A GPU batch of the trial that only did not start within its ten minutes (`gpu_route` `timed_out`) "
                     "is no lack of hardware either: leave its capabilities selected and say so.",
                     "once (its tool `settle_untested`)",
                     "a check of a capability that stays is its check too, or loads its modules",
                     "**What only the freeze finds, the job settles by itself.**",
                     "Do not cancel the job and do not submit again for any of this, attended or not",
                     "**One consequence of `untested=drop`, to tell the user.**",
                     "A capability that is reached only by a name built at run time (a dispatcher that picks a backend by "
                     "a string, a registry) is not seen as needed.",
                     "`carry=<path>`, `carry=auto` (for device kernels) or `untested=keep` keep it.",
                     # What the last summary names first, and the result fields it names after.
                     "begin your summary with what is not in this edition and what was kept as the original's, before "
                     "anything else",
                     '"Not in this edition: ... (cannot be verified on this machine). To keep them, type `untested=keep` '
                     'or put their paths under `carry=`."',
                     "`result.dropped_capabilities`", "`result.untested_capabilities.by_cause`", "`result.size_parts`",
                     "never count what was dropped as compression", "`result.carry_suggestions`",
                     "`result.carry_candidates`", "`result.carried_joins`", "when a list of it is not empty, `result.lacks`",
                     "Name `result.carry_suggestions` right after the first lines",
                     "**What the run keeps, leaves out and could keep is said without being asked.**",
                     "**What a job settles when its freeze ends cancels nothing.**"):
            self.assertIn(said, self.skill)
        events = " ".join(self.page("events-and-results.md").split())
        for code in ("untested_capabilities_dropped", "untested_capabilities_carried_in_freeze",
                     "untested_environment_advice", "local_pair", "processes_isolated", "processes_by_instruction",
                     "check_rerun_after_signal", "beside_draft_job", "session_commands_read", "carry_candidates",
                     "carry_suggested", "carried_joins_checked", "delivery_lacks"):
            self.assertIn("`" + code + "`", events, code)
        for field in ("dropped_capabilities", "size_parts", "carried_joins", "carry_candidates", "lacks", "pair"):
            self.assertIn("- `" + field + "`", events, field)
        self.assertIn("`carry_suggestions` (`capability`, `paths`, and `why`: `preparation_failed_twice` or "
                      "`performance_still_failed`)", events)
        # Both manuals have the three options in one table, with the same defaults, and a paragraph for each.
        for text, rows in ((self.readme, ("| `carry=` | `auto`, and/or paths (files or folders, separated by commas) | "
                                          "nothing is kept by this option |",
                                          "| `untested=` | `keep`, `rewrite`, `drop` | `keep` |",
                                          "**One job unless you ask for two.**", "**Keeping code as the original's.**",
                                          "**Code that cannot be verified on this machine.**")),
                           (self.chinese, ("| `carry=` | `auto` / 路径（文件或文件夹，逗号分隔；可以和 `auto` 写在一起） | "
                                           "这个选项什么都不保留 |",
                                           "| `untested=` | `keep` / `rewrite` / `drop` | `keep` |",
                                           "**不写就是一个 job。**", "**原样保留代码。**", "**本机没法验证的代码。**"))):
            for said in rows:
                self.assertIn(said, text)

    def test_every_text_states_the_default_of_untested_that_the_code_has(self):
        # The owner made keep the default (it was drop). Every text that states the default, or what happens
        # where nothing is typed, is held to the code's own default. What a job then does with a manifest that
        # states nothing is asked of the settle itself in the test of the rule above and in
        # tests/test_untested_settle.py.
        import inspect
        from nanolize import capabilities, execution_readiness, job_tools, leaf_test_design, test_environment
        default = capabilities.UNTESTED_DEFAULT
        self.assertEqual((default, capabilities.untested_policy({}), capabilities.untested_policy(None),
                          capabilities.untested_policy(self.manifest)), ("keep",) * 4)
        flat = lambda *parts: " ".join(ROOT.joinpath(*parts).read_text(encoding="utf-8").split())
        owned = " ".join(self.page("owner-checks.md").split())
        meaning = ("**What the default `%s` means for a user who types nothing.** A selected capability that cannot be "
                   "verified on this machine stays in the edition as the original's code: no author writes it, and it is "
                   "in no size figure of the job (where something is kept, the result's `repository_size` is the whole "
                   "repository's figure). The result names it (`untested_capabilities.carried`, `carried_files`), and "
                   "that is no gap of the delivery. Kept code is verified by nothing here, and of what it uses of the "
                   "rewritten code only the names it imports at the top of a module are looked for. `untested=rewrite` has "
                   "it rewritten with no test that would notice a mistake; `untested=drop` leaves it out of this edition, "
                   "with the exceptions listed above." % default)
        for text, said in (
                (self.entry, "- `untested=keep|rewrite|drop` (default `%s`)" % default),
                (self.entry, "nothing for it without the option, which is `%s`." % default),
                (self.entry, meaning), (self.skill, meaning),
                (self.entry, "as `untested=` says: kept where nothing is typed, and kept where the test environment is the "
                             "cause."),
                (self.entry, "Under `untested=drop` it is left out when nothing here can verify it"),
                (self.skill, "where they said nothing, write nothing, which is `%s`." % default),
                (self.skill, "- `%s` (also where nothing was typed): put every file of it under the manifest's `carry`" % default),
                # What a host adds where it keeps a capability whose every check it took out, or under a strict
                # policy; and what it tells the user to type for what is kept.
                (self.skill, "and take out the checks that cannot run for the same reason. Where that leaves the capability "
                             "without a check, or the leaf test policy is strict, also name it under `check_validation`'s "
                             "`coverage_exemptions`: a job exempts by itself only what it keeps itself, and stops for such "
                             "a leaf that you carried."),
                (owned, "A carried capability that this leaves without a check is named under `coverage_exemptions` too, "
                        "strict policy or not"),
                (self.skill, "\"Kept as the original's: ... (cannot be verified on this machine). To have them rewritten "
                             "with no test, type `untested=rewrite`; `untested=drop` leaves out those that the test "
                             "environment is not to blame for and the edition can do without.\""),
                (self.skill, "with what to type to have it otherwise (\"To have them rewritten with no test, type "
                             "`untested=rewrite`; `untested=drop` leaves out those that the test environment is not to "
                             "blame for and the edition can do without.\")"),
                (self.skill, "Where it cannot tell, it keeps: `drop` removes code, so every doubt goes to keeping."),
                (self.skill, "So under `untested=drop`, such a capability that cannot be verified here is left out"),
                (self.skill, "and, under `untested=drop`, the one consequence that step 11 states. Apply `untested=` as the "
                             "user gave it, `%s` where they gave nothing" % default),
                (owned, "a manifest without the key says `%s`." % default),
                (owned, "With `%s`, where the user typed it or typed nothing (the first line only where they typed it):" % default),
                (owned, "With `drop`, where the user typed it, the same capability is left out of the selection and named:"),
                (owned, "that they stay as the original's; the default is `%s`." % default),
                (self.readme, "these follow `untested=`, and with nothing typed they are kept: such a capability stays as "
                              "the original's code, no author writes it, it is in no size figure of the job, the result "
                              "names it, and that is no gap; it is verified by nothing here, and of what it uses of the "
                              "rewritten code only the names it imports at the top of a module are looked for"),
                (self.chinese, "这里没有任何东西验证它，它用到重写后的代码时，只核对它在模块顶部导入的名字"),
                (self.readme, "is left out under `untested=drop`, also when it is the backend for the hardware you have."),
                (self.chinese, "这两类按 `untested=` 处理，不写就是按原样保留：这样的功能按原版代码留在这一版里"),
                (self.chinese, "而你写了 `untested=drop` 的时候会被去掉"),
                (flat("docs", "graph-rewrite.md"), '`"rewrite"` or `"drop"`, and `"%s"` where the manifest says nothing.' % default),
                (flat("docs", "job-tools.md"), "(the manifest's `untested_capabilities`: `%s`, the default, `rewrite` or `drop`)" % default),
                (flat("docs", "job-tools.md"), "where the policy `drop` would leave out a leaf that nothing was designed for")):
            self.assertIn(said, text)
        # The texts in code: the job's tool, the notes of the readiness audit and of the environment proposal,
        # the failure of a leaf whose designed files no runner collects.
        settle = next(item for item in job_tools.catalog() if item["name"] == "settle_untested")
        self.assertIn("apply the owner's policy (untested_capabilities: %s, the default, rewrite or drop)" % default,
                      settle["summary"])
        for module, said in (
                (execution_readiness, "by default it is kept as the original's (untested=%s); untested=drop leaves it out of "
                                      "this edition, or keeps it as the original's where something that stays needs it; "
                                      "untested=rewrite has it rewritten with no test." % default),
                (test_environment, "Under the default untested policy (%s) a capability of which no check can be run is not "
                                   "rewritten" % default),
                (leaf_test_design, "untested_capabilities decides what becomes of it (%s, the default: it stays the original's "
                                   "code; drop: it is left out of the edition; rewrite: it is rewritten with no test that "
                                   "would notice a mistake)" % default)):
            # (as the text reads once its adjacent literals are joined)
            joined = re.sub(r'"\s*\n\s*"', "", inspect.getsource(module))
            self.assertIn(said, joined, module.__name__)
        # The run page says of what an edition leaves out that it was left out under untested=drop, and what the
        # default does, in both languages.
        page = (ROOT / "src" / "nanolize" / "assets" / "run-dashboard.js").read_text(encoding="utf-8")
        self.assertEqual(page.count("are left out under untested=drop (the default, untested=%s, keeps them as the "
                                    "original's code): no gap of the delivery" % default), 2)  # the text and its key
        self.assertIn("按 untested=drop 不放进这一版（默认是 untested=%s，按原样保留）" % default, page)
        # No text says any more that nothing typed leaves code out.
        events = " ".join(self.page("events-and-results.md").split())
        for text in (self.entry, self.skill, owned, events, self.readme, self.chinese, flat("docs", "graph-rewrite.md"),
                     flat("docs", "job-tools.md"), page, settle["summary"]):
            for gone in ("(default `drop`)", "which is `drop`", "default is `drop`", "key says `drop`", "drop, the default",
                         "`drop` (also where nothing was typed)", "the default removes code", "of the default `drop`",
                         "consequence of the default,", "with nothing typed they are dropped", "left out with nothing typed",
                         '`"drop"` where the manifest says nothing', "which is the default: no gap", "untested=drop（默认）",
                         "不写就是不包含", "你什么都没写的时候会被去掉", "the default policy would leave out"):
                self.assertNotIn(gone, text, gone)

    def test_checks_go_to_nodes_by_need_and_no_rule_of_an_unattended_run_ends_in_a_loop(self):
        import inspect
        import tempfile
        from unittest.mock import patch
        from nanolize import check_executor, execution, mcp_server, verification
        scheduler = " ".join(self.page("scheduler.md").split())
        self.assertIn("[settling the scheduler's values](references/scheduler.md)", self.skill)
        for said in ('A check whose command needs a GPU says `"gpus": N`, with N the fewest GPUs that command runs with, '
                     "never the number the project's documents use: checks that declare the same number go to a node "
                     "together, in a batch that asks for that number on one node",
                     'Checks go to nodes by need, so a job may have two partitions. `"partition"` (with `"qos"`) is where '
                     "the batches go that need no GPU",
                     '`"gpu_partition"` (with `"gpu_qos"`) is where every batch goes that needs one: checks that declare '
                     "`gpus`, a designed test that asks for one, the measurement of a performance claim whose `device` is "
                     "`gpu`, a command claim that declares GPUs (step 10).",
                     "each batch asks it for what its own checks declare, and a batch of checks that declare none, the "
                     "probe too, asks for none. Where that partition takes no request without a GPU, the "
                     '`check_executor` says `"gpus": 1`, whatever the checks declare: every batch then asks for one at '
                     "least.",
                     "The batches that need GPUs wait that long in all in one launch of the job: after ten times "
                     "`queue_timeout` of waiting in vain each further one is given a minute, and a resume waits again from "
                     "the start."):
            self.assertIn(said, self.skill)
        self.assertNotIn("asks it for one GPU with every batch by itself", self.skill)
        for said in ('Ask it of `"partition"` without `--gpus`, and of `"gpu_partition"` with `--gpus=N`',
                     "Of a site's one partition ask both, with `--gpus=N` (1 where nothing declares any) and without.",
                     'Name it once, as `"partition"`: its batches that need no GPU ask for none.',
                     'Add `"gpus": 1` to the `check_executor`, the setting by which every batch of the job asks for at '
                     "least one GPU, also where a check declares `gpus` (the batches of the checks that declare none ask "
                     "for none).",
                     "A request the scheduler has refused is never submitted as it was",
                     "Where checks declare `gpus` and this machine has none, no job could run them: end the run at stage 01 "
                     "with the scheduler's answer as the reason."):
            self.assertIn(said, scheduler)
        self.assertNotIn("its batches run on the job's own partition", self.skill + scheduler)
        self.assertNotIn("every batch asks for one by itself", scheduler)
        self.assertNotIn("pass the values as they are and put the answer", self.skill + scheduler)
        self.assertEqual(verification._checks([{"name": "a", "argv": ["x"], "gpus": 2}])[0]["gpus"], 2)
        with self.assertRaises(ValueError):
            verification._checks([{"name": "a", "argv": ["x"], "gpus": 65}])
        # Where a batch goes and what it asks for, by the executor's own rules (no scheduler is asked): two
        # partitions, one partition of GPU nodes, one partition and no check that declares a GPU, the owner's
        # gpus, and one partition named twice. A batch of checks that declare no GPU, and the probe, ask for
        # none unless the owner's gpus says otherwise, on one partition too.
        plain, heavy = {"name": "plain", "argv": ["true"]}, {"name": "heavy", "argv": ["true"], "gpus": 2}

        def executor(settings, checks, delivery=()):
            return check_executor.SlurmExecutor({"job_dir": self.base / "no-job", "manifest": {"checks": checks},
                                                 "check_executor": {"kind": "slurm", **settings},
                                                 "candidate_checks": list(delivery)})

        def batch(*checks):
            return {"function": "_run_checks", "arguments": {"checks": list(checks)}}
        asked = {}
        for name, settings, checks in (("two", {"partition": "cpu", "gpu_partition": "gpu"}, [plain, heavy]),
                                       ("one", {"partition": "gpu"}, [plain, heavy]),
                                       ("none declared", {"partition": "gpu"}, [plain]),
                                       ("owner", {"partition": "gpu", "gpus": 1}, [plain]),
                                       ("twice", {"partition": "mixed", "gpu_partition": "mixed"}, [plain, heavy])):
            found = executor(settings, checks)
            asked[name] = (found._apart(batch(heavy)), found._gpus(batch(heavy)), found._gpus(batch(plain)),
                           found._gpus({}, probe=True))
        self.assertEqual(asked, {"two": (True, 2, 0, 0), "one": (False, 2, 0, 0), "none declared": (False, 2, 0, 0),
                                 "owner": (False, 2, 1, 1), "twice": (True, 2, 0, 0)})
        # Checks are sent in runs of those that declare the same number of GPUs, in their order.
        light = {"name": "light", "argv": ["true"], "gpus": 1}
        self.assertEqual(check_executor.SlurmExecutor._by_need(
            "_run_checks", {"checks": [plain, light, heavy, heavy, light, plain]}), [[0], [1], [2, 3], [4], [5]])
        self.assertEqual(check_executor.BY_NEED, ("_run_checks", "run_each"))
        # A batch that needs GPUs and gets none: not started in its time, or refused for want of the resource, its
        # checks did not run, the job says so in one event and goes on. Any other refusal is no such batch. What
        # was not had is kept with the job, and the waits of one launch add up to ten times queue_timeout, after
        # which a batch is given a minute.
        self.assertEqual(check_executor.NOT_HAD, (check_executor.QUEUE_LIMIT, check_executor.REFUSED))

        def waiting(state=None):
            directory = Path(tempfile.mkdtemp(prefix="nanolize-waits-", dir=self.base))
            (directory / check_executor.STATE).write_text(json.dumps({"kind": "slurm"}))
            return check_executor.SlurmExecutor({"job_dir": str(directory), "manifest": {"checks": [plain, heavy]},
                                                 "check_executor": {"kind": "slurm", "partition": "cpu",
                                                                    "gpu_partition": "gpu", "queue_timeout": 1800}})

        def refusal(words):
            return check_executor._NotStarted("sbatch: error: Batch job submission failed: " + words,
                                              cause=check_executor.REFUSED)
        for words, counted in (("Requested node configuration is not available", True),
                               ("Invalid generic resource (gres) specification", True),
                               ("Invalid account or account/partition combination specified", False),
                               ("Invalid qos specification", False),
                               ("Requested time limit is invalid (missing or exceeds some limit)", False)):
            with self.subTest(words=words):
                self.assertEqual(waiting().not_had(refusal(words), batch(heavy)), counted)
        waited = check_executor._NotStarted("it waited", cause=check_executor.QUEUE_LIMIT)
        waited.waited = 18000.0
        job = waiting()
        self.assertEqual((job._gpu_allowance(), job._gpu_wait(job._gpu_allowance())), (18000, 18000))
        self.assertTrue(job.not_had(waited, batch(heavy)))
        self.assertEqual(job._gpu_wait(job._gpu_allowance()), check_executor.GPU_ASK)
        self.assertEqual((check_executor.GPU_ASK, check_executor.LATER_QUEUE_FACTOR), (60, 10))
        self.assertEqual(json.loads((job.directory / check_executor.STATE).read_text())["gpus_not_had"], 2)
        # How many GPUs a designed file may ask for is what the settings say a batch of checks can be given,
        # below what the job just did not get.
        self.assertEqual(check_executor.check_gpus(job.config), 1)
        for settings, checks, most in (({"gpu_partition": "gpu"}, [plain], 1), ({"gpus": 4}, [plain], 4),
                                       ({}, [plain, heavy], 2), ({}, [plain], 0)):
            fresh = waiting()
            fresh.config.update(manifest={"checks": checks}, check_executor={"kind": "slurm", "partition": "p", **settings})
            self.assertEqual(check_executor.check_gpus(fresh.config), most, settings)
        for said in ("A designed file may ask for as many GPUs as the settings say a batch of the job's checks can be given: "
                     "the owner's `gpus`, or the most a check of the manifest or a delivery check declares, and one where "
                     "the job names `gpu_partition`",
                     "a file whose batch got none is refused, and the files after it are offered fewer than it asked for, "
                     "none after one that asked for one"):
            self.assertIn(said, self.skill)
        self.assertEqual(check_executor.no_gpu(heavy), {"name": "heavy", "status": "not_run", "exit_code": None,
                                                        "reason": "no_gpu_within_wait_limit"})
        self.assertEqual(check_executor.NOT_RUN_HERE, (check_executor.EXCLUDED, check_executor.NO_GPU))
        with tempfile.TemporaryDirectory(prefix="nanolize-no-gpu-") as directory:
            (Path(directory) / "public.json").write_text(json.dumps({"status": "running", "phase": "baseline", "events": []}))
            execution.batch_events(Path(directory))(
                "gpus_not_had", function="_run_checks", checks=1, of=3, gpus=2, check=None, declared=None, partition="gpu",
                cause=check_executor.QUEUE_LIMIT, said="it waited", queue_timeout=1800, waited=18000.0, allowance=18000,
                next=60)
            record = json.loads((Path(directory) / "public.json").read_text())
        [event] = record["events"]
        self.assertEqual((record["status"], event["codes"]), ("running", ["batch_gpus_not_had"]))  # nothing paused
        self.assertIn("recorded as not run (no_gpu_within_wait_limit), and the job goes on", event["message"])
        events = " ".join(self.page("events-and-results.md").split())
        for said in ("A batch of checks that declare `gpus` which does not start within its time in the queue, or which "
                     "the scheduler refuses because no node gives what it asks (\"Requested node configuration is not "
                     "available\", no such generic resource), pauses nothing: the event `batch_gpus_not_had` says what it "
                     "asked for and which check declares the most, those checks are recorded as not run "
                     "(`no_gpu_within_wait_limit`), and the job goes on",
                     "resume, cancel and submit nothing for it",
                     "Any other refusal of such a batch (an account, a partition's name, a QOS, a limit, the form of the "
                     "request, fewer GPUs than the site gives a job) stops the job as a refused batch always did, with the "
                     "scheduler's words and how the request was written: only a new submission whose `check_executor` is "
                     "corrected helps, and a resume ends the same.",
                     # Whose step that resume is stands once, in the triage of a stopped job.
                     "the main job of a pair pauses (`check_executor_unavailable`; a resume continues it when GPUs can "
                     "be had), and a "
                     "single job in its freeze moves its checks to this machine where that has a GPU and otherwise ends "
                     "`failed` with the check and the GPUs named"):
            self.assertIn(said, self.skill)
        for said in ("| `batch_gpus_not_had` | a batch of checks that declare `gpus` was refused by the scheduler because "
                     "no node gives the GPUs it asks for, or did not start within its time in the queue |",
                     "it is listed under the gap `owner_delivery_checks_not_passed` (`no_gpu`), "
                     "and the delivery is `completed_with_gaps`",
                     "three times at most (the third without any check that declares GPUs)",
                     "(`waited` of `allowance` seconds) and what the next one may wait (`next`)",
                     "keeps the fewest GPUs a batch did not get (`gpus_not_had`)"):
            self.assertIn(said, events)
        # What a job in its freeze does when its node cannot be used: it moves to this machine by itself, but
        # not where its checks need a GPU this machine has not, and never the main job of a pair.
        self.assertEqual((check_executor.NEEDS_A_GPU, check_executor.BOUND_TO_A_NODE),
                         ("checks_need_a_gpu", "main_job_of_a_pair"))
        from nanolize import leaf_test_validity
        self.assertEqual(leaf_test_validity.WITHOUT_GPU_TRIES, 3)
        # A capture that the checks which got no GPU leave nothing of is not kept: it raises what a node that
        # cannot be used raises, with the count of those checks.
        starved = check_executor.starved({"job_dir": str(job.directory)}, 2)
        self.assertIsInstance(starved, check_executor.CheckExecutorUnavailable)
        self.assertIn("the baseline has no check that passed, or no output check that passed", str(starved))
        from nanolize.job_tools import acceptance
        self.assertIn("owner_delivery_checks_not_passed", acceptance.GAPS)
        # The executor's settings the skill names, as the code takes them; the names a client may not be given.
        setting = check_executor.normalize({"kind": "auto", "partition": "cpu", "gpu_partition": "gpu", "gpu_qos": "short",
                                            "gpus": 1, "client_environment": ["LD_LIBRARY_PATH"]})
        self.assertEqual((setting["gpus"], setting["gpu_partition"], setting["client_environment"]),
                         (1, "gpu", ["LD_LIBRARY_PATH"]))
        for name in ("SBATCH_PARTITION", "sbatch_partition", "API_TOKEN", "PATH", "HOME"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "client_environment"):
                check_executor.normalize({"kind": "auto", "client_environment": [name]})
        self.assertEqual(check_executor.MAX_CLIENT_NAMES, 16)
        self.assertIn("check_executor", inspect.signature(mcp_server.task_doctor).parameters)
        for said in ('as `"client_environment": ["LD_LIBRARY_PATH"]`, and ask step 7\'s `task_doctor` again with that '
                     "`check_executor`",
                     "The setting takes names only, sixteen at most, and none that reads as a credential's (a key, a "
                     "token, a secret, a password), none of the scheduler's own (`SBATCH_...`, `SQUEUE_...` and the like) "
                     "and none a worker has itself (`PATH`, `HOME`)"):
            self.assertIn(said, scheduler)
        # A job whose checks need a GPU that this machine has not cannot be moved here: the last resort of the
        # pause rule is refused for it, so the rule ends such a job's waiting after the third pause.
        with tempfile.TemporaryDirectory(prefix="nanolize-move-") as directory, patch.object(check_executor, "gpu_here", return_value=False):
            (Path(directory) / check_executor.STATE).write_text(json.dumps({"kind": "slurm"}))
            job = {"job_dir": directory, "manifest": {"checks": []}}
            for bound in ({**job, "check_executor": {"kind": "auto", "gpus": 1}},
                          {**job, "check_executor": {"kind": "auto"}, "manifest": {"checks": [{"name": "a", "gpus": 1}]}}):
                with self.assertRaisesRegex(ValueError, "need a GPU, which this machine has not: they cannot be moved here"):
                    check_executor.movable(bound)
            self.assertEqual(check_executor.movable({**job, "check_executor": {"kind": "auto"}})["kind"], "slurm")
        unattended = self.skill[self.skill.index("## When the run is unattended"):self.skill.index("## Finish")]
        for said in ("nor a job whose checks need a GPU that this machine has not (`\"gpus\"` in its `check_executor`, or "
                     "checks that declare some). Leave such a job paused after its third pause, record it in `issues.md`, "
                     "and end the run with that pause as its result",
                     "when the second job is interrupted too, end the run with that as its result",
                     "(A batch that needs GPUs and gets none pauses nothing: its checks are recorded as not run, or its "
                     "claims as not measured, and the job goes on. Record it in `issues.md`, and neither resume nor "
                     "submit again for it. Stages 03–06 say when a job stops for its GPUs all the same",
                     "For the last of these the correction is `\"gpus\": 1`, and for a request for GPUs in a form or a "
                     "number the site does not take `\"gpu_request\"` or `\"gpu_minimum\"`, each in the `check_executor` "
                     "of a new submission"):
            self.assertIn(said, self.skill)
        self.assertNotIn("until the queue runs its batches", unattended)

    def test_the_form_and_the_fewest_number_of_a_request_for_gpus_are_settled_before_submit(self):
        import tempfile
        from nanolize import capabilities, check_executor, check_trial
        scheduler = " ".join(self.page("scheduler.md").split())
        events = " ".join(self.page("events-and-results.md").split())
        owned = " ".join(self.page("owner-checks.md").split())
        # The two settings as the code takes them: three forms, and a number from 1 to 64.
        self.assertEqual(check_executor.GPU_REQUESTS, {"gpus": "--gpus=%d", "gpus-per-node": "--gpus-per-node=%d",
                                                       "gres": "--gres=gpu:%d"})
        self.assertEqual([check_executor.gpu_option({"gpu_request": form}, 4) for form in ("gpus", "gpus-per-node", "gres")],
                         ["--gpus=4", "--gpus-per-node=4", "--gres=gpu:4"])
        self.assertEqual(check_executor.gpu_option({}, 2), "--gpus=2")
        taken = check_executor.normalize({"kind": "auto", "gpu_request": "gpus-per-node", "gpu_minimum": 4})
        self.assertEqual((taken["gpu_request"], taken["gpu_minimum"]), ("gpus-per-node", 4))
        for refused in ({"gpu_request": "per-node"}, {"gpu_minimum": 0}, {"gpu_minimum": 65}, {"gpu_minimum": "4"}):
            with self.subTest(refused=refused), self.assertRaises(ValueError):
                check_executor.normalize({"kind": "auto", **refused})
        # With a minimum a batch that needs GPUs asks for it at least, one that needs none asks for none, and the
        # checks that declare no more than it share a batch.
        plain, one, two, eight = ({"name": name, "argv": ["true"], **({"gpus": gpus} if gpus else {})}
                                  for name, gpus in (("plain", 0), ("one", 1), ("two", 2), ("eight", 8)))
        directory = Path(tempfile.mkdtemp(prefix="nanolize-minimum-", dir=self.base))
        (directory / check_executor.STATE).write_text(json.dumps({"kind": "slurm"}))
        job = check_executor.SlurmExecutor({"job_dir": str(directory), "manifest": {"checks": [plain, one, two, eight]},
                                            "check_executor": {"kind": "slurm", "partition": "cpu", "gpu_partition": "gpu",
                                                               "gpu_request": "gres", "gpu_minimum": 4}})

        def batch(*checks):
            return {"function": "_run_checks", "arguments": {"checks": list(checks)}}
        self.assertEqual([job._gpus(batch(check)) for check in (plain, one, two, eight)], [0, 4, 4, 8])
        self.assertEqual(check_executor.SlurmExecutor._by_need("_run_checks", {"checks": [plain, one, two, eight, plain]}, 4),
                         [[0], [1, 2], [3], [4]])
        # This site's two refusals are no "GPU that was not had": the job stops with the scheduler's words.
        for words in ("--gpus/-G creates a job-scoped GPU request, which is temporarily disabled on this cluster. Use a "
                      "per-node GPU request instead: --gpus-per-node=N or --gres=gpu[:TYPE]:N",
                      "QOSMinGRES\nsbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job "
                      "submit limit, user's size and/or time limits)"):
            refusal = check_executor._NotStarted("sbatch: error: " + words, cause=check_executor.REFUSED)
            self.assertFalse(job.not_had(refusal, batch(two)), words)
        self.assertNotIn("gpus_not_had", json.loads((directory / check_executor.STATE).read_text()))
        # "No node gives it" is a GPU that was not had only where the checks themselves declare that many: a number
        # that gpu_minimum or the owner's gpus raised stops the job, and so does a form the owner named that the
        # scheduler calls an invalid specification.
        def refused(settings, check, words="Requested node configuration is not available"):
            place = Path(tempfile.mkdtemp(prefix="nanolize-raised-", dir=self.base))
            (place / check_executor.STATE).write_text(json.dumps({"kind": "slurm"}))
            asking = check_executor.SlurmExecutor({"job_dir": str(place), "manifest": {"checks": [one, eight]},
                                                   "check_executor": {"kind": "slurm", "partition": "cpu",
                                                                      "gpu_partition": "gpu", **settings}})
            return asking.not_had(check_executor._NotStarted("sbatch: error: Batch job submission failed: " + words,
                                                             cause=check_executor.REFUSED), batch(check))
        self.assertEqual([refused({"gpu_minimum": 8}, one), refused({"gpus": 8}, one), refused({"gpu_minimum": 8}, eight),
                          refused({}, eight)], [False, False, True, True])
        invalid = "Invalid generic resource (gres) specification"
        self.assertEqual([refused({"gpu_request": "gres"}, one, invalid), refused({}, one, invalid)], [False, True])
        self.assertTrue(check_executor._REFUSAL.search("Requested GRES option unsupported by configured SelectType plugin"))
        for said in ('the scheduler\'s own "Requested GRES option unsupported by configured SelectType plugin"',
                     "Never set M above what one node of the partition has: a batch whose number the setting raised and "
                     "that no node can give stops the job."):
            self.assertIn(said, scheduler)
        self.assertIn("Where the event says that `gpu_minimum` (or the owner's `gpus`) made the batch ask for more than "
                      "its checks declare and the scheduler answers that no node gives it, the setting is larger than a "
                      "node has: submit again with the number one node has.", self.skill)
        for said in ("`--gpus=N` is the first question about GPUs and not the last: before you conclude that no GPU can be "
                     "had, ask in the other two forms (`--gpus-per-node=N`, `--gres=gpu:N`) and, in the form that is "
                     "taken, with larger numbers (2, 4, 8 and no further)",
                     'add `"gpu_request": "gpus-per-node"` (or `"gres"`) to the `check_executor`: every batch of the job '
                     "then writes its request for GPUs in that form",
                     'add `"gpu_minimum": M` to the `check_executor`, M the smallest number it accepts',
                     "Say in the summary that the job's GPU batches take M GPUs each.",
                     "No partition has GPUs, or the scheduler accepts no pair in any of the three forms and with none of "
                     "those numbers"):
            self.assertIn(said, scheduler)
        for said in ("a site may take a request for GPUs only in another form than `--gpus=N`, or give a job no fewer than "
                     'some number, and the `check_executor` then says `"gpu_request"` (`"gpus-per-node"` or `"gres"`) or '
                     '`"gpu_minimum"` (that number)',
                     'with `"gpu_partition"`, `"gpu_qos"`, `"gpu_request"` and `"gpu_minimum"` where the scheduler\'s '
                     "answers asked for them",
                     "find the value as step 9's page says, cancel the job and submit once more with it"):
            self.assertIn(said, self.skill)
        # The trial tries the route of a GPU batch: a check for each number of GPUs, and a summary of what became
        # of each batch, the worst first.
        self.assertEqual((check_trial.MAX_GPU_SAMPLED, check_trial.GPU_ROUTE), (3, "gpu"))
        route = check_trial.summarize([], None, [
            {"gpus": 1, "items": 1, "status": "accepted", "asked": 4, "partition": "gpu", "node": "n1"},
            {"gpus": 2, "items": 1, "status": "timed_out", "asked": 4, "partition": "gpu", "cause": "queue_limit",
             "message": "waited"},
            {"gpus": 8, "items": 1, "status": "refused", "asked": 8, "partition": "gpu", "cause": "submission_refused",
             "message": "QOSMinGRES"}])["gpu_route"]
        self.assertEqual((route["status"], route["gpus"], route["message"], len(route["batches"])),
                         ("refused", 8, "QOSMinGRES", 3))
        self.assertNotIn("gpu_route", check_trial.counts({"status": "completed", "summary": {"gpu_route": route}}))
        step = self.skill[self.skill.index("11. **Try the checks before the review.**"):self.skill.index("Finish with `status=\"done\"`")]
        for said in ("one check for each number of GPUs that checks declare",
                     "- `gpu_route`: what became of the trial's batches that ask for GPUs, sent as the job will send them. "
                     "`refused`: a job would stop at its first such batch. Where `gpu_route.message` is about the form of "
                     'the request or about a fewest number, set `"gpu_request"` or `"gpu_minimum"` as step 9\'s page says '
                     "and try once more.",
                     "Refused for another reason that step 9 cannot correct: the GPU cannot be had",
                     "`timed_out` (no node within the ten minutes): the queue was busy, which is no lack of hardware"):
            self.assertIn(said, step)
        for status in ("refused", "timed_out", "not_tried", "accepted"):
            self.assertIn("`" + status + "`", events[events.index("- `summary.gpu_route`"):][:900], status)
        self.assertIn('`route: "gpu"`', events)
        # A capability carried for want of a test gets no designer; one carried by its owner's choice does.
        self.assertEqual(capabilities.carried_without_test({"carried_capabilities": [
            {"capability": "kernels", "reason": "needs_gpu"}, {"capability": "legacy", "reason": "owner_choice"},
            {"capability": "ext", "reason": "compiled_code"}, {"capability": "io", "reason": "not_importable"},
            {"capability": "old", "reason": "no_valid_test"}]}), {"kernels", "ext", "io", "old"})
        for said in ("gets no designed test: the job spends no designer session on it",
                     "Use `owner_choice` for a capability that is to stay as it is and for which tests should still be "
                     "designed",
                     "also name a capability carried for want of a test under `coverage_exemptions`"):
            self.assertIn(said, owned)
        self.assertIn("gets no designed test", self.skill)
        self.assertIn("`without_valid_test` (the capabilities carried for a declared want of a test that the sealed "
                      "baseline indeed leaves without a valid test; each is under `untested_capabilities.carried` too)",
                      events)

    def test_a_job_with_a_command_claim_and_declared_directories_exports_its_bundle(self):
        # The bundle restates a claim's interpreter and withholds its environment and the manifest's directories:
        # a claim that passes its weights through env stops no export, one that names them in its command does.
        import sys
        from nanolize import capabilities, verification_bundle
        owned = " ".join(self.page("owner-checks.md").split())
        root = self.base / "benchmarked"
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "__init__.py").write_text("")
        (root / "pkg" / "core.py").write_text("def add(a, b):\n    return a + b\n")
        (root / "bench.py").write_text("print('tokens per second: 5')\n")
        self.git(root, "init", "--quiet", "--initial-branch=main")
        self.git(root, "add", "--all")
        self.git(root, "commit", "--quiet", "-m", "A project with a benchmark of its own")
        weights, cache = self.base / "weights", self.base / "kernel-cache"
        weights.mkdir()
        cache.mkdir()

        def notes(argv, env):
            manifest = {"schema_version": 1, "name": "pkg", "goal": "Keep adding", "checks": [], "carry": ["bench.py"],
                        "asset_directories": [str(weights)], "cache_directories": [str(cache)],
                        "performance_commands": [{
                            "id": "speed", "measures": "Tokens per second.", "argv": argv, "scripts": ["bench.py"],
                            "numbers": [{"name": "tps", "regex": "tokens per second: ([0-9.]+)", "direction": "higher"}],
                            "env": env}],
                        "capabilities": [{"id": "core", "label": "Adding", "required": True,
                                          "paths": ["pkg/__init__.py", "pkg/core.py"], "surface": "internal", "interface": []}]}
            return verification_bundle.export_refusals(root, capabilities.plan_capabilities(root, manifest, scope_preset="all"))
        self.assertEqual(notes([sys.executable, "bench.py"], {"MODEL_DIR": str(weights / "model")}), [])
        [note] = notes([sys.executable, "bench.py", "--model", str(weights / "model")], {})
        self.assertIn("plan.manifest.performance_commands[0].argv[3]", note)
        for said in ("The bundle states the claim's interpreter as `{python}` and withholds its `env` values, so write no "
                     "other absolute path into the claim's `argv`, `measures` or `stdin`",
                     "A bundle states neither list: the export's receipt names them under `withheld`, and where the bundle "
                     "is verified elsewhere its checks run without the directories."):
            self.assertIn(said, owned)
        [declared] = self.blocks("The project's own benchmark command")
        claim = declared["performance_commands"][0]
        self.assertFalse([word for word in claim["argv"][1:] if word.startswith("/")])  # the page's own example
        self.assertTrue(claim["env"]["MODEL_DIR"].startswith("/"))

    def test_the_page_on_what_a_host_writes_shows_examples_the_code_takes(self):
        import inspect
        from nanolize import capabilities, execution, mcp_server, performance_commands, verification
        # A recipe: a check with the paths its build depends on. A path that is none is refused when the review starts.
        [recipes] = self.blocks("Preparation recipes")
        taken = execution._owner_checks(recipes, "prepare_checks")
        self.assertEqual((len(taken), taken[0]["argv"][1:], taken[0]["inputs"]),
                         (1, ["setup.py", "build_ext", "--inplace"], ["setup.py", "pkg/ext"]))
        for unreadable in ("/abs/setup.py", "{worktree}/setup.py", "../setup.py"):
            with self.subTest(unreadable=unreadable), self.assertRaisesRegex(ValueError, "declares inputs that are no paths"):
                execution._owner_checks([{**recipes[0], "inputs": [unreadable]}], "prepare_checks")
        self.assertEqual(execution.JOB_PRIVATE[:3], ("{job_dir}", "{plan_path}", "{baseline_path}"))
        # Installation steps start with the new environment's interpreter, and a step's time is a check's.
        [installation] = self.blocks("Installation checks")
        self.assertEqual([check["name"] for check in execution._installation_checks(installation)], ["install", "import", "console-script"])
        with self.assertRaisesRegex(ValueError, "must start with {python}"):
            execution._installation_checks([{"name": "install", "argv": ["python", "-m", "pip", "install", "."]}])
        self.assertEqual((verification._checks([{"name": "a", "argv": ["x"]}])[0]["timeout"], verification.MAX_CHECK_TIMEOUT), (30, 3600))
        self.assertIn("`timeout` (30 seconds unless named, 3600 at most)", " ".join(self.page("owner-checks.md").split()))
        # The directories of the manifest, and the same two as fields of an owner's delivery check.
        [directories] = self.blocks("Directories outside the repository")
        self.assertEqual(tuple(directories), capabilities.CHECK_DIRECTORIES)
        check = verification._checks([{"name": "a", "argv": ["x"], "assets": ["/data/weights"], "caches": ["/data/cache"]}])[0]
        self.assertEqual((check["assets"], check["caches"]), (["/data/weights"], ["/data/cache"]))
        # The command claim of the page is one the code reads, with the defaults the page states, and its scripts
        # are carried in the example.
        [declared] = self.blocks("The project's own benchmark command")
        [claim] = performance_commands.listed(declared[performance_commands.FIELD])
        self.assertEqual((claim["id"], claim["repeats"], claim["gpus"], [number["name"] for number in claim["numbers"]]),
                         ("text-speed", 3, 1, ["tokens_per_second", "first_token_ms"]))
        self.assertLessEqual(set(claim["scripts"]), set(declared["carry"]))
        self.assertEqual((performance_commands.REPEATS, performance_commands.GPUS, performance_commands.TIMEOUT), (3, 1, 600))
        # The skill says when each is needed and names the page; the review takes the three lists.
        for said in ("**The owner's own checks.** `installation_checks` (always, for a Python package: a job without them "
                     "ends `completed_with_gaps` at best) and `prepare_checks` (always where the project's code needs "
                     "something that is not in the commit",
                     "[what a host writes](references/owner-checks.md)",
                     "never at an internal file of the original",
                     "Declare it in the manifest instead, under `performance_commands`, before the plan of step 5"):
            self.assertIn(said, self.skill)
        self.assertLessEqual({"prepare_checks", "candidate_checks", "installation_checks", "installation_python"},
                             set(inspect.signature(mcp_server.start_execution_review).parameters))

    def test_a_compiled_capability_gets_its_tests_by_the_declared_inputs_and_a_design_is_read_as_it_records(self):
        import inspect
        import sys
        from nanolize import capabilities, leaf_coverage, leaf_test_design, leaf_test_validity
        from nanolize.job_tools import freeze
        owned = " ".join(self.page("owner-checks.md").split())
        events = " ".join(self.page("events-and-results.md").split())
        # A project with a leaf whose code is C: with the recipe's declared paths in the baseline's record, a
        # knockout of that leaf withholds what the preparation built; without them it withholds nothing.
        root = self.base / "compiled"
        (root / "pkg" / "ext").mkdir(parents=True)
        (root / "pkg" / "__init__.py").write_text("")
        (root / "pkg" / "core.py").write_text("def add(a, b):\n    return a + b\n")
        (root / "pkg" / "ext" / "fast.c").write_text("int fast(void) { return 1; }\n")
        self.git(root, "init", "--quiet", "--initial-branch=main")
        self.git(root, "add", "--all")
        self.git(root, "commit", "--quiet", "-m", "A project with a compiled leaf")
        plan = capabilities.plan_capabilities(root, {"schema_version": 1, "name": "pkg", "goal": "Keep adding", "checks": [],
                                                     "capabilities": [
            {"id": "core", "label": "Adding", "required": True, "paths": ["pkg/__init__.py", "pkg/core.py"],
             "surface": "internal", "interface": []},
            {"id": "fast", "label": "Fast", "paths": ["pkg/ext/fast.c"], "surface": "internal", "interface": []}]},
                                             scope_preset="all")
        recipes = [{"name": "build", "argv": ["python", "setup.py", "build_ext", "--inplace"], "inputs": ["setup.py", "pkg/ext"]},
                   {"name": "link", "argv": ["true"]}]
        built_from = freeze.recipe_inputs({"prepare_checks": recipes})
        self.assertEqual(built_from, ["pkg/ext", "setup.py"])  # of the recipes that declare any
        product = {"path": "pkg/_fast.so", "kind": "binary"}
        self.assertEqual(leaf_test_validity.withheld(plan, [{**product, "from": built_from}]), {"fast": ["pkg/_fast.so"]})
        self.assertEqual(leaf_test_validity.withheld(plan, [product]), {})
        self.assertEqual(leaf_test_validity.WITHHELD, "built_product_withheld")
        # That knockout is for a leaf in which the knockout of functions found nothing to replace; the job names
        # the capabilities that are tested by it alone, at its seal and in its result.
        self.assertEqual(leaf_test_validity.NOTHING_TO_REPLACE,
                         {"no_exclusive_python_source", "no_exclusive_source", "no_function_bodies"})
        self.assertEqual(leaf_test_validity.UNIMPORTABLE, "project_import_fails_without_built_product")
        self.assertEqual(freeze.weakly_tested_capabilities(plan, {"leaf_coverage": {"validated_by_withheld_product": ["fast"]}}),
                         ["fast"])
        self.assertEqual(freeze.weakly_tested_capabilities(plan, {"leaf_coverage": {}}), [])
        self.assertIn("capabilities_validated_by_withheld_product", inspect.getsource(freeze._say_weakly_tested))
        for said in ("Where a capability's code is compiled by a recipe (C, C++, CUDA) and it holds no Python function, the "
                     "declared `inputs` are also what lets it get a valid test.",
                     "So map the compiled sources as a capability of their own, and keep build scripts and Python wrappers "
                     "in another one.",
                     "A capability that holds a wrapper and its compiled sources is tested through the wrapper's "
                     "functions, like any Python capability",
                     "(`withheld_inconclusive`)"):
            self.assertIn(said, owned)
        for said in ("- `validated_by_withheld_product`, beside it, and the event "
                     "`capabilities_validated_by_withheld_product` at the seal",
                     "They count as tested and are rewritten."):
            self.assertIn(said, events)
        self.assertNotIn("A broad declaration makes every capability", owned)
        self.assertIn("selected_leaf_validated_by_withheld_product", inspect.getsource(leaf_coverage))
        for said in ("the capability's checks are then run once more without what the recipe built, and one that fails there "
                     "counts as its test (`built_product_withheld`)",
                     "Without `inputs` no test of such a capability can be shown to depend on it.",
                     "Build the product inside the worktree (in place, or copied beside the source), not only into "
                     "`build/` or into the environment",
                     "in a tracked `.gitignore`",
                     "A compiled capability whose recipe declares the directory of its sources is not kept or dropped "
                     "for that",
                     # The rule of carry=auto goes by the same declaration, and keeps such an extension whatever its tests.
                     "in a run with `carry=auto` an extension with device source is kept as the original's whatever its "
                     "tests"):
            self.assertIn(said, owned)
        for said in ("a capability whose work is done in compiled code that no knockout reaches (`compiled_code`). (A "
                     "capability of compiled sources alone, with no Python function, whose recipe declares them as "
                     "`\"inputs\"` is not such a one",
                     "In a run with `carry=auto` an extension with device source is kept all the same, whatever its tests",
                     "Name `result.validated_by_withheld_product` too: those capabilities count as tested only because "
                     "their checks need what a recipe built.",
                     "and can show that a capability's tests need the code the recipe compiles"):
            self.assertIn(said, self.skill)
        self.assertIn("compiled code that no knockout reaches", self.entry)
        # The design's records: the marks of a test that depends on a clock, and the owner's setting for them.
        self.assertLessEqual({"internal_clock", "shared_clock", "autouse_clock"}, set(leaf_test_design.CLOCK_MARKS))
        self.assertEqual(leaf_test_validity.validate_policy({"internal_clock_tests": "unverifiable"})["internal_clock_tests"],
                         "unverifiable")
        with self.assertRaisesRegex(ValueError, 'must be "attempt" or "unverifiable"'):
            leaf_test_validity.validate_policy({"internal_clock_tests": "skip"})
        for said in ('`"internal_clock_tests": "unverifiable"` in the leaf test policy (off by default: `attempt`)',
                     "`rejected[].failure`", "`migration.migrated_in_part`", "`accepted[].knockout` `built_product_withheld`",
                     "A file of which one test passed, or a module that lies in the repository, never ends a capability "
                     "this way."):
            self.assertIn(said, events)
        # The command for one designed test file carries the designed tests' environment: a src layout names its
        # source directory there, and the policy takes it.
        template = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "src"}}
        self.assertEqual(leaf_test_validity.validate_policy({"test_template": template})["test_template"]["env"],
                         {"PYTHONPATH": "src"})
        self.assertIn("a project that is not importable from the repository root (a `src/` layout) needs its source "
                      "directory there, `\"env\": {\"PYTHONPATH\": \"src\"}`, as its checks have it.", self.skill)

    def test_recipes_cache_directories_and_command_claims_are_described_as_the_reviews_fixes_left_them(self):
        import tempfile
        from nanolize import capability_verification, execution, performance_commands, repository
        from nanolize.job_tools import freeze
        owned = " ".join(self.page("owner-checks.md").split())
        events = " ".join(self.page("events-and-results.md").split())
        # A recipe's inputs are paths below the root, each written as it is.
        recipe = {"name": "build", "argv": ["python", "setup.py", "build_ext", "--inplace"]}
        self.assertEqual(execution._owner_checks([{**recipe, "inputs": ["setup.py", "pkg/ext"]}], "prepare_checks")[0]["inputs"],
                         ["setup.py", "pkg/ext"])
        for refused in ("pkg/ext/*.c", "{worktree}/setup.py", "/absolute/setup.py"):
            with self.subTest(inputs=refused), self.assertRaisesRegex(ValueError, "no paths below the repository's root"):
                execution._owner_checks([{**recipe, "inputs": [refused]}], "prepare_checks")
        self.assertIn("An absolute path, a placeholder such as `{worktree}` and a pattern such as `pkg/ext/*.c` are refused "
                      "when the review starts.", owned)
        # An author is told places, never the recipe's output; the reasons for which no author is called.
        self.assertEqual(freeze.TOLD_PLACES, 5)
        self.assertEqual(sorted(freeze.NO_AUTHOR), ["absent", "draft", "original", "source", "stopped", "undeclared",
                                                    "unowned", "unplaced", "unwritten"])
        self.assertIn("carry_suggested", freeze.NO_AUTHOR["stopped"])
        for said in ("The author is told those places only (file, line, and the compiler's word or the exception's class) "
                     "and never a word of the output.",
                     "names no place, and then no author is called for the build alone"):
            self.assertIn(said, owned)
        self.assertNotIn("with the last lines the recipe printed", owned + events)
        for said in ("| `preparation_inputs_not_awaited` | at the freeze |",
                     "The author is told at most five places in its own files",
                     "(and three more: a pair's draft job, whose main job prepares the candidate, a recipe that changed "
                     "the candidate's source, and a build whose scope was already told of a failure and that failed twice "
                     "again, for which the job makes no further call of its own: `carry_suggested`)",
                     "A build that fails in files the job keeps as the original's goes to the author of the build entry's "
                     "scope, with the kept files named."):
            self.assertIn(said, events)
        self.assertIn("The job makes that call once for a failure: where the build fails twice again on the candidate that "
                      "follows, it makes no further call for the build alone and names the paths of the original to put "
                      "under `carry=` in a next run", owned)
        # The owner's delivery and installation checks are given the manifest's directories, each kind unless the
        # check names that kind itself; without a sandbox a check with a declared cache is not started.
        with tempfile.TemporaryDirectory(prefix="nanolize-assets-") as assets, \
                tempfile.TemporaryDirectory(prefix="nanolize-caches-") as caches:
            declared = {"asset_directories": [assets], "cache_directories": [caches]}
            given = capability_verification.with_directories(declared, {"name": "delivery", "argv": ["true"]})
            self.assertEqual((given["assets"], given["caches"]), ([assets], [caches]))
            own = capability_verification.with_directories(declared, {"name": "delivery", "argv": ["true"], "assets": []})
            self.assertEqual((own["assets"], own["caches"]), ([], [caches]))
        from nanolize import check_sandbox
        import inspect
        self.assertIn("it is not started with a cache both sides would write", inspect.getsource(check_sandbox._unconfined))
        for said in ("its result is `execution_failed` with \"it is not started with a cache both sides would write\"",
                     "The owner's delivery checks (`candidate_checks`) and installation checks see the same directories "
                     "as the manifest's checks"):
            self.assertIn(said, owned)
        self.assertNotIn("are no checks of the manifest: one that needs the directories names them itself", owned)
        # A command claim's output: what is read of it, and the reasons a number has none.
        self.assertEqual(performance_commands.MAX_OUTPUT_BYTES, 4 * 1024 * 1024)
        self.assertLessEqual({"output_truncated", "not_positive"}, set(performance_commands.REASONS))
        for said in ("A command that prints more than 4 MiB is read for no number (`output_truncated`)",
                     "fails that criterion (`not_positive`)", "Choose `timeout` near what one run really takes"):
            self.assertIn(said, owned)
        self.assertIn("It is information: its outcome is `inconclusive` whatever the numbers showed", events)
        self.assertEqual(repository.MAX_TOTAL_BYTES, 128 * 1024 * 1024)
        self.assertIn("lies beyond 128 MiB of such text in all", events)

    def test_what_a_draft_job_a_status_and_a_receipt_say_is_read_as_the_code_writes_it(self):
        import inspect
        from nanolize import check_executor, execution, execution_backends, execution_readiness, mcp_server, pair, scope_check
        # A draft job designs no tests and runs its checks on this machine: its blocked audit carries the mark the
        # skill names, and its event has a code of its own.
        audits = scope_check.audited({"status": "ready", "issues": []},
                                     {"status": "blocked", "issues": [{"code": "selected_leaf_checks_missing"}]})
        self.assertEqual(audits["draft"]["expected"], execution_readiness.DRAFT_EXPECTED)
        self.assertEqual(execution_readiness.DRAFT_EXPECTED, "draft_designs_no_tests")
        self.assertNotIn("expected", scope_check.audited({"status": "ready", "issues": []}, {"status": "blocked", "issues": [
            {"code": "selected_leaf_checks_missing"}, {"code": "check_freezes_production_source"}]})["draft"])
        self.assertEqual(pair.executor({pair.KEY: {"role": "draft"}}, {"kind": "auto"})["kind"], "local")
        for said in ("Where that is all, it says `expected: draft_designs_no_tests`",
                     "says `draft_designs_no_tests` in place of this event where all it lacks is the tests the main job designs",
                     "A draft job's `draft_designs_no_tests` cancels nothing: record it once."):
            self.assertIn(said, self.skill)
        self.assertNotIn("A pair's draft job says this event for two reasons", self.skill)
        # A job stopped before its seal says so in a field and a sentence of its own; a resume of it is refused.
        self.assertTrue(issubclass(execution.FreezeInterrupted, execution.ResumeUnavailable))
        self.assertIn("An interrupted freeze cannot be resumed", execution.FREEZE_INTERRUPTED)
        for said in ("its status says so with the field `interrupted: \"freeze\"`. Rely on that field, not on the status "
                     "beside it: a worker that the machine ends with a signal (a shutdown, a session that is closed, "
                     "`nanolize stop`) records `cancelled`, one that is killed outright is recorded `failed` by the next "
                     "status read, and `resume_execution_job` refuses both.",
                     "`resume_available: true`, a resume is the way on (the next sentences say whose step it is); "
                     "`interrupted: \"freeze\"`, a new review, once; `cancelled` or "
                     "`failed` without a result, which you did not cancel and which offers no resume (a job stopped "
                     "before its freeze began), a new review, once.",
                     # Whose step the resume is. Before: "`resume_available: true`, resume it", beside "Do not cancel,
                     # resume or clean up a job unless the user asks": of four hosts of an attended run that read a
                     # job recorded failed after its worker was killed, three resumed it unasked and one asked.
                     "In an attended run the resume of the first look waits for the user's word, as the point on "
                     "cancel, resume and cleanup below says: tell the user what the record says stopped the job and "
                     "that a resume goes on from its checkpoint, and call `resume_execution_job` when they say so.",
                     "The record does not tell a worker that the machine ended from one the user stopped themselves "
                     "(`nanolize stop` in another conversation ends a worker with the signal a shutdown sends), so "
                     "whether the job goes on is theirs to say.",
                     "In an unattended run nobody gives that word: where **When the run is unattended** has a rule "
                     "for the job's pause, do what that rule says (some leave the job paused), and resume every "
                     "other job of this look yourself (`resume_execution_job` with `allow_execution=True`).",
                     "a pause with a rule of its own in this section follows that rule, attended or not",
                     "Do not cancel, resume or clean up a job unless the user asks (`cancel_execution_job`, "
                     "`resume_execution_job`, `cleanup_execution_job`). Two exceptions:",
                     # A job its owner cancelled from outside is not one the machine stopped: an unattended host of
                     # a real run submitted the same selection again four minutes after its owner's cancel.
                     "None of the three is for a job that its owner cancelled from outside your session: one of its "
                     "events has the phase `cancel_requested` (\"Owner requested cancellation\") and you called no "
                     "`cancel_execution_job` for it (a worker the machine ended has no such event).",
                     "start no new review and submit nothing again for it, record it in `issues.md` and end the run "
                     "with that as its result."):
            self.assertIn(said, self.skill)
        # The event the sentence goes by is the owner's cancel alone: a worker ended by a signal writes another.
        cancel = inspect.getsource(execution.ExecutionController.cancel)
        self.assertIn('_with_event(record, "cancel_requested",', cancel)
        self.assertIn('"Owner requested cancellation; confirming resource shutdown."', cancel)
        self.assertEqual(inspect.getsource(execution).count('"cancel_requested"'), 1)
        self.assertNotIn("`resume_available: true`, resume it", self.skill)
        # `nanolize stop` ends a job's worker with the signal a shutdown sends, and writes no cancel of an owner.
        from nanolize import stop
        self.assertIn("_signal(batch, signal.SIGTERM)", inspect.getsource(stop))
        self.assertNotIn("cancel_requested", inspect.getsource(stop))
        # A job out of run time is paused with a resume offered that a resume as it is does not take. The skill
        # names the pause and its ways on by the tool's arguments, and whose they are. (Before: no sentence of a
        # skill named the pause, `extra_seconds` or `deliver`.)
        for said in ("follows that rule, attended or not (a runner's trial that failed at the job's start, in the point on "
                     "cancel, resume and cleanup; the scope baseline and the end of the job's run time, each in a point "
                     "of its own below).",
                     "**A job that used up its run time with nothing accepted pauses, and a resume as it is does not "
                     "continue it.** Where that happens after its contract is sealed, it keeps its candidates and its "
                     "evidence and waits: "
                     "its record says `status` `paused`, `waits_for` `budget_exhausted` and `resume_available: true`, "
                     "and its last event says what it lacks and which ways on it has.",
                     "`resume_execution_job` without one of those ways is refused with the event's sentence, and the "
                     "job stays paused. The ways on are arguments of that tool, beside `allow_execution=True`: "
                     "`extra_seconds=<seconds>` adds that much active run time, and `deliver=True` has the job deliver "
                     "the best candidate it has, with what that candidate still fails listed.",
                     # The event does not name the delivery where the time is used up to the end, and nothing else a
                     # host reads before it calls says that a delivery is still to be had with more time: this stays.
                     "The event offers the delivery only where a candidate was verified and run time is left for "
                     "delivering it: where the time is used up to the end, a delivery needs `extra_seconds` as well.",
                     "Both are the user's to decide: tell the user what the event says and both ways on, and take "
                     "neither without their word. An unattended run leaves the job paused (**When the run is "
                     "unattended**)."):
            self.assertIn(said, self.skill)
        # The argument of a token limit stands where the token pause is named, so that the unattended rule's "as
        # stages 03–06 give them" holds for both arguments it names.
        self.assertIn("(`token_budget_exhausted` is the same pause for a token limit, which no step of this skill "
                      "gives a job; `extra_tokens` adds to it.)", self.skill)
        from unittest.mock import patch

        def event(waits, remaining, verified):  # what the pause's event says for a job in that state
            with patch.object(execution, "_budget_remaining", return_value=remaining), \
                    patch.object(execution, "_verified_candidate", return_value=verified):
                return execution._budget_pause(waits, {}, None)
        more = "add run time (nanolize job-resume --add-seconds N, or extra_seconds)"
        self.assertTrue(event("budget_exhausted", 600.0, True).endswith(
            more + ", or resume with --deliver (or deliver) for the best candidate there is."))
        used_up = event("budget_exhausted", 0.0, True)  # a candidate was verified, and it names more time alone
        self.assertTrue(used_up.endswith(more + " to continue."))
        self.assertNotIn("deliver", used_up.replace("can be delivered", ""))
        self.assertIn("add tokens (nanolize job-resume --add-tokens N, or extra_tokens)",
                      event("token_budget_exhausted", 600.0, False))
        self.assertLessEqual({"budget_exhausted", "token_budget_exhausted"}, set(execution.WAITS))
        resume = inspect.getsource(execution.ExecutionController._resume)
        self.assertIn('if waits == "budget_exhausted" and extra_seconds is None and (spent or not deliver):', resume)
        self.assertIn('" A delivery of the best candidate needs run time as well." if deliver else ""', resume)
        self.assertIn("deliverable = _verified_candidate(config) and not spent", inspect.getsource(execution._budget_pause))
        # A job its owner holds from outside, or took onto other code, is neither lost nor the host's to resume: the
        # unattended host of a real run read "no resume, cancel only" after its owner's hold and adoption, took the
        # job for lost and ended its session, and the job ran on with nobody to follow it to its delivery.
        from unittest.mock import patch
        from nanolize import job_debug
        for said in ("Nor is any of the three for a job that is in its owner's hands or that its owner took onto other "
                     "code: the next two points.",
                     # A held job is known by its events, not by its status: on the record of that run the owner's call
                     # by hand died, the next status read settled the job failed with a resume offered, and the owner
                     # resumed it four minutes later; a job of the fixed strategy is never paused by a hold.
                     "**A job that its owner holds or works on by hand, from outside your session, is in its owner's "
                     "hands.** You know it by its events and not by its status: the latest of its events that has the "
                     "code `owner_hold_requested` (its owner asked it to hold; the event with which the hold takes "
                     "effect has the code again) or `owner_by_hand` (its owner runs its tools by hand) is followed by "
                     "no event of the phase `queued` or `resuming`, so no worker was started since, the job has no "
                     "`result`, and you called no `hold_execution_job` for it.",
                     # A job its owner delivered by hand has no worker started after the hold: by its events alone
                     # a host waited an hour and reported a delivered job as held.
                     "A job that ended with a `result` has ended, whatever its events say: its owner may have "
                     "delivered it by hand, and then no worker was started after the hold. It is in nobody's hands: "
                     "write the run's summary from that result as for any job, and say that its owner finished it by "
                     "hand.",
                     "`paused` with `pause.reason` `owner_hold`: the hold took effect, or the calls by hand ended.",
                     "Or `failed` without a `result` (or `cancelled` without an event of the phase `cancel_requested`): "
                     "a call by hand that died is settled so by the next status read, and the hold of a job of the "
                     "fixed strategy is recorded so from the start (`failed` with the `error` \"Held by the owner "
                     "between two steps; resume the job to continue.\" and `resume_available: true`).",
                     "So neither resume nor cancel it, whatever its status offers, and do not end the run, also where "
                     "it reads `failed`: go on reading its status at your usual interval, for an hour after its last "
                     "event, and go on as before when a worker runs it again. Only when no worker was started an hour "
                     "after its last event, end the run with that stop as its result",
                     "**A job that its owner took onto other nanolize code is still this run's job.** Its status says "
                     "so in `other_code`, which stays for as long as the job is on that code: the code it runs on "
                     "(`job`), when its owner took it there and that it was the owner's word (`since`, `by`), when it "
                     "left this session's code (`left_this_code`), and that this session reads it and does not resume "
                     "it (`read`, `resume`; `resume_available` is false, `actions` lists no resume, and "
                     "`resume_execution_job` is refused with the words of its `note`).",
                     "The event with the code `runtime_adopted` (\"The owner took the job onto the nanolize code that "
                     "resumes it\") is where it first shows; a record keeps its last hundred events, so go by the field.",
                     "start no new review and no new run for it, and call none of `resume_execution_job`, "
                     "`hold_execution_job` and `cancel_execution_job` for it (a cancel only when the user asks for one). "
                     "Follow it to its end by `execution_job_status` as you follow any job, through every stage that is "
                     "left, and write the run's summary from its result. Its end is a result: a stop without one while "
                     "the job is in its owner's hands (the point above) is waited out as that point says, and is no end.",
                     "A sixth is no pause of the job's own: its owner's hold from outside your session, which you wait "
                     "out and do not resume (stages 03–06).",
                     "A job that its owner took so stays the job of the run that submitted it: that run's session "
                     "follows it to its end (stages 03–06)."):
            self.assertIn(said, self.skill)
        # What those sentences go by in the code: the two codes and where they are written, the phases of a worker's
        # start, the record of a fixed job's hold, the hundred events a record keeps, the adoption's event and code,
        # the status's field with the keys the skill names, and the refusal that says the field's note.
        self.assertEqual((execution.OWNER_HOLD_REQUESTED, execution.OWNER_BY_HAND), ("owner_hold_requested", "owner_by_hand"))
        self.assertIn("status=record[\"status\"], event_codes=[OWNER_HOLD_REQUESTED])", inspect.getsource(execution.ExecutionController.hold))
        self.assertIn('"The owner is running job tools by hand.",\n                      reopen=True, resume_available=False, '
                      'event_codes=[ex.OWNER_BY_HAND])', inspect.getsource(job_debug))
        from nanolize import job_runner
        resume = inspect.getsource(execution.ExecutionController)
        self.assertIn('_event(directory, "queued",', resume)  # a resume's first event, whatever its sentence
        self.assertIn('else "Validated checkpoint accepted; resuming only unfinished stages.",\n'
                      '                   status="queued", reopen=True, cleanup_pending=False)', resume)
        self.assertIn('ex._event(job_dir, "resuming", "Resuming a validated " + checkpoint["phase"] + " checkpoint.")',
                      inspect.getsource(job_runner))  # the worker that starts from a checkpoint
        self.assertEqual(job_debug.HELD, "Held by the owner between two steps; resume the job to continue.")
        self.assertEqual(job_debug.HELD, execution.HELD_SAID)
        self.assertIn("else HELD_SAID if isinstance(error, JobHeld)", inspect.getsource(execution._worker))
        # The event with which a hold takes effect has the hold's code again: the worker's, and what calls by hand leave.
        self.assertIn('hold = {"event_codes": [OWNER_HOLD_REQUESTED]} if stop_error == HELD_SAID else {}',
                      inspect.getsource(execution._worker))
        self.assertIn('fields["event_codes"] = [ex.OWNER_HOLD_REQUESTED]', inspect.getsource(job_debug._held))
        self.assertIn('"failed", error=HELD,', inspect.getsource(job_debug._held))
        self.assertIn('else "owner_hold"', inspect.getsource(execution._pause))
        self.assertIn('record["events"] = (record.get("events", []) + [event])[-100:]', inspect.getsource(execution._with_event))
        self.assertIn('"The owner took the job onto the nanolize code that resumes it: "',
                      inspect.getsource(execution._adoption_said))
        self.assertIn('_adoption_said(config), status="queued", event_codes=["runtime_adopted"])',
                      inspect.getsource(execution.ExecutionController))
        self.assertIn('record = {**record, "other_code": elsewhere}', inspect.getsource(execution.ExecutionController.status))
        with patch.object(execution.runtime, "identity", return_value={"version": "1.0.0", "digest": "a" * 64}):
            field = execution.other_code({"runtime": {"version": "1.0.1", "digest": "b" * 64, "history": [
                {"version": "1.0.0", "digest": "a" * 64, "left": "2026-01-01T00:00:00+00:00"}]}})
        self.assertEqual({key: field[key] for key in ("job", "since", "by", "left_this_code", "read", "resume")},
                         {"job": {"version": "1.0.1", "digest": "b" * 12}, "since": "2026-01-01T00:00:00+00:00",
                          "by": "owner", "left_this_code": "2026-01-01T00:00:00+00:00", "read": True, "resume": False})
        self.assertIn('raise RuntimeMismatch(elsewhere["note"]) from None',
                      inspect.getsource(__import__("nanolize.execution_server", fromlist=["x"]).resume_execution_job))
        self.assertNotIn("ends `failed` with `interrupted", self.skill)
        self.assertIn("one stopped in its freeze says `interrupted: \"freeze\"`, as `cancelled` or as `failed`, and nothing "
                      "resumes it", self.entry)
        # How long a read from another machine takes to find a killed worker is the code's two numbers.
        told = " ".join(self.page("events-and-results.md").split())
        self.assertEqual((execution_backends.HEARTBEAT_WATCH, execution_backends.HEARTBEAT_FRESH), (20, 30))
        self.assertIn("takes about 20 seconds, at the earliest 30 seconds after the worker's last heartbeat", told)
        for sentence in ("Job cancelled.", "Execution worker is no longer running."):
            self.assertIn('"' + sentence + '"', told)
        self.assertTrue(issubclass(execution.SelectionUnreadable, ValueError))
        self.assertIn("(HTTP 422, `selection_unreadable`)", told)
        # The record's executor is the worker's backend; where the checks run is in a file of the job's own.
        self.assertEqual((execution_backends.LocalBackend.kind, check_executor.STATE), ("local", "check-executor.json"))
        self.assertIn("`<state_root>/jobs/jobs/<job id>/check-executor.json`", self.skill)
        self.assertIn("execution_backend", inspect.signature(mcp_server.start_execution_review).parameters)
        # A bundle that will not be exported is said before Submit, by its field and never by the value: here a
        # default of the project's own code that reads like a path, which the host does not reword.
        from nanolize import capabilities, verification_bundle
        [note] = verification_bundle.export_refusals(
            self.root, capabilities.plan_capabilities(self.root, self.manifest, scope_preset="all"))
        self.assertIn("baseline.snapshot.contracts.pkg/extra.py.route", note)
        self.assertNotIn("get_worker_address", note)
        self.assertIn("a field of the project's own signatures (`baseline.snapshot. ...`) stays, and the summary says that "
                      "the bundle will be unavailable and why", self.skill)
        # The receipt's fields that the skill has the host read, as the tool describes its own answer.
        described = mcp_server.start_execution_review.__doc__
        for field in ("submit_refusals", "check_notes", "bundle_notes", "inventory_notes"):
            self.assertIn(field, described, field)
            self.assertIn("`" + field + "`", self.skill, field)
        self.assertIn("- `submit_refusals`: why a Submit of the selection the review opens with is certain to be refused as "
                      "the review is configured", self.skill)
        self.assertIn("a Submit of the selection the review opens with is certain to be refused", " ".join(described.split()))
        from nanolize import execution_server
        self.assertIn('"This selection cannot start a job: "', Path(execution_server.__file__).read_text())
        # What a result says of capabilities without a valid test, as the page on events and results lists it.
        self.assertIn("Name `result.untested_capabilities`: `rewritten` (written anew, verified by nothing) apart from `carried` "
                      "(the original's code, not verified)", self.skill)
        events = " ".join(self.page("events-and-results.md").split())
        for code in (execution_readiness.DRAFT_EXPECTED, "unverified_on_original", "design_environment_missing",
                     "untested_capabilities_rewritten", "candidate_preparation_left_nothing", "carried_modules_not_importable"):
            self.assertIn("`" + code + "`", events, code)

    def test_the_installation_notes_name_every_marked_tool_a_run_calls(self):
        named, marked = {}, {name for name, policy in OPERATIONS.items()
                             if policy["annotations"]["destructiveHint"] or policy["annotations"]["openWorldHint"]}
        for name, text, start, end in (("docs/manual.md", self.readme, "The tools a run calls that nanolize itself marks", "Two more write"),
                                       ("docs/manual.zh-CN.md", self.chinese, "一次运行会调用、并且 nanolize 自己标注为", "另有两个工具")):
            paragraph = text[text.index(start):]
            named[name] = set(re.findall(r"`([a-z][a-z_]+)`", paragraph[:paragraph.index(end)])) & set(OPERATIONS)
            # The two that write into the repository without the marks are named after the list.
            for tool in ("open_input_branch", "propose_contract"):
                self.assertIn("`" + tool + "`", paragraph[paragraph.index(end):][:600], name)
                self.assertNotIn(tool, marked)
        # Both ways: every tool the list names carries one of the two marks, and every marked tool that the two
        # run skills name is in the list. (Two names are a job's step and a tool for manual use, which no host
        # calls in a run. A host's approval policy refused the installation of the test environment in a recorded
        # run, and the unattended run ended there.)
        self.assertLessEqual(named["docs/manual.md"], marked)
        called = set()
        for skill in ("nanolize-run", "nanolize"):
            text = (ROOT / "skills" / skill / "SKILL.md").read_text(encoding="utf-8")
            called |= (set(re.findall(r"`([a-z][a-z_]+)\(", text)) | set(re.findall(r"`([a-z][a-z_]+)`", text))) & set(OPERATIONS)
        self.assertEqual(named["docs/manual.md"], (called & marked) - {"capture_baseline", "design_leaf_tests"})
        self.assertEqual(named["docs/manual.zh-CN.md"], named["docs/manual.md"])
        self.assertIn("**A tool call that your own client refuses is called once more.**", self.skill)

    def test_the_trial_says_whether_a_designed_test_file_would_be_collected_and_the_skill_reads_it(self):
        from nanolize import check_trial, leaf_assignment, leaf_test_design
        step = self.skill[self.skill.index("11. **Try the checks before the review.**"):self.skill.index("Finish with `status=\"done\"`")]
        for said in ("- `designed_tests` (beside `summary`, only where the job would take the command for a designed test "
                     "file from a retained check that starts vitest or Jest, and a selected leaf could be given a "
                     "designer): whether that test runner collects a designed test file, tried with a file of one passing "
                     "test.",
                     "It is about that command (`command`): where you give `check_validation` a `test_template`, the job "
                     "runs its designed files with yours, and the answer says nothing of it.",
                     "`collected` `true`: nothing to do, and `place` and `leaves` say where the designed files will stand, "
                     "which is `tests/nanolize_contracts/` or, where the project's own configuration collects no file "
                     "there, a directory `nanolize_contracts/` beside the project's own tests.",
                     "`collected` `false`: the job could design no test for the leaves that `leaves` gives no place, and "
                     "what no check of its own verifies is then settled by `untested=`. Do what `remedy` says **before "
                     "the Submit**: map to such a leaf a retained check that names a test file the project's own "
                     "configuration collects, or give `check_validation` a `test_template` whose `--config` names a "
                     "configuration of the repository that collects one of the places, or set `check_validation` "
                     "`design` false, and say which.",
                     "`null`: not known (`tried` says why a run was not made, `not_known` which leaves): do nothing for it "
                     "and go on, as `next_step` says. The job's design step makes the same runs before it asks a designer "
                     "and says what it found: the event `designed_tests_placed` where the files stand elsewhere, a "
                     "`not_collected` failure in `designed-tests.json` for a leaf with no place, which `untested=` then "
                     "settles."):
            self.assertIn(said, step)
        self.assertIn("in the `nanolize_contracts/` directories beside its own tests that the job's event "
                      "`designed_tests_placed` names", self.skill)
        # The names and the numbers are the code's: the two directories, the fields of the answer, the reason of a
        # run that was not needed, and how many places are tried.
        self.assertEqual((leaf_assignment.DESIGNED_TESTS, leaf_assignment.DESIGNED_DIRECTORY),
                         ("tests/nanolize_contracts/", "nanolize_contracts"))
        design = {"runner": "vitest", "command": ["node"], "leaves": {"leaf": ["src/nanolize_contracts/"]},
                  "probes": [{"place": "tests/nanolize_contracts/"}, {"place": "src/nanolize_contracts/"}]}
        no = {"status": "failed", "exit_code": 1, "cases": {"executed": 0}}
        answer = leaf_test_design.trial_answer(design, [no, no])
        self.assertEqual(set(answer), {"runner", "command", "note", "collected", "place", "leaves", "tried", "remedy"})
        self.assertIn("A job whose check_validation gives a test_template runs its designed files with that command, of "
                      "which this says nothing.", answer["note"])
        self.assertEqual((answer["collected"], answer["leaves"]), (False, {"leaf": None}))
        # Where it is not known, the answer says what a host does, in the place of a remedy, and which leaves.
        unknown = leaf_test_design.trial_answer(design, [no, {"status": "not_run", "reason": "trial_time_ended"}])
        self.assertEqual(set(unknown), {"runner", "command", "note", "collected", "place", "leaves", "tried", "not_known", "next_step"})
        self.assertEqual((unknown["collected"], unknown["not_known"], unknown["next_step"]),
                         (None, ["leaf"], leaf_test_design.TRIAL_UNKNOWN))
        self.assertIn("Nothing is to be done for it before Submit", unknown["next_step"])
        events = " ".join(self.page("events-and-results.md").split())
        told = events[events.index("- `designed_tests`: only where"):][:2300]
        for word in ("`runner`", "`command`", "`note`", "`collected`", "`place`", "`leaves`", "`tried`", "`remedy`", "`not_needed`",
                     "`shown`", "`not_known`", "`next_step`", "four in a trial at most",
                     "No field where no selected leaf could be given a designer"):
            self.assertIn(word, told)
        # An author's file in a directory of the plan's designed tests is refused in words of its own.
        from nanolize import rewrite
        self.assertIn("designed_tests_place", rewrite.REJECTIONS)
        self.assertIn("is refused at integration, in words of its own (`designed_tests_place`)",
                      " ".join((ROOT / "docs" / "node-projects.md").read_text(encoding="utf-8").split()))
        self.assertEqual((check_trial.NOT_NEEDED, leaf_test_design.MAX_TRIAL_PLACES, leaf_test_design.MAX_PLACES),
                         ("not_needed", 4, 3))
        self.assertIn("three at most: a directory `nanolize_contracts/` beside each test file that a retained check of the "
                      "leaf names", " ".join((ROOT / "docs" / "node-projects.md").read_text(encoding="utf-8").split()))


if __name__ == "__main__":
    unittest.main()
