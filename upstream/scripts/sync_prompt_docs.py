# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write what each agent reads to docs/prompts.md and pin every text's digest; --check fails on stale copies.

The views come from nanolize.prompt_views: each is made by the code that makes it for a job. The
texts that live in the code (feedback, reasons of refusals, notes, next steps, tool descriptions)
come from nanolize.prompt_texts, which finds them in the package's source. Run this after changing
the prompt catalog, a tool description, a text in the code or the code that builds a text, and
review the difference it leaves in docs/prompts.md: that is what an agent will read differently.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DOCUMENT, DIGESTS, TEXTS = ROOT / "docs/prompts.md", ROOT / "tests/prompt_views.json", ROOT / "tests/prompt_texts.json"
WHOLE = 200  # a text in code of at most this many characters stands on the page whole, a longer one with its first sentence


def _fenced(text):
    """``text`` in a fence longer than any run of backticks in it."""
    fence = "`" * max(4, 1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    return fence + "text\n" + text + ("" if text.endswith("\n") else "\n") + fence


def _row(view):
    return ("| `" + view["key"] + "` | " + str(len(view["text"])) + " | `"
            + hashlib.sha256(view["text"].encode("utf-8")).hexdigest()[:12] + "` |")


def _block(lines):
    """``lines`` as one block of text. What an agent is told is printed as text, never as a code span or a
    block of commands: a text that speaks of a program would read there as a command shown to the reader."""
    return _fenced("\n".join(lines)).split("\n")


def _code_texts(role, prompt_texts):
    """The lines of a role's texts in code: by kind, one line per text with its place, its size, the first
    digits of its digest and its first sentence. No line number: the page would be stale after every edit
    above a text (``nanolize prompts show ROLE`` gives the line)."""
    lines = []
    mine = prompt_texts.texts(role)
    for kind in prompt_texts.LISTED:
        rows = [row for row in mine if row["kind"] == kind]
        if not rows:
            continue
        listed = []
        for row in rows:
            whole = " ".join(row["text"].split())
            if row["name"] == "<source>":
                shown = "the file's whole source"
            elif len(whole) <= WHOLE:
                shown = whole
            else:
                shown = prompt_texts.first_sentence(row["text"], WHOLE)
                shown += "" if shown.endswith("…") else " …"
            others = [other for other in row["roles"] if other != role]
            listed.append(prompt_texts.place(row) + " (" + str(len(row["text"])) + " characters, "
                          + prompt_texts.digest(row["text"])[:12]
                          + (", also read by " + ", ".join(others) if others else "") + "): " + shown)
        lines += ["", "**" + kind + "** (" + str(len(rows)) + "): " + prompt_texts.KIND_TITLES[kind] + ".", "",
                  *_block(listed)]
    return mine, lines


HOW = """
`src/nanolize/prompt_texts.py` parses every Python file of the package (it imports none) and takes each string of
{minimum} characters or more, whole where the code joins it from pieces; an MCP tool's docstring counts, other
docstrings do not. The strings of the package's JSON files are read the same way. What a text is, and who reads
it, is decided by what it syntactically is (an exception's message, a pattern or a name without a space, command-line
help, an event of a job's record, a job tool's summary or refusal) and otherwise by the declaration of its place
in `src/nanolize/prompt_text_readers.py`: the file, the function or constant, where needed the dictionary key or
the first words.

Listed above are the {listed} texts a model is given to act on. Not listed, because no reader was traced for them
one by one (and not counted here, so that this page changes only when a listed text does): texts that only report
a state or an outcome (events, messages of results and records), messages of exceptions, what only a person reads
(command-line help, pages, reports) and what is no reader's text (patterns, embedded programs, names). Models do
read some of them: a host reads the message that ends its own call and the events of a job it follows, and a
controller is shown the first 300 characters of the message a job tool stopped with. An exception's message that the code catches and hands on as a reason or as
feedback is declared and listed where the tracing found it; a handler that passes on whatever the code below it
raised (the knowledge query of a job tool, the saving of an author's files) can pass on messages that are not.
`nanolize prompts find --all WORD` searches the texts that are not listed too.

Where the line between two kinds is thin, it is drawn so: the `detail` of an answer that says why a call did not
do what was asked (an index that cannot be bound, a tool that is unavailable) is a refusal, listed for the host
that reads the answer; the `detail` of a finding of a report or an audit only reports and is not listed. A
sentence that tells its reader what to do is a next step wherever it stands, also in an event of a job's record
and in what a paused or stopped job says of itself; an event that only reports is not listed. What a
controller's answer or call is refused with is listed for the host too, who reads the decision's record and the
journal of the job's operations.

What a test notices, and what it cannot:

- A new text of {minimum} characters in a place nothing declares fails `tests/test_prompt_texts.py` until somebody
  says who reads it.
- A new or changed text in a place that is declared as listed changes its role's digest: the tests fail until the
  script has been run and the difference on this page was read.
- A new text in a place that is declared as not listed, or one that is an exception's message, command-line help
  or an event by its syntax, takes that kind unseen. If such a text does reach a model, nothing here notices it.
- A text shorter than {minimum} characters is looked at only where a rule lists it for a reader (its place is
  declared as listed, or it is a job tool's refusal), from {short} characters and with a space in it: the lists
  above hold such words, some of them parts of a sentence the code joins. A shorter one, and a short one in a
  place that is not declared as listed, is not seen.
- Text that code assembles from shorter pieces, or reads from outside the package, is not seen at all.
- Only the package's Python and JSON files are read. The programs with which the verifier builds and runs the
  designed files of a compiled language (the header, the runners and the launcher under `compiled/assets/`) are
  sources of C++, Go and Rust and a script: what they print for a draft a designer builds and runs, what they
  write into a failed case's report and the launcher's word for a build it refuses are read by a test designer,
  and nothing here lists them or notices a change of them.
"""


def _how(prompt_texts):
    """The page's last section: how the texts in code are found and what a test sees of them."""
    return ["", '<a id="how-the-texts-in-code-are-found"></a>', "", "## How the texts in code are found",
            *HOW.format(minimum=prompt_texts.MIN, short=prompt_texts.SHORT,
                        listed=len(prompt_texts.texts())).rstrip("\n").split("\n")]


def document(views, roles, titles):
    from nanolize import prompt_texts

    lines = [
        "# What each agent reads",
        "",
        "<!-- Generated by `python scripts/sync_prompt_docs.py` from src/nanolize/prompt_views.py and",
        "     src/nanolize/prompt_texts.py. Do not edit: change the prompt catalog, a text in the code or the code",
        "     that builds a text, then run the script. -->",
        "",
        "Every text below is produced by the code that produces it for a job, over fixed sample data",
        "(`/path/to/job/authoring`, `capability-a`, a payload that says it is a sample). Where a job's data",
        "would stand, the sample stands; everything else is what the role receives, character for character.",
        "",
        "- To change a text, edit `src/nanolize/prompts/prompts.json` (or, for a tool's description, its",
        "  definition), run `python scripts/sync_prompt_docs.py` and review what changed here.",
        "- `nanolize prompts show ROLE` prints a role's texts; `nanolize prompts show --all ROLE` adds the",
        "  variants that this page only lists.",
        "- `tests/prompt_views.json` pins the SHA-256 of every text, listed or printed. A change to any of",
        "  them fails the tests until the script has been run, so no agent reads different words unnoticed.",
        "- After a role's texts stands **Texts in code**: what the code itself gives that role and the catalog",
        "  does not hold (what it is told of its work, why something was refused, notes, next steps, tool",
        "  descriptions, programs). One line each, in a block of text: the file and the function or constant the",
        "  text stands in, its size, the first digits of its SHA-256, and its first sentence, or the whole text",
        "  where it is short.",
        "  `{name}` stands where the code puts a value in, `[one | other]` where it chooses between two wordings.",
        "  A long text stands with its first sentence alone: where the digest in its line changed and no word",
        "  did, the change is further on in the text, and `nanolize prompts show --all ROLE` prints it whole.",
        "  `nanolize prompts show ROLE` prints the same list with each text's line, `--all` with every text in",
        "  full; `nanolize prompts find WORD` searches these texts, the catalog and the skills together.",
        "- Before them stands **Entries of the catalog no view shows**, where a role has such entries: texts of",
        "  the catalog that are read in a case the sample does not reach, so that no view renders them.",
        "- `tests/prompt_texts.json` pins a SHA-256 for each role's list of texts in code and one for its entries",
        "  of the catalog. [How the texts in code are found](#how-the-texts-in-code-are-found) says what that",
        "  list can and cannot notice.",
        "",
        "## Roles",
        "",
    ]
    lines += ["- [" + titles[role] + "](#" + role.replace("_", "-") + ")" for role in roles if any(v["role"] == role for v in views)]
    for role in roles:
        mine = [view for view in views if view["role"] == role]
        if not mine:
            continue
        lines += ["", '<a id="' + role.replace("_", "-") + '"></a>', "", "## " + titles[role]]
        for view in mine:
            if view["main"]:
                lines += ["", "### " + view["title"], "", "`" + view["key"] + "`: " + view["where"] + ".", "", _fenced(view["text"])]
        rest = [view for view in mine if not view["main"]]
        if rest:
            lines += ["", "### Listed only", "",
                      "The same texts under other settings, and long texts that are rarely read. "
                      "`nanolize prompts show --all " + role + "` prints them.", "",
                      "| View | Characters | SHA-256 |", "| --- | --- | --- |", *[_row(view) for view in rest]]
        outside = prompt_texts.entries_outside(role, mine)
        if outside:
            listed = []
            for key, entry in outside:
                whole = " ".join(entry["text"].split())
                shown = prompt_texts.first_sentence(entry["text"], WHOLE)
                listed.append(key + " (" + str(len(entry["text"])) + " characters, "
                              + prompt_texts.digest(entry["text"])[:12] + "): " + entry["title"] + ". "
                              + (shown if shown == whole or shown.endswith("…") else shown + " …"))
            lines += ["", "### Entries of the catalog no view shows", "",
                      str(len(outside)) + " entries this role reads in a case the sample above does not reach (the "
                      "reason of one refusal, a note on one field). `nanolize prompts show ID` prints one.", "",
                      *_block(listed)]
        texts, listed = _code_texts(role, prompt_texts)
        if texts:
            lines += ["", "### Texts in code", "",
                      str(len(texts)) + " texts the code itself gives this role. `nanolize prompts show " + role
                      + "` names each one's line.", *listed]
    unknown, listed = _code_texts(prompt_texts.UNKNOWN, prompt_texts)
    if unknown:
        lines += ["", "## Texts in code whose reader is not known", "",
                  str(len(unknown)) + " texts that instruct somebody, and nobody found whom: listed here instead of "
                  "under a guessed role. `nanolize prompts show unknown` names each one's line.", *listed]
    lines += _how(prompt_texts)
    return "\n".join(lines) + "\n"


def pins():
    """tests/prompt_texts.json: a digest for each role's list of texts in code, one for its entries of the catalog."""
    from nanolize import prompt_texts

    return json.dumps({"texts": prompt_texts.digests(), "entries": prompt_texts.entry_digests()},
                      indent=1, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    from nanolize import prompt_views

    views = prompt_views.views()
    wanted = {DOCUMENT: document(views, prompt_views.ROLES, prompt_views.ROLE_TITLES),
              DIGESTS: json.dumps(prompt_views.digests(), indent=1, ensure_ascii=False) + "\n",
              TEXTS: pins()}
    stale = [path for path, text in wanted.items() if not path.is_file() or path.read_text(encoding="utf-8") != text]
    if args.check and stale:
        raise SystemExit("Stale prompt views: " + ", ".join(str(path.relative_to(ROOT)) for path in stale)
                         + ". Run python scripts/sync_prompt_docs.py and review what an agent now reads differently.")
    for path in stale:
        path.write_text(wanted[path], encoding="utf-8")


if __name__ == "__main__":
    main()
