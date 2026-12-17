# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Edit the prompt catalog (src/nanolize/prompts/prompts.json) without writing JSON strings by hand.

    python scripts/prompt_catalog.py export author.prompt > author.txt
    python scripts/prompt_catalog.py import author.prompt author.txt
    python scripts/prompt_catalog.py format
    python scripts/prompt_catalog.py format --check

export prints an entry's text. import replaces an entry's text with a file's (the catalog keeps no
final line break, so the file's are dropped); the entry keeps its roles, title and slots, and the
text must use exactly those slots. format rewrites the file in its one written form after an
edit by hand: a line of two or more sentences stands as the list of its sentences, one to a line
of the file, so that a change of one sentence is a change of one line. No text changes by it (a
list is read as its sentences joined by one space), and format refuses to write if one would.
format --check writes nothing and fails when the file is not in that form. Then run
python scripts/sync_prompt_docs.py and review what an agent now reads.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CATALOG = ROOT / "src/nanolize/prompts/prompts.json"
_PAIRS = {"(": ")", "[": "]", "{": "}"}
# A word before a full stop that does not end a sentence, or may not: an abbreviation, initials, one
# letter, a number (the mark of a list item, or a version).
_NO_END = re.compile(r"e\.g|i\.e|etc|cf|vs|viz|[A-Za-z](?:\.[A-Za-z])*|\d+(?:\.\d+)*")
_STARTS = "_`\"'$([{<"  # besides a letter or a digit: what a next sentence begins with


def _ends(line, index):
    """Whether the mark at ``index`` ends a sentence that a next one follows after exactly one space."""
    if index == 0 or line[index - 1].isspace() or line[index + 1:index + 2] != " " or index + 2 >= len(line):
        return False
    start = line[index + 2]
    if not (start.isalnum() or start in _STARTS):
        return False
    return line[index] != "." or (line[index - 1] != "."
                                  and not _NO_END.fullmatch(line[:index].split()[-1].lstrip("(\"'[{")))


def sentences(line):
    """``line`` as the list of its sentences, or ``line`` itself when it is one sentence or cannot be
    cut safely. One space joins the list back into the line, character for character.

    A sentence ends at a full stop, question mark or exclamation mark that is followed by exactly one
    space and the start of a next sentence. Nothing is cut inside backquotes, quotation marks,
    brackets or a ${slot}, after an abbreviation, a single letter or a number, or after an ellipsis:
    where a cut is in doubt the sentences stay together."""
    cuts, open_brackets, quote, code, index = [], [], None, 0, 0
    while index < len(line):
        char = line[index]
        if char == "`":
            run = len(line) - index - len(line[index:].lstrip("`"))
            if not code:
                code = run
            elif code == run:
                code = 0
            index += run
            continue
        before = line[index - 1] if index else " "
        after = line[index + 1] if index + 1 < len(line) else " "
        if code:
            pass
        elif quote:
            # An apostrophe inside a word closes nothing.
            if char == quote and not (char == "'" and before.isalnum() and after.isalnum()):
                quote = None
        elif char == '"' or (char == "'" and not before.isalnum() and not after.isspace()):
            quote = char
        elif char in _PAIRS:
            open_brackets.append(_PAIRS[char])
        elif open_brackets and char == open_brackets[-1]:
            open_brackets.pop()
        elif char in ".?!" and not open_brackets and _ends(line, index):
            cuts.append(index + 1)
        index += 1
    parts = [line[start:end] for start, end in zip([0, *[cut + 1 for cut in cuts]], [*cuts, len(line)])]
    if len(parts) < 2 or " ".join(parts) != line or any(not part or part != part.strip() for part in parts):
        return line
    return parts


def formatted(data):
    """``data`` (a parsed catalog) with every entry's text in the written form, the lines unchanged."""
    from nanolize import prompts

    for key, entry in data["prompts"].items():
        lines = prompts.lines(entry["text"])
        entry["text"] = [sentences(line) for line in lines]
        if prompts.lines(entry["text"]) != lines:  # cannot happen: a guard that no reader's text is ever changed here
            raise SystemExit("Formatting would change the text of " + key + "; nothing was written")
    return data


def main(argv=None):
    from nanolize import prompts

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_subparsers(dest="action", required=True)
    for name in ("export", "import"):
        command = action.add_parser(name)
        command.add_argument("id")
        if name == "import":
            command.add_argument("file")
    action.add_parser("format").add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    raw = CATALOG.read_text(encoding="utf-8")
    data = prompts.parse(raw)
    if args.action != "format" and args.id not in data["prompts"]:
        raise SystemExit("No entry " + args.id + " in " + str(CATALOG.relative_to(ROOT)))
    if args.action == "export":
        from nanolize.prompt_cli import _write  # UTF-8 whatever the terminal's encoding: import reads UTF-8

        _write("\n".join(prompts.lines(data["prompts"][args.id]["text"])) + "\n")
        return
    if args.action == "import":
        text = Path(args.file).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
        data["prompts"][args.id]["text"] = text.split("\n")
    written = prompts.dumps(formatted(data))
    try:
        prompts.parse(written)
    except prompts.PromptCatalogError as exc:
        raise SystemExit(str(exc)) from None
    if args.action == "format" and args.check:
        if written != raw:
            raise SystemExit(str(CATALOG.relative_to(ROOT)) + " is not in its written form; "
                             "python scripts/prompt_catalog.py format rewrites it without changing a text")
        return
    CATALOG.write_text(written, encoding="utf-8")


if __name__ == "__main__":
    main()
