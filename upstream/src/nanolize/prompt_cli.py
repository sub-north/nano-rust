# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize prompts``: list the prompt catalog, show what a role reads, find a word in everything an agent can be
told, check the catalog and the list of the texts that live in code."""

from __future__ import annotations

import json
import os
import sys


def add_parser(sub):
    from .prompts import ROLES

    prompts = sub.add_parser("prompts", help="List the prompt catalog, show what each agent reads, find a word in "
                                             "everything an agent can be told, or check the catalog")
    action = prompts.add_subparsers(dest="prompts_action", required=True)
    listing = action.add_parser("list", help="The catalog's entries: id, roles, slots, size and title")
    listing.add_argument("--role", choices=ROLES, help="Only the entries this role reads")
    listing.add_argument("--json", action="store_true")
    show = action.add_parser(
        "show", help="What a role receives (its views, then the entries of the catalog no view holds and the texts "
                     "the code itself gives it, each with its file and line), one view exactly, or one entry's own "
                     "text exactly")
    show.add_argument("target", help="A role (" + ", ".join(ROLES) + "), a view's key as show ROLE names it "
                                     "(author/knowledge/overview.md), an entry's id (author.prompt), or the word "
                                     "unknown: the texts of the code whose reader is not known")
    show.add_argument("--all", action="store_true",
                      help="With a role: also print the variants and long texts that are otherwise only named, and "
                           "the entries no view holds and the texts of the code in full")
    find = action.add_parser(
        "find", help="Where a word or phrase stands in what an agent can be told: the catalog, the texts in code "
                     "(tool descriptions among them) and the skills; prints reader, place and sentence")
    find.add_argument("word", help="A word or a phrase; letter case is ignored")
    find.add_argument("--all", action="store_true",
                      help="Also search the texts of the code that are not listed for a role: status and result "
                           "messages, messages of errors, what only a person reads")
    find.add_argument("--skills", metavar="DIR",
                      help="The skills folder to search (default: the one beside a checkout's package; an installed "
                           "wheel carries none)")
    find.add_argument("--json", action="store_true")
    check = action.add_parser("check", help="Check the catalog, its use and that every text in code has a declared "
                                            "reader; exit 1 when something is wrong")
    check.add_argument("--json", action="store_true")


def _write(text):
    """``text`` to standard output as UTF-8, whatever the terminal's encoding: prompts hold characters
    a legacy code page cannot write, and what is piped on is the text itself."""
    stream = sys.stdout
    stream.flush()
    binary = getattr(stream, "buffer", None)
    if binary is None:  # a text stream standing in for standard output
        stream.write(text)
    else:
        binary.write(text.encode("utf-8"))
        binary.flush()


def run(args):
    """Print what was asked for; the exit status. A reader that stops early (``| head``) ends it quietly."""
    try:
        return _run(args)
    except BrokenPipeError:
        try:  # as the Python documentation advises: nothing more is written at exit
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            pass
        return 1


def _run(args):
    from . import prompts

    if args.prompts_action == "check":
        found, listed = prompts.problems(), None
        if not found:  # a catalog that cannot be used is said alone; then what the code itself tells its agents
            from . import prompt_texts
            found, listed = prompt_texts.problems(), len(prompt_texts.texts())
        if args.json:
            _write(json.dumps({"schema_version": 1, "status": "failed" if found else "passed", "problems": found},
                              ensure_ascii=False) + "\n")
        else:
            _write(("\n".join(found) if found else
                    "The prompt catalog is usable: " + str(len(prompts.entries())) + " entries. Every text in the "
                    "code has a declared reader: " + str(listed) + " are listed for a role.") + "\n")
        return 1 if found else 0
    if args.prompts_action == "list":
        rows = [{"id": key, "roles": entry["roles"], "slots": sorted(entry["slots"]),
                 "characters": len(entry["text"]), "title": entry["title"]}
                for key, entry in prompts.entries().items() if args.role in {None, *entry["roles"]}]
        if args.json:
            _write(json.dumps({"schema_version": 1, "entries": rows}, ensure_ascii=False) + "\n")
        else:
            width = max((len(row["id"]) for row in rows), default=0)
            _write("".join(
                row["id"].ljust(width) + "  " + str(row["characters"]).rjust(6) + "  " + ",".join(row["roles"])
                + ("  ${" + "} ${".join(row["slots"]) + "}" if row["slots"] else "") + "  " + row["title"] + "\n"
                for row in rows))
        return 0
    from . import prompt_texts

    if args.prompts_action == "find":
        return _find(args, prompt_texts)
    from . import prompt_views

    target = args.target
    if target == prompt_texts.UNKNOWN:
        _write(_texts(prompt_texts, target, args.all))
        return 0
    if target in prompts.ROLES:
        views = prompt_views.views(target)
        for view in views:
            if view["main"] or args.all:
                _write("=== " + view["key"] + " ===\n" + view["title"] + ": " + view["where"] + ".\n\n" + view["text"]
                       + ("" if view["text"].endswith("\n") else "\n") + "\n")
        rest = [view["key"] for view in views if not view["main"]]
        if rest and not args.all:
            _write("Named only (--all prints them; nanolize prompts show KEY prints one):\n"
                   + "".join("  " + key + "\n" for key in rest) + "\n")
        _write(_entries(prompt_texts, target, views, args.all) + _texts(prompt_texts, target, args.all))
        return 0
    if "/" in target:
        found = [view for view in prompt_views.views() if view["key"] == target]
        if not found:
            raise ValueError("No view has the key " + target + "; nanolize prompts show ROLE names a role's views")
        _write(found[0]["text"])
        return 0
    found = prompts.entries().get(target)
    if found is None and "." not in target:  # no id of an entry: a role that is misspelled, most likely
        raise ValueError("No role is called " + target + ": the roles are " + ", ".join(prompts.ROLES) + " (and "
                         + prompt_texts.UNKNOWN + ", for the texts of the code whose reader is not known). A view's "
                         "key holds a slash and an entry's id a full stop")
    if found is None:
        raise ValueError("No entry has the id " + target + "; nanolize prompts list names the entries")
    _write(found["text"])
    return 0


def _entries(prompt_texts, role, views, whole):
    """The entries of the catalog ``role`` reads that none of its views holds, after the views; nothing where
    the views hold them all."""
    outside = prompt_texts.entries_outside(role, views)
    if not outside:
        return ""
    lines = ["=== " + role + ": entries of the catalog no view above holds ===",
             str(len(outside)) + " entries this role reads in a case the views' sample does not reach (the reason of "
             "one refusal, a note on one field)." + ("" if whole else " Each with its first sentence; --all prints them "
                                                     "in full, nanolize prompts show ID prints one."), ""]
    for key, entry in outside:
        lines.append("  " + key + "  (" + str(len(entry["text"])) + " characters)  " + entry["title"])
        lines += (["      " + line for line in entry["text"].split("\n")] + [""] if whole
                  else ["      " + prompt_texts.first_sentence(entry["text"])])
    return "\n".join(lines).rstrip("\n") + "\n\n"


def _texts(prompt_texts, role, whole):
    """What the code itself gives ``role``, after its views: every listed text by kind, with its file and line."""
    mine = prompt_texts.texts(role)
    who = "texts in code whose reader is not known" if role == prompt_texts.UNKNOWN else role + ": texts in code"
    lines = ["=== " + who + " ===",
             str(len(mine)) + " texts that stand in the code, beside what decides them, and not in the catalog"
             + (" (the list of nanolize.prompt_texts). {name} stands where the code puts a value in, [one | other] "
                "where it chooses between two wordings." if mine else ".")
             + ("" if whole or not mine else " Each with its first sentence; --all prints them in full."), ""]
    for kind in prompt_texts.LISTED:
        rows = [row for row in mine if row["kind"] == kind]
        if not rows:
            continue
        lines += [kind + " (" + str(len(rows)) + "): " + prompt_texts.KIND_TITLES[kind], ""]
        for row in rows:
            others = [other for other in row["roles"] if other != role]
            lines.append("  " + row["file"] + ":" + str(row["line"]) + "  " + row["name"]
                         + ("[" + row["key"] + "]" if row["key"] else "") + "  (" + str(len(row["text"])) + " characters"
                         + (", also read by " + ", ".join(others) if others else "") + ")")
            if row["name"] == "<source>":
                lines.append("      The file's whole source, as the package holds it.")
            elif whole:
                lines += ["      " + line for line in row["text"].split("\n")] + [""]
            else:
                lines.append("      " + prompt_texts.first_sentence(row["text"]))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _find(args, prompt_texts):
    """Print where the word stands: reader, place and sentence; the exit status is 1 when it stands nowhere."""
    from pathlib import Path

    skills = Path(args.skills) if args.skills else prompt_texts.skills_directory()
    if skills is not None and not skills.is_dir():
        raise ValueError("No such skills folder: " + str(args.skills))
    found = prompt_texts.search(args.word, everything=args.all, skills=skills)
    searched = ["the catalog", "the texts in code" + (" (also those not listed for a role)" if args.all else ""),
                *(["the skills"] if skills is not None else [])]
    if args.json:
        _write(json.dumps({"schema_version": 1, "word": args.word, "searched": searched, "found": found},
                          ensure_ascii=False) + "\n")
        return 0 if found else 1
    _write("".join(item["reader"] + " | " + item["place"] + "\n    " + item["sentence"] + "\n" for item in found)
           + str(len(found)) + " places in " + ", ".join(searched) + "."
           + ("" if skills is not None else " The skills were not searched: this installation has no skills folder "
                                             "beside it (--skills DIR names one).") + "\n")
    return 0 if found else 1
