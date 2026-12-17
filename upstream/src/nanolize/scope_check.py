# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope check: what the kept part of a selection still asks of what the selection leaves out.

A plan says which capabilities a job keeps and which files each of them owns. Whether the kept
files can stand without the others is not in it: a kept function that imports a removed module, a
package ``__init__.py`` that pulls a removed package in for what it registers when it is imported,
a data file that no rule brings into a candidate. A job finds these after its authors have
written, as failed checks that no author can repair. This module finds them from the plan alone,
before a job is submitted, and reports them; it never changes a plan and never decides a scope.

Three sources, each named wherever a number comes from it:

- the plan: ownership, the selection, the carried files, the declared dependencies and interfaces;
- nanolize's own import table (capabilities._static_evidence over the tree the plan was made of):
  every Python import, also one written inside a function, resolved to the file of the imported
  module. It is current by construction and knows nothing below a module. The imports of
  TypeScript and JavaScript files are rows of it too (es_imports, read without a parser: a
  relative specifier resolved to its file, ``export ... from``, ``import()`` and ``require``
  included), and ``sources`` says how many such files may import more than their rows say;
- the structure index, when there is one (a SQLite file, opened as everything opens an index,
  codegraph_tool.open_index, and read only by the tables and columns named in _read_index):
  calls, instantiation, inheritance, includes and the file a re-exported name is defined in,
  each with its line. Whether an index can be used is the bind's rule and no other
  (understanding.index_refusal), and so is whether a manifest could be bound
  (understanding.bindable) and what a whole-module import is (understanding.whole_module_import).

An edge of the index counts as a fact only when the index resolved it through an import or a file
path (FACT). Every other edge is a hint: it was matched by a name or by a guessed receiver type, and
some of those are wrong. Hints are listed in the class ``hints`` and nowhere else: nothing they say
blocks a submission or implies a dependency. An include between two files of C or C++ is such a
hint too wherever the language's own rule does not name the file the index names (the bind's
rule, understanding.include_rule): the index matches an include by its name where no file lies
beside the including one, a standard header's name to a project's file among them.

Where a statement stands is read from the kept file itself, parsed once for a check (_places): an
import under ``if TYPE_CHECKING:`` or in a ``try`` that catches the failed import is code written
to stand without what it imports, and a finding says so (``guarded``).

The report's classes (CLASSES) are lists of findings, sorted, with no time and no machine path in
them: the same plan, tree and index give the same report byte for byte. ``public`` is what a page
that may be shared shows of it: classes and counts.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sqlite3
from pathlib import Path, PurePosixPath

from . import codegraph_tool, understanding
from .capabilities import MAX_CARRIED

SCHEMA = 1
# How the index resolved an edge that counts as a fact; any other value, also one this version has
# never seen, makes the edge a hint. The kinds of reference that are read. Both are the bind's:
# what is a fact for a block is a fact here.
FACT = understanding.FACT_RESOLUTIONS
EDGE_KINDS = understanding.REFERENCE_KINDS

CLASSES = ("kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "runs_at_import",
           "undeclared_dependencies", "interface_gaps", "hints", "unreachable_resources", "readiness", "bind_missing")
# Without an index these classes are not there at all, and these have only what the import table gives.
INDEX_ONLY = ("runs_at_import", "interface_gaps", "hints")
INDEX_REDUCED = ("kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "undeclared_dependencies")
# The classes a submission is refused for when the switch says block.
BLOCKING = ("kept_uses_removed", "bind_missing")
# How an import statement brings a module in, the strongest first: an entry of runs_at_import says the
# first of these that one of its statements has.
FORMS = ("whole", "star", "names")
# Every word a report's ``index`` says: an index was read; there is none to read (no state directory was
# named, or its store holds no index); or why the index that is there cannot be used, which is the bind's
# reason for it and no word of this module's (index_state). For whoever shows the field or checks it.
INDEX_STATES = ("read", "none", *(reason for reason in understanding.NEXT_STEPS if reason.startswith("index_")))

# The switch of the refusal at Submit. report: the check is made, recorded and told, and nothing is
# refused. block: a submission is refused while a BLOCKING class holds, unless it carries a written
# reason. A review that was started without the check (the command line, a test) is never asked.
# It was report while the check was read on real plans and in a real run (one finding that was right, none
# that was wrong); it is block since.
REPORT, BLOCK = "report", "block"
ENFORCEMENT = BLOCK

MAX_SITES = 20        # sites one finding lists; it counts them all
MAX_SYMBOLS = 100     # symbols one capability's interface gap lists; it counts them all
MAX_CALLS = 40        # module-level calls one module of a chain lists; it counts them all
MAX_NAMED_BY = 5      # files listed as naming one resource; it counts them all
MAX_TEXT = 300        # characters of a name taken from the index
MAX_STATEMENT = 20_000  # characters of an import statement's text that are read for what it imports
MAX_REASON = 2000     # characters of the written reason a submission carries
MAX_SOURCE = 2 * 1024 * 1024  # bytes of one file that is searched for names or parsed for a main guard
MAX_ROWS = 5_000_000  # rows of one table of an index; a larger one is not read
MAX_LOADED = 20_000   # files that are followed from the test runner's configuration and the kept test files
RECEIPT_ENTRIES = 12  # findings of one class an answer carries; the file holds them all
MAX_CLOSING_ROUNDS = 64  # selections that are tried one after the other for what closes a selection (_closing)
MAX_CLOSING = 200     # capabilities an answer names of those that close a selection; the file holds them all

REMEDIES = {
    "kept_uses_removed": "A kept file uses a file that only removed capabilities own. Keep the capability that owns "
                         "it, or accept that the kept code loses this use. Selecting that capability, in the "
                         "selection that is planned or on the page of a review, changes no manifest: a review "
                         "that is open takes the new selection as it is. Making the capability required or a "
                         "declared dependency of the one that uses it, or moving the file to a kept capability, "
                         "changes the manifest: bind and plan again, and start a new review.",
    "init_imports_removed_module": "A kept package's __init__.py imports a removed module or package whole. A "
                                   "candidate without that module cannot keep the statement; see runs_at_import for "
                                   "what the import does besides making a name available.",
    "init_reexports_removed": "A kept package's __init__.py re-exports names of a removed module. The names leave "
                              "the package with their capability; see runs_at_import for what the module runs "
                              "when it is imported.",
    "runs_at_import": "A removed module that kept code imports (form: whole, by a star, or by names) runs these "
                      "calls when it is imported. If kept code or kept tests rely on what they register, keep the "
                      "module's capability or declare the dependency.",
    "undeclared_dependencies": "Two kept capabilities reference each other without a declared dependency. A "
                               "depends_on makes its target part of every selection that keeps the source, so of "
                               "every selection when the source is required: the target can then no longer be "
                               "left out by itself. Declare one where the author of the source has to read the "
                               "target's files (an author is lent the files of declared dependencies only). Do "
                               "not declare one for a re-export in a package's __init__.py (a pair marked "
                               "init_only: the names leave the package when the target is left out), and not in "
                               "both directions (a pair marked mutual: the two would be one unit).",
    "interface_gaps": "Other kept capabilities use these symbols, and the owner's declared interface does not name "
                      "them.",
    "hints": "For information only: references the index matched by name or by a guessed type. Some are wrong; none "
             "blocks.",
    "unreachable_resources": "No route brings these files into a candidate (configuration and data files; of "
                             "capabilities kept whole also documents, images and files that hold nothing): no call "
                             "of a kept capability is lent them, no check freezes them and the manifest does not "
                             "carry them. For each that kept code or kept tests need, add to the manifest's carry "
                             "list (carried files are in every candidate unchanged and count on neither side of "
                             "the size comparison).",
    "readiness": "The job readiness audit of this selection, for the main job and for the draft job of a pair. "
                 "A draft job designs no tests: where its audit is blocked only for leaves that the main job's test "
                 "design covers, it says expected: draft_designs_no_tests, and nothing is to be corrected for it.",
    "bind_missing": "The manifest could be bound to the structure index and is not: bind it (bind_understanding) "
                    "after the contract conversion, plan again and start the review again.",
}
# What a remedy says in addition where the report gives a reason for it (_remedies).
NOT_LENT_REMEDY = ("A file with beside lies beside the source of capabilities an author writes (beside names them), "
                   "where a call is lent resource files, but only so many of them, the first by path: this one is "
                   "lent to no call, so no author can write it and every candidate lacks it. Put it under the "
                   "manifest's carry where kept code or a kept test needs it.")
KEPT_WITH_REMEDY = ("A file with kept_with goes with capabilities the manifest keeps whole as the original's "
                    "(kept_with names them): it lies beside their source or under their paths, and no call of a "
                    "capability an author writes is lent it. Nobody writes a "
                    "capability that is kept whole, so nobody is lent the file and every candidate lacks it, while "
                    "the kept code may read it: put every such file under the manifest's carry with them, whether "
                    "or not anything names it.")
GUARDED_REMEDY = ("A finding marked guarded has only guarded sites: the import stands under if TYPE_CHECKING or "
                  "in a try that catches the failed import, so the kept code is written to stand without the "
                  "target. It holds no submission back: leave it, and name it in the summary.")
# What the remedies say of a finding in a TypeScript or JavaScript file, whose words for the same things are
# other ones: the guarded import (the data keeps the word type_checking; a text says "type-only import"), and
# the file of a directory.
ES_GUARDED = ("the import is a type-only import (import type, names that are all marked type, or names the imported "
              "file exports as types alone), which loads nothing when the file runs")
ES_GUARDED_REMEDY = ("A finding marked guarded has only guarded sites: " + ES_GUARDED + ", so the kept code stands "
                     "without the target. It holds no submission back: leave it, and name it in the summary.")
ES_GUARDED_ALSO = "In a TypeScript file " + ES_GUARDED + "."
ES_INDEX_REMEDY = ("In a TypeScript or JavaScript project the file is a directory's index file and the statement an "
                   "export ... from; any other import of such a file is listed under kept_uses_removed.")
# What the remedy of kept_uses_removed says in addition where a source is no file of a capability (_loaded_by_tests).
# What ``closing`` says of itself (_closing): its own words, so that the remedies of the classes read as they did.
CLOSING_REMEDY = ("Keeping these capabilities leaves no finding of kept_uses_removed that holds a submission back: "
                  "what they use in turn was followed, so this is one answer and not one finding at a time. Pass "
                  "locked as it stands here to the plan, and to the start of a review or to a submission, which "
                  "changes no manifest; selection is the selection that then stands. Every one of them is then "
                  "rewritten like the rest of the selection. Or keep them as the original's instead, not rewritten "
                  "and in every candidate unchanged (their own checks still run): every file of theirs under the "
                  "manifest's carry, with what else goes with them and no author would be lent (the resource files "
                  "beside their source, and whatever lies under their paths alone, a document or an image too: "
                  "no candidate holds those otherwise), and each named in carried_capabilities "
                  "with the reason needed_by_scope; carry, in the file of this report, lists the paths for each of "
                  "them. That "
                  "fits where files (the files of theirs that carry has to take) and the files the manifest "
                  "carries already are at most {:,} together, and it is not for one listed under shared, which "
                  "shares files with a capability the selection rewrites and stays selected.".format(MAX_CARRIED))
CLOSING_DROPPED = (" The ones under dropped are listed under dropped_capabilities (their host found that nothing here "
                   "can verify them) and are the only owners of a target that kept code uses: they are kept all the "
                   "same, as code that stays needs them, and the policy for what cannot be verified here says how.")
CLOSING_OPEN = (" Findings are left all the same (left: how many pairs, and why): those the manifest has to correct.")
# What ``closing`` says where its capabilities bring far more than the kept code loads (_closing: where they do not
# fit under carry, or are more than half of the source files, and ``needed`` is fewer and fits): the cut, not the scope.
CLOSING_COARSE = (" These capabilities bring {brought:,} files, and the kept code loads {needed:,} of what this "
                  "selection leaves out (needed: the files, each followed through what it uses in turn; the whole "
                  "report, which a plan writes where it is given a state root, lists them under "
                  "closing.needed.list). The capabilities are cut too coarsely for this "
                  "scope, since a capability brings every file it owns: move the files of needed into a capability "
                  "of their own, keep that one as the original's, and plan again.")
# And where what the test files of some retained checks load is not known (_python_tests_load): no cut by need.
CLOSING_UNNAMED = (" These capabilities bring {brought:,} files, and the kept code loads at least {needed:,} of what "
                   "this selection leaves out (needed), but not all that the checks load is known: {checks} "
                   "no test file, and which files its runner collects is not read here. A capability of the "
                   "needed files alone could lack what those tests load. Keep the capabilities whole, or name the "
                   "test files in the checks' commands and plan again.")
# What it says instead where the kept code itself loads more than half of the source files: no cut helps there.
CLOSING_WIDE = (" These capabilities bring {brought:,} files, and the kept code itself loads {needed:,} of what this "
                "selection leaves out (needed), more than half of the source files: the scope reaches most of the "
                "repository as the code is written, whatever the cut of the capabilities. A scope that can stand "
                "apart is a thinner one, a layer or a feature that loads little.")
RUNNER_REMEDY = ("Where the source is a configuration file of the test runner (source_verifier) or a test file of a "
                 "retained check (source_test), the file is in every candidate as the original has it and loads the "
                 "target when the checks run, itself or through the file a site names (through): every check that "
                 "the file takes part in fails on every candidate without the target. No capability can take the "
                 "dependency: keep the target's capability (make it required), or carry the target.")
# What two remedies say instead where the report was made without a structure index: it has no runs_at_import
# then, and it does not follow a name through a package.
REMEDIES_WITHOUT_INDEX = {
    "init_imports_removed_module": "A kept package's __init__.py imports a removed module or package whole. A "
                                   "candidate without that module cannot keep the statement. What the import runs "
                                   "besides making a name available (what the module registers) is not in this "
                                   "report: it was made without a structure index.",
    "init_reexports_removed": "A kept package's __init__.py re-exports names of a removed module. The names leave "
                              "the package with their capability. This report was made without a structure index: "
                              "it does not say what the module runs when it is imported, and it does not follow a "
                              "name through a package to the file that defines it, so a kept file that imports one "
                              "of these names from the package loses it and is not listed under kept_uses_removed. "
                              "Look for the kept files that import the listed names from the package (after a star "
                              "import: any name of the module).",
}


class ScopeBlocked(ValueError):
    """A submission the scope check refuses (the switch says block). Its text names classes and
    counts and no file; ``public`` is the report's public projection and ``details`` is for the
    owner alone: the findings themselves, which name files. ``closing`` is the owner's too: the
    capabilities whose keeping lifts every finding of kept_uses_removed (the report's ``closing``),
    None where the report names none.

    The text says what lifts the refusal. A correction of the manifest ends the review, and a
    written reason starts the selection as it is. Where a kept file uses a removed capability's
    file there is a third way, which needs neither: each submission is checked for the selection
    it sends, so one that keeps that capability is not refused for the finding, on the same
    review."""

    def __init__(self, report):
        self.public = public(report)
        self.details = [_finding_words(name, item) for name in BLOCKING if name != "bind_missing" for item in
                        [item for item in report.get(name, []) if not item.get("guarded")][:RECEIPT_ENTRIES]]
        # For the owner alone, beside the findings: what to keep so that none is left (the report's ``closing``,
        # as an answer carries it), or None.
        closing = receipt(report).get("closing")
        self.closing = closing if isinstance(closing, dict) and closing.get("capabilities") else None
        held = blocking(report)
        again = (". A selection that keeps the capabilities whose files the kept files use is not refused for these "
                 "uses: selecting those capabilities back on this review needs no new manifest and no new review"
                 + (" (closing.locked in the review's receipt names them all)" if isinstance(closing, dict) else "")
                 if _holds(report, "kept_uses_removed") else "")
        super().__init__("The scope check refuses this selection: " + "; ".join(held) + ". Correct the manifest "
                         "(a correction ends this review: bind and plan again, then start a new one), or submit "
                         "again with a written reason (scope_reason) why the job should start as it is" + again)


# --- the plan -----------------------------------------------------------------------------------------------------

def _plan_scope(plan):
    """What the check reads of ``plan``: who owns each file, which files a candidate holds
    (``present``: those of kept capabilities, those no capability owns, and the carried ones) and
    which it lacks (``absent``: owned only by removed capabilities and not carried). A plan
    without these parts is a ValueError."""
    from .capabilities import carried_paths
    try:
        nodes = {node["id"]: node for node in plan["capabilities"]}
        kept = set(plan["selection"]["kept"])
        inventory = set(plan["inventory"])
        retained = set(plan["selection"]["retained_files"])
        carried = set(carried_paths(plan, measured=True))
        owners = {}
        for key in sorted(nodes):
            for name in nodes[key]["files"]:
                owners.setdefault(name, []).append(key)
        reach = {key: _closure(nodes, key) for key in kept}
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("The scope check requires a complete capability plan") from error
    return {"nodes": nodes, "kept": kept, "inventory": inventory, "owners": owners, "carried": carried,
            "present": (retained | carried) & inventory, "absent": inventory - retained - carried,
            "retained": retained & inventory, "reach": reach}


def _closure(nodes, start):
    """What the capability ``start`` declares to need: what it and its closure depend on, and their parents."""
    found, queue = set(), [start]
    while queue:
        node = nodes[queue.pop()]
        for key in [*node.get("depends_on", []), *([node["parent"]] if node.get("parent") else [])]:
            if key in nodes and key not in found:
                found.add(key)
                queue.append(key)
    return found - {start}


# --- the import table ---------------------------------------------------------------------------------------------

def _leaf(path):
    """The last part of a Python file's module name: the package for an ``__init__.py``. (For
    job_structure, which reads the same table; the check itself goes by _module_parts.)"""
    pure = PurePosixPath(path)
    return pure.parent.name if pure.name == "__init__.py" else pure.stem


def _module_parts(path):
    """The parts of a Python file's module name as its path gives them (the package for an ``__init__.py``)."""
    parts = PurePosixPath(path).with_suffix("").parts
    return parts[:-1] if parts[-1:] == ("__init__",) else parts


def _imported_as(targets, names, module):
    """How a statement imports each of the files ``targets`` (the import table's ``local_targets``
    of the statement): {file: "module" (the module whole), "star" or "names"}. ``names`` are the
    names of a ``from`` statement (None for ``import a.b``) and ``module`` the module the
    statement names, resolved (``a.b`` for ``from a.b import ...``).

    In ``from M import names`` the file of ``M`` itself gives names. A file is imported whole only
    where it lies below ``M``: its module name is ``M`` and one of the names. So ``from .render
    import render`` takes a name of ``render.py``, and ``from . import render`` takes the module,
    whatever the name is called. A file's path gives its module name from some directory on,
    which the table does not say, so both readings fit a file whose last two parts are one name
    (``pkg/pkg.py`` in ``from pkg import pkg``; the package ``lib/foo/foo/`` in ``from foo import
    foo``). Such a file is the module below where another of the statement's files is ``M``
    itself by a shorter path, and ``M`` itself where none is."""
    if names is None:
        return {target: "module" for target in targets}
    if names == ["*"]:
        return {target: "star" for target in targets}
    above = tuple(module.split(".")) if module else ()
    parts = {target: _module_parts(target) for target in targets}
    # (A statement that names no module, "from . import helper" in a file at the root, has no file of its own.)
    itself = {target: bool(above) and len(above) <= len(found) and found[len(found) - len(above):] == above
              for target, found in parts.items()}
    below = {target: len(found) > len(above) and found[len(found) - len(above) - 1:-1] == above and found[-1] in names
             for target, found in parts.items()}
    return {target: "module" if below[target] and (not itself[target] or any(
        itself[other] and len(parts[other]) < len(parts[target]) for other in targets)) else "names" for target in targets}


def _table_references(snapshot, inventory):
    """The import table as references between files of the inventory: (source, target, site), a site
    naming the line, the statement's module and how the target is imported (``form``: "module" for a
    module imported whole, "star", or "names", and then ``names``: the names the statement takes
    from that module, without the ones that are modules below it)."""
    from .capabilities import _static_evidence

    found = []
    for row in _static_evidence(snapshot, inventory, None)["static_evidence"]["imports"]:
        names = row.get("names")
        module = "." * row.get("level", 0) + row.get("module", "")
        said = (module if names is None else module + " import " + ", ".join(names))[:MAX_TEXT]
        forms = _imported_as(row.get("local_targets", ()), names, str(row.get("resolved_module") or ""))
        modules = {_module_parts(target)[-1] for target, form in forms.items() if form == "module" and names is not None}
        taken = [name for name in names or () if isinstance(name, str) and name not in modules]
        for target, form in forms.items():
            if target == row["path"] or target not in inventory:
                continue
            found.append((row["path"], target, {"line": row["line"], "kind": "imports", "name": said, "by": "import_table",
                                                "form": form, **({"names": taken} if form == "names" else {})}))
    return found


def _es_references(snapshot, inventory):
    """The rows of the import table for the TypeScript and JavaScript files of the inventory
    (capabilities._es_table), as _table_references gives Python's: (the references, how many files
    of the inventory may import more than their rows say, {each such file of the inventory: where
    its imports stand, as _places gives it}).

    A row says its own form (es_imports: "module" for a module brought in whole, "star" for
    ``export * from``, "names"), and the site is named as Python's is: the specifier, then the
    names it takes. ``reexport`` marks an ``export ... from``: in a directory's index file that is
    the barrel's line, as an import in a package's ``__init__.py`` is, and every other import of
    such a file is one the file makes for itself (_own_import). ``guard`` is the row's own guard
    ("type_checking" for a type-only import, else None): the statement the site is, which its line
    alone does not say. Both marks are the check's own and are no part of a finding's site."""
    from . import es_imports
    from .capabilities import _es_table

    table = _es_table(snapshot, inventory)
    found, places = [], {name: [] for name in es_imports.package_sources(inventory, snapshot["files"])}
    for row in table["rows"]:
        places[row["path"]].append((row["line"], row["end_line"], "type_checking" if row["type_only"] else None,
                                    row["inside"]))
        form, names, said = row["form"], row.get("names") or [], _es_said(row)
        for target in row["local_targets"]:
            if target in inventory:
                found.append((row["path"], target, {"line": row["line"], "kind": "imports", "name": said[:MAX_TEXT],
                                                    "by": "import_table", "form": form,
                                                    **({"names": names} if form == "names" else {}),
                                                    **({"reexport": True} if row["how"] == "reexport" else {}),
                                                    "guard": "type_checking" if row["type_only"] else None}))
    return found, len(table["undecided"]), {name: {"main": [], "imports": sorted(items, key=lambda item: item[:2])}
                                            for name, items in places.items()}


# The test runners whose configuration the check reads, each with the names its configuration file has in a
# directory, the first that is there being the one the runner reads (vitest reads vite.config.* only where
# there is no vitest.config.*). What another file configures (postcss, babel) loads plugins, not the project.
_RUNNER_CONFIGURATIONS = {"vitest": ("vitest.config.*", "vite.config.*"), "jest": ("jest.config.*",)}
_SCRIPT_WORD = re.compile(r"[\w@./\\-]+")
_PROGRAM_SUFFIXES = ("", ".js", ".mjs", ".cjs", ".cmd")  # vitest, vitest.mjs, jest.js: the runner's program, no test of that name


def _runner_named(word):
    """The runner whose program the word of a command is, by its own name: None for any other word."""
    name = PurePosixPath(word.replace("\\", "/")).name
    return next((runner for runner in _RUNNER_CONFIGURATIONS
                 if not word.startswith("-") and name in tuple(runner + suffix for suffix in _PROGRAM_SUFFIXES)), None)


def _runner_of(argv, scripts=None):
    """The test runner the command ``argv`` of a check starts, ``vitest`` or ``jest``, or None: by
    one of its first words that names the runner's program (``vitest``, ``npx jest``, ``node
    node_modules/vitest/vitest.mjs``), or, for a script of the package.json (``npm test``,
    ``npm run name``; ``scripts``: the root's), by a word of that script."""
    words = [word for word in argv if isinstance(word, str)]
    found = next((runner for runner in map(_runner_named, words[:3]) if runner), None)
    if found is None and scripts and words and PurePosixPath(words[0]).name in ("npm", "pnpm", "yarn", "bun"):
        rest = [word for word in words[1:] if not word.startswith("-") and word not in ("run", "run-script")]
        script = scripts.get(rest[0]) if rest else None
        if isinstance(script, str):
            found = next((runner for runner in map(_runner_named, _SCRIPT_WORD.findall(script)) if runner), None)
    return found


# The programs that collect test files by themselves, by what they collect: Python's, and every other runner's
# (a runner of JavaScript takes its patterns from a configuration that is code). ``unittest`` is a module and
# no program (``python -m unittest``); a launcher of several environments (tox, nox) runs a Python project's.
_PYTHON_RUNNERS = ("pytest", "py.test", "nose2", "nosetests", "tox", "nox")
_PYTHON_MODULES = ("pytest", "unittest", "nose2", "nose", "tox", "nox")
_OTHER_RUNNERS = ("vitest", "jest", "mocha", "ava", "tap", "uvu", "jasmine", "playwright", "cypress", "karma")
_PACKAGE_MANAGERS = ("npm", "pnpm", "yarn", "bun")
_INLINE_PROGRAM = ("-e", "--eval", "-p", "--print")  # of node and its like: the next word is the program itself
_NODE_LIKE = ("node", "nodejs", "bun", "deno", "tsx", "ts-node")
# Options of node and of python that take the next word for their value: that word is no script.
_VALUE_OPTIONS = ("--import", "--require", "-r", "--loader", "--experimental-loader", "--conditions", "-C", "-W", "-X")
_PROGRAM_ENDINGS = (".exe", ".cmd", ".js", ".mjs", ".cjs")
MAX_SCRIPT_DEPTH = 3  # a script of the package.json that starts another one is followed so far


def _collects(argv, scripts=None, depth=0):
    """What the command ``argv`` of a check collects by itself where it names no test file:
    ``"python"`` where it starts a runner of Python tests (pytest, ``python -m pytest``,
    ``python -m unittest``, nose2, tox, nox, also behind ``uv run``, ``poetry run`` or
    ``coverage run``), ``"other"`` where it starts another test runner (vitest and jest as
    _runner_of finds them, mocha, ava, tap, uvu, jasmine, playwright, cypress, karma, ``node
    --test``, the ``test`` command of bun, deno, cargo and go, and a package manager's ``test``
    script whatever it starts), and None where it starts none.

    None is the answer for a program given in the command (``python -c``, ``node -e``, ``node
    -p``: the form of a host's output check; the words after it are that program's own, whatever
    they name), for a script of the project's own (``node scripts/build.js``, ``python
    tools/report.py``) and for every command that names none of the above among its first
    words: such a command runs no test file, so nothing is collected. A script of the
    package.json (``npm run name``; ``scripts``: the root's) and a shell's command line (``sh -c
    "..."``) are read as the command they start. Not known here, and so None: a launcher of the
    project's own that runs its tests (``make test``, ``python manage.py test``, ``node
    scripts/jest/jest-cli.js``); a file such a check loses is found in the reduced tree of a
    trial."""
    words = [word for word in argv if isinstance(word, str)]
    if not words or depth > MAX_SCRIPT_DEPTH:
        return None

    def program(word):
        name = PurePosixPath(word.replace("\\", "/")).name
        return next((name[:-len(ending)] for ending in _PROGRAM_ENDINGS if name.endswith(ending)), name)

    first = program(words[0])
    if first in ("sh", "bash", "zsh", "dash") and "-c" in words[1:3]:
        line = words[words.index("-c") + 1:][:1]
        return _collects(_SCRIPT_WORD.findall(line[0]), scripts, depth + 1) if line else None
    python = first.startswith(("python", "pypy"))
    interpreter, index = python or first in _NODE_LIKE, 1
    if interpreter:
        # The interpreter's own words, up to the script it runs: a program given in the command is no test
        # runner, ``-m`` names the module python runs, ``--test`` is node's own runner.
        while index < len(words) and words[index].startswith("-"):
            word = words[index]
            if word == "-c" and python or word in _INLINE_PROGRAM and not python:
                return None
            if word == "-m" and python:
                module = words[index + 1].split(".")[0] if index + 1 < len(words) else ""
                if module in _PYTHON_MODULES:
                    return "python"
                # ``python -m coverage run -m pytest``: the module is a launcher. Any other one is the program.
                return _collects(words[index + 1:], scripts, depth + 1) if module == "coverage" else None
            if word == "--test" and not python:
                return "other"
            index += 2 if word in _VALUE_OPTIONS else 1
    # What follows the script an interpreter runs are the script's own words, whatever they name.
    own = words[:index + 1] if interpreter and first not in _PACKAGE_MANAGERS else words
    if _runner_of(own, scripts):
        return "other"
    head = [word for word in own[:6] if not word.startswith("-")]
    if first in ("bun", "deno", "cargo", "go") and head[1:2] == ["test"]:
        return "other"
    if first in _PACKAGE_MANAGERS:
        rest = [word for word in words[1:] if not word.startswith("-") and word not in ("run", "run-script")]
        script = scripts.get(rest[0]) if rest and isinstance(scripts, dict) else None
        if isinstance(script, str):
            found = _collects(_SCRIPT_WORD.findall(script), scripts, depth + 1)
            return found or ("other" if rest[0] == "test" else None)
        if rest[:1] == ["test"]:
            return "other"
    if not python and any(word == "-m" and own[at + 1:at + 2] and own[at + 1].split(".")[0] in _PYTHON_MODULES
                          for at, word in enumerate(own[:6])):
        return "python"  # ``coverage run -m pytest``, ``uv run python -m pytest``
    names = [program(word) for word in head]
    if any(name in _PYTHON_RUNNERS for name in names):
        return "python"
    return "other" if any(name in _OTHER_RUNNERS for name in names) else None


# A word of a command that may name a Python module: ``python -m unittest tests.test_core``, ``pytest --pyargs pkg.tests``.
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def _runner_files(plan, files, scripts, unnamed=None):
    """What the retained checks of ``plan`` put before the scope check beside the source, in a
    tree with the files ``files``: (the configuration files their runners read, the test files
    they name).

    A configuration file: for a check that starts vitest or jest (_runner_of), the file its
    ``--config`` (``-c``) names, else the runner's configuration at the root (the first of
    _RUNNER_CONFIGURATIONS that is there; for jest also the package.json, whose ``jest`` may
    name setup files); and the runner's configuration in a directory the check names, or such a
    file the check names itself. No other configuration file is read: not one a runner never
    reads (a vite.config.* beside a vitest.config.*), not one below the root that no check
    names, not what configures another tool.

    A test file: one a retained check names, by a test node, a word of its command or an input,
    or a directory above it; a dotted word names a Python test file as unittest names a module
    (``tests.test_core``, also with a class or a method behind it: the longest part that is a
    test file or a directory of test files). A check that names none adds none. Where its command
    starts a test runner (_collects), the runner finds its files itself and nothing here says
    which: such a check is added to ``unnamed`` where the caller gives a list. Where it starts
    none (a host's output check, ``node -e`` or ``python -c`` with the program in the command, a
    script of the project's own), it runs no test file and is not added. (Before, every check
    that named no test file was added: one output check beside the tests read as a run of every
    test file, or as a runner whose files are not known.) (_kept_tests, which counts every
    test file for a check that names none, is the rule of a class that blocks nothing.)"""
    import fnmatch

    from . import es_imports
    measured = plan.get("size_measurement") or {}
    known = sorted(name for name, entry in (measured.get("excluded_files") or {}).items()
                   if isinstance(entry, dict) and entry.get("category") == "test")
    directories = {str(parent) for name in files for parent in PurePosixPath(name).parents if str(parent) != "."}
    groups = plan.get("checks") or {}
    configurations, tests = [], set()

    def configured(directory, runner):
        """The runner's configuration file in ``directory``: the first of its names that a file there has."""
        here = sorted(name for name in files if str(PurePosixPath(name).parent) == (directory or ".") and es_imports.reads(name))
        return next((name for pattern in _RUNNER_CONFIGURATIONS[runner] for name in here
                     if fnmatch.fnmatchcase(PurePosixPath(name).name, pattern)), None)

    for check in [*groups.get("retained", []), *groups.get("count", [])]:
        argv = [str(word) for word in check.get("argv", [])]
        words = [word.split("::", 1)[0].rstrip("/").removeprefix("./") for word in
                 [*argv, *(value for word in argv if word.startswith("-") and "=" in word for value in [word.split("=", 1)[1]]),
                  *map(str, check.get("test_nodes", [])), *map(str, check.get("inputs", []))]]
        named = {name for name in known for word in words if word and (name == word or name.startswith(word + "/"))}
        for word in words:
            parts = word.split(".") if _DOTTED.fullmatch(word) else []
            for size in range(len(parts), 0, -1):
                path = "/".join(parts[:size])
                module = {name for name in known if name.endswith(".py") and (name == path + ".py" or name.startswith(path + "/"))}
                if module:
                    named |= module
                    break
        tests.update(named)
        if unnamed is not None and not named and _collects(argv, scripts):
            unnamed.append(check)
        runner = _runner_of(argv, scripts)
        if runner is None:
            continue
        stated = [value.removeprefix("./") for index, word in enumerate(argv) for value in (
            [word.split("=", 1)[1]] if word.startswith("--config=") else
            argv[index + 1:index + 2] if word in ("--config", "-c") else [])]
        chosen = [name for name in stated if name in files] or [name for name in [configured("", runner)] if name]
        chosen += ["package.json"] if runner == "jest" and not stated and "package.json" in files else []
        for word in words:
            if word in directories:
                chosen += [name for name in [configured(word, runner)] if name]
            elif word in files and any(fnmatch.fnmatchcase(PurePosixPath(word).name, pattern)
                                       for pattern in _RUNNER_CONFIGURATIONS[runner]):
                chosen.append(word)
        configurations += [name for name in chosen if name not in configurations]
    return configurations, sorted(tests)


def _loaded_by_tests(root, plan, scope, snapshot):
    """The kept_uses_removed findings of the files that are in every candidate and that no
    capability owns, in a project that declares the node ecosystem: the configuration files
    that the runners of the retained checks read, and the test files those checks name
    (_runner_files). They are kept code too: what they load when the checks run and a candidate
    lacks fails every check they take part in.

    What such a file loads is read from the import table (es_imports: an import of types loads
    nothing) and followed through the files beside the tests and through the files a candidate
    lacks, to everything that lacks with them; kept source is not followed, its own imports are
    the check's findings already. A configuration file also loads the files it names as plain
    strings under ``runner``, ``setupFiles``, ``globalSetup`` and the other keys of
    repository.SETUP_KEYS: the reader a snapshot has for its setup files is asked
    (repository.configured_setup_files for the configuration at the root, and its
    _written_setup for another file, whose names are paths from its own directory). A file is
    followed once, from the first file that reaches it (the configuration files before the test
    files, each in their order), so a finding names that file as its source, and a site names
    the file the import stands in where that is another one (``through``). At most MAX_LOADED
    files are followed."""
    import fnmatch

    from . import ecosystems, es_imports, es_modules, repository, verification

    files, inventory = snapshot["files"], scope["inventory"]
    declared = verification.declared_ecosystems(files)
    if ecosystems.NODE not in declared:
        return []
    try:
        scripts = json.loads((Path(root) / "package.json").read_text(encoding="utf-8")).get("scripts")
    except (OSError, ValueError, AttributeError, RecursionError):
        scripts = None
    configurations, tests = _runner_files(plan, files, scripts if isinstance(scripts, dict) else None)
    # A configuration file that is source of the inventory (one a check names by another name than the
    # runner's own) is followed for what it names only: what it imports is the import of kept source already.
    configurations = [name for name in configurations if es_imports.in_package(name, files)
                      and (name == "package.json" or es_imports.reads(name))
                      and (name not in inventory or name in scope["present"])]
    tests = [name for name in tests if name not in inventory and es_imports.reads(name) and es_imports.in_package(name, files)]
    keys, named = (*repository.SETUP_KEYS, "runner"), {}
    top = {name for name in files if "/" not in name
           and any(fnmatch.fnmatchcase(name, pattern) for pattern in repository.SETUP_CONFIGURATIONS)}
    for name in configurations:
        if name in top:  # asked file by file, the other configuration files at the root set aside
            named[name] = sorted(repository.configured_setup_files(
                root, {other for other in files if other == name or other not in top}, keys=keys))
            continue
        # Another file (one a check names, or one below the root): the same reader, its names from the file's own place.
        path, place = Path(root) / name, PurePosixPath(name).parent.as_posix()
        try:
            written = ([] if path.is_symlink() or path.stat().st_size > repository.MAX_CONFIGURATION_BYTES
                       else repository._written_setup(path.read_text(encoding="utf-8"), name, keys)[0])
        except (OSError, UnicodeError):
            written = []
        # ``<rootDir>/`` is the configuration's own directory, as the root's reader takes it. A name is read
        # from the file's place first (Jest's rule), then from the root of the tree (vitest's: its root is
        # the directory it runs in unless the configuration says another).
        named[name] = sorted({target for item, base in written
                              for item in [item[len("<rootDir>/"):] if item.startswith("<rootDir>/") else item]
                              if item and not item.startswith("/") and not base.startswith("/")
                              for target in [next((found for found in (
                                  es_modules.resolve("./" + PurePosixPath(folder, base, item).as_posix(), "", files)
                                  for folder in dict.fromkeys((place, "."))) if found is not None), None)]
                              if target is not None})
    tree, seen, found = es_imports.Tree(root, files), set(), {}
    for start, mark in [*((name, "source_verifier") for name in configurations), *((name, "source_test") for name in tests)]:
        queue = [start]
        while queue and len(seen) < MAX_LOADED:
            name = queue.pop(0)
            if name in seen:
                continue
            seen.add(name)
            rows = (es_imports.table(root, files, [name], tree)["rows"]
                    if es_imports.reads(name) and not (name == start and name in inventory) else [])
            loads = [(row, target) for row in rows if not row["type_only"] for target in row["local_targets"]]
            for row, target in [*loads, *((None, target) for target in named.get(name, ()))]:
                if target in inventory and target not in scope["absent"]:
                    continue  # kept source: what it imports is found as the import of kept source is
                if target in inventory:
                    # A file the configuration names as a string (a setup file, a runner) is loaded as an
                    # import is. Before: it was followed and never a finding, so a candidate lacked it unseen.
                    site = ({"line": row["line"], "kind": "imports", "name": _es_said(row)[:MAX_TEXT], "by": "import_table"}
                            if row is not None else
                            {"line": _named_at(root, name, target), "kind": "names", "name": target[:MAX_TEXT],
                             "by": "configuration"})
                    found.setdefault((start, mark, target), []).append({**site, **({"through": name} if name != start else {})})
                if target not in seen and target in files:
                    queue.append(target)
    result = []
    for (source, mark, target), sites in sorted(found.items()):
        listed, count = _sites(sites)
        result.append({"source": source, "target": target, "source_capabilities": [],
                       "target_capabilities": scope["owners"].get(target, []), mark: True,
                       "evidence": sorted({site["by"] for site in sites}), "site_count": count, "sites": listed})
    return result


def _named_at(root, name, target):
    """The line of the configuration file ``name`` that names the file ``target`` as a string: the
    first that holds its file name, with its suffix or without it; 1 where none does (a name the
    file puts together)."""
    try:
        lines = (Path(root) / name).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return 1
    for word in (PurePosixPath(target).name, PurePosixPath(target).stem):
        for number, line in enumerate(lines, 1):
            if word in line:
                return number
    return 1


def _python_tests_load(plan, scope, snapshot):
    """(The files a candidate lacks that the Python test files of the retained checks load, as a
    set; the names of the retained checks of which that is not known, sorted.)

    What a test file a check names imports (_runner_files), what a ``conftest.py`` beside it or
    above it imports, and what the files beside the tests that those import do in turn. Kept
    source is not followed, and a lacking file is not followed here (_needed does that); an
    import under ``TYPE_CHECKING`` or in a ``try`` that catches an ImportError is not followed,
    as a guarded finding asks for nothing.

    A check that names no test file and starts a test runner runs what the runner collects
    (_collects; a check that starts none, an output check with its program in the command,
    runs no test file and adds nothing here). Where the tree has Python test files and the
    runner is one of Python tests, that is taken to be all of them (the wide side: a runner's
    own settings may collect fewer). Else nothing here says which files it collects (a runner
    of JavaScript takes its patterns from a configuration that is code), and the check is
    named: the list of needed files is then not known to be whole.

    These are no findings: a Python check that loses a file is found by the trial and by the
    job's freeze, in the reduced tree. They are what ``closing.needed`` has to hold beside the
    targets of the findings, so that a selection cut by need keeps what its checks load as one
    cut by capability did."""
    from .capabilities import _static_evidence

    if not snapshot:
        return set(), []
    analysis = snapshot.get("analysis") or {}  # empty for a tree without Python: nothing of it to read
    inventory, absent, where = scope["inventory"], scope["absent"], scope["where"]
    try:
        scripts = json.loads((Path(scope["root"]) / "package.json").read_text(encoding="utf-8")).get("scripts")
    except (OSError, ValueError, AttributeError, RecursionError):
        scripts = None
    unnamed = []
    named = _runner_files(plan, snapshot["files"], scripts if isinstance(scripts, dict) else None, unnamed)[1]
    measured = (plan.get("size_measurement") or {}).get("excluded_files") or {}
    every = {name for name, entry in measured.items() if isinstance(entry, dict) and entry.get("category") == "test"
             and name.endswith(".py") and name not in inventory and name in analysis}
    tests, unknown = {name for name in named if name in every}, []
    for check in unnamed:
        argv = [str(word) for word in check.get("argv", [])]
        if every and _collects(argv, scripts if isinstance(scripts, dict) else None) == "python":
            tests |= every
        else:
            unknown.append(str(check.get("name")))
    if not tests:
        return set(), sorted(unknown)
    beside = {name for name in analysis if name not in inventory}
    above = {str(parent) for name in tests for parent in PurePosixPath(name).parents}
    rows = {}
    for row in _static_evidence(snapshot, beside, None)["static_evidence"]["imports"]:
        rows.setdefault(row["path"], []).append(row)
    queue = sorted(tests | {name for name in beside if PurePosixPath(name).name == "conftest.py"
                            and str(PurePosixPath(name).parent) in above})
    seen, found = set(), set()
    while queue and len(seen) < MAX_LOADED:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        for row in rows.get(name, ()):
            if where.guard(name, row["line"]):
                continue
            for target in row["local_targets"]:
                if target in absent:
                    found.add(target)
                elif target in beside and target not in seen:
                    queue.append(target)
    return found, sorted(unknown)


def _es_said(row):
    """A row of the import table of a TypeScript or JavaScript file as a site names it: the
    specifier, then the names the statement takes (``*`` for ``export * from``)."""
    form = row["form"]
    return (row["module"] if form == "module"
            else row["module"] + " import " + ("*" if form == "star" else ", ".join(row.get("names") or [])))


def _package_file(path, node=()):
    """Whether ``path`` is the file of a package or of a directory: Python's ``__init__.py``, or
    the ``index`` file a specifier that names a directory of a Node project leads to
    (es_imports.is_index; ``node``: the files of the inventory that are source of a Node
    package, which the check's table reads)."""
    from . import es_imports
    return PurePosixPath(path).name == "__init__.py" or (path in node and es_imports.is_index(path))


def _own_import(here, site):
    """Whether the import-table row ``site`` of the file ``here`` is an import a directory's index
    file makes for itself: any of it that is no ``export ... from``. Such a file is often a
    module with code of its own, and what it imports and does not hand on it uses. Never for an
    ``__init__.py``: an import there binds a name of the package, and the row cannot say more."""
    from . import es_imports
    return es_imports.is_index(here) and not site.get("reexport")


# --- the index ----------------------------------------------------------------------------------------------------

def _text(value):
    return value[:MAX_TEXT] if isinstance(value, str) else ""


def _read_index(path):
    """The rows of the index at ``path`` that the check reads, or a ValueError that says why it
    cannot be read. Fixed tables and columns, a bound on the rows, every text cut: the file is
    the output of another program, read as data. These are other columns than a bind reads (a
    node's own name, the references the index could not resolve), so the reading is the check's
    own; whether the index may be read at all is not (index_state)."""
    def rows(connection, sql):
        found = connection.execute(sql).fetchmany(MAX_ROWS + 1)
        if len(found) > MAX_ROWS:
            raise ValueError("the index holds more rows than are read")
        return found
    try:
        connection = codegraph_tool.open_index(path)
        try:
            nodes = {row[0]: row[1:] for row in rows(
                connection, "SELECT id, kind, name, qualified_name, file_path, language, start_line, end_line, "
                            "signature FROM nodes") if isinstance(row[0], str)}
            edges = rows(connection, "SELECT source, target, kind, metadata, line FROM edges WHERE kind != 'contains'")
            unresolved = rows(connection, "SELECT from_node_id, reference_name, line FROM unresolved_refs "
                                          "WHERE reference_kind = 'calls'")
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise ValueError("the index cannot be read (" + type(error).__name__ + ")") from error
    return {"nodes": nodes, "edges": edges, "unresolved": unresolved}


def index_state(path, snapshot):
    """Whether the index at ``path`` can be used for the tree of ``snapshot``: ("read", its
    rows), or (a reason, None). The rule is the bind's (understanding.index_refusal: readable,
    built to its end by the pinned version, from the contents the tree's files that are no tests
    have now, judged by content and never by a commit), and so are the reasons: index_missing,
    index_unreadable, index_version_mismatch, index_not_current, index_empty, index_too_large."""
    try:
        refused = understanding.index_refusal(path, snapshot)
        if refused is not None:
            return refused[0], None
        return "read", _read_index(path)
    except (OSError, ValueError):
        return "index_unreadable", None


def _stored(state_root, root, snapshot):
    """The index of the store in ``state_root`` that the check reads for the tree of ``snapshot``,
    and what to say where there is none: (its path, None) or (None, a state).

    The store is the tool's. First the entry a bind would take (codegraph_tool.stored_index: the
    one whose receipt names this source file by file). A checkout a bind refuses has no such
    source (a file Git does not hold lies in it), and a file added since the build names another:
    the check reads rows and may still read an index whose rows are of this tree, so it then
    takes, of the whole entries that the freshness rule accepts (understanding.index_cover), the
    one that covers the most of the tree's source, the newest of those. What a bind makes of
    such a checkout is said by ``bind_missing``. Where nothing can be read the state is ``none``
    (the store holds no whole entry) or why the newest entry cannot be used."""
    try:
        source = understanding._binding(snapshot, understanding._clean_source(root, snapshot))
    except ValueError:
        source = None
    if source is not None:
        entry = codegraph_tool.stored_index(state_root, source)
        if entry is not None:
            return Path(entry["db_path"]), None
    best, refused = None, None
    for entry in codegraph_tool.stored_entries(state_root):  # newest first
        reason, covered = understanding.index_cover(entry["db_path"], snapshot)
        if reason is not None:
            refused = refused or reason[0]
        elif best is None or covered > best[0]:
            best = (covered, entry["db_path"])
    return (Path(best[1]), None) if best is not None else (None, refused or "none")


def _index_references(index, inventory):
    """The index as the check reads it: ``edges`` are the references between two files of the
    inventory, (source, target, site, fact), where a site names the line, the edge's kind, the
    name it was written with, the symbol it leads to and how the index resolved it;
    ``whole`` and ``star`` are {(source, target): lines} of the import statements that bring a
    whole module in; ``imports`` is {(source, target): {line: form}} for every import statement
    with a fact edge between the two, by the statement's first line (form: one of FORMS, the
    first of them that an edge of the statement has); ``stated`` is {(source, target): the
    (first line, last line) of those statements}; ``calls`` is {file: [(line, name)]}, what each
    file calls at module level; ``symbols`` is {(source, target): {(symbol, kind): uses}} for the
    edges that are facts.

    Whether an import edge brings a whole module in, and whether by a star, is the bind's rule
    (understanding.whole_module_import), asked edge by edge with the statement the edge belongs
    to, chosen as the bind chooses it: of the import statements of the file that cover the
    edge's line the one that starts on it, else the narrowest."""
    nodes = index["nodes"]
    statements = {}
    for kind, _, _, name, language, start, end, signature in nodes.values():
        if kind == "import" and isinstance(start, int) and isinstance(end, int):
            text = signature[:MAX_STATEMENT] if isinstance(signature, str) else ""
            if isinstance(language, str):  # a statement whose language is no text is none this check reads
                statements.setdefault(name, []).append((end - start, start, end, text, language))
    for found in statements.values():
        found.sort()  # the narrowest statement first, whatever order the rows came in
    included = understanding.include_rule({row[3] for row in nodes.values() if row[0] == "file"})
    edges, by_statement, calls, symbols = [], {}, {}, {}
    for source, target, kind, metadata, line in index["edges"]:
        origin, aim = nodes.get(source), nodes.get(target)
        if origin is None or aim is None or kind not in EDGE_KINDS:
            continue
        try:
            meta = json.loads(metadata) if isinstance(metadata, str) else {}
        except ValueError:
            meta = {}
        meta = meta if isinstance(meta, dict) else {}
        line = line if isinstance(line, int) else 0
        name = _text(meta.get("refName")) or _text(aim[1])
        if origin[0] == "file" and kind in {"calls", "instantiates"}:
            calls.setdefault(origin[3], set()).add((line, name))
        here, there = origin[3], aim[3]
        if here == there or here not in inventory or there not in inventory:
            continue
        resolved = _text(meta.get("resolvedBy")) or "unknown"
        fact = resolved in FACT
        if kind == "imports" and fact:
            # Of the statements that cover the line the one that starts on it, else the narrowest: the bind's
            # choice (understanding._relations). The index ends an include on the line after it, so the second
            # of two includes in a row is covered by the first one too.
            covering = [item[1:] for item in statements.get(here, ()) if item[1] <= line <= item[2]]
            statement = ([item for item in covering if item[0] == line] or covering or [(line, line, "", "")])[0]
            # An include of C or C++ is a fact only where the language's rule names the file the index names
            # (the bind's rule, understanding.include_rule); any other one is a hint here as it is there.
            if aim[0] == "file" and not included(here, there, statement[2]):
                resolved, fact = understanding.INCLUDE_NAME, False
        site = {"line": line, "kind": kind, "name": name, "by": resolved}
        if aim[0] != "file":
            site["to"] = _text(aim[2]) or _text(aim[1])
        # A number a record can hold: JSON as Python reads it also has NaN and the infinities, and a
        # report with one of them could not be written.
        if (not fact and isinstance(meta.get("confidence"), (int, float)) and not isinstance(meta.get("confidence"), bool)
                and math.isfinite(meta["confidence"])):
            site["confidence"] = meta["confidence"]
        edges.append((here, there, site, fact))
        if fact and aim[0] != "file":
            uses = symbols.setdefault((here, there), {})
            uses[(site["to"], aim[0])] = uses.get((site["to"], aim[0]), 0) + 1
        if kind == "imports" and fact:
            reference = meta.get("refName") if isinstance(meta.get("refName"), str) else None
            by_statement.setdefault((here, statement), []).append((there, aim[0], reference))
    for source, name, line in index["unresolved"]:
        origin = nodes.get(source)
        if origin is not None and origin[0] == "file":
            calls.setdefault(origin[3], set()).add((line if isinstance(line, int) else 0, _text(name)))
    whole, star, imports, stated = {}, {}, {}, {}
    for (here, (start, end, text, language)), targets in by_statement.items():
        named = any(kind != "file" for _, kind, _ in targets)
        for there, kind, reference in targets:
            form = "names"
            if kind == "file":
                brought, by_star = understanding.whole_module_import(text, language, reference, named)
                if brought:
                    (star if by_star else whole).setdefault((here, there), set()).add(start)
                    form = "star" if by_star else "whole"
            lines = imports.setdefault((here, there), {})
            lines[start] = min(lines.get(start, form), form, key=FORMS.index)
            stated.setdefault((here, there), set()).add((start, end))
    return {"edges": edges, "whole": whole, "star": star, "imports": imports, "stated": stated, "symbols": symbols,
            "calls": {name: sorted(found) for name, found in calls.items()},
            "indexed": {row[3] for row in nodes.values() if row[0] == "file"}}


def _stated(graph, here, there, line):
    """Whether the index has an import statement of ``there`` in ``here`` that covers ``line``, by
    a fact edge: the import table's row of that statement then says the same thing again."""
    return graph is not None and any(start <= line <= end for start, end in graph["stated"].get((here, there), ()))


# --- where a statement stands -------------------------------------------------------------------------------------

_IMPORT_FAILURES = frozenset({"ImportError", "ModuleNotFoundError"})


def _named(node):
    """The name an expression ends with: ``TYPE_CHECKING`` for ``typing.TYPE_CHECKING`` too."""
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


_EVERY_FAILURE = frozenset({"Exception", "BaseException"})
_LEAVING = frozenset({"exit", "quit", "_exit", "abort"})  # sys.exit, exit, quit, os._exit, os.abort


def _leaves(statements):
    """Whether ``statements`` (the body of an ``except`` clause) can end the program's way on:
    a ``raise`` or a call that exits, anywhere in them but in a function they define."""
    queue = list(statements)
    while queue:
        node = queue.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Raise) or (isinstance(node, ast.Call) and _named(node.func) in _LEAVING):
            return True
        queue.extend(ast.iter_child_nodes(node))
    return False


def _import_guard(handlers, guard):
    """What the body of a ``try`` with the clauses ``handlers`` is guarded by, where the ``try``
    itself stands under ``guard``. The first clause that would take a failed import decides (one
    that names ImportError or ModuleNotFoundError, one for every exception, a bare one):

    - it leaves (_leaves): the module is needed, and the body is not guarded, whatever stands
      around it (what the clause raises is no failed import any more);
    - it names the failed import and goes on: "import_error";
    - it is a clause for every exception that goes on: no guard of its own. Such a clause names
      no failed import, so nothing says that the code is written to stand without the module.

    Under ``if TYPE_CHECKING:`` nothing runs, whatever the clauses are."""
    if guard == "type_checking":
        return guard
    for handler in handlers:
        caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type] if handler.type else []
        named = any(_named(item) in _IMPORT_FAILURES for item in caught)
        if named or not caught or any(_named(item) in _EVERY_FAILURE for item in caught):
            return None if _leaves(handler.body) else "import_error" if named else guard
    return guard


def _main_test(test):
    """Whether a condition is ``__name__ == "__main__"``, written either way round."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    ends = [test.left, test.comparators[0]]
    return (any(isinstance(end, ast.Name) and end.id == "__name__" for end in ends)
            and any(isinstance(end, ast.Constant) and end.value == "__main__" for end in ends))


def _places(root, name):
    """Where the statements of the Python file ``name`` stand, as far as the check asks:

    - ``main``: the line ranges of what an ``if __name__ == "__main__":`` holds, wherever it
      stands outside a function, from the condition's line to the last line of its block (a
      decorator of the block's first statement is a call too). What is called there does not
      run when the module is imported. Only the block of the condition itself: its ``else``
      runs at import, and so does the block of ``!=``;
    - ``imports``: (first line, last line, guard, inside) of every import statement. ``guard`` is
      "type_checking" (under ``if TYPE_CHECKING:``, which never runs), "import_error" (in the
      body of a ``try`` with a clause for the failed import, _import_guard) or None; ``inside``
      says that the statement stands in a function, so it does not run when the module is
      imported.

    Nothing for a file that is no readable Python. (Where the imports of a TypeScript or
    JavaScript file of a Node package stand, a check has from the rows of its import table,
    _es_references, and never asks here.)"""
    found = {"main": [], "imports": []}
    path = Path(root) / name
    try:
        if path.suffix != ".py" or path.is_symlink() or path.stat().st_size > MAX_SOURCE:
            return found
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError, RecursionError):
        return found
    queue = [(tree.body, None, False)]
    while queue:  # no recursion: a file is another's text, however deep it nests
        statements, guard, inside = queue.pop()
        for node in statements:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                found["imports"].append((node.lineno, node.end_lineno or node.lineno, guard, inside))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # A function defined in a try is not thereby guarded; one under TYPE_CHECKING never exists.
                queue.append((node.body, guard if guard == "type_checking" else None, True))
            elif isinstance(node, ast.If):
                if _main_test(node.test) and not inside and node.body:
                    found["main"].append((node.lineno, node.body[-1].end_lineno or node.body[-1].lineno))
                queue.append((node.body, "type_checking" if _named(node.test) == "TYPE_CHECKING" else guard, inside))
                queue.append((node.orelse, guard, inside))
            elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                queue.append((node.body, _import_guard(node.handlers, guard), inside))
                queue.extend((part, guard, inside) for part in
                             [*(handler.body for handler in node.handlers), node.orelse, node.finalbody])
            else:
                # Whatever else holds statements: a class, a loop, a with block, the cases of a match.
                queue.extend((part, guard, inside) for part in
                             [getattr(node, "body", None), getattr(node, "orelse", None),
                              *(case.body for case in getattr(node, "cases", ()))]
                             if isinstance(part, list) and all(isinstance(item, ast.stmt) for item in part))
    found["main"].sort()
    found["imports"].sort(key=lambda item: item[:2])
    return found


class _Where:
    """Where the statements of the tree's Python files stand (_places), each file parsed once for a check."""

    def __init__(self, root):
        self.root, self.files = root, {}

    def of(self, name):
        if name not in self.files:
            self.files[name] = _places(self.root, name)
        return self.files[name]

    def _statements(self, name, line):
        return [item for item in self.of(name)["imports"] if item[0] <= line <= item[1]]

    def guard(self, name, line):
        """How the import statements of ``name`` that cover ``line`` are guarded: "type_checking",
        "import_error", or None (also for a line no import statement of a readable file covers).

        A line is not a statement: two imports can stand on one line, and one can begin on the
        line another ends on (``import type { T } from "./a"; import { g } from "./a"``). The
        line is guarded only as every statement on it is: before, the first of them answered for
        all, and an import that loads its file was called guarded for the import of types beside
        it. Whoever knows which statement it asks about asks that statement (a row of the import
        table of a TypeScript or JavaScript file carries its own guard, _es_references)."""
        found = self._statements(name, line)
        return found[0][2] if found and all(item[2] == found[0][2] for item in found) else None

    def at_import(self, name, line):
        """Whether an import statement of ``name`` that covers ``line`` runs when the module is
        imported: not one in a function, not one under TYPE_CHECKING. One the parse does not
        know (another language, a file that cannot be read) runs."""
        found = self._statements(name, line)
        return not found or any(not item[3] and item[2] != "type_checking" for item in found)

    def main(self, name, line):
        """Whether ``line`` of ``name`` lies in what a main guard holds."""
        return any(start <= line <= end for start, end in self.of(name)["main"])


registration_like = codegraph_tool.registration_like  # the rule of a build's receipt, and no other


# --- the classes --------------------------------------------------------------------------------------------------

def _sites(sites):
    """Sites as a finding lists them: once each, by line, at most MAX_SITES."""
    unique = {json.dumps(site, sort_keys=True): site for site in sites}
    ordered = sorted(unique.values(), key=lambda site: (site["line"], site["kind"], site["name"], site.get("to", ""),
                                                        site["by"]))
    return ordered[:MAX_SITES], len(ordered)


def _crossing(scope, table, graph, uses_only=False):
    """The findings about a file a candidate holds that references a file it lacks: the classes
    kept_uses_removed, init_imports_removed_module, init_reexports_removed, hints and
    runs_at_import (the last two from the index alone: ``graph``, None without one).

    A reference counts for the first three when the import table has it or the index has it as a
    fact. Of a package's ``__init__.py`` it is a use only when the file does more with the other
    than import it (a fact edge of another kind); an import of the whole module and a re-export of
    names are classes of their own, which block nothing.

    A site of kept_uses_removed says where its import is guarded (``guarded``: "type_checking" or
    "import_error", _places). A site that is no import carries the mark when every import of the
    target in that file is guarded: what it uses is only there through a guarded import. A
    finding whose every site is guarded is marked itself (``guarded``: true): such code is
    written to stand without the target, and the finding holds no submission back (_counts).

    ``uses_only``: the caller reads kept_uses_removed alone (_closing, which asks one selection
    after the other): what the removed modules run at import is not looked up."""
    owners, present, absent, where = scope["owners"], scope["present"], scope["absent"], scope["where"]
    pairs = {}

    def pair(here, there):
        return pairs.setdefault((here, there), {"table": [], "fact": [], "hint": []})

    for here, there, site in table:
        if here in present and there in absent:
            pair(here, there)["table"].append(site)
    for here, there, site, fact in graph["edges"] if graph else ():
        if here in present and there in absent:
            pair(here, there)["fact" if fact else "hint"].append(site)
    result = {name: [] for name in ("kept_uses_removed", "init_imports_removed_module", "init_reexports_removed",
                                    "runs_at_import", "hints")}
    whole_lines = graph["whole"] if graph else {}
    star_lines = graph["star"] if graph else {}
    for (here, there), found in sorted(pairs.items()):
        ends = {"source": here, "target": there,
                "source_capabilities": [key for key in owners.get(here, []) if key in scope["kept"]],
                "target_capabilities": owners.get(there, [])}
        if here in scope["carried"] and not ends["source_capabilities"]:
            ends["source_carried"] = True
        fact = found["fact"] + found["table"]
        # The table's row of a statement the index has an import edge for says the same thing again: the
        # index's answer stands, for what the statement imports whole as for its place among the sites.
        rows = [site for site in found["table"] if not _stated(graph, here, there, site["line"])]
        whole = set(whole_lines.get((here, there), ())) | {site["line"] for site in rows if site["form"] == "module"}
        star = set(star_lines.get((here, there), ())) | {site["line"] for site in rows if site["form"] == "star"}
        evidence = sorted({"index" for _ in found["fact"]} | {"import_table" for _ in found["table"]})
        merged, own = [dict(site) for site in found["fact"]], {}
        for site in rows:
            merged.append({key: value for key, value in site.items() if key not in ("form", "names", "reexport", "guard")})
            if "guard" in site:  # a row that says how its own statement is guarded
                own[id(merged[-1])] = site["guard"]

        def guard_of(site):
            return own[id(site)] if id(site) in own else where.guard(here, site["line"])

        for site in merged:
            if site["kind"] == "imports" and site["line"] in whole:
                site["whole_module"] = True
        if found["hint"]:
            listed, count = _sites(found["hint"])
            result["hints"].append({**ends, "also_fact": bool(fact), "site_count": count, "sites": listed})
        if not fact:
            continue
        if (not _package_file(here, scope.get("node", ())) or any(site["kind"] != "imports" for site in found["fact"])
                or any(_own_import(here, site) for site in found["table"])):
            guards = [guard_of(site) for site in merged if site["kind"] == "imports"]
            every = ("type_checking" if set(guards) == {"type_checking"} else "import_error") if guards and all(guards) else None
            for site in merged:
                guard = guard_of(site) if site["kind"] == "imports" else every
                if guard:
                    site["guarded"] = guard
            listed, count = _sites(merged)
            result["kept_uses_removed"].append({**ends, "evidence": evidence, **({"guarded": True} if every else {}),
                                                "site_count": count, "sites": listed})
            continue
        # A package's __init__.py that does nothing with the module but import it.
        if whole - star:
            result["init_imports_removed_module"].append({**ends, "evidence": evidence, "lines": sorted(whole - star)})
        named = [site for site in found["fact"] if site["line"] not in whole - star]
        stated = [site for site in rows if site["line"] not in whole - star]
        # The symbols where the index names them, and the names the statement itself takes from the module:
        # the import table has those, also of a statement the index has (a star import names none). The
        # index's word for the module only where the table has no row of the pair.
        names = sorted({site["to"] for site in named if "to" in site}
                       | {name for site in found["table"] if site["line"] not in whole - star for name in site.get("names", ())}
                       or {site["name"] for site in named if not found["table"]})
        # "from .sub import mod" takes the module mod and no name of the package sub itself: no re-export.
        if names or (star and (named or stated)):
            result["init_reexports_removed"].append({
                **ends, "evidence": evidence, "star": bool(star), "lines": sorted({site["line"] for site in named + stated}),
                "name_count": len(names), "names": names[:MAX_SITES]})
    if graph and not uses_only:
        result["runs_at_import"] = _runs_at_import(scope, table, graph)
    return result


def _needed(scope, table, graph, found, loaded=()):
    """The files a candidate of this selection lacks and its kept code loads, sorted: the targets
    of the findings of kept_uses_removed that hold (``found``), the lacking files the checks'
    Python test files load (``loaded``, _python_tests_load: those are no findings), and from each
    of them on what a lacking file loads of another lacking file in turn.

    A finding of a kept file names what that file uses itself and no more, while a finding of a
    test file or of the runner's configuration was followed through already (_loaded_by_tests):
    the findings alone are no list of what to keep, and keeping their targets shows the next
    layer in the next plan. What a lacking file loads is read by the rule the findings are made
    with (_crossing, asked with the lacking files the walk has reached as the ones that use): a
    use that holds, and what a package's ``__init__.py`` or a directory's index file imports
    whole or re-exports, which a kept file of that kind may lose and one kept as the original's
    still loads. A use whose every import is guarded is not followed, as a guarded finding asks
    for nothing. Only the files the walk reaches are asked: where an import stands in a file is
    read from the file, and a selection leaves out thousands that nothing kept loads."""
    absent = scope["absent"]
    rows, edges = {}, {}
    for row in table:
        if row[0] in absent and row[1] in absent:
            rows.setdefault(row[0], []).append(row)
    for edge in graph["edges"] if graph else ():
        if edge[0] in absent and edge[1] in absent:
            edges.setdefault(edge[0], []).append(edge)
    needed, front = set(), {item["target"] for item in found if not item.get("guarded")} | (set(loaded) & absent)
    while front:
        needed |= front
        among = _crossing({**scope, "present": front}, [row for name in sorted(front) for row in rows.get(name, ())],
                          {**graph, "edges": [edge for name in sorted(front) for edge in edges.get(name, ())]} if graph else None,
                          uses_only=True)
        front = {item["target"] for name in ("kept_uses_removed", "init_imports_removed_module", "init_reexports_removed")
                 for item in among[name] if not item.get("guarded")} - needed
    return sorted(needed)


def _sealed(root, plan, snapshot=None):
    """The original's files that every candidate of a job on ``plan`` holds as the seal of its
    contract decides it (execution_readiness._held: what the checks read, the notices, what the
    manifest carries), or None where the seal would refuse the contract or the tree could not
    be read for it. ``snapshot`` is the check's own of the tree."""
    from . import capability_verification as scoped
    from .execution_readiness import _held, _input_names
    try:
        executable = {check["name"]: check for check in scoped._all_checks(plan)}
        return _held(root, plan, list(executable.values()), _input_names(root, executable.values()), snapshot)
    except (KeyError, TypeError, AttributeError, ValueError, OSError):
        return None


def _closing(root, plan, scope, table, graph, snapshot, found):
    """Which capabilities the selection of ``plan`` has to keep beside its own so that no kept file
    uses a file that only removed capabilities own, or None where no finding of
    kept_uses_removed holds a submission back (``found``: the findings of this selection).

    A finding is lifted by keeping a capability that owns its target. Keeping it brings its files
    and what it declares to need, and those files use others in turn: correcting pair by pair
    is one plan for each layer of that, and an answer lists twelve findings. So the selection is
    widened here until nothing is left: every round keeps, for each finding that holds, one
    capability that owns the target (a file with several owners is reached through any of them):
    one the manifest does not list under ``dropped_capabilities`` first, then one already kept for
    another finding, then the first in the plan's order. Then it plans the selection again from the plan's own frozen inputs
    (capabilities.replan: nothing of the tree is read again) and asks the same two readers the
    report is made with (_crossing and _loaded_by_tests) for what holds then.

    ``capabilities``: what was added, sorted; ``locked``: the plan's own pins and those, which is
    what a plan, the start of a review or a submission takes as ``locked`` (the capabilities a
    selection leaves out are then the rest, as a preset chooses them); ``rounds``; ``selection``:
    what the selection is with them, in the numbers the report has of its own; ``files``: how many
    files the manifest's ``carry`` would have to take to keep them as the original's (needed_by_scope,
    within capabilities.MAX_CARRIED with what it carries already): every file of theirs that it
    does not carry already (also one that holds nothing, which no candidate holds otherwise, and
    one a selected capability owns too), and every other file that goes with them once they have
    no author and that no candidate would hold (scope_baseline.kept_alone of the plan as it would
    read then, the rule the scope baseline's tree is made with: a resource file beside their
    source and beside none an author writes, and whatever else lies under their paths alone); ``carry``, in the report's file alone and never in an answer: those
    paths for each of them that is not under ``shared``, ``{capability: [paths]}``, for a host to
    copy into the manifest's list;
    ``shared`` (only where there is one): the added capabilities that share files with a capability
    the widened selection keeps and that is not itself added, each ``{"capability", "with", "files"}``:
    carrying one would freeze code the selection rewrites, so such a one stays selected;
    ``dropped`` (only where there is one): the added capabilities the manifest lists under
    ``dropped_capabilities``, kept because they alone own a target; ``needed``: the same answer
    in files (_needed: the files this selection leaves out that its kept code and the test files
    of its checks load, each followed through what it uses in turn), as ``{"files": how many,
    "of": {capability: how many of them it owns}, "list": the files}``, with ``beside`` where
    resource files go with them (scope_baseline.kept_alone, asked of the plan as it would read
    with a capability of the needed files alone kept whole: what carry has to take beside the list) and ``unnamed_checks`` where retained
    checks name no test file and what their tests load is not known (an answer carries it without
    the list and with how many files are beside, the report's file with both lists); and ``status``:
    ``closed`` when no finding is left that holds a submission back, ``open`` otherwise, with
    ``left`` (how many pairs, and why: ``no_owner`` for targets no capability owns, ``kept_already``
    where the owner was kept and the file is still not in a candidate, ``not_planned`` where the
    widened selection could not be planned, ``rounds`` where MAX_CLOSING_ROUNDS selections did not
    end it); ``remedy``: what to do with it, in words. A guarded finding is never a reason to keep
    anything.

    A capability brings every file it owns, so where capabilities are cut by directory the
    closing of a small scope can be most of a repository while ``needed`` is a part of it. Where
    the closing does not fit under carry with what is carried already, or is more than half of
    the source files, ``remedy`` says one thing more, with the two numbers: where ``needed``
    itself is more than half of the source files, that the scope reaches most of the repository
    whatever the cut (CLOSING_WIDE); else, where ``needed`` is fewer files than the closing
    brings and fits under carry with what goes beside it, that the capabilities are cut too
    coarsely and what to do (CLOSING_COARSE), or, where retained checks name no test file and
    what their tests load is not known, that the list may not be whole and what to do instead
    (CLOSING_UNNAMED). Every other closing reads as it did.

    It widens and never narrows, and it decides nothing: a selection is what its owner, or the host
    by the owner's instructions, submits. Nothing here says that the kept code may lose a use."""
    from .capabilities import _closure as needs, replan

    def held(findings):
        return [item for item in findings if not item.get("guarded")]

    left = held(found)
    if not left:
        return None
    nodes = {key: {"parent": None, "depends_on": [], **node} for key, node in scope["nodes"].items()}
    required = {key for key, node in nodes.items() if node.get("required")}
    # Which owner of a target is kept: not one its host left out as not verifiable here, then one kept already,
    # then the plan's order (scope["nodes"] is in it). Before: the alphabetically first, also a dropped one.
    listed = {entry.get("capability") for entry in (plan.get("manifest") or {}).get("dropped_capabilities") or ()
              if isinstance(entry, dict)}
    order = {key: index for index, key in enumerate(scope["nodes"])}
    pinned, added, why, rounds, current, now = list(plan.get("locked") or []), [], None, 0, plan, scope
    while left:
        if rounds == MAX_CLOSING_ROUNDS:
            why = "rounds"
            break
        wanted = set()
        for item in left:
            if item["target_capabilities"]:
                chosen = set(added) | wanted
                wanted.add(min(item["target_capabilities"],
                               key=lambda key: (key in listed, key not in chosen, order.get(key, len(order)), key)))
        wanted -= set(added)
        if not wanted:
            why = "kept_already" if any(item["target_capabilities"] for item in left) else "no_owner"
            break
        added += sorted(wanted)
        try:
            protected = needs(nodes, required | set(pinned) | set(added))
            current = replan(plan, locked=[*pinned, *added],
                             excluded=[key for key in plan.get("excluded") or [] if key not in protected])
            now = {**_plan_scope(current), "root": scope["root"], "where": scope["where"], "node": scope["node"]}
        except (ValueError, KeyError, TypeError):
            why = "not_planned"
            break
        rounds += 1
        left = held(_crossing(now, table, graph, uses_only=True)["kept_uses_removed"]
                    + _loaded_by_tests(root, current, now, snapshot))
    # What keeping them as the original's would put under carry: every file of theirs that holds anything and that
    # the manifest does not carry already (a needed_by_scope entry is refused otherwise), also one a selected
    # capability owns too. Before: only the files the selection did not hold, which understated it.
    from .capabilities import left_to_write
    from .scope_baseline import as_kept_whole, kept_alone
    carried = set((plan.get("manifest") or {}).get("carry") or ())
    owned = set().union(*(nodes[key].get("files") or () for key in added)) if added else set()
    source = owned - carried  # their own files that carry would take: source files, the empty ones too
    # The added capabilities that share a file with one the widened selection keeps and that is not added: carrying
    # one would freeze that file, which the selection rewrites, and the other capability with it.
    others = set(now["kept"]) - set(added)
    shared = []
    for key in sorted(added):
        mine = set(nodes[key].get("files") or ())
        withs = sorted({owner for name in mine for owner in scope["owners"].get(name, ()) if owner in others})
        if withs:
            shared.append({"capability": key, "with": withs, "files": len(
                {name for name in mine if set(scope["owners"].get(name, ())) & set(withs)})})
    dropped = sorted(set(added) & listed)
    # The same in files: what this selection's kept code loads of what it leaves out, however the capabilities are cut.
    loaded, unnamed = _python_tests_load(plan, scope, snapshot)
    needed, of = _needed(scope, table, graph, found, loaded), {}
    for name in needed:
        for key in scope["owners"].get(name, ()):
            of[key] = of.get(key, 0) + 1
    # What goes with them beside their own files, by the rule the scope baseline's tree is made with
    # (scope_baseline.kept_alone, asked of the plan as it would read with their files under carry: they have no
    # author then, the added ones that stay selected for a shared file have one): the resource files beside
    # their source and beside no source an author writes, which no call of any kind is lent, and
    # whatever else lies under their paths alone (a file in a directory whose name starts with a dot, a
    # document, an image). Before, only their source and what lies beside it was counted and named, and the
    # rest was in no candidate: a host that copied the list learned of it from the next plan's check.
    # Never a file the seal keeps in every candidate whatever is carried (a notice, a check's input), asked of
    # the plan each list is made of: before, the list named those too, and they counted against carry's bound.
    selected = {entry["capability"] for entry in shared}
    taken = set(added) - selected
    near = {path: [name for name in names if name in taken]
            for path, names in kept_alone(as_kept_whole(current, taken), _sealed(root, current, snapshot) or ()).items()
            if set(names) & taken and path not in owned}
    carry = {key: sorted({name for name in nodes[key].get("files") or () if name not in carried}
                         | {path for path, names in near.items() if key in names})
             for key in sorted(set(added) - selected)}
    brought = source | set(near)
    # What goes with the needed files as it would with a capability of them alone, by the same rule and asked
    # the same way: the plan as it would read with such a capability kept and its files under carry (the
    # selection as it was planned, and one capability more), and what no candidate would then hold of what
    # goes with it: the resource files beside them and beside no source an author writes. Carry has to take
    # those too.
    alone = "\x00needed"
    cut = {**plan, "capabilities": [*(plan.get("capabilities") or []),
                                   {"id": alone, "label": alone, "parent": None, "depends_on": [], "paths": [], "files": list(needed)}],
           "selection": {**(plan.get("selection") or {}), "kept": [*((plan.get("selection") or {}).get("kept") or ()), alone]}}
    with_needed = sorted(path for path, names in kept_alone(as_kept_whole(cut, {alone}), _sealed(root, plan, snapshot) or ()).items()
                         if alone in names and path not in scope["inventory"])
    # What the remedy adds for a closing that does not fit under carry or is more than half of the source
    # files. Where the kept code itself loads more than half of them, the scope is what reaches so far. Else,
    # where the needed files fit under carry and are fewer than the closing's own, the cut is. Each side of a
    # comparison counts the same things: what carry takes (the resource files beside too) against its bound,
    # source files against source files, and for "fewer" the files that hold anything on both sides (an
    # empty __init__.py above a needed module is a file of the capability and no file the code loads, and a
    # table beside it is no source: a capability that is the needed module with those two is cut to the need).
    large = len(brought) + len(carried) > MAX_CARRIED or 2 * len(source) > len(scope["inventory"])
    wide = large and 2 * len(needed) > len(scope["inventory"])
    holding = plan.get("inventory")
    fewer = len(left_to_write(needed, carried, holding)) < len(left_to_write(source, carried, holding))
    fits = len(needed) + len(with_needed) + len(carried) <= MAX_CARRIED
    coarse = large and not wide and fits and fewer and not unnamed
    said = (CLOSING_WIDE if wide else CLOSING_COARSE if coarse else CLOSING_UNNAMED if large and fits and fewer else "").format(
        brought=len(brought), needed=len(needed),
        checks=", ".join(unnamed[:MAX_SITES]) + (" names" if len(unnamed) == 1 else " name"))
    return {"status": "open" if left else "closed", "capabilities": sorted(added), "locked": [*pinned, *sorted(added)],
            "rounds": rounds, "files": len(brought), "carry": carry,
            "needed": {"files": len(needed), "of": dict(sorted(of.items())), "list": needed,
                       **({"beside": with_needed} if with_needed else {}),
                       **({"unnamed_checks": unnamed} if unnamed else {})},
            **({"shared": shared} if shared else {}), **({"dropped": dropped} if dropped else {}),
            "selection": {"kept": len(now["kept"]), "removed": len(now["nodes"]) - len(now["kept"]),
                          "files_in_candidate": len(now["present"]), "files_left_out": len(now["absent"])},
            **({"left": {"pairs": len(left), "why": why}} if left else {}),
            "remedy": CLOSING_REMEDY + said
            + (CLOSING_DROPPED if dropped else "") + (CLOSING_OPEN if left else "")}


def _runs_at_import(scope, table, graph):
    """For each file a candidate holds and each module the candidate lacks that the file imports,
    whatever the form of the import (``form``: the first of FORMS that one of its statements
    has): what that module, and the lacking modules it imports in turn, call at module level.
    ``from .heads import Head`` runs ``heads.py`` as ``from . import heads`` does, and with it
    what the module registers. Only pairs whose chain calls anything are listed.

    An import is one the index has as a fact edge, or a row of the import table (which also has
    an import written in a function, where the index has none). A statement under
    ``if TYPE_CHECKING:`` runs nothing and starts no chain. A chain goes on through the
    statements that run when a module is imported: not through one in a function or under
    TYPE_CHECKING. A call is named as it is written; which function it reaches is not said here
    (that may be a hint), and what a main guard holds is left out (_places)."""
    owners, present, absent, where = scope["owners"], scope["present"], scope["absent"], scope["where"]
    imports = {}  # {file: {left-out module it imports: {line: form}}}, the index's answer where it has the statement
    for here, there, site in table:
        if there in absent and not _stated(graph, here, there, site["line"]):
            lines, form = imports.setdefault(here, {}).setdefault(there, {}), "whole" if site["form"] == "module" else site["form"]
            lines[site["line"]] = min(lines.get(site["line"], form), form, key=FORMS.index)  # two statements on one line
    for (here, there), lines in graph["imports"].items():
        if there in absent:
            imports.setdefault(here, {}).setdefault(there, {}).update(lines)
    found = []
    for here in sorted(name for name in imports if name in present):
        for there in sorted(imports[here]):
            lines = {line: form for line, form in imports[here][there].items() if where.guard(here, line) != "type_checking"}
            if not lines:
                continue
            chain, queue = [there], [there]
            while queue:
                module = queue.pop(0)
                for following in sorted(imports.get(module, {})):
                    if following not in chain and any(where.at_import(module, line) for line in imports[module][following]):
                        chain.append(following)
                        queue.append(following)
            modules = []
            for name in chain:
                calls = [(line, text) for line, text in graph["calls"].get(name, ()) if not where.main(name, line)]
                if calls:
                    modules.append({"file": name, "call_count": len(calls),
                                    "registrations": sum(registration_like(text) for _, text in calls),
                                    "calls": [{"line": line, "name": text, **({"registration": True}
                                                                               if registration_like(text) else {})}
                                              for line, text in calls[:MAX_CALLS]]})
            if modules:
                forms = set(lines.values())
                found.append({"source": here, "lines": sorted(lines), "target": there,
                              "form": next(form for form in FORMS if form in forms), "star": "star" in forms,
                              "source_capabilities": [key for key in owners.get(here, []) if key in scope["kept"]],
                              "target_capabilities": owners.get(there, []),
                              "calls": sum(item["call_count"] for item in modules),
                              "registrations": sum(item["registrations"] for item in modules), "modules": modules})
    return found


def _undeclared(scope, table, graph):
    """Kept capability pairs with a reference between their files (a fact edge or an import-table
    row) and no declared dependency: the target is not in what the source and its closure depend
    on, nor a parent of those. A file that several capabilities own is satisfied by any owner the
    source reaches.

    A pair lists its first sites, one for each line of a file and kind of reference (the index
    has an import as an edge to the file and one to each name: one import). Two marks say what
    a ``depends_on`` for the pair would do: ``init_only``, where every reference of the pair is
    an import written in a package's ``__init__.py`` (a re-export: with the target left out the
    names leave the package, which a dependency would forbid), and ``mutual``, where the pair is
    listed in both directions (declared both ways, the two capabilities are one unit)."""
    owners, kept, retained, reach = scope["owners"], scope["kept"], scope["retained"], scope["reach"]
    pairs = {}
    references = [(here, there, site, "index", False) for here, there, site, fact in (graph["edges"] if graph else ()) if fact]
    # The table's row of a statement the index has an import edge for is evidence and no site of its own.
    references += [(here, there, None if _stated(graph, here, there, site["line"]) else site, "import_table",
                    _own_import(here, site)) for here, there, site in table]
    for here, there, site, source, own in references:
        # A carried file is in every candidate as it is: no author is lent it or writes it.
        if here not in retained or there not in retained or there in scope["carried"]:
            continue
        holders = [key for key in owners.get(there, []) if key in kept]
        for key in owners.get(here, []):
            if key not in kept or key in holders or any(holder in reach[key] for holder in holders):
                continue
            for holder in holders:
                entry = pairs.setdefault((key, holder), {"evidence": set(), "files": set(), "sites": {}, "more": False})
                entry["evidence"].add(source)
                entry["files"].add((here, there))
                # More than a re-export: any reference that is no import written in a package's __init__.py (in
                # a directory's index file: that is no ``export ... from``).
                if ((site["kind"] if site is not None else "imports") != "imports"
                        or not _package_file(here, scope.get("node", ())) or own):
                    entry["more"] = True
                if site is not None:
                    place = (here, site["line"], site["kind"])
                    said = {"source": here, "target": there, "line": site["line"], "kind": site["kind"], "name": site["name"]}
                    if place not in entry["sites"] or (there, site["name"]) < (entry["sites"][place]["target"],
                                                                                entry["sites"][place]["name"]):
                        entry["sites"][place] = said  # the same one whatever order the rows came in
    found = []
    for (key, holder), entry in sorted(pairs.items()):
        ordered = [entry["sites"][place] for place in sorted(entry["sites"])]
        found.append({"from": key, "to": holder, "evidence": sorted(entry["evidence"]), "file_pairs": len(entry["files"]),
                      **({} if entry["more"] else {"init_only": True}), **({"mutual": True} if (holder, key) in pairs else {}),
                      "site_count": len(ordered), "sites": ordered[:3]})
    return found


def _interface_gaps(scope, graph):
    """For each kept capability: the symbols of its files that files of other kept capabilities
    use (fact edges of the index, to the symbol) and that its declared interface does not name.
    An interface names a symbol by a dotted name that ends with it; a class it names stands for
    its members. An internal capability declares no interface, so each such use is listed."""
    from .graph_contract import _NAMED

    owners, kept, retained, nodes = scope["owners"], scope["kept"], scope["retained"], scope["nodes"]
    named = {}
    for key in kept:
        tails = set()
        for entry in nodes[key].get("interface", []):
            match = _NAMED.match(entry) if isinstance(entry, str) else None
            parts = match.group(1).split(".") if match else []
            tails.update(".".join(parts[-size:]) for size in range(1, min(len(parts), 3) + 1))
        named[key] = tails
    used = {}
    for (here, there), symbols in graph["symbols"].items():
        if here not in retained or there not in retained or there in scope["carried"]:
            continue  # a carried file's symbols are the original's in every candidate
        users = [key for key in owners.get(here, []) if key in kept]
        for holder in owners.get(there, []):
            if holder not in kept or holder in users:
                continue
            for (symbol, kind), count in symbols.items():
                dotted = symbol.replace("::", ".")
                if dotted in named[holder] or dotted.split(".")[0] in named[holder]:
                    continue
                entry = used.setdefault(holder, {}).setdefault((there, symbol, kind), {"used_by": set(), "uses": 0})
                entry["used_by"].update(users)
                entry["uses"] += count
    found = []
    for holder in sorted(used):
        symbols = [{"file": name, "symbol": symbol, "kind": kind, "used_by": sorted(entry["used_by"]), "uses": entry["uses"]}
                   for (name, symbol, kind), entry in sorted(used[holder].items())]
        found.append({"capability": holder, "surface": nodes[holder].get("surface", "undeclared"),
                      "symbol_count": len(symbols), "symbols": symbols[:MAX_SYMBOLS]})
    return found


def _reads_as_name(text):
    """What reads as a file's name in a text: more than one path segment, or a name with an
    extension that starts with a letter (knowledge.carried_contracts judges the same way)."""
    return "/" in text or re.search(r"[^.]\.[A-Za-z][A-Za-z0-9_]*$", text) is not None


def _resource_names(path, every):
    """How a text may name the file ``path``: (its name, its stem). The name is its shortest
    trailing part that reads as a file's name and that no other file of the repository
    (``every``) ends with; the stem is that part without its extension, and only where it still
    has a directory in it (a bare word names nothing). None where there is no such part."""
    parts = path.split("/")
    name = next((tail for tail in ("/".join(parts[start:]) for start in range(len(parts) - 1, -1, -1))
                 if _reads_as_name(tail) and not any(other != path and (other == tail or other.endswith("/" + tail))
                                                     for other in every)), None)
    stem = None
    if name is not None and "." in parts[-1].lstrip("."):
        bare = name[:name.rindex(".")]
        if "/" not in bare and len(parts) > 1:
            bare = parts[-2] + "/" + bare
        stem = bare if "/" in bare else None
    return name, stem


def _named_in(text, name, stem):
    """How ``text`` names a file: "name", "stem" or None. A name counts where it is no part of a longer word or path segment."""
    if name is not None and name in text and re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])(?!\.\w)", text):
        return "name"
    if stem is not None and stem in text and re.search(r"(?<![\w.-])" + re.escape(stem) + r"(?![\w-])", text):
        return "stem"
    return None


def _kept_tests(plan):
    """The test files the retained checks run or read, by what the checks name: a test node's file,
    a path among a command's words or inputs, or a directory above the file. A retained check that
    names no test file runs the project's own suite, so then every test file counts."""
    measured = plan.get("size_measurement") or {}
    tests = sorted(name for name, entry in (measured.get("excluded_files") or {}).items()
                   if isinstance(entry, dict) and entry.get("category") == "test")
    kept, everything = set(), False
    groups = plan.get("checks") or {}
    for check in [*groups.get("retained", []), *groups.get("count", [])]:
        words = [str(word).split("::", 1)[0].rstrip("/") for word in
                 [*check.get("argv", []), *check.get("test_nodes", []), *check.get("inputs", [])]]
        found = {name for name in tests for word in words if word and (name == word or name.startswith(word + "/"))}
        everything = everything or not found
        kept |= found
    return tests if everything else sorted(kept)


_WORDS = re.compile(r"\w+")


def _first_word(name):
    """The word a file's name can be looked up by: the run of word characters its last path
    segment starts with, or None where it starts with none (``.flake8``). Wherever a text names
    the file (_named_in), by its name or by its stem, this word stands in the text as a whole
    word: the segment begins after a ``/`` or at the name's own start, where no word character
    may stand before it, and the word ends where the segment's first other character is."""
    found = _WORDS.match(name.rsplit("/", 1)[-1]) if name is not None else None
    return found.group() if found else None


def _unreachable_resources(root, plan, scope, snapshot=None):
    """The files the size measurement counts as configuration that no route brings into a
    candidate: the seal of the contract does not keep them (a check's input, the verifier's own
    files), the manifest does not carry them, and no kept capability has source beside them
    (source_reference.resources, which lends by place). Each with the kept source files and kept
    test files that name it, by its name or by its stem (``named_as``: which of the two, over
    all of them; ``named_by``: the first of them). ``seal_read`` is false where the seal would
    refuse the contract or the tree could not be read for it: the list then leaves out only what
    is carried or lent. ``snapshot`` is the check's own of the tree: the seal is asked with it.

    Each reader is read once and split into its words once; a file's name is then looked for
    only in the readers that hold the word it starts with (_first_word), so the work grows with
    the text that is read and with the names that are really there, not with their product."""
    from .scope_baseline import kept_alone, kept_whole, verifier_keeps
    from .source_reference import beside, lent as lent_to

    measured = plan.get("size_measurement") or {}
    counted = measured.get("inventory") or {}
    candidates = sorted(name for name, entry in counted.items()
                        if isinstance(entry, dict) and entry.get("category") == "configuration")
    held, sealed = set(scope["carried"]), True
    kept_by_seal = _sealed(root, plan, snapshot)
    if kept_by_seal is None:
        sealed = False  # the seal would refuse this contract, or the tree could not be read for it
    else:
        held |= kept_by_seal
    # Lent to an author: beside the source of a kept capability that has one. A capability kept whole as the
    # original's has none (no scope holds it and no call is made for it), so a file that lies beside such
    # capabilities alone reaches no candidate unless it is carried with them: ``kept_with`` names them. Before,
    # such a file counted as lent, and nothing said that every candidate lacks it.
    # Lent is what the calls of the plan's scopes are lent, not where a file lies (source_reference.lent, which
    # asks the lending itself): a call's index reaches its capabilities, what they depend on and their
    # ancestors, and names so many resource files beside those an author writes and no more. One beyond that
    # reaches no candidate of the first implementation: ``beside`` names the capabilities with source beside
    # it. (Read off the place alone, such a file counted as lent, and the list that had named it said
    # nothing.) A table beside kept-whole code alone is lent to no call of any kind, a dependency's
    # neither, and is among the files below.
    whole, near = kept_whole(plan), beside(plan)
    authored = set(scope["kept"]) - whole
    lent = lent_to(plan, held)
    # What goes with capabilities kept whole and reaches no candidate, as the scope baseline's tree decides it:
    # every such file is listed, also one the size does not count (a document, an image, a launcher's file
    # below the top) or that is source which holds nothing, since carrying it is all that brings it anywhere.
    alone = kept_alone(plan, held)
    # Not a file of which integration keeps all it holds in every candidate (a shared runner file with a test
    # runner's section and no other setting, which it puts back): a route brings that one, whatever the
    # seal's list names. One that holds other settings too is named: a candidate has its section alone.
    keeps = verifier_keeps(plan)
    unreachable = sorted(name for name in {*candidates, *alone}
                         if name not in held and name not in lent and not keeps(name))
    every = set(counted) | set(measured.get("excluded_files") or {})
    names = {name: _resource_names(name, every) for name in unreachable}
    by_word, always = {}, []
    for name in unreachable:
        word = _first_word(names[name][0])
        if word is None:
            always.extend([name] if names[name][0] is not None else [])  # a name no word leads to is looked for everywhere
        else:
            by_word.setdefault(word, []).append(name)
    readers = [(name, "source") for name in sorted(scope["present"])] + [(name, "test") for name in _kept_tests(plan)]
    named = {name: [] for name in unreachable}
    for reader, kind in readers if unreachable else ():
        path = Path(root) / reader
        try:
            if path.is_symlink() or path.stat().st_size > MAX_SOURCE:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        words = set(_WORDS.findall(text)) & by_word.keys()
        for name in sorted([*always, *(name for word in words for name in by_word[word])]):
            how = _named_in(text, *names[name])
            if how:
                named[name].append({"file": reader, "kind": kind, "as": how})
    return {"seal_read": sealed, "files": [
        {"path": name, **({"kept_with": alone[name]} if name in alone else {}),
         **({"beside": sorted(near[name] & authored)} if name not in alone and near.get(name, set()) & authored else {}),
         **({"named_as": sorted({use["as"] for use in named[name]}), "named_by_count": len(named[name]),
             "named_by": named[name][:MAX_NAMED_BY]} if named[name] else {})} for name in unreachable]}


def _bind_missing(root, plan, snapshot, index_path, state_root=None):
    """Whether the manifest could be bound to the index and is not. The bind itself is asked
    (understanding.bindable, which a bind decides by too), so it holds exactly where a bind would
    bind: there is an index a bind accepts, the manifest has checks (a bound manifest without any
    could not be executed, so none is made), and the checkout is one a bind accepts. It is asked
    as a bind would be made: with the state directory where the index is a store's (a bind takes
    the entry whose receipt names the source, which is stricter than what the check may read),
    else with the index file. ``state`` says which: "unbound" where it holds;
    otherwise "bound", "no_index" (no index and no store to ask about), "manifest_refused" (no
    manifest a bind takes), or the reason the bind gives (understanding.NEXT_STEPS: no_checks,
    why the source is refused, why the index is). The state alone: the bind's ``detail`` for it
    is text (for a tree that could not be read whole, the snapshot's warnings, which can be Git's
    own words or a directory of this machine), and a report is kept in a review's record and in
    a job's. A bind says the detail itself, to its host."""
    if "understanding" in plan["manifest"]:
        return {"holds": False, "state": "bound"}
    if index_path is None and state_root is None:
        return {"holds": False, "state": "no_index"}
    # An index file that is a store's entry is bound by that store, however this check came to it: a
    # review reads the store once and checks its submissions with the file it found there.
    state_root = state_root if state_root is not None else codegraph_tool.store_of(index_path)
    where = {"state_root": state_root} if state_root is not None else {"index_path": index_path}
    try:
        answer = understanding.bindable(root, plan["manifest"], snapshot=snapshot, **where)
    except ValueError:  # no manifest a bind takes: nothing a bind would have added is missing
        return {"holds": False, "state": "manifest_refused"}
    if answer["status"] == "bindable":
        return {"holds": True, "state": "unbound"}
    return {"holds": False, "state": answer["reason"]}


def check_scope(path, plan, index_path=None, *, state_root=None, read=None, snapshot=None):
    """The scope check's report for ``plan`` of the repository at ``path``; ``index_path`` names
    the structure index, when there is one, or ``state_root`` the state directory in whose store
    it is looked for (_stored; ``index`` then says ``none`` for a store without an index and
    otherwise why the newest one cannot be used). ``read``, a list, is given the path of the
    index the report was made with, where one was read (a report holds no path of a machine).
    ``snapshot`` is a snapshot of the tree that the caller has just taken (repository.
    collect_snapshot of ``path``, with its analysis): the check then takes none of its own. It
    reads the tree once in either case: the seal is asked with the same snapshot.

    Nothing of the project runs and nothing is written. The plan must be of this tree (its
    inventory's digests are the files' digests now): a ValueError otherwise, and for a plan that
    lacks its parts. An index that cannot be used (index_state) does not stop the check: the
    report is made from the import table alone, ``index`` says why, and ``without_index`` names
    the classes that are missing (INDEX_ONLY) and the ones that have less (INDEX_REDUCED)."""
    from .capabilities import _source_inventory
    from .graph_contract import enabled
    from .repository import collect_snapshot

    if not isinstance(plan, dict) or plan.get("operation") != "capability_plan":
        raise ValueError("The scope check requires a complete capability plan")
    root = Path(path).expanduser().resolve(strict=True)
    scope = {**_plan_scope(plan), "root": root, "where": _Where(root)}
    if snapshot is not None and Path(snapshot["root"]) != root:
        raise ValueError("The scope check was given a snapshot of another repository path")
    # One taken without the analysis has no import to read: the check then takes its own, as with none.
    if snapshot is None or (not snapshot.get("analysis") and any(name.endswith(".py") for name in scope["inventory"])):
        snapshot = collect_snapshot(root)
    current = {name: entry["sha256"] for name, entry in _source_inventory(snapshot).items()}
    if current != {name: entry.get("sha256") for name, entry in plan["inventory"].items()}:
        raise ValueError("The plan is not of this tree: the repository's source files differ from the plan's "
                         "inventory. Plan again")
    table = _table_references(snapshot, scope["inventory"])
    # The rows of the TypeScript and JavaScript files, and how many of those files may import more than
    # their rows say (a computed ``import()``, a file not read to its end): no file and no key for a tree
    # without such a file.
    es_table, undecided, es_places = _es_references(snapshot, scope["inventory"])
    table += es_table
    scope["where"].files.update(es_places)  # the guard of an import is the one its row has
    scope["node"] = set(es_places)
    state, graph, stored = "none", None, None
    if index_path is None and state_root is not None:
        stored = state_root
        index_path, state = _stored(state_root, root, snapshot)
    if index_path is not None:
        state, index = index_state(index_path, snapshot)
        graph = _index_references(index, scope["inventory"]) if index is not None else None
    if state == "read" and read is not None:
        read.append(Path(index_path))
    report = {"schema_version": SCHEMA, "operation": "scope_check", "manifest_sha256": plan.get("manifest_sha256"),
              "locked": list(plan.get("locked") or []), "excluded": list(plan.get("excluded") or []),
              "index": state,
              "without_index": {"missing": [] if graph else list(INDEX_ONLY), "reduced": [] if graph else list(INDEX_REDUCED)},
              "sources": {"import_table": {"references": len(table), **({"may_import_more": undecided} if undecided else {})},
                          "index": {"references": len(graph["edges"]),
                                    "fact_references": sum(1 for edge in graph["edges"] if edge[3]),
                                    "inventory_files_not_indexed": len(scope["inventory"] - graph["indexed"])}
                          if graph else None},
              "selection": {"kept": len(scope["kept"]), "removed": len(scope["nodes"]) - len(scope["kept"]),
                            "files_in_candidate": len(scope["present"]), "files_left_out": len(scope["absent"]),
                            "carried_files": len(scope["carried"])}}
    report.update(_crossing(scope, table, graph))
    # What the test runner's configuration and the kept test files load and a candidate lacks: kept code that
    # no capability owns. Nothing for a tree that declares no Node package.
    loaded = _loaded_by_tests(root, plan, scope, snapshot)
    if loaded:
        report["kept_uses_removed"] = sorted(report["kept_uses_removed"] + loaded,
                                             key=lambda item: (item["source"], item["target"]))
    # What to keep so that none of these is left, where one holds a submission back: no key where none does.
    closing = _closing(root, plan, scope, table, graph, snapshot, report["kept_uses_removed"])
    if closing is not None:
        report["closing"] = closing
    report["undeclared_dependencies"] = _undeclared(scope, table, graph)
    report["interface_gaps"] = _interface_gaps(scope, graph) if graph and enabled(plan["manifest"]) else []
    if graph and not enabled(plan["manifest"]):
        report["sources"]["index"]["interfaces"] = "not_declared"
    report["unreachable_resources"] = _unreachable_resources(root, plan, scope, snapshot)
    report["readiness"] = {"status": "not_run"}
    report["bind_missing"] = _bind_missing(root, plan, snapshot, index_path, stored)
    report["counts"] = _counts(report)
    report["remedies"] = _remedies(report)
    return report


# --- what is made of a report -------------------------------------------------------------------------------------

def _counts(report):
    """How much each class holds, in numbers alone."""
    resources = report["unreachable_resources"]["files"]
    readiness = report.get("readiness") or {}
    uses = [item for item in report["kept_uses_removed"] if not item.get("guarded")]
    return {
        # ``pairs`` and their ``sites`` are the findings that hold a submission back; a finding whose every
        # site is guarded is listed and counted apart (``guarded_pairs``), and holds nothing back.
        "kept_uses_removed": {"pairs": len(uses), "guarded_pairs": len(report["kept_uses_removed"]) - len(uses),
                              "sites": sum(item["site_count"] for item in uses)},
        "init_imports_removed_module": {"imports": len(report["init_imports_removed_module"])},
        "init_reexports_removed": {"pairs": len(report["init_reexports_removed"])},
        "runs_at_import": {"imports": len(report["runs_at_import"]),
                           "with_registrations": sum(1 for item in report["runs_at_import"] if item["registrations"]),
                           "calls": sum(item["calls"] for item in report["runs_at_import"])},
        "undeclared_dependencies": {"pairs": len(report["undeclared_dependencies"])},
        "interface_gaps": {"capabilities": len(report["interface_gaps"]),
                           "symbols": sum(item["symbol_count"] for item in report["interface_gaps"])},
        "hints": {"pairs": len(report["hints"]),
                  "pairs_without_fact": sum(1 for item in report["hints"] if not item["also_fact"])},
        "unreachable_resources": {"files": len(resources), "named": sum(1 for item in resources if "named_by" in item),
                                  "named_by_name": sum(1 for item in resources if "name" in item.get("named_as", ())),
                                  # Only where there are any: the ones beside capabilities kept whole as the original's.
                                  **({"kept_with": sum(1 for item in resources if "kept_with" in item)}
                                     if any("kept_with" in item for item in resources) else {}),
                                  # And the ones beside source an author writes that no call has room for.
                                  **({"beside": sum(1 for item in resources if "beside" in item)}
                                     if any("beside" in item for item in resources) else {})},
        "readiness": {"status": readiness.get("status", "not_run"),
                      **{job: readiness[job]["status"] for job in ("main", "draft") if job in readiness}},
        "bind_missing": {"holds": bool(report["bind_missing"]["holds"])},
    }


def public(report):
    """What a page that may be shared shows of ``report``: which sources it was made from, the
    classes and their counts, and which of them would refuse a submission. No file, symbol,
    line or text of the report."""
    if report.get("operation") != "scope_check" or "counts" not in report:
        return {"schema_version": SCHEMA, "operation": "scope_check", "status": "unavailable"}
    return {"schema_version": SCHEMA, "operation": "scope_check", "status": "checked", "index": report["index"],
            "without_index": {key: list(report.get("without_index", {}).get(key, ())) for key in ("missing", "reduced")},
            "classes": {name: dict(report["counts"][name]) for name in CLASSES},
            "blocking": [name for name in BLOCKING if _holds(report, name)]}


# The count of each class that says whether it holds anything.
_HELD_BY = {"kept_uses_removed": "pairs", "init_imports_removed_module": "imports", "init_reexports_removed": "pairs",
            "runs_at_import": "imports", "undeclared_dependencies": "pairs", "interface_gaps": "symbols", "hints": "pairs",
            "unreachable_resources": "files"}


def _holds(report, name):
    """Whether the class ``name`` of ``report`` holds anything, by its counts (a receipt has the
    counts of every class and not every class). Of kept_uses_removed these are the pairs with a
    site that is not guarded: what a submission can be refused for."""
    counts = report["counts"][name]
    if name == "bind_missing":
        return bool(counts["holds"])
    if name == "readiness":
        return counts["status"] == "run"
    return counts[_HELD_BY[name]] > 0


def _says(report, name):
    """Whether the class ``name`` of ``report`` has anything to say: it holds something, or, for
    kept_uses_removed, it lists findings that hold nothing back (guarded ones). Such a class is in
    an answer's receipt and has its words among the remedies."""
    return _holds(report, name) or (name == "kept_uses_removed"
                                    and report["counts"][name].get("guarded_pairs", 0) > 0)


def _remedies(report):
    """What to do about each class of ``report`` that has something to say; a class with nothing
    to say gets no words. Three remedies follow the report: that of kept_uses_removed says
    more where a finding is guarded, and those of the two __init__.py classes do not point to
    runs_at_import where no index was read (the class is missing then; nor are the kept files
    found that take a re-exported name from the package)."""
    from . import es_imports

    def es(name):
        """Whether a finding of the class is of a TypeScript or JavaScript file."""
        return any(isinstance(item, dict) and es_imports.reads(item.get("source", "")) for item in report.get(name) or ())

    without = REMEDIES_WITHOUT_INDEX if report.get("index") != "read" else {}
    said = {name: without.get(name, REMEDIES[name]) for name in CLASSES if _says(report, name)}
    if report["counts"]["kept_uses_removed"].get("guarded_pairs", 0) > 0:
        # What a guarded site is called where it is: a type-only import in a TypeScript file, and Python's two
        # guards elsewhere (also for a report that lists no finding to ask).
        guarded = [item for item in report.get("kept_uses_removed") or () if isinstance(item, dict) and item.get("guarded")]
        typed = [item for item in guarded if es_imports.reads(item.get("source", ""))]
        said["kept_uses_removed"] += " " + (ES_GUARDED_REMEDY if typed and len(typed) == len(guarded)
                                            else GUARDED_REMEDY + (" " + ES_GUARDED_ALSO if typed else ""))
    for name in ("init_imports_removed_module", "init_reexports_removed"):
        if name in said and es(name):
            said[name] += " " + ES_INDEX_REMEDY
    if any(isinstance(item, dict) and (item.get("source_verifier") or item.get("source_test"))
           for item in report.get("kept_uses_removed") or ()):
        said["kept_uses_removed"] += " " + RUNNER_REMEDY
    if "unreachable_resources" in said and report["counts"]["unreachable_resources"].get("kept_with"):
        said["unreachable_resources"] += " " + KEPT_WITH_REMEDY
    if "unreachable_resources" in said and report["counts"]["unreachable_resources"].get("beside"):
        said["unreachable_resources"] += " " + NOT_LENT_REMEDY
    return said


def blocking(report):
    """In words, the classes of ``report`` a submission is refused for (BLOCKING) when the switch
    says block; empty when none holds. The number of kept_uses_removed is that of its findings:
    pairs of a kept file and a file it uses, so one kept file that uses two such files is two."""
    held = []
    if _holds(report, "kept_uses_removed"):
        count = report["counts"]["kept_uses_removed"]
        held.append("%d pair%s of a kept file and a file it uses that only removed capabilities own (kept_uses_removed)"
                    % (count["pairs"], "" if count["pairs"] == 1 else "s"))
    if _holds(report, "bind_missing"):
        held.append("the manifest could be bound to the structure index and is not (bind_missing)")
    return held


def _finding_words(name, item):
    lines = sorted({site["line"] for site in item.get("sites", ())})
    return (name + ": " + item["source"] + " -> " + item["target"]
            + (" (line " + ", ".join(map(str, lines[:6])) + ")" if lines else "")
            + " [" + ", ".join(item["source_capabilities"]) + " -> " + ", ".join(item["target_capabilities"]) + "]")


def summary(report):
    """One sentence of ``report`` in counts, for a line that may be shown on a shared page."""
    shown = public(report)
    if shown["status"] != "checked":
        return "The scope check could not be made for this selection."
    classes = shown["classes"]
    parts = ["%d kept-to-removed reference%s" % (classes["kept_uses_removed"]["pairs"],
                                                 "" if classes["kept_uses_removed"]["pairs"] == 1 else "s"),
             "%d whole-module import%s of a removed module in an __init__.py"
             % (classes["init_imports_removed_module"]["imports"],
                "" if classes["init_imports_removed_module"]["imports"] == 1 else "s"),
             "%d undeclared dependenc%s among kept capabilities"
             % (classes["undeclared_dependencies"]["pairs"], "y" if classes["undeclared_dependencies"]["pairs"] == 1 else "ies"),
             "%d file%s no route brings into a candidate (%d of them named by kept code or tests)"
             % (classes["unreachable_resources"]["files"], "" if classes["unreachable_resources"]["files"] == 1 else "s",
                classes["unreachable_resources"]["named"])]
    source = ("the import table and the structure index" if shown["index"] == "read"
              else "the import table alone (no structure index: " + shown["index"] + ")")
    return "Scope check of this selection, from " + source + ": " + "; ".join(parts) + "."


def receipt(report, path=None, entries=RECEIPT_ENTRIES):
    """``report`` as an answer carries it: which sources it was made from, the counts of every
    class, and of each class that has something to say its first ``entries`` findings with what
    to do about them. ``left_out`` names the classes that were cut, and ``path`` the file that
    holds the whole report, when there is one. What the plan says itself (its selection, its
    digests) and the classes with nothing in them are left to the file: an answer is read by an
    agent, word by word."""
    if report.get("operation") != "scope_check" or "counts" not in report:
        return dict(report)
    brief = {key: report[key] for key in ("schema_version", "operation", "index")}
    if report["index"] != "read":
        brief["without_index"] = report["without_index"]
    brief["counts"], left = report["counts"], []
    for name in CLASSES:
        if not _says(report, name):
            continue
        value = report[name]
        if name == "unreachable_resources":
            # The ones to act on first: beside capabilities kept whole, then those kept code or kept tests name.
            files = sorted(value["files"], key=lambda item: ("kept_with" not in item, "named_by" not in item, item["path"]))
            brief[name] = {**value, "files": files[:entries]}
            left += [name] if len(files) > entries else []
        elif isinstance(value, list):
            # Of kept_uses_removed the findings that can refuse a Submit first, the guarded ones after them.
            listed = sorted(value, key=lambda item: bool(item.get("guarded"))) if name == "kept_uses_removed" else value
            brief[name] = listed[:entries]
            left += [name] if len(value) > entries else []
        else:
            brief[name] = value
    closing = report.get("closing")
    if isinstance(closing, dict):
        # Never the paths: ``carry`` is thousands of them on a large repository, and the file has them.
        closing = {key: value for key, value in closing.items() if key != "carry"}
        # Whole where it is short; of a long one the first names, and the file has them all (``left_out``).
        names, pins = closing.get("capabilities") or [], closing.get("locked") or []
        if isinstance(closing.get("needed"), dict):  # how many files and whose; the file has their names
            closing = {**closing, "needed": {key: len(value) if key == "beside" else value
                                             for key, value in closing["needed"].items() if key != "list"}}
        if len(names) > MAX_CLOSING:
            # The plan's own pins stand first in ``locked``: they are never what is cut.
            own = len(pins) - len(names)
            closing = {**closing, "capabilities": names[:MAX_CLOSING], "locked": [*pins[:own], *names[:MAX_CLOSING]],
                       "capabilities_count": len(names)}
            left.append("closing")
        brief["closing"] = closing
    return {**brief, "remedies": report["remedies"], "left_out": left, **({"path": str(path)} if path is not None else {})}


PLAN_REPORTS = "scope-checks"  # in a run's state directory: the whole report of each plan's check (report_path)
# What an answer says where the whole report of a plan's check was written nowhere (attach).
NO_STATE_ROOT = ("No state directory was named (state_root, --state-root), so the whole report was written nowhere: "
                 "it is written only into a state directory, which a job's sessions and checks are kept from. "
                 "This answer lists the first findings of each class, and left_out names the classes that hold more.")
STATE_ROOT_IN_REPOSITORY = ("The state directory lies in the repository and outside its .nanolize directory, so the "
                            "whole report was written nowhere: a file there would be a file of the next plan. Name "
                            "a state directory outside the repository.")


def report_path(state_root, plan):
    """Where the whole report of ``plan``'s check is written: in the state directory ``state_root``, as
    ``scope-checks/<the first 16 hex digits of the plan's digest>.json`` (the digest a baseline
    binds its plan by, capability_verification.plan_digest: of the plan without what an interface
    attached beside it). One plan has one file there; planned again, it is written again.

    Not beside the plan file. The report names files, lines and names of the original, the kept
    tests that name a resource among them, and the hints: a job's sessions and the code its
    checks run are kept from a state directory (codex_boundary.state_paths names this directory)
    and from nothing else that a host writes, the directory of its plans included. A session is
    kept from what is there when it starts: a review makes this directory when it starts
    (execution_server.start_execution_review), so it is there before any of its jobs' sessions."""
    from .capability_verification import plan_digest
    return Path(state_root).expanduser().resolve() / PLAN_REPORTS / (plan_digest(plan)[:16] + ".json")


def _why(error):
    """Why something failed, in words that name no place of this machine where that can be
    helped: the text of an OSError names the path it failed on, so of one the type and what the
    system said of it; of a command that failed or did not end, the program and how; of any
    other error the type and its text (which is this package's own where the check raised it)."""
    import subprocess
    if isinstance(error, OSError):
        return type(error).__name__ + (": " + error.strerror if isinstance(error.strerror, str) else "")
    if isinstance(error, (subprocess.TimeoutExpired, subprocess.CalledProcessError)):
        # The text of these holds the whole command, with the repository's path among its words.
        command = error.cmd if isinstance(error.cmd, (list, tuple)) else str(error.cmd).split()
        program = PurePosixPath(str(command[0])).name if command else "a command"
        return type(error).__name__ + ": " + program + (
            " did not end within %s seconds" % error.timeout if isinstance(error, subprocess.TimeoutExpired)
            else " ended with status %s" % error.returncode)
    return type(error).__name__ + ": " + str(error)


def unavailable(error):
    """What stands in a report's place when the check could not be made: why (_why), and nothing else."""
    return {"schema_version": SCHEMA, "operation": "scope_check", "status": "unavailable", "reason": _why(error)[:MAX_REASON]}


def checked(path, plan, index_path=None, *, state_root=None, snapshot=None):
    """check_scope for a caller that goes on whatever the check says: the report, or what stands
    in its place when it could not be made (unavailable). The check stands beside a plan, a
    review and a submission; none of them fails for it, whatever went wrong in it, and each says
    that it is not there."""
    return located(path, plan, index_path, state_root=state_root, snapshot=snapshot)[0]


def located(path, plan, index_path=None, *, state_root=None, snapshot=None):
    """checked, and the index the report was made with: (the report or what stands in its place,
    the path of the index that was read or None). For a review, whose submissions are checked
    with the index its first check found in the store."""
    read = []
    try:
        report = check_scope(path, plan, index_path, state_root=state_root, read=read, snapshot=snapshot)
    except Exception as error:  # whatever it was: the plan, the review or the submission goes on, and says so
        return unavailable(error), None
    return report, read[0] if read else None


def attach(path, plan, state_root=None, *, snapshot=None):
    """What the plan tool and the plan command put beside ``plan`` under ``scope_check``: a receipt
    of the report (receipt), made with the index of ``state_root``'s store when one is current.
    With ``state_root`` (the run's state directory) the whole report is written there
    (report_path) and the receipt names that file (``path``). Without one nothing is written and
    the receipt says so (``not_written``); so it does for a state directory that lies in the
    repository outside its .nanolize directory, where a file would be a file of the next plan.
    ``left_out`` names the classes that hold more than the receipt lists either way. Where the
    plan itself was written to plays no part: the directory of a plan file is one a job's
    sessions can read. ``snapshot``: the snapshot the plan was just made from, where the caller
    has it (check_scope).

    Planning never fails for the check: a check that cannot be made is said in its place
    (``status`` "unavailable", with the reason), and the plan stands; a report that could not be
    written is said beside its receipt (``not_written``, with why)."""
    report = checked(path, plan, state_root=state_root, snapshot=snapshot)
    if "counts" not in report:
        return receipt(report)  # of what stands in a report's place, that itself
    if state_root is None:
        return {**receipt(report), "not_written": NO_STATE_ROOT}
    from .records import write_json
    try:
        destination, root = report_path(state_root, plan), Path(path).expanduser().resolve()
        if destination.is_relative_to(root) and not destination.is_relative_to(root / ".nanolize"):
            return {**receipt(report), "not_written": STATE_ROOT_IN_REPOSITORY}
        write_json(destination, report)
    # The place cannot be written, is no place (a loop of links), or the plan or the report holds what no record can.
    except (OSError, RuntimeError, ValueError) as error:
        return {**receipt(report), "not_written": _why(error)[:MAX_TEXT]}
    return receipt(report, destination)


# --- the readiness audits and the refusal at Submit -----------------------------------------------------------

def _audit(audit, advisory):
    """A readiness audit as the report holds it: its status, whether a submission is refused for
    it (a controller job is refused only for what fails for certain), and its issues by code,
    with the check and the capabilities each names."""
    from .execution_readiness import CERTAIN_FAILURES
    issues = [{"code": issue["code"], **{key: issue[key] for key in ("check", "capabilities") if key in issue}}
              for issue in audit["issues"]]
    return {"status": audit["status"], "issues": issues, "notes": len(audit.get("notes", ())),
            "refuses_submission": any(not advisory or issue["code"] in CERTAIN_FAILURES for issue in issues)}


def _draft_marked(found):
    """``found`` (the class ``readiness``) with the draft job's audit marked where its ``blocked``
    is what a pair expects of a job that designs no tests (execution_readiness.expected_of_draft):
    ``expected`` names it (DRAFT_EXPECTED). Nothing else of the audit changes: its status and its
    issues are the audit's own, and a submission is refused for what it was refused for."""
    from .execution_readiness import DRAFT_EXPECTED, expected_of_draft
    if expected_of_draft(found.get("draft"), found.get("main")):
        found["draft"] = {**found["draft"], "expected": DRAFT_EXPECTED}
    return found


def audited(main, draft=None, advisory=True):
    """The class ``readiness`` from audits already made (execution_readiness): the main job's, and
    the draft job's when the submission is two jobs."""
    return _draft_marked({"status": "run", "main": _audit(main, advisory),
                          **({"draft": _audit(draft, True)} if draft else {})})


def readiness(root, plan, check_validation=None, advisory=True, refusals=(), draft=True, trial=None):
    """The class ``readiness``: the job readiness audit of ``plan`` as a submission makes it for
    its main job (with the job's leaf test policy ``check_validation``; ``advisory`` for a
    controller job) and as it makes it for the draft job of a pair (no policy: a draft job
    designs no test). An audit that cannot be made is said in its place. ``draft``: whether a
    submission makes a draft job at all; for a review of one job the class holds the main job's
    audit alone, as the class of a single job's own record does (audited). Before, such a
    review's receipt said ``draft: blocked`` of a job nobody makes, which read as a problem.

    ``refusals``: the sentences a Submit of ``plan`` is refused with whatever its audit says
    (execution.submission_refusals: the review's settings leave the test design or the
    performance measurement without what it needs). The main job's audit then says that a
    submission is refused and carries them (``refusals``), also where the audit itself is ready
    or could not be made; the draft job's is as it was, since it is the Submit that is refused.

    ``trial``: what the latest trial of this commit found (check_trial.latest). The audit reads
    the checkout and runs nothing. A check whose inputs the capture of a job's baseline would
    refuse once the recipes have run (a link the build leaves among the files a command names:
    check_trial.prepared_inputs), and a check that changes the tree it runs in
    (check_trial.tree_changes), are ready there and end the job in its first capture. So each
    check the trial names for either is an issue of the main job's audit
    (check_trial.readiness_issues), and that audit is not ``ready`` while such a finding stands.
    No Submit is refused for it by this: the audit a submission makes reads the checkout too, and
    the receipt says it among its warnings."""
    from .execution_readiness import audit_execution_readiness
    from .leaf_test_validity import exempted
    found = {"status": "run"}
    for job, policy, lenient in (("main", check_validation, advisory), *((("draft", None, True),) if draft else ())):
        try:
            found[job] = _audit(audit_execution_readiness(root, plan, require_behavior_checks=True,
                                                          exempted=exempted(policy), policy=policy), lenient)
        except Exception as error:  # whatever it was: the review starts, and the class says the audit is not there
            found[job] = {"status": "unavailable", "issues": [], "notes": 0, "refuses_submission": False,
                          "reason": type(error).__name__}
    if refusals:
        found["main"] = {**found["main"], "refuses_submission": True, "refusals": list(refusals)}
    from .check_trial import readiness_issues
    tried = readiness_issues(trial)
    if tried:
        found["main"] = {**found["main"], "status": "blocked", "issues": [*found["main"]["issues"], *tried]}
    return _draft_marked(found)


def with_readiness(report, audits):
    """``report`` with the class ``readiness`` filled from ``audits`` (readiness) and its counts made again."""
    if report.get("operation") != "scope_check" or "counts" not in report:
        return report
    filled = {**report, "readiness": audits}
    filled["counts"] = _counts(filled)
    filled["remedies"] = _remedies(filled)
    return filled


JOB_RECORD = "scope-check.json"  # in a job's directory and in a review's: the check as it was made there

# Whether a job had a structure index, as its delivery says it (structure_index).
STRUCTURE_INDEX_STATES = ("bound", "unbound", "none", "unknown")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def structure_index(manifest, record=None):
    """Whether the job of ``manifest`` had a structure index, from what the job itself holds and
    from nothing a host says: {"state": one of STRUCTURE_INDEX_STATES, "reason": a code or None}.

    ``bound``: the manifest carries the block a bind writes (schema 2, the bind's provider): what
    a job reads of the original's structure, it reads for such a manifest alone (job_structure).
    Otherwise ``record`` decides, the job's own record of the scope check that its submission
    made (JOB_RECORD in the job's directory: {"report": ...}):
    ``unbound`` where that check read an index and the manifest carries no block. ``reason`` is
    "bind_missing" where the manifest could have been bound (the class of that name holds), else
    the reason a bind gives for refusing (bind_missing's ``state``: understanding.NEXT_STEPS);
    ``none`` where that check read no index. ``reason`` is None where the review had read none
    (a submission is then checked without one, whether the store held no index or one the review
    could not use: the review's own record says which), else why the index the review had read
    could no longer be used at the Submit (the report's ``index``: index_state's reasons);
    ``unknown`` where the manifest carries no block and the job holds no such record (its review
    asked for no check, or an earlier version made the job), reason None, or the record is of a
    check that could not be made, reason "scope_check_unavailable". Nothing then says whether an
    index was built, so nothing is said: a delivery leaves the key out of its result.

    States and codes alone: no path, no file name and no finding of the record."""
    def code(value):
        return value if isinstance(value, str) and _CODE.fullmatch(value) else None

    block = manifest.get("understanding") if isinstance(manifest, dict) else None
    if (isinstance(block, dict) and block.get("schema_version") == 2
            and block.get("provider") == understanding.PROVIDER):
        return {"state": "bound", "reason": None}
    report = record.get("report") if isinstance(record, dict) else None
    if not isinstance(report, dict):
        return {"state": "unknown", "reason": None}
    if report.get("operation") != "scope_check" or "counts" not in report or not isinstance(report.get("index"), str):
        return {"state": "unknown", "reason": "scope_check_unavailable" if report.get("status") == "unavailable" else None}
    if report["index"] == "read":
        missing = report.get("bind_missing") if isinstance(report.get("bind_missing"), dict) else {}
        return {"state": "unbound", "reason": "bind_missing" if missing.get("holds") is True else code(missing.get("state"))}
    return {"state": "none", "reason": None if report["index"] == "none" else code(report["index"])}


def review_setting(value):
    """The scope check a review asks its controller for: None (no check), or {"mode": REPORT or
    BLOCK, "index": the structure index's path or None}. Anything else is a ValueError."""
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"mode", "index"}
            or not (value["index"] is None or isinstance(value["index"], str) and value["index"])):
        raise ValueError("scope_check names a mode (report or block) and the structure index's path or null")
    return {"mode": enforcement(value["mode"]), "index": value["index"]}


def started_anyway(record):
    """One sentence, in counts and without a file, for the events of a job that started although
    the scope check holds something against its selection, or although the check could not be
    made for it (``record``: decide's, with its report; ``decision`` reported, waived or
    unavailable)."""
    if record["decision"] == "unavailable":
        return "The scope check could not be made for this selection, so nothing was refused for it."
    held = "; ".join(blocking(record["report"]))
    if record["decision"] == "waived":
        return ("The scope check holds against this selection: " + held + ". The submission carried a written "
                "reason, which is kept with the job, and the job starts as selected.")
    return ("The scope check holds against this selection: " + held + ". The check only reports for now, so "
            "nothing was refused; the findings are kept with the job.")


def enforcement(value):
    """The switch as a review holds it: REPORT or BLOCK; anything else is a ValueError."""
    if value not in (REPORT, BLOCK):
        raise ValueError("scope_check must be report or block")
    return value


def written_reason(value):
    """The written reason a submission carries, or None: text of at most MAX_REASON characters that says something."""
    if value is None:
        return None
    text = value.strip() if isinstance(value, str) else ""  # measured as it is kept: without the space around it
    if not text or len(text) > MAX_REASON:
        raise ValueError("scope_reason must be text of at most %d characters that says why the job should start" % MAX_REASON)
    return text


def decide(report, mode, reason=None):
    """What a submission does with ``report`` under the switch ``mode``: the record a job keeps
    ({"mode", "blocking", "decision", "reason"?}), or ScopeBlocked. ``decision`` is "clear" (no
    BLOCKING class holds), "reported" (one holds and the switch only reports), "waived" (one
    holds, the switch blocks and the submission carries a written reason) or "unavailable" (the
    check could not be made: nothing is refused for a check that is not there)."""
    reason = written_reason(reason)
    record = {"mode": enforcement(mode), **({"reason": reason} if reason is not None else {})}
    if report.get("operation") != "scope_check" or "counts" not in report:
        return {**record, "blocking": [], "decision": "unavailable"}
    held = [name for name in BLOCKING if _holds(report, name)]
    if held and mode == BLOCK and reason is None:
        raise ScopeBlocked(report)
    return {**record, "blocking": held, "decision": "clear" if not held else "waived" if mode == BLOCK else "reported"}


# --- delivery -----------------------------------------------------------------------------------------------------

def scope_drift(plan, files):
    """The files of a delivered candidate (``files``: its paths, without what the verifier itself
    keeps in every candidate) that the selection left out: files of the original that only removed
    capabilities own and the manifest does not carry, found again at the same path. A repair that
    brings such a file back has widened the scope the owner chose. {"files": the paths,
    "capabilities": {removed capability: how many of its files}}, or None when there is none. Only
    paths are compared: a removed file written again under another name is not found."""
    try:
        scope = _plan_scope(plan)
    except ValueError:
        return None
    back = sorted(scope["absent"] & set(files))
    if not back:
        return None
    capabilities = {}
    for name in back:
        for key in scope["owners"].get(name, []):
            capabilities[key] = capabilities.get(key, 0) + 1
    return {"files": back, "capabilities": dict(sorted(capabilities.items()))}
