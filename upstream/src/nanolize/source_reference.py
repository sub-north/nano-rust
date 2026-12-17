# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original source an author may read while it writes.

Every author call is lent the original's files of what it is for: the capabilities of its scope or
request (the whole selection where it names none), the capabilities those declare as dependencies,
and the ancestors of both in the capability graph, where a hook that a capability fills in may be
defined. The files are in the workspace's control directory only while the author runs, read-only,
never part of a candidate; an index beside them says what they are (INDEX). It is the same for the
first implementation, a repair, an optimization and a review, in the job's own workspace, in an
implementation workspace and for a member of a group: what a call is lent is decided where its
author process starts (provide), from what the workspace says the call is for, and by nothing a
controller or a feedback could ask for.

What is never lent, checked when the files are chosen (describe) and again for each file that is
copied (provide):

- a file outside the original's size measurement, which counts its source and configuration: no
  test, fixture, document, launcher file or history;
- a test module that a check runs by name, which is production source by its name and the check's
  test file all the same (the seal's ``frozen_test_modules``);
- a path of the sealed protected list (``protected_files``): what the verifier puts into every
  candidate itself, the files its checks read among them;
- a link, and a file that other tools run or obey (rewrite.acted_on: an agent's instructions would
  steer the author that reads them).

One kind of file is lent although it is on the protected list and outside the measurement: a file
the job keeps as the original's (the manifest's ``carry``; carried). It is production code of the
original that every candidate holds unchanged, beside code an author writes against it. Before,
such a file was a path to its neighbours and, for a Python file, the names it binds: an author
had to match the signatures of code it could not read, and a kept file's own imports from the
rewritten code were told to nobody. A call is lent the kept files of its capabilities (its own,
their dependencies, the ancestors) and those that the original files of its own capabilities
import or are imported by (the plan's ``file_imports``), and its index says which they are
(``carried_files``): there to read, never to write.

Two texts of the lent files are copied. The first is the examples of a docstring that a check of
the original runs as a doctest (docstring_examples). A candidate passes such a check only with the
original's examples, so the index names, for the files a call is lent, the objects whose docstring
a check runs (``docstring_examples``), from the first call on. The second is a docstring that the
original's own code reads when it runs, to print it as help or to parse its options out of it,
with the string constants that code joins to it (docstring_examples.read_at_run_time). What the
program shows its users is their wording, so the index names them too
(``docstrings_read_at_run_time``), with the lent files that read them, where a file of a kept
capability reads them: a docstring that only code outside the selection reads (a capability
left out, a script that builds the documentation) is shown by nothing the job keeps and stays
the author's to write or leave out. Nothing checks the second by itself: the author is told,
and the checks that compare what the program prints decide.

That filter is all that stands between an author and the verifier's tests, so nothing else names a
file: no feedback, no request and no parameter of a tool.

A capability's files are its original source files and the resource files that go with them
(resources): a man page, a template or a data file that the capability reads or installs is no
source file, so no capability's paths can name it, and yet a check may compare it byte for byte.
A resource file is lent where it lies beside source that an author writes (written): beside
capabilities the job keeps whole as the original's alone it is the original's as their code is,
in every candidate where the manifest carries it and in none where it does not, and no call of
any kind is lent it. Before, a call was lent the tables beside a kept-whole capability it
depends on or stands under, and a call for the whole selection those of every kept capability:
which calls a job makes then decided whether a candidate could hold such a file, while the scope
baseline's tree, built once, left it out.

A call is lent at most MAX_FILES files and MAX_BYTES bytes. The files of the capabilities a repair
has failed checks for come first, then the call's own, then those of the dependencies and of the
ancestors, then the resources; what a limit cut is counted in the index and named in the record.

A group of capabilities that is too large for one call is written in parts, one call each
(scopes.partition), and the parts are its original files, divided. Each such call is lent the
whole group's files, since a part is written against the others, and its index names the ones
that are its own (``part``): what they implement is this call's to write, the rest another
call's. Before, no call was told which files were its part, and the first one wrote them all.

In a job whose manifest was bound to a structure index the index says two things more of the
lent code of the call's own capabilities (structure, from job_structure's record of the
original's references): the original files that code refers to and that the call is not lent
(``not_lent``, with the line of each reference and whether the job keeps the file), and the
names of that code that other kept capabilities use (``relied_on``). Both are only said. No file
is lent for either: more lent files are more of the original in what an author writes. In a
measured run kept code used a module of a capability that was left out, and no author was lent
that module or told of it. A job whose manifest has no block is told neither, and its index is
what it was.

A job in parallel mode writes all its scopes in one group, or in two, whatever they build on: a
first draft of such a group is written without a sight of what the other authors of the group
write, each reading the original. The index of such a call says which lent files that concerns
(``unseen``, from the plan's import table and what its C and C++ files include): the files of
its own scope that files of the scopes written at the same time import or include, whose
declarations stay the original's, and the files of scopes its workspace holds nothing of yet
that its own files import or include, which it writes against as the original has them. Before,
an author of such a group was told that other scopes are written at the same time and nothing of
which files meet: a header and the file that includes it could be two authors' work with nothing
said to either. The call's brief names the scopes of its group (``written_beside``, which only
a job in parallel mode gives, to a first draft that another scope is written beside): a job
without that mode, a call alone, a repair and a session of a fixed job are told nothing of it,
and their index is what it was.

- scope: the capabilities a call is lent the files of.
- describe: the files, as the index names them.
- unseen: what the index says of files that are written without a sight of each other.
- structure: what the index of a bound job says of the files that were not lent and of the names others use.
- provide: put them in place before the author starts, with the index, and record that it was done.
- withdraw: check that the author left them unchanged and remove them again.
- close: add to the record what is known when the call has ended (how many files it opened).
- granted: what a job lent, call by call, for its delivery report.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
import uuid
from pathlib import Path

from . import prompts
from .records import read_object
from .runners import REFERENCE as DIRECTORY  # in an authoring workspace, while an author runs: .nanolize-rewrite/reference


INDEX = DIRECTORY + ".json"                 # beside it: what the directory holds, as the author reads it
RECORDS = "source-reference"                # in the job directory: one record for each call that was lent files
SEALED = "rewrite-state.json"               # in the job directory: the seal's protected paths and frozen test modules
SESSION = "scope.json"                      # in the control directory: the scope of one session of a call written scope by scope
MAX_FILES = 400
MAX_BYTES = 32 * 1024 * 1024
MAX_RESOURCES = 100  # resource files among them, after the source files
MAX_CONFIGURATION = 40  # files of the verifier's build configuration among them, before every other file
MAX_OMITTED = 50     # files a limit cut that a record names; it counts them all
# Objects an index names whose docstring examples a check runs, and as many again (objects and constants)
# for the docstrings the original's own code reads; it counts the rest of each.
MAX_DOCSTRINGS = 200
# Files in the lists of an index's unseen block, the most imported first; it counts the rest. The call's own
# files, which it is told to keep the declarations of, and the files of other scopes that it reads.
MAX_UNSEEN_OWN, MAX_UNSEEN = 40, 12
SCHEMA = 2           # of a record; the records of the setting that lent files to repairs alone were 1


# What a caller that still passes the setting of earlier versions is told (refuse_setting).
REMOVED = ("source_reference is no longer a setting: every author call may read the original source files it is "
           "lent (those of the capabilities it is for, of their declared dependencies and of their ancestors; never "
           "a test), so leave it out")


def refuse_setting(value):
    """The owner's setting of earlier versions ("on_failed_check", "never") chose whether a repair
    may read original files. There is one way now, so a value that is still passed is refused with
    the reason (ValueError), never taken for the default in silence."""
    if value is not None:
        raise ValueError(REMOVED)


def _inside(path):
    """A relative path that stays inside the tree."""
    return (isinstance(path, str) and bool(Path(path).parts) and not Path(path).is_absolute()
            and ".." not in Path(path).parts)


def _kept(plan):
    return [name for name in plan.get("selection", {}).get("kept", []) if isinstance(name, str)]


def _names(value):
    """The strings of a list, in order and once each; nothing for anything else."""
    return list(dict.fromkeys(item for item in value if isinstance(item, str))) if isinstance(value, (list, tuple)) else []


def dependencies(plan, capabilities):
    """The capabilities that ``capabilities`` directly depend on (the reviewed manifest's depends_on), kept ones only."""
    kept = set(_kept(plan))
    wanted = set(capabilities)
    found = {name for node in plan.get("manifest", {}).get("capabilities", []) if node.get("id") in wanted
             for name in node.get("depends_on", [])}
    return sorted((found & kept) - wanted)


def ancestors(plan, capabilities):
    """The capabilities above ``capabilities`` in the reviewed manifest's tree (each one's parent, and
    the parent of that), kept ones only and none of ``capabilities`` themselves."""
    parents = {node.get("id"): node.get("parent") for node in plan.get("manifest", {}).get("capabilities", [])
               if isinstance(node, dict)}
    wanted, found = set(capabilities), set()
    for name in wanted:
        above = parents.get(name)
        while isinstance(above, str) and above not in found:  # a parent seen before was followed to the top
            found.add(above)
            above = parents.get(above)
    return sorted((found & set(_kept(plan))) - wanted)


def scope(plan, capabilities=None):
    """The capabilities whose original files a call for ``capabilities`` is lent: those, the kept
    capabilities they declare as dependencies, and the kept ancestors of both. ``capabilities``
    None: the call names none, and is for the whole selection."""
    kept = _kept(plan)
    if capabilities is None:
        return {"capabilities": sorted(kept), "dependencies": [], "ancestors": []}
    own = sorted(set(capabilities) & set(kept))
    needed = dependencies(plan, own)
    return {"capabilities": own, "dependencies": needed,
            "ancestors": [name for name in ancestors(plan, own + needed) if name not in needed]}


def failed_capabilities(failed_checks):
    """The capabilities a repair has failed checks for, whose files come first among the ones it is
    lent: those of failed checks that name their capabilities (a check of the whole selection
    names none), and the capabilities that own the files of the docstrings a failed check runs as
    doctests and lost (``docstring_capabilities``, repair_policy), whatever that check declares.
    The repair is told to copy those docstrings' examples from the original file, so that file
    has to be among the ones it is lent, also where its request names other capabilities."""
    return sorted({name for check in failed_checks or [] if isinstance(check, dict) and not check.get("global_obligation")
                   for name in _names(check.get("capabilities"))}
                  | docstring_capabilities(failed_checks))


def docstring_capabilities(failed_checks):
    """The capabilities that own the files of the docstring examples ``failed_checks`` lost."""
    return {name for check in failed_checks or [] if isinstance(check, dict)
            for name in _names(check.get("docstring_capabilities"))}


def beside(plan):
    """{resource file: the capabilities whose source it lies beside}, in the order of the paths:
    the original's files the size measurement counts as configuration (no source suffix: a manual
    page, a template, a data file), each with every capability that has source in the nearest
    directory above it that holds production source. That directory is the file's own, or one
    above it where the directories between hold no production source of their own
    (``pkg/templates/`` beside ``pkg/render.py``).

    Which capability reads a file cannot be read from the file, so the place stands for it. That
    hands a file to every capability with source in its directory, which is more than its one
    reader and still only what the measurement counts. Never handed out this way, and so not
    here: a file at the top of the repository (the project's own configuration, which no single
    capability reads), a file in a directory whose name starts with a dot, a file other tools run
    or obey (rewrite.acted_on), and a file with no production source in any directory above it.

    The one place of the rule, for everything that asks who a resource file goes with: what a
    call is lent (resources), what a tree without the removed capabilities leaves out
    (scope_baseline), what no route brings into a candidate (scope_check). Nothing is cut here."""
    from .rewrite import acted_on

    owners = {}
    for node in plan.get("capabilities", []):
        for path in node.get("files", []):
            if _inside(path):
                owners.setdefault(Path(path).parent.as_posix(), set()).add(node.get("id"))
    found = {}
    for path, entry in sorted(plan.get("size_measurement", {}).get("inventory", {}).items()):
        parts = Path(path).parts if _inside(path) else ()
        if (len(parts) < 2 or not isinstance(entry, dict) or entry.get("category") != "configuration"
                or any(part.startswith(".") for part in parts) or acted_on(path)):
            continue
        home = next((folder.as_posix() for folder in Path(path).parents if folder.as_posix() in owners), None)
        if home is not None:
            found[path] = set(owners[home])
    return found


def resources(plan, capabilities):
    """The original's resource files that go with ``capabilities``: the files that lie beside the
    source of one of them (beside, which says what that means and which files are never handed
    out). At most MAX_RESOURCES, first by path."""
    wanted = set(capabilities)
    return [path for path, near in beside(plan).items() if near & wanted][:MAX_RESOURCES]


def written(plan, capabilities):
    """Those of ``capabilities`` that an author writes: every one that the job does not keep whole
    as the original's (scope_baseline.kept_whole: no scope holds such a capability and no call
    is made for it). Where a plan cannot say which those are, all of them."""
    from .scope_baseline import kept_whole
    try:
        whole = kept_whole(plan)
    except (KeyError, TypeError, AttributeError):
        whole = set()
    return [name for name in capabilities if name not in whole]


def lent(plan, withheld=()):
    """The resource files that the calls a job of ``plan`` makes for its first implementation are
    lent, as a set: for each scope of the plan's partition (scopes.partition: the calls an author
    is asked for, one a scope or a part), what the index of that call names under ``resources``
    (describe, which is what a call is given). ``withheld``: the files the seal keeps from every
    author, where the caller knows them.

    A call is lent the resource files beside its capabilities, beside the kept capabilities they
    depend on and beside their ancestors, where an author writes the capability (written); all
    of them share one bound (MAX_RESOURCES, first by path), and a call that is lent more than
    MAX_FILES files loses resource files first. So where a file lies does not say that the
    first implementation's author gets it: one beyond a bound is lent to none of these calls.
    A repair that names fewer capabilities has room for other files, and a call's bytes and the
    seal's test modules are not counted here, so this is no rule for what a candidate can hold:
    the tree of a scope baseline is made by the place alone (scope_baseline.kept_alone), and
    this answers for what a scope check names beforehand as beyond a call's room.
    (Before: each capability by itself up to the bound, which named files that no call of a
    scope of several capabilities is lent.)"""
    from .scopes import partition

    seal, found, asked = {"protected_files": sorted(withheld), "frozen_test_modules": []}, set(), set()
    try:
        scopes = partition(plan)
    except (KeyError, TypeError, AttributeError, ValueError):
        # A plan that cannot say its calls (it holds no measurement of its source): what lies beside source an
        # author writes is taken as lent, which is the place's answer and keeps such a file where it is.
        authored = set(written(plan, _names((plan.get("selection") or {}).get("kept"))))
        return {path for path, owners in beside(plan).items() if owners & authored and path not in set(withheld)}
    for item in scopes:
        names = tuple(item.get("capabilities") or ())
        if names in asked:
            continue  # the parts of one group are lent the same files
        asked.add(names)
        index = describe(plan, list(names), sealed=seal, scope=item.get("id"))
        found.update((index or {}).get("resources") or ())
    return found


def sealed(job_dir):
    """What the job's seal keeps from every author, as it recorded it (SEALED): the protected paths
    and the test modules a check runs by name. None when the record cannot be read: nothing is
    lent then, since nothing says what must not be."""
    state = read_object(Path(job_dir) / SEALED, None)
    if not isinstance(state, dict) or not isinstance(state.get("protected_files"), list):
        return None
    return {"protected_files": _names(state["protected_files"]),
            "frozen_test_modules": _names(state.get("frozen_test_modules") or [])}


def _withheld(sealed):
    """The paths the seal keeps from every author (sealed), as one set."""
    return set(sealed["protected_files"]) | set(sealed["frozen_test_modules"])


def lendable(path, counted, withheld):
    """Whether the original's file ``path`` may be lent at all: the size measurement counts it
    (``counted``: its inventory), it is neither a test module a check runs by name nor a path of
    the sealed protected list (``withheld``: both, _withheld), and no other tool runs or obeys it."""
    from .rewrite import acted_on

    return _inside(path) and path in counted and path not in withheld and not acted_on(path)


def carried(plan, chosen, *, sealed):
    """The kept files (the manifest's ``carry``) a call for the capabilities ``chosen`` (scope's
    answer) is lent, sorted: those that a capability of the call owns (its own, a dependency, an
    ancestor), and those that an original file of the call's own capabilities imports or that
    import one (the plan's ``file_imports``: static, the original's Python imports). The first
    are the kept code the call's capabilities are made of or build on; the second are the joins,
    where the kept file calls what this call writes or this call's code calls the kept file.

    Only a file the plan's measurement records as carried, so the original's file at that path
    is the one the plan was made from (provide holds it against the recorded digest), and never a
    test module a check runs by name, a path outside the tree or a file other tools run or obey
    (rewrite.acted_on). [] for a manifest that keeps none."""
    from .capabilities import carried_paths
    from .rewrite import acted_on

    excluded = (plan.get("size_measurement") or {}).get("excluded_files") or {}
    kept_out = set(sealed["frozen_test_modules"])
    listed = [path for path in carried_paths(plan)  # of this selection: a kept file that was left out is in no candidate
              if _inside(path) and path not in kept_out and not acted_on(path)
              and isinstance(excluded.get(path), dict) and excluded[path].get("category") == "carried"]
    if not listed:
        return []
    owned = {}
    for node in plan.get("capabilities", []):
        owned.setdefault(node.get("id"), set()).update(_names(node.get("files")))
    own = {path for name in chosen["capabilities"] for path in owned.get(name, ())}
    near = own | {path for name in (*chosen["dependencies"], *chosen["ancestors"]) for path in owned.get(name, ())}
    table = plan.get("file_imports") if isinstance(plan.get("file_imports"), dict) else {}
    return sorted(path for path in listed if path in near or own & set(_names(table.get(path)))
                  or any(path in _names(table.get(name)) for name in own))


def build_configuration(plan, *, sealed):
    """The verifier's build configuration that every call is lent to read: the files of the seal's
    protected list that the plan's measurement records as the verifier's configuration of an
    ecosystem the original declares (``verifier_configuration``) and that the ecosystem's table
    lends (ecosystems.lent_to_authors: a Node project's package.json and tsconfig*.json; never a
    lock file or a test runner's own configuration). An author does not write them and has to
    know what they say: the module type, the entry points, the compiler's options, the
    dependencies. Nearest the root first, MAX_CONFIGURATION at most; [] for a project that has
    none, a Python one among them. Never a path outside the tree or a file other tools run or obey."""
    from . import ecosystems
    from .rewrite import acted_on

    excluded = (plan.get("size_measurement") or {}).get("excluded_files") or {}
    found = [path for path in sealed["protected_files"]
             if _inside(path) and not acted_on(path) and ecosystems.lent_to_authors(path) is not None
             and isinstance(excluded.get(path), dict) and excluded[path].get("category") == "verifier_configuration"]
    return sorted(found, key=lambda path: (path.count("/"), path))[:MAX_CONFIGURATION]


def listing(plan, capabilities=None, *, sealed, first=()):
    """The capabilities a call for ``capabilities`` is lent the files of (scope) and those files, in
    the order in which a limit keeps them: the files of ``first`` (capabilities among them, the ones
    a repair has failed checks for), of the call's own capabilities, of their dependencies, of the
    ancestors, each group by path, and then the resource files beside those of them that an author
    writes (resources, written: never one that lies beside capabilities kept whole alone, in a
    call of any kind). Only files that may be lent (lendable, under the seal's lists ``sealed``).
    Returns (scope, source files, resource files)."""
    chosen = scope(plan, capabilities)
    counted, kept_out, owned = set(plan.get("size_measurement", {}).get("inventory", {})), _withheld(sealed), {}
    for node in plan.get("capabilities", []):
        owned.setdefault(node.get("id"), []).extend(path for path in _names(node.get("files"))
                                                    if lendable(path, counted, kept_out))
    everything = [*chosen["capabilities"], *chosen["dependencies"], *chosen["ancestors"]]
    heading = [name for name in sorted(set(first)) if name in set(everything)]
    files = list(dict.fromkeys(path for group in (heading, chosen["capabilities"], chosen["dependencies"], chosen["ancestors"])
                               for name in group for path in sorted(owned.get(name, []))))
    beside = [path for path in resources(plan, written(plan, everything))
              if path not in set(files) and lendable(path, counted, kept_out)]
    return chosen, files, beside


def part(plan, scope_id, files):
    """What the index of a call for the scope ``scope_id`` says of its part, when that scope is one
    part of a group cut into parts (scopes.partition): which part it is and which of the lent
    ``files`` are its own, with the words on what that means. None for any other call, and for a
    part none of whose files is lent. It is told to the call that writes the part's first draft
    (provide: asked's ``drafting``): the division is that draft's, and a repair, an optimization or
    a review of the same scope reads and changes whichever file what it deals with lies in."""
    from .scopes import find

    try:
        found = find(plan, scope_id) if isinstance(scope_id, str) else None
    except (KeyError, TypeError, AttributeError):
        found = None
    if not found or not found.get("parts"):
        return None
    own = set(found["files"])
    mine = [path for path in files if path in own]
    return {"part": found["part"], "parts": found["parts"], "files": mine,
            "note": prompts.text("author.source_reference.part")} if mine else None


def describe(plan, capabilities=None, *, sealed, first=(), performance=False, scope=None):
    """What a call for ``capabilities`` (None: the whole selection) is lent, as its index names it:
    the directory, the capabilities (scope) and the original files that implement them, by their
    paths in the original, with the resource files beside them, which are also listed apart
    (``resources``), and the kept files the call is lent (carried), which come after the source
    and are also listed apart with the words on what they are (``carried_files``). Before them all
    stands the verifier's build configuration, which every call of a project that has one is lent
    (build_configuration), listed apart with its own words too (``build_configuration``). At most
    MAX_FILES, in listing's order: a long list loses resources before kept files, kept files
    before source and the ancestors' files before the call's own; ``omitted_files`` counts what was cut.
    None when there is nothing to read, or nothing says what must not be lent (``sealed`` None).
    ``performance``: the call is for performance (a repair for it, or an optimization of code whose
    benchmarks failed), which the words on how to use the
    files say. ``scope``: the scope the call names; for one part of a group cut into parts the
    index says which of the files are that part's (``part``)."""
    if sealed is None:
        return None
    chosen, files, beside = listing(plan, capabilities, sealed=sealed, first=first)
    if not files:
        return None
    kept = [path for path in carried(plan, chosen, sealed=sealed) if path not in set(files)]
    configuration = build_configuration(plan, sealed=sealed)
    listed = (configuration + files + kept + beside)[:MAX_FILES]
    lent = [path for path in beside if path in set(listed)]
    own = part(plan, scope, listed)
    held = [path for path in kept if path in set(listed)]
    total = len(configuration) + len(files) + len(kept) + len(beside)
    return {"directory": DIRECTORY, **chosen, "files": listed,
            **({"part": own} if own else {}),
            **({"resources": lent} if lent else {}),
            **({"carried_files": {"note": prompts.text("author.source_reference.carried_files"), "files": held}}
               if held else {}),
            **({"build_configuration": {"note": prompts.text("author.source_reference.build_configuration"),
                                        "files": configuration}} if configuration else {}),
            **({"omitted_files": total - MAX_FILES} if total > MAX_FILES else {}),
            "use": prompts.text("author.source_reference.use.performance") if performance
                   else prompts.text("author.source_reference.use")}


def _original(job_dir):
    """The baseline that the job captured of the original, or None where it cannot be read."""
    from . import verification
    try:
        return verification._load_baseline(Path(read_object(Path(job_dir) / "baseline-result.json", {})["original_baseline_path"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def docstring_examples(job_dir, files, original=None):
    """What the index says of the docstring examples the original's checks run as tests, for the lent
    ``files``: [{"file", "objects"}] with each file's objects by their qualified names
    ("(module)": the module's own docstring), at most MAX_DOCSTRINGS objects in all, and how many
    more there are. ([], 0) where the job's baseline cannot be read or pins none in these files.
    ``original``: that baseline, where the caller has read it already."""
    from .docstring_examples import pinned_objects
    original = _original(job_dir) if original is None else original
    if original is None:
        return [], 0
    pinned, listed, left = pinned_objects(original.get("results"), original.get("docstring_examples_possible")), [], MAX_DOCSTRINGS
    wanted = [name for name in sorted(files) if pinned.get(name)]
    for name in wanted:
        objects = [item or "(module)" for item in pinned[name]][:left]
        if objects:
            listed.append({"file": name, "objects": objects})
            left -= len(objects)
    return listed, sum(len(pinned[name]) for name in wanted) - (MAX_DOCSTRINGS - left)


def kept_files(plan):
    """The original's files of the capabilities that ``plan`` keeps, as the plan names them: the code
    of the selection, whatever a call is lent of it."""
    kept = set(_kept(plan))
    return {path for node in plan.get("capabilities", []) if isinstance(node, dict) and node.get("id") in kept
            for path in _names(node.get("files"))}


def docstrings_read_at_run_time(job_dir, files, original=None, kept=None):
    """What the index says of the docstrings that the original's own code reads when it runs and of
    the string constants it joins to them (docstring_examples.read_at_run_time, as the job's
    baseline keeps it), for the lent ``files``: [{"file", "objects", "constants", "read_in"}], one
    entry for each lent file that holds some, with its objects by their qualified names
    ("(module)": the module's own docstring), its constants by name and the lent files whose code
    reads them. A reading file that this call is not lent is not named: only the choice of the
    lent files decides which files of the original an author hears of. ``kept`` (kept_files) are
    the files of the capabilities the job keeps: an object or constant is named only where one
    of them reads it, since text that nothing of the selection shows to anybody is no behavior
    of what the author writes (None: any reader counts); an entry whose list of readers the
    baseline had to cut (its ``cut``) is named too, since nothing then says who reads it. At
    most MAX_DOCSTRINGS names in all, and
    how many more there are. ([], 0) where the baseline cannot be read, was captured before this
    was kept, or names nothing in these files. ``original``: as for docstring_examples."""
    original = _original(job_dir) if original is None else original
    recorded = original.get("docstrings_read_at_run_time") if isinstance(original, dict) else None
    lent, held = set(files), {}
    cut = set(_names(recorded.get("cut"))) if isinstance(recorded, dict) else set()
    for kind in ("objects", "constants"):
        found = recorded.get(kind) if isinstance(recorded, dict) else None
        for key, readers in sorted(found.items()) if isinstance(found, dict) else ():
            name, _, inner = key.partition("::") if isinstance(key, str) else ("", "", "")
            if name in lent and (inner or kind == "objects") and (
                    kept is None or key in cut or any(reader in kept for reader in _names(readers))):
                entry = held.setdefault(name, {"objects": [], "constants": [], "read_in": set()})
                entry[kind].append(inner or "(module)")
                entry["read_in"].update(reader for reader in _names(readers) if reader in lent)
    listed, left, named = [], MAX_DOCSTRINGS, 0
    for name in sorted(held):
        entry, kept = held[name], {}
        for kind in ("objects", "constants"):
            named += len(entry[kind])
            if entry[kind][:left]:
                kept[kind] = entry[kind][:left]
                left -= len(kept[kind])
        if kept:
            listed.append({"file": name, **kept, **({"read_in": sorted(entry["read_in"])} if entry["read_in"] else {})})
    return listed, named - (MAX_DOCSTRINGS - left)


def unseen(plan, scope_id, beside, lent, authoring):
    """What the index of a call that writes the first draft of the scope ``scope_id`` says of the
    files that it and other authors write without a sight of each other's work; None where there
    is nothing to say. ``beside``: the other scopes its call's group writes at the same time
    (ids; asked reads them from the call's brief, which names them in a job in parallel mode
    alone); ``lent``: the files the call was lent; ``authoring``: its workspace. provide asks it
    for a call with such scopes beside it, and for no other.

    From the plan's import table and what its C and C++ files include (``file_imports``,
    ``scopes.includes``), two lists, of lent files only, since an index names no file its call
    cannot open:

    - ``imported_by_them``: the files of the call's own scope that a file of a scope of ``beside``
      imports or includes. That scope's author writes at the same time and never sees what this
      call writes, so what those files declare stays as the original declares it. A file that
      only scopes written later import is not named: their authors find this call's file in
      their workspace;
    - ``imported_from_them``: the files of other scopes that a file of the call's own scope
      imports or includes, of a scope of ``beside`` or of one the workspace holds no file of: it
      is written at the same time or later, and the call writes against what the original's
      version declares. A scope of ``beside`` counts whatever the workspace holds of it: its
      author writes it now (also again, where a controller has two scopes written once more at
      the same time, and where an earlier author left a file at one of its paths), and what is
      there is not what the two drafts will meet. Before, the workspace was asked of such a scope
      too, and the two authors were told opposite things: the one nothing, the other that its
      readers write against the original.

    Whether a scope that is not of the group is written is asked of the scope and not of the
    file: it is written where a file, and no link, is at one of its original paths in the workspace. An author that merged
    two files of its scope or left one out wrote the scope all the same (in the last drafts of
    39 jobs, 22 lacked an original path of a written scope), and its work is there to read. So a
    file that a call of the same workspace left at another scope's path makes that scope count
    as written: the list is then shorter, never wrong about what the workspace holds.

    Files of languages whose imports no plan holds are in neither list. A list names the files
    that the most files import first (a header that twenty files include before one that one
    does), then by path: at most MAX_UNSEEN_OWN of the call's own (the author is told to keep
    what they declare, so it has to know which they are; on a Python plan of ten scopes the
    longest such list held 29) and MAX_UNSEEN of the others', and it counts the rest
    (``omitted_imported_by_them``, ``omitted_imported_from_them``)."""
    from .scopes import _scopes
    try:
        found = _scopes(plan)
    except (KeyError, TypeError, AttributeError):
        return None
    files = {scope["id"]: scope["files"] for scope in found}
    home = {path: name for name, paths in files.items() for path in paths}
    own, blind = set(files.get(scope_id, ())), {name for name in beside if name in files and name != scope_id}
    cut = plan.get("scopes") if isinstance(plan.get("scopes"), dict) else {}
    table = {}
    for rows in (plan.get("file_imports"), cut.get("includes")):
        for name, targets in (rows.items() if isinstance(rows, dict) else ()):
            table.setdefault(name, set()).update(_names(targets))
    written = {}

    def unwritten(name):
        if name not in written:
            def there(path):
                try:
                    place = Path(authoring) / path
                    return place.is_file() and not place.is_symlink()
                except OSError:
                    return False
            written[name] = any(there(path) for path in files[name])
        return not written[name]

    given, said = set(lent), {}
    for key, bound, pairs in (
            ("imported_by_them", MAX_UNSEEN_OWN, [(target, name) for name in sorted(table) if home.get(name) in blind
                                                  for target in table[name] & own & given]),
            ("imported_from_them", MAX_UNSEEN, [(target, name) for name in sorted(own & set(table))
                                                for target in table[name] & given
                                                if home.get(target, scope_id) != scope_id
                                                and (home[target] in blind or unwritten(home[target]))])):
        users = {}
        for target, name in pairs:
            users.setdefault(target, set()).add(name)
        listed = sorted(users, key=lambda target: (-len(users[target]), target))
        if listed:
            said[key] = listed[:bound]
        if len(listed) > bound:
            said["omitted_" + key] = len(listed) - bound
    return {"note": prompts.text("author.source_reference.unseen"), **said} if said else None


def structure(not_lent=(), more=0, relied_on=(), further=0):
    """What the index of a call's lent files says of the original's structure around them, in a job
    whose manifest was bound to a structure index: ``not_lent`` (the original files that the lent
    code of the call's own capabilities refers to and that the call is not lent:
    job_structure.not_lent's entries, and how many ``more`` there are) and ``relied_on`` (the names
    of that code that other kept capabilities use: job_structure.relied_on's entries, and how many
    names ``further``), each with the words on what it is and what to do with it. A key with
    nothing to say is absent, so {} where neither has."""
    said = {}
    if not_lent:
        said["not_lent"] = {"note": prompts.text("author.source_reference.not_lent"), "files": list(not_lent),
                            **({"omitted_files": more} if more else {})}
    if relied_on:
        said["relied_on"] = {"note": prompts.text("author.source_reference.relied_on"), "files": list(relied_on),
                             **({"omitted_names": further} if further else {})}
    return said


def _structure(config, plan, capabilities, lent, part=None, seal=None):
    """structure for the call that is lent the files ``lent`` for ``capabilities`` (its own, as its
    index names them), and what the call's record keeps of it; ({}, None) in a job whose manifest
    has no block, which reads nothing for it.

    The code that is the call's to write is the lent files of its own capabilities, and for a
    call that writes one part of a group (``part``: the index's) that part's files: the files of
    its dependencies and ancestors are lent to be read, and what they refer to is another call's
    concern. A file of the call's own capabilities that it is not lent (a limit cut it, which the
    index counts, or the seal withholds it) is its own all the same and is not named as one it
    was not given: the words on such a file say it is another call's to write, and a call for the
    whole selection has no other call beside it. ``seal`` (sealed): a file among its protected
    paths is in every candidate, whoever owns it, and a test module a check runs by name is named
    to no author. Nothing here fails the author call: what cannot be said is left out, and the
    call's record then names the error, so that a job that says nothing can be told from one
    that has nothing to say."""
    from . import job_structure
    if job_structure.bound(plan) is None:
        return {}, None
    try:
        found = job_structure.read(config, plan)
        wanted = set(capabilities)
        owned = {path for node in plan.get("capabilities", []) if isinstance(node, dict) and node.get("id") in wanted
                 for path in _names(node.get("files"))}
        own = set(part["files"]) if part else owned & set(lent)
        entries, more = job_structure.not_lent(found, plan, own, set(lent) | owned, (seal or {}).get("protected_files") or (),
                                               (seal or {}).get("frozen_test_modules") or ())
        names, further = job_structure.relied_on(found, plan, own, capabilities)
        said = structure(entries, more, names, further)
    except Exception as error:
        from .execution import WORKER_STOPS
        if isinstance(error, WORKER_STOPS):
            raise  # the job's own stop, raised wherever its worker is
        return {}, {"error": type(error).__name__}
    return said, {"import_table": found.get("import_table") is True, "binding_report": found.get("binding_report") is True,
                  "not_lent": len(entries) + more, "relied_on": sum(len(entry["names"]) for entry in names) + further}


def _text(data):
    """Whether the bytes of a kept file are text an author can read: UTF-8 without a NUL byte."""
    try:
        return b"\x00" not in data and data.decode("utf-8") is not None
    except UnicodeDecodeError:
        return False


def asked(authoring, session=False):
    """What the workspace ``authoring`` says the call that is about to start is for, as its control
    directory holds it: ``capabilities`` (None: the whole selection), ``first`` (the capabilities the
    call has failed checks or failed benchmarks for), ``performance`` (it is a call for performance:
    a repair for it, or an optimization of code whose benchmarks failed, each told the failed
    benchmarks), the scope it names, for its record (``scope``), and whether it writes the first
    draft of what it names (``drafting``: a part of a group is told as a part only then, see part).

    ``session``: the call is one session of a first implementation that the fixed pipeline writes
    scope by scope, and is for the scope the pipeline wrote before it started (SESSION). Any other
    call is for what its request names (the feedback's ``controller_request``, whose capabilities
    are its scope's where it names one), and for the whole selection where it has no request or
    the request names none. SESSION is no frozen input of the workspace, so it is read for a
    session alone: a file an author left under that name names nothing a later call is lent. The
    capabilities that own docstring examples a failed check lost are lent beside a request's own
    (failed_capabilities)."""
    control = Path(authoring) / ".nanolize-rewrite"
    feedback = read_object(control / "feedback.json", {})
    request = feedback.get("controller_request") if isinstance(feedback.get("controller_request"), dict) else {}
    failed = feedback.get("failed_obligations") if isinstance(feedback.get("failed_obligations"), list) else []
    measured = feedback.get("performance") if isinstance(feedback.get("performance"), dict) else {}
    slow = {name for item in measured.get("findings") or [] if isinstance(item, dict) for name in _names(item.get("capabilities"))}
    told = read_object(control / SESSION, {}) if session else request
    told_beside = (feedback.get("scope_brief") if isinstance(feedback.get("scope_brief"), dict) else {}).get("written_beside")
    named = _names(told.get("capabilities"))
    if named:
        named = sorted(set(named) | docstring_capabilities(failed))
    scope_id = told.get("scope")
    return {"capabilities": named or None, "first": sorted(set(failed_capabilities(failed)) | slow),
            # Findings a repair of behavior is told beside its failed checks (performance_evidence.counted_feedback)
            # put their capabilities first too, and make the call no repair for performance.
            "performance": bool(slow) and "counted" not in measured,
            "scope": scope_id if isinstance(scope_id, str) else None,
            # Whether the call writes the first draft of what it names: a session, or an implement request.
            "drafting": session or request.get("role") in (None, "implement"),
            # The other scopes that the group of a first draft writes at the same time, as its brief names them
            # (scopes.brief: written_beside, in a job in parallel mode alone): the index then names the files that
            # are written without a sight of each other (unseen). None for a session, which is written alone, and
            # for a repair, an optimization or a review, which start from a candidate that holds every scope's files.
            "beside": _names((told_beside if isinstance(told_beside, dict) else {}).get("scopes"))
                      if not session and request.get("role") in (None, "implement") else []}


def _remove(path):
    """Remove a file, a link or a whole directory, read-only as it may be."""
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if not path.exists():
        return
    path.chmod(stat.S_IRWXU)  # first, and each folder before the walk enters it: one made unreadable is still removed
    for base, dirs, names in os.walk(path):
        for name in dirs + names:
            inner = Path(base, name)
            if not inner.is_symlink():
                inner.chmod(stat.S_IRWXU)
    shutil.rmtree(path)


def _clear(directory):
    """Remove a reference directory, read-only as it is, and the index beside it, whatever an
    author made of either (the index is a file of the workspace: one an author replaced by a
    directory is removed like the file)."""
    _remove(Path(str(directory) + ".json"))
    _remove(directory)


def provide(config, authoring, *, mode=None, session=False):
    """Lend the author call that is about to start in ``authoring`` the original's files of what it
    is for (asked, describe): copied from the reviewed original into the workspace's control
    directory, read-only, with the index of what they are (INDEX). Returns the record withdraw
    checks against, or None when the call is lent nothing (no file of its capabilities may be
    lent, or the seal's record cannot be read). The job keeps one record for each call that was
    lent files (RECORDS): the capabilities, the files with the digest of each, what a limit cut,
    and, once the call has ended, how many of the files it opened (close); in a job whose manifest
    was bound to a structure index also what the index said of the original's structure
    (``structure``: _structure). ``mode``: the call's
    mode where its caller knows it, for the record. ``session``: the call is one session of a first
    implementation written scope by scope (asked)."""
    authoring = Path(authoring)
    directory, job_dir = authoring / DIRECTORY, Path(config["job_dir"])
    _clear(directory)  # what an interrupted call left behind is no input of this one
    seal, plan, call = sealed(job_dir), read_object(job_dir / "plan.json", {}), asked(authoring, session)
    # A first draft of a part that holds other capabilities whole is lent their files before the group's: it
    # alone writes them, and a group of more files than a call is lent would cut them from the end of the
    # list (the capabilities come in the order of their names).
    from .scopes import whole
    first = [*(whole(plan, call["scope"]) if plan and call["drafting"] and call["scope"] else ()), *call["first"]]
    named = describe(plan, call["capabilities"], sealed=seal, first=first, performance=call["performance"],
                     scope=call["scope"] if call["drafting"] else None) if plan and seal else None
    if named is None:
        return None
    kept_out = _withheld(seal)
    _, files, beside = listing(plan, call["capabilities"], sealed=seal, first=first)
    kept = [path for path in carried(plan, named, sealed=seal) if path not in set(files)]
    configuration = build_configuration(plan, sealed=seal)
    cut = (configuration + files + kept + beside)[MAX_FILES:]  # what MAX_FILES kept out, and below what MAX_BYTES does
    original = Path(config["root"])
    # Only what the frozen measurement of the original counts is handed out (its source and
    # configuration: no test, document or launcher file), and never what the seal keeps from an
    # author: each file is judged again here, whatever the list above holds. A kept file is handed
    # out as what that measurement records as carried, and only with the bytes it recorded.
    measured = config.get("size_measurement") or {}
    known, excluded = set(measured.get("inventory", {})), measured.get("excluded_files") or {}
    digests, total, limit = {}, 0, "files" if cut else None
    for position, name in enumerate(named["files"]):
        source = original / name if isinstance(name, str) else None
        entry = excluded.get(name) if (name in kept or name in configuration) and isinstance(excluded.get(name), dict) else None
        # A file of the verifier's build configuration is handed out as what the measurement records as that,
        # like a kept file: only with the bytes it recorded.
        recorded = "verifier_configuration" if name in configuration else "carried"
        # Nor a link, nor a file a linked directory leads to: only the file that lies at this path itself.
        if (source is None or not (name in known and lendable(name, known, kept_out)
                                   or entry is not None and entry.get("category") == recorded)
                or source.is_symlink() or not source.is_file()
                or os.path.realpath(source) != os.path.join(os.path.realpath(original), *Path(name).parts)):
            continue
        if entry is not None and source.stat().st_size > MAX_BYTES - total:
            # A kept file that does not fit is left out by itself: the files after it in the order are the
            # kept sources and the resources, which one large kept table must not cut.
            cut, limit = [name, *cut], limit or "bytes"
            continue
        data = source.read_bytes()
        if entry is not None and (hashlib.sha256(data).hexdigest() != entry.get("sha256") or not _text(data)):
            continue  # not the bytes the plan measured, or no text an author can read (carry is also for those)
        if total + len(data) > MAX_BYTES:
            cut, limit = [*named["files"][position:], *cut], "bytes"
            break
        total += len(data)
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(stat.S_IRUSR | stat.S_IRGRP)
        digests[name] = hashlib.sha256(data).hexdigest()
    if not digests:
        _clear(directory)
        return None
    for base, dirs, _ in os.walk(directory, topdown=False):
        Path(base).chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    index = {**{key: value for key, value in named.items() if key != "omitted_files"}, "files": sorted(digests),
             **({"resources": [path for path in named["resources"] if path in digests]} if named.get("resources") else {}),
             **({"omitted_files": len(cut)} if cut else {})}
    if not index.get("resources"):
        index.pop("resources", None)
    if "carried_files" in index:  # of the files that were copied, like the part below
        index["carried_files"] = {**index["carried_files"],
                                  "files": [path for path in index["carried_files"]["files"] if path in digests]}
        if not index["carried_files"]["files"]:
            index.pop("carried_files")
    if "build_configuration" in index:  # of the files that were copied
        index["build_configuration"] = {**index["build_configuration"], "files": [
            path for path in index["build_configuration"]["files"] if path in digests]}
        if not index["build_configuration"]["files"]:
            index.pop("build_configuration")
    if "part" in index:  # of the files that were copied: a part none of whose files is here names none
        index["part"] = {**index["part"], "files": [path for path in index["part"]["files"] if path in digests]}
        if not index["part"]["files"]:
            index.pop("part")
    original = _original(job_dir)
    examples, more = docstring_examples(job_dir, digests, original)
    if examples:
        index.update(docstring_examples=examples, **({"omitted_docstring_examples": more} if more else {}))
    read, more = docstrings_read_at_run_time(job_dir, digests, original, kept_files(plan))
    if read:
        index.update(docstrings_read_at_run_time=read, **({"omitted_docstrings_read_at_run_time": more} if more else {}))
    # In a job whose manifest was bound to a structure index: what the lent code of the call's own capabilities
    # refers to that was not lent, and which of its names other kept capabilities use. Nothing in any other job.
    said, kept = _structure(config, plan, named["capabilities"], digests, index.get("part"), seal)
    index.update(said)
    # A first draft of a job in parallel mode that other scopes are written beside: which lent files are written
    # without a sight of each other (unseen). Nothing for any other call.
    met = unseen(plan, call["scope"], call["beside"], digests, authoring) if call["beside"] else None
    if met:
        index["unseen"] = met
    (authoring / INDEX).write_text(json.dumps({"schema_version": 1, **index}, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    record = {"schema_version": SCHEMA, "id": uuid.uuid4().hex,
              "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "order": time.time_ns(),
              "workspace": "job" if authoring == job_dir / "authoring" else authoring.parent.name,
              "mode": mode, "scope": call["scope"],
              **{key: named[key] for key in ("capabilities", "dependencies", "ancestors")},
              "files": len(digests), "bytes": total, "sha256": digests,
              # The kept files among them (carried), by path: lent to be read beside what the call writes.
              **({"carried": index["carried_files"]["files"]} if "carried_files" in index else {}),
              # The files of the verifier's build configuration among them, by path: lent to be read, never written.
              **({"configuration": index["build_configuration"]["files"]} if "build_configuration" in index else {}),
              # What a limit kept out: how many files, which limit it was (the one that cut first, where
              # both did) and the first MAX_OMITTED of them by name.
              "omitted": {"limit": limit, "files": len(cut), "paths": cut[:MAX_OMITTED]},
              "opened": None, "overlap_percent": None,
              # Of a job whose manifest was bound to a structure index alone: which of the two sources the job
              # could read, how many files the call was told it is not lent and how many names others use; or
              # the error for which it was told nothing.
              **({"structure": kept} if kept else {}),
              # Of a first draft that was told of such files alone: how many each list holds, named or counted.
              **({"unseen": {key: len(met[key]) + met.get("omitted_" + key, 0)
                             for key in ("imported_by_them", "imported_from_them") if key in met}} if met else {})}
    _save(job_dir, record)
    return record


def _save(job_dir, record):
    records = Path(job_dir) / RECORDS
    records.mkdir(mode=0o700, exist_ok=True)
    path = records / (record["id"] + ".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def close(config, record, *, opened=None, overlap_percent=None):
    """Add to the record of a call that has ended how many of the lent files its session opened
    (``opened``: how many its commands and reading tools named, as its runner's events say,
    runners.named_references; no measurement of what it read; None where the runner cannot say) and how much of
    the workspace's drafts repeated the original when it ended (``overlap_percent``: None where
    that was not measured). A record that cannot be written again keeps what provide wrote."""
    if record is None:
        return
    if type(opened) is int and opened >= 0:
        record["opened"] = min(opened, record["files"])
    if isinstance(overlap_percent, (int, float)) and not isinstance(overlap_percent, bool):
        record["overlap_percent"] = overlap_percent
    try:
        _save(config["job_dir"], record)
    except OSError:
        pass


def clear(authoring):
    """Remove what a call that never ended left in ``authoring`` (a kill between provide and withdraw)."""
    try:
        _clear(Path(authoring) / DIRECTORY)
    except OSError:
        pass


def clear_job(job_dir):
    """clear for every authoring workspace of a job: its own and its implementation workspaces'
    (each gets its reference from the same author call, so each can be left with one)."""
    job_dir = Path(job_dir)
    for authoring in [job_dir / "authoring", *sorted(job_dir.glob("implementation-workspaces/*/authoring"))]:
        clear(authoring)


def withdraw(authoring, record):
    """Remove the reference files and their index again; False when the author changed, removed or
    added a file (the files were its to read: a call that rewrote them is no call to build on)."""
    directory = Path(authoring) / DIRECTORY
    if record is None:
        _clear(directory)
        return True
    found = {}
    try:
        if directory.is_dir() and not directory.is_symlink():
            for path in sorted(directory.rglob("*")):
                if path.is_symlink() or not path.is_file():
                    if not path.is_dir() or path.is_symlink():
                        found[path.relative_to(directory).as_posix()] = None
                    continue
                found[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        found = None  # a file the author made unreadable was changed, and is removed like the rest
    finally:
        _clear(directory)  # whatever the author did to them: the originals never stay
    return found == record["sha256"]


def _records(job_dir):
    records = Path(job_dir) / RECORDS
    found = []
    for path in sorted(records.glob("*.json")) if records.is_dir() else ():
        record = read_object(path, {})
        # A record of the setting that lent files to repairs alone is another format: not counted here.
        if record.get("schema_version") == SCHEMA and isinstance(record.get("sha256"), dict):
            found.append(record)
    return sorted(found, key=lambda record: (record.get("order") if type(record.get("order")) is int else 0,
                                             str(record.get("id"))))


def granted(job_dir):
    """What a job lent its authors, for its delivery: the capabilities and the distinct files over
    all calls, the number of calls, and each call (``calls``, oldest first) with its workspace,
    mode and scope, its capabilities, how many files and bytes it was lent, how many a limit cut
    (``omitted``), how many its session opened (``opened``: None where its runner cannot say) and
    how much of its workspace's drafts repeated the original when it ended (``overlap_percent``:
    None where that was not measured). ``carried_files``, of the job and of a call, counts the
    kept files among the lent ones (carried) and is there only where some were. None when no call
    was lent a file."""
    records = _records(job_dir)
    if not records:
        return None
    kept = {path for record in records for path in _names(record.get("carried"))}
    return {"author_calls": len(records),
            "capabilities": sorted({name for record in records for name in _names(record.get("capabilities"))}),
            "files": len({path for record in records for path in record["sha256"]}),
            **({"carried_files": len(kept)} if kept else {}),
            "calls": [{"call": record.get("id"), "workspace": record.get("workspace"), "mode": record.get("mode"),
                       "scope": record.get("scope"), "capabilities": _names(record.get("capabilities")),
                       "files": len(record["sha256"]), "bytes": record.get("bytes"),
                       "omitted": (record.get("omitted") or {}).get("files", 0),
                       "opened": record.get("opened"), "overlap_percent": record.get("overlap_percent"),
                       **({"carried_files": len(_names(record.get("carried")))} if _names(record.get("carried")) else {})}
                      for record in records]}
