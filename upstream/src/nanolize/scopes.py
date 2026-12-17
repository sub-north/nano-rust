# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The selected capabilities in scopes an author can take one at a time.

An author session's context grows with everything it reads and writes: one call for a whole
capability graph reached several hundred thousand tokens in a measured run, most of it reread
on every turn. ``partition`` cuts the selected capabilities into scopes for short sessions:

- capabilities that share an original file are in one group, so scopes own disjoint files;
- a scope holds at most ``max_tokens`` of original source. A group that is larger (capabilities
  that share files cannot be told apart) is cut by its files into parts under the limit: each
  part is a scope of the same capabilities (``part`` k of ``parts``; in a plan that says how it
  is cut, one of them may hold small capabilities beside them, whole). Its author is told which
  original files are its part: the index of the files the call is lent names them
  (source_reference: ``part``), and where the knowledge names files it is given the records
  of those files. Only a single file larger than the limit makes a scope that is over it;
- the parts are written one after the other (in a plan that says how it is cut: a part after
  the parts its files import, and parts that import nothing of each other at the same time), so
  the files are cut in the order they import each other, a file after the files of the group it imports (the plan's ``file_imports``, the
  original's import table as the plan was made with it): the author of a part then finds what its
  files import already written. Files that import each other in a circle stay in one part where
  one part can hold them; a circle larger than a part is cut by its files in path order, and
  only then does a file import one of a later part. Files that no import orders are in path
  order, which is also the order of a plan that carries no table;
- a plan that carries no table is the plan of a job started before plans carried one: it is cut
  as it was then, at the limit of that time (EARLIER_MAX_TOKENS) and in path order, so that a job
  resumed by a later version finds under each scope's id the files its authors were given;
- the order is the plan's, and a group of capabilities comes after the groups that hold its
  capabilities' parents and dependencies, so a later scope builds on earlier ones (sharing a
  file can pull a child in front of its parent's group; the groups are sorted for that);
- each scope names the earlier scopes it builds on (``after``): those that hold its capabilities'
  parents and dependencies, and for a later part of a group the part before it (the earlier parts
  its files import, in a plan that says how it is cut). ``layers`` puts
  the scopes in dependency layers, whose scopes do not build on each other. That is what the
  manifest declares; where the original's files of two scopes of one layer refer to each other
  all the same, ``same_layer_references`` reports it (a job whose manifest was bound to a
  structure index tells its controller and its delivery), and nothing is cut differently;
- a plan that says how it is cut (``scopes``: the rule's number and the limit, which planning
  writes from RULE on, and which every later plan of its job keeps; a number this version does
  not cut by is refused) is cut so that fewer scopes wait for others (_scopes: a group joins the
  earliest scope that holds it without a new dependency, and the parts of a group build only on
  the parts their files import) and so that no session is spent on a scope that holds almost
  nothing: the files of a group fill its parts first-fit as far as their imports allow (_fits),
  and a small scope joins another, a part of a group too (_join_small). A scope may then be one
  part of a group with other capabilities whole. A plan without it is cut as its version cut it,
  as above.

A scope names capability ids and their original size only: nothing here is an original path.
(The files of a part reach its author with the original's files it is lent, under the rules that
decide what may be lent, and reach no controller.) Every part gets its author call, whatever an
earlier part's author wrote: whether a part is written already cannot be read from the files with
the certainty that leaving out its call would need, so its author is told what is there
(``present``) and judges it.
``brief`` is what the author of one scope is told beside its knowledge, and ``size_share`` what
part of the job's size target is that scope's: the target is one number for the whole
implementation, and an author that writes one scope of it is told its scope's part, so that no
first draft fills what the target holds for the scopes other calls write.
"""
from __future__ import annotations

import re

from . import languages, prompts

# Original source tokens in one scope. 45,000 until a measured plan showed what that costs: its selection of
# 199,901 tokens was five scopes, each in a layer of its own, and at 72,000 it is three.
MAX_TOKENS = 72_000
# How planning says a plan is cut (the plan's ``scopes``: {"rule": RULE, "max_tokens": MAX_TOKENS}). A plan
# keeps its rule and its limit whatever a later version's are, so a resumed job finds its scopes as they were.
# Rule 2 was measured on the plans of thirteen repositories: seven of ten selections of several scopes had
# been cut into a chain, one scope a layer, and for five of them fewer layers hold the same dependencies.
RULE = 2
SMALL = 4  # a scope that holds less than one part in SMALL of the limit is small (rule 2 joins it to another)
# What a first-draft session is taken to last where the ways of writing the scopes are told apart (ways): minutes
# whatever it writes, and minutes for every 1,000 tokens of its scope's original source. An estimate to compare
# with: measured sessions lasted as long as the tokens they wrote took, about 100 a second, and nothing waits for it.
SESSION_MINUTES, MINUTES_PER_1000 = 15, 0.33
NEAR = 1.15  # two groups are the mainline's way while they take at most this many times the minutes of one group
# The limit of a plan that carries no import table (``file_imports``). Such a plan was made before the limit
# was raised and before plans carried a table: it is the plan of a job that was started then, whose authors
# may have written some of its scopes already. A scope is an id and the files that the partition gives it,
# computed again from the plan by every call, so that job keeps its scopes only while its plan is cut as
# it was: at this limit and in path order. The new limit and the order by imports are those of the plans
# that carry a table. (Not above MAX_TOKENS, so that a limit set lower than this one holds for every plan.)
EARLIER_MAX_TOKENS = 45_000
# The knowledge records a scope's brief names: MAX_KNOWLEDGE_IDS for every KNOWLEDGE_TOKENS of the scope's original
# source, a part of them counted as the whole. 200 was the bound of a scope when a scope held at most 45,000
# tokens, and a larger scope holds the records of several such scopes: with 200 for any size the briefs of that
# plan left out 173, 137 and 157 records of its three scopes, where the five scopes of 45,000 left out 5, 99,
# 6, 59 and none.
MAX_KNOWLEDGE_IDS = 200
KNOWLEDGE_TOKENS = 45_000


def partition(plan, max_tokens=None):
    """``[{"id": "scope-N", "capabilities": [...], "tokens": n, "after": [...]}]`` over the selected
    capabilities that own files; a scope that is one part of a larger group also has ``part`` and
    ``parts`` (under rule 2 the parts are numbered in the order of the scopes, and such a scope may
    name other capabilities beside its group's, which it holds whole). ``after`` names the scopes
    a scope builds on, in their order: the scopes that hold its capabilities' parents and dependencies (every part of a group cut into parts), and for part
    k of a group, k > 1, part k - 1 too, as each part's author reads what the earlier parts wrote
    (in a plan that says how it is cut: the earlier parts its files import, and what the
    capabilities it holds whole build on).
    It names only earlier scopes: capabilities that build on each other in a circle keep the plan's
    order, and what such a scope builds on in a later one is not named, so ``after`` makes no circle.
    (Under rule 2 the scopes are sorted by layer, so with such a circle a scope may also build on an
    earlier scope of the list that its ``after`` does not name: the one placed after it.)"""
    return [{key: value for key, value in scope.items() if key != "files"} for scope in _scopes(plan, max_tokens)]


def _scopes(plan, max_tokens=None):
    """partition, each scope with the original files it owns (``files``; never shown to a controller,
    and to an author only as the part of the lent files that is its own: source_reference.part)."""
    rule = plan.get("scopes") if isinstance(plan.get("scopes"), dict) else None
    if rule is not None and rule.get("rule") != RULE:
        # A plan is cut by the rule it states. Before, the number was read by nothing: a plan that stated
        # another rule was cut by this one without a word. A plan whose ``scopes`` state no rule at all
        # (an empty object too) states none this version has: the job's gate and a plan read again refuse
        # it, and so does the cut.
        raise UnknownRule(unknown_rule(rule.get("rule")))
    # What imports what among the original's files: the plan's table, and under rule 2 what C and C++ include.
    imports = {**(plan.get("file_imports") or {}), **rule.get("includes", {})} if rule else plan.get("file_imports")
    if max_tokens is None:
        # A plan keeps the limit it was cut with: the one it states, and EARLIER_MAX_TOKENS without an import table.
        max_tokens = min(MAX_TOKENS, rule["max_tokens"] if rule else MAX_TOKENS
                         if isinstance(plan.get("file_imports"), dict) else EARLIER_MAX_TOKENS)
    groups, order = _groups(plan)
    pending, order = order, []
    while pending:  # the plan's order, except that no group precedes one it builds on (a cycle keeps the plan's order)
        placed = set(order)
        ready = next((root for root in pending if groups[root]["after"] <= placed), pending[0])
        pending.remove(ready)
        order.append(ready)
    tokens = {name: entry.get("tokens", 0) for name, entry in plan.get("size_measurement", {}).get("inventory", {}).items()}
    scopes, current, held = [], None, {}  # held: each group's root -> the scopes that hold it
    for root in order:
        group = groups[root]
        size = sum(tokens.get(path, 0) for path in group["files"])
        # Rule 2: the scopes that hold what the group builds on (a group of a circle that comes later holds none
        # yet), and the layer of a scope that builds on some: the one after the latest of theirs.
        needs = [scope for name in sorted(group["after"]) for scope in held.get(name, ())] if rule else []
        layer = lambda built_on: 1 + max((other["layer"] for other in built_on), default=0)
        if size > max_tokens and len(group["files"]) > 1:
            # Larger than a scope may be, and not divisible by capability: cut by its files.
            # at: each file placed so far -> the number of its part, from 0; after: for each part, the earlier
            # parts it is written after (what _imported says of it, kept as the files are placed).
            parts, at, after = [], {}, []
            circles = _import_order(group["files"], imports)
            for circle in _leaves_last(circles, imports) if rule else circles:
                # Files that import each other stay in one part where a part can hold them: the next part takes
                # them when this one has no room. (A file alone is cut as it always was.)
                together = sum(tokens.get(path, 0) for path in circle)
                filling = parts[-1] if parts else None
                if rule and together <= max_tokens and all(_tabled(path) or path in imports for path in circle):
                    # Rule 2, where the plan holds what these files import: they go into the earliest part with
                    # room that may take them (_fits), and open a part where none has. Before, only the part
                    # filled last was asked: two headers of 1,457 tokens stood in a part alone, because the
                    # next file was larger than a part, and the file that includes them opened a third.
                    imported = {at[target] for path in circle for target in imports.get(path) or () if target in at}
                    filling = next((part for number, part in enumerate(parts)
                                    if part["tokens"] + together <= max_tokens and _fits(after, number, imported)), None)
                elif filling is not None and filling["tokens"] + together > max_tokens >= together:
                    filling = None
                for path in circle:
                    if filling is None or filling["tokens"] + tokens.get(path, 0) > max_tokens:
                        filling = {"capabilities": list(group["capabilities"]), "tokens": 0, "files": []}
                        parts.append(filling)
                        after.append(set())
                    filling["files"].append(path)
                    filling["tokens"] += tokens.get(path, 0)
                    if rule:
                        at[path] = number = next(number for number, part in enumerate(parts) if part is filling)
                        after[number].update(range(number) if not (_tabled(path) or path in imports) else (
                            at[target] for target in imports.get(path) or () if at.get(target, number) < number))
            for number, part in enumerate(parts, 1):
                part.update(part=number, parts=len(parts), groups=[root])
                if rule:
                    part["cut"] = root
                    # A part builds on the earlier parts its files import, not on the part before it whatever
                    # that holds: parts that import nothing of each other are written at the same time.
                    part["needs"] = [*needs, *_imported(part, parts[:number - 1], imports)]
                    part["layer"] = layer(part["needs"])
            held[root] = parts
            scopes.extend(parts)
            current = None
            continue
        if rule:
            # The group is written in the earliest layer it can be: in the scope that holds what it builds on
            # last, else in a scope of the layer after that, a new one where none has room. Before, it went into
            # the scope filled last or opened the next one, so what only built on the first scope came to stand
            # in the third, and all that builds on it behind.
            level = layer(needs)
            current = next((scope for scope in sorted(scopes, key=lambda scope: scope["layer"])
                            if "part" not in scope and scope["tokens"] + size <= max_tokens and scope["layer"] <= level
                            and all(other is scope or other["layer"] < scope["layer"] for other in needs)), None)
        if current is None or current["tokens"] + size > max_tokens:
            current = {"capabilities": [], "tokens": 0, "files": [], "groups": [], "needs": [], "layer": 1}
            scopes.append(current)
        held[root] = [current]
        current["groups"].append(root)
        current["capabilities"].extend(group["capabilities"])
        current["files"].extend(sorted(group["files"]))
        current["tokens"] += size
        current["needs"].extend(other for other in needs if other is not current)
        current["layer"] = max(current["layer"], layer(current["needs"]))
    if rule:
        _join_small(scopes, max_tokens)
        scopes.sort(key=lambda scope: scope["layer"])  # a scope after the scopes it builds on, else as they were made
        for root in {scope["cut"]: None for scope in scopes if scope.get("cut") is not None}:
            # The parts of a group are numbered as they stand now: a part may have joined another scope.
            parts = [scope for scope in scopes if scope.get("cut") == root]
            for number, part in enumerate(parts, 1):
                part.update(part=number, parts=len(parts))
    place = {id(scope): number for number, scope in enumerate(scopes)}
    found = []
    for number, scope in enumerate(scopes):
        # The scopes of what its groups build on (all parts of a group cut into parts), and for a later part
        # the part before it; never itself (what its groups build on in it) or a later scope (a circle).
        if rule:  # what it was placed on, which its layer was counted from
            built_on = {place[id(other)] for other in scope["needs"]}
        else:
            built_on = {place[id(other)] for root in scope["groups"] for name in groups[root]["after"]
                        for other in held[name]}
            if scope.get("part", 1) > 1:
                built_on.add(number - 1)
        scope = {key: value for key, value in scope.items() if key not in ("groups", "needs", "layer", "cut")}
        found.append({"id": "scope-" + str(number + 1), **scope,
                      "after": ["scope-" + str(other + 1) for other in sorted(built_on) if other < number]})
    return found


def _groups(plan):
    """The groups a plan's cut orders, and their roots in the plan's order: ({root: {"capabilities",
    "files", "after"}}, [roots]). A group is the selected capabilities that an author writes and that
    share a file, joined through every file they share; ``after`` names the groups that hold what its
    capabilities build on (parent, depends_on)."""
    kept = set(plan["selection"]["kept"])
    # A capability whose every file the manifest carries is no author's to write: no scope holds it and no
    # call is made for it, and a carried file of a capability that an author still writes in part is no file
    # of its scope. Before, such a capability was in a scope with none of its tokens and got its call (a
    # capability its host carried before the review, and now one the job keeps at the end of its freeze).
    from .capabilities import carried_paths, wholly_carried
    carried, whole = set(carried_paths(plan)), wholly_carried(plan)
    nodes = [node if not carried & set(node["files"]) else
             {**node, "files": [path for path in node["files"] if path not in carried]}
             for node in plan["capabilities"]
             if node["id"] in kept and node.get("files") and node["id"] not in whole]
    parent = {node["id"]: node["id"] for node in nodes}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    owner = {}
    for node in nodes:  # capabilities that share a file belong together
        for path in node["files"]:
            if path in owner:
                parent[find(node["id"])] = find(owner[path])
            else:
                owner[path] = node["id"]
    groups, order = {}, []
    for node in nodes:
        root = find(node["id"])
        if root not in groups:
            groups[root] = {"capabilities": [], "files": set(), "after": set()}
            order.append(root)
        groups[root]["capabilities"].append(node["id"])
        groups[root]["files"].update(node["files"])
        # The groups of what this capability builds on come first.
        for name in [node.get("parent"), *(node.get("depends_on") or [])]:
            if name in parent and find(name) != root:
                groups[root]["after"].add(find(name))
    return groups, order


class UnknownRule(Exception):
    """A plan says that its scopes are cut by a rule this version does not have (unknown_rule's words).

    No ValueError, on purpose. The mainline, the controller's context and other readers of a job's plan
    take a plan they cannot read for one without scopes (they catch ValueError, KeyError and OSError
    around partition), and go on: the mainline then writes the whole selection in one call. When this
    refusal was a ValueError they took a plan of another rule so too, and the job went on with a cut
    that is not its plan's, which is what the refusal is there to prevent. Nothing that reads a job's
    plan to act on it catches this type; a job is refused by it before it takes a step
    (execution._require_known_cut). The run page, which acts on nothing, lists no layers for such a
    plan. Where a plan is made or read again, the refusal is the ValueError of every other plan that
    is not what planning makes (capabilities._require_cut)."""


def unknown_rule(number):
    """What a plan is refused with that says its scopes are cut by a rule this version does not have."""
    return ("This plan says that its scopes are cut by rule " + repr(number) + ". This version cuts a plan by rule "
            + str(RULE) + ", or as plans were cut before they said how, and by no other: any other cut would give "
            "the plan's scopes other files than its job's authors were given.")


def _join_small(scopes, max_tokens):
    """Rule 2's last step, on the scopes as they are placed (each with ``needs``, the scopes it builds on,
    its ``layer`` and, for a part of a group cut by its files, ``cut``, the group): a scope that holds less
    than one part in SMALL of the limit joins another, since every session costs its fixed part whatever
    it writes (sessions for scopes of 5,000 tokens wrote 26,000 to 41,000). In the scopes' order, each
    small scope joins the first of these that has room for it:

    - a scope of its own layer or a later one, the earliest, that stands in no later layer than any
      other scope that builds on the small one: nothing that waits for the small scope waits longer;
    - else an earlier scope that it builds on, or an earlier part of its own group: it is written
      with what it uses. The two stand where the later of them has to (after all that either
      builds on, which is the small scope's layer wherever it builds on something as late as the
      other), so only a scope that no other scope builds on before that layer's end; of several,
      the one that then stands earliest, and of those the smallest, which is moved the least.

    Each of the two is asked first of the scopes of the small one's kind (a scope that is no part
    of a group for one that is none, another part of its group for a part), then of the others: a
    part joins a scope of other capabilities, or a scope that is no part a part, only where no
    scope of its kind takes it. The scope that holds both is that group's part with the other
    capabilities whole (its files are the part's and theirs, as its author's index names them,
    and its brief says which capabilities are whole). Never the parts of two groups in one scope,
    whose author would be one part of each. No scope builds on a later one for a join, and no
    other scope comes to stand in a later layer than it stood.

    Before, only a scope that is no part joined, only one that is none, and only of its own layer
    or a later one: a capability of 5,027 tokens stood alone in the last layer of a measured plan,
    a session for itself, beside scopes it builds on that had room for it."""
    def relayer():
        depth = {}

        def of(scope):
            if id(scope) not in depth:
                depth[id(scope)] = 1 + max((of(other) for other in scope["needs"]), default=0)
            return depth[id(scope)]
        for scope in scopes:
            scope["layer"] = of(scope)

    builds = lambda scope, other: any(found is other for found in scope["needs"])  # noqa: E731
    for small in list(scopes):
        if small["tokens"] * SMALL >= max_tokens:
            continue
        # The layer an earlier scope would stand in with the small one: after all that either builds on.
        stands = lambda scope: max(scope["layer"], 1 + max(  # noqa: E731
            (other["layer"] for other in small["needs"] if other is not scope), default=0))
        by_layer = sorted(scopes, key=lambda scope: scope["layer"])
        ways = (
            lambda scope: scope["layer"] >= small["layer"] and all(  # noqa: E731
                user is scope or user["layer"] > scope["layer"] for user in scopes if builds(user, small)),
            lambda scope: scope["layer"] < small["layer"] and (  # noqa: E731
                builds(small, scope) or small.get("cut") is not None and scope.get("cut") == small["cut"]) and all(
                user is small or user["layer"] > stands(scope) for user in scopes if builds(user, scope)))
        # Whether a scope is of the small one's kind (both no part, or parts of one group); None for the
        # parts of two groups, which no scope holds.
        alike = lambda scope: (True if scope.get("cut") == small.get("cut")  # noqa: E731
                               else False if None in (scope.get("cut"), small.get("cut")) else None)
        host = next((scope for kind in (True, False) for number, way in enumerate(ways)
                     for scope in (sorted(by_layer, key=lambda scope: (stands(scope), scope["tokens"])) if number else by_layer)
                     if scope is not small and scope["tokens"] + small["tokens"] <= max_tokens
                     and alike(scope) is kind and way(scope)), None)
        if host is None:
            continue
        for key in ("capabilities", "files", "groups"):
            host[key].extend(name for name in small[key] if name not in host[key])
        host["tokens"] += small["tokens"]
        if small.get("cut") is not None:
            host["cut"] = small["cut"]
        scopes[:] = [scope for scope in scopes if scope is not small]
        for scope in scopes:  # what built on the small scope builds on the one that holds it now
            needs = []
            for other in [*scope["needs"], *(small["needs"] if scope is host else ())]:
                other = host if other is small else other
                if other is not scope and not any(other is found for found in needs):
                    needs.append(other)
            scope["needs"] = needs
        relayer()


def _leaves_last(circles, imports):
    """``circles`` (_import_order's) with those that no other file of the group imports at the end, each
    kind in its order: the files the others build on are cut into the first parts and written first
    (a C header before the files that include it), and the parts of files that only use them build
    on those parts alone. Still a file after the files it imports: nothing imports a moved file."""
    imports = imports if isinstance(imports, dict) else {}
    inside = {name for circle in circles for name in circle}
    used = {target: circle for circle in map(frozenset, circles) for name in sorted(circle)
            for target in imports.get(name) or () if target in inside and target not in circle}
    return sorted(circles, key=lambda circle: not any(name in used for name in circle))


def _fits(after, number, imported):
    """Whether files of a group may join its part ``number`` (from 0) under rule 2. ``imported``: the
    numbers of the parts that hold what they import; ``after``: for each part, the earlier parts it
    is written after. A part that is written after each of those parts already, itself apart: so
    no file is written before one it imports (a part is written after earlier ones only), and no
    part comes to wait for another because of a file that joined it, with the parts that import
    from it waiting behind."""
    waits, pending = {number}, [number]
    while pending:
        for other in after[pending.pop()]:
            if other not in waits:
                waits.add(other)
                pending.append(other)
    return imported <= waits


def _tabled(path):
    """Whether ``path`` is a file whose imports a plan holds wherever it stands: Python's
    (capabilities._file_imports) and what the languages table calls C or C++ (capabilities._cut reads
    what those include). Of other files a plan holds rows only in some places (a Node package's), or none."""
    return languages.of_path(path) in (languages.PYTHON, languages.CPP)


def _imported(part, earlier, imports):
    """Of the parts ``earlier`` of a group, those a file of ``part`` imports (the plan's table), in their
    order; all of them for a part with a file whose imports the table need not hold (_tabled), as
    before: where nothing says that two parts are independent, the later one is written after."""
    imports = imports if isinstance(imports, dict) else {}
    if not all(_tabled(path) or path in imports for path in part["files"]):
        return list(earlier)
    needed = {target for path in part["files"] for target in imports.get(path) or ()}
    return [other for other in earlier if needed & set(other["files"])]


def _import_order(files, imports):
    """``files`` (a group's) in the order a group too large for one scope is cut, as a list of lists:
    the files that import each other in a circle are one list, in path order, and a file that is in
    no circle is a list of its own. A list comes after the lists that hold what its files import.

    ``imports`` is the plan's ``file_imports`` ({path: the files it imports}); only the imports
    between two files of the group count. Where the imports leave the order open it is the path
    order: the files are visited by path, and so is what each imports, a file being placed when
    all it imports is placed. So a group whose files import nothing of each other, and any group of
    a plan without a table (``imports`` None), is in path order, one file a list.

    The circles are the strongly connected components of the imports (Tarjan's algorithm, which
    finishes a component after every component it leads to), found without recursion: a chain of
    imports may be longer than the interpreter's stack is deep."""
    names = sorted(files)
    if not isinstance(imports, dict):
        return [[name] for name in names]
    inside = set(names)
    needs = {name: [other for other in sorted(imports.get(name) or ()) if other in inside and other != name]
             for name in names}
    found, seen, low, stack, held = [], {}, {}, [], set()  # seen: file -> when it was first visited; held: on the stack

    def visit(name):
        seen[name] = low[name] = len(seen)
        stack.append(name)
        held.add(name)
        return name, iter(needs[name])

    for first in names:
        walk = [] if first in seen else [visit(first)]
        while walk:
            name, rest = walk[-1]
            other = next((other for other in rest if other not in seen or other in held and seen[other] < low[name]), None)
            if other is None:  # all it imports is visited
                walk.pop()
                if walk:
                    low[walk[-1][0]] = min(low[walk[-1][0]], low[name])
                if low[name] == seen[name]:  # nothing of it leads back before it: what the stack holds from it on is whole
                    circle = []
                    while not circle or circle[-1] != name:
                        circle.append(stack.pop())
                    held.difference_update(circle)
                    found.append(sorted(circle))
            elif other in seen:
                low[name] = seen[other]  # an import back into what is still on the stack: one circle with it
            else:
                walk.append(visit(other))
    return found


def whole(plan, scope_id):
    """The capabilities that the scope ``scope_id`` holds whole though it is one part of a group cut by its
    files: those of its capabilities that no other scope names (rule 2 joins a small scope to a part,
    _join_small). None for a scope that is no part, for a part of its group alone, and for an id the plan
    has not. What a reader does for them: its brief names them and counts their records as its own (brief),
    and their original files come first among the files its first draft is lent (source_reference.provide)."""
    try:
        found = _scopes(plan)
    except (KeyError, TypeError, AttributeError):
        return []
    return _whole(found, next((item for item in found if item["id"] == scope_id), None))


def _whole(found, scope):
    """whole, for ``scope`` of the cut ``found`` (_scopes'): a brief asks it of every part of a group, and
    cuts the plan once for all of them."""
    if not scope or not scope.get("parts"):
        return []
    elsewhere = {name for other in found if other is not scope for name in other["capabilities"]}
    return [name for name in scope["capabilities"] if name not in elsewhere]


def circles(plan):
    """The selected capabilities whose scopes cannot be put in an order in which each is written after
    what it builds on, each circle a sorted list: the capabilities of the groups that build on each
    other in a circle (parent and depends_on between the groups _scopes orders: capabilities that
    share a file are one group, and only selected capabilities that an author writes count). Such
    groups keep the manifest's order. Before, the circles were looked for among the capabilities:
    a builds on c, b builds on a, and b and c share a file is no circle of capabilities, and the
    manifest's order decided all the same which of the two groups is written first, with no word
    in the plan; and capabilities of one group that build on each other were named, though one
    scope holds them and nothing is left to an order."""
    groups, _ = _groups(plan)
    builds = {root: sorted(group["after"]) for root, group in groups.items()}
    return [sorted(name for root in circle for name in groups[root]["capabilities"])
            for circle in _import_order(builds, builds) if len(circle) > 1]


def find(plan, scope_id):
    """The scope ``scope_id`` of the plan's partition, with its files; None for an id it has not."""
    return next((scope for scope in _scopes(plan) if scope["id"] == scope_id), None)


def size_share(plan, scope_id, held=0):
    """What the author that writes the first draft of the scope ``scope_id`` is told of the plan's
    size target; None for an id the partition has not, a plan that names no target, and a scope or a
    selection that holds no measured source (no share is told of nothing, not a share of 0).

    The target (the plan's ``source_budget``) is advisory and for the whole candidate. A first
    implementation is written scope by scope, and every author used to read that one number: the
    author of the first scope found itself far below it, with the other scopes unwritten, and
    wrote to no size at all (two measured first implementations came out at 55% against a target
    of 50%). So the target is divided among the scopes in proportion to their original source:

    - ``target_tokens``: the target for the workspace once every scope is written, the plan's
      less ``held``, what the verifier's own files count in every candidate (the job's record of
      them: rewrite.verifier_tokens), which is no scope's to write;
    - ``scope_original_tokens`` of ``selected_original_tokens``: the scope's original source and
      that of all scopes (the selected capabilities' files);
    - ``share_tokens``: the scope's part of ``target_tokens`` by that proportion, rounded down.

    A share is a size to write to only while it is smaller than what the scope's original holds.
    The target is a percentage of the whole original, also where the selection leaves capabilities
    out, so it can hold more than all the selected source: on the plan of a measured run every
    share was 1.38 times its scope's original, and "write this scope to about" that number asked
    for more code than the original has. Such a share is not told (no ``share_tokens``): the target
    does not bind the scope, and nothing puts a tighter one in its place, which would change what
    the owner's target means. And where the verifier's files count as much as the whole target,
    nothing is left for a workspace, or so little that the scope's part of it is less than one
    token: then ``candidate_target_tokens`` and ``verifier_tokens`` say so, with no target and no
    share of 0.

    Nothing is decided by it: no call is made, refused or repeated for a size."""
    found = _scopes(plan)
    scope = next((item for item in found if item["id"] == scope_id), None)
    budget = plan.get("source_budget")
    target, selected = (budget.get("target_tokens") if isinstance(budget, dict) else None), sum(item["tokens"] for item in found)
    if scope is None or type(target) is not int or target < 0 or selected <= 0 or scope["tokens"] <= 0:
        return None
    held = held if type(held) is int and held > 0 else 0
    told = {"scope_original_tokens": scope["tokens"], "selected_original_tokens": selected}
    share = max(0, target - held) * scope["tokens"] // selected
    if share < 1:  # nothing is left for a workspace, or less than one token of it for this scope: no "about 0"
        return {**told, "candidate_target_tokens": target, "verifier_tokens": held}
    return {**({"share_tokens": share} if share < scope["tokens"] else {}), **told, "target_tokens": target - held}


def layers(scopes):
    """The ids of ``scopes`` (partition's, or any list of {"id", "after"}) in dependency layers, first
    to last: a scope whose ``after`` is empty is in the first layer, any other one in the layer after
    the latest layer of the scopes it names. No scope of a layer builds on another of the same layer,
    so a layer's scopes can be written at the same time. Each layer keeps the order of ``scopes``.
    ValueError for an id listed twice, an ``after`` that names a scope the list does not hold, or
    scopes that build on each other in a circle (partition's never do)."""
    ids = [scope["id"] for scope in scopes]
    twice = sorted({name for name in ids if ids.count(name) > 1})
    if twice:
        raise ValueError("A scope is listed twice: " + ", ".join(map(str, twice)))
    after = {scope["id"]: list(scope.get("after") or ()) for scope in scopes}
    unknown = sorted({str(name) for names in after.values() for name in names if name not in after})
    if unknown:
        raise ValueError("after names scopes the list does not hold: " + ", ".join(unknown))
    depth, pending = {}, list(ids)
    while pending:
        ready = [name for name in pending if all(other in depth for other in after[name])]
        if not ready:
            raise ValueError("These scopes build on each other in a circle, or on scopes that do: "
                             + ", ".join(map(str, pending)))
        for name in ready:
            depth[name] = 1 + max((depth[other] for other in after[name]), default=0)
        pending = [name for name in pending if name not in depth]
    found = [[] for _ in range(max(depth.values(), default=0))]
    for name in ids:
        found[depth[name] - 1].append(name)
    return found


def ways(plan, width, layered=False):
    """What each way of writing all the plan's scopes would take with ``width`` author sessions at a
    time: ``layers`` (a group for each dependency layer, as a job without the parallel mode writes
    them), ``one`` (all scopes in one group) and, where the layers are more than two, ``two`` (the
    first layers in one group and the others in a second: of the places to divide them, the one
    that ends soonest). Each has its ``groups`` (lists of scope ids, a group written once the one
    before it is saved), ``minutes`` (an estimate from the scopes' sizes, SESSION_MINUTES) and
    ``blind``: the share of the imports between files of two scopes whose imported file is
    written in the same group or a later one, so that the importing scope's author is lent the
    original's file and reads no new one (None for a plan that holds no such import).

    One of them is the ``mainline``'s, which a job in parallel mode follows where its controller
    does not choose (strategies.advice._waves): one group, or the two groups where they take at
    most NEAR times its minutes (of two layers the layers themselves, which then are the
    mainline's way); the layers where its owner keeps them (``layered``). On the plans of ten selections of several scopes one group took
    1.9 to 3.7 times less than the layers with four sessions at a time. Where an author has to
    wait for a free session anyway (more scopes than ``width``), two groups cost little or
    nothing more and leave about half as many imports blind; where every scope has its session
    at once, a second group doubles the time."""
    found = _scopes(plan)
    rule = plan.get("scopes") if isinstance(plan.get("scopes"), dict) else {}
    home = {path: scope["id"] for scope in found for path in scope.get("files") or ()}
    pairs = [(home[name], home[target]) for name, targets in {**(plan.get("file_imports") or {}),
                                                              **rule.get("includes", {})}.items()
             for target in targets if name in home and target in home and home[name] != home[target]]
    minutes = {scope["id"]: SESSION_MINUTES + MINUTES_PER_1000 * scope["tokens"] / 1000 for scope in found}

    def way(name, groups):
        at, took = {scope: number for number, group in enumerate(groups) for scope in group}, 0
        for group in groups:  # width sessions at a time, the next scope when one ends
            ends = [0] * max(1, min(width, len(group)))
            for scope in group:
                ends[ends.index(min(ends))] += minutes[scope]
            took += max(ends)
        told = {"way": name, "groups": groups, "minutes": round(took),
                "blind": round(sum(at[target] >= at[name] for name, target in pairs) / len(pairs), 2) if pairs else None}
        exact[id(told)] = took
        return told

    exact = {}  # each way's minutes before they are rounded, by which the mainline is chosen
    by_layer = layers(found)
    one = way("one", [[scope["id"] for scope in found]])
    two = min((way("two", [[name for layer in by_layer[:cut] for name in layer],
                           [name for layer in by_layer[cut:] for name in layer]]) for cut in range(1, len(by_layer))),
              key=lambda item: (item["minutes"], item["blind"] or 0)) if len(by_layer) > 2 else None
    told = [way("layers", by_layer), one, *([two] if two else [])]
    # The two groups the mainline may take: the best place to divide more than two layers, and of two layers the
    # layers themselves, which are their only division. Before, a plan of two layers was always one group, also
    # where its layers take no longer and leave no import blind. Compared before the minutes are rounded: 56.5
    # and 64.6 minutes are 14.3% apart, and told as 56 and 65 they were more than the 15%.
    apart = two or (told[0] if len(by_layer) == 2 else None)
    (told[0] if layered else apart if apart and exact[id(apart)] <= NEAR * exact[id(one)] else one)["mainline"] = True
    return told


def across_layers(plan, names):
    """Whether the scopes ``names`` (ids of the plan's partition; None and an id it has not count for
    nothing) lie in more than one of its dependency layers (layers). First drafts written at the same
    time for such scopes may be those of a scope and of one that builds on it, each in a workspace that
    does not hold what the other writes. The mainline's split of a first implementation is one layer's;
    a split the controller of a job in parallel mode cuts and a batch of the controller's own workspaces
    may lie across layers. The layers stand in for what the sentence is about, a call that is lent a
    file another call of the same group writes, and they are not the same thing: a call is lent the
    files of every kept ancestor and declared dependency of its capabilities (source_reference), which
    may belong to a scope of its own layer or of a later one. Such a call of a group of one layer is
    told nothing more, as before the sentence."""
    depth = {name: number for number, layer in enumerate(layers(partition(plan))) for name in layer}
    return len({depth[name] for name in names if name in depth}) > 1


def same_layer_references(plan, references):
    """A report: the scopes of one dependency layer of the plan's partition whose original files
    refer to each other. Nothing is cut or ordered differently for it.

    The layers come from what the manifest declares: a scope builds on the scopes that hold its
    capabilities' parents and dependencies, and the scopes of one layer are taken to be
    independent, so they are written at the same time. Where the original's code of one such scope
    refers to a file of another, that is not so: the author of the first is lent none of the
    other's files unless a declared dependency or an ancestor brings them (or the two are parts
    of one group, see below), and writes against names that the other scope's author may not
    have written yet, or writes differently.

    ``references``: the references between two files of the original, each {"from", "to", "line",
    "kind", "by"} (job_structure's record: the import table's and the binding report's). Returns
    one entry for each ordered pair of scopes of one layer with a reference from a file of the
    first to a file of the second, by layer and in the partition's order: ``layer`` (1 is the
    first), ``from`` and ``to`` (scope ids), ``references`` (the places that refer, a place both
    sources name counted once), ``file_pairs``, ``mutual`` (the second refers to the first as
    well) and ``evidence`` (which sources say so). Scope ids and counts only: no path, as
    everything a controller reads of a scope. In a plan that does not say how it is cut, the
    parts of a group cut into parts are chained and never lie in one layer. In one that does
    (rule 2), two parts of one group whose files import nothing of each other by the plan's
    tables lie in one layer, and a reference between them that those tables do not hold (one the
    structure index resolved) is a pair like any other; the call for each part is lent the whole
    group's files, so such a pair is written with the other's original files at hand."""
    found = _scopes(plan)
    home = {path: scope["id"] for scope in found for path in scope["files"]}
    order = {scope["id"]: place for place, scope in enumerate(found)}
    depth = {name: number for number, layer in enumerate(layers(found), 1) for name in layer}
    pairs = {}
    for item in references:
        first, second = home.get(item["from"]), home.get(item["to"])
        if first is None or second is None or first == second or depth[first] != depth[second]:
            continue
        entry = pairs.setdefault((first, second), {"places": set(), "files": set(), "evidence": set()})
        entry["places"].add((item["from"], item["to"], item.get("line"), item.get("kind")))
        entry["files"].add((item["from"], item["to"]))
        entry["evidence"].add(str(item.get("by")))
    return [{"layer": depth[first], "from": first, "to": second, "references": len(entry["places"]),
             "file_pairs": len(entry["files"]), "mutual": (second, first) in pairs, "evidence": sorted(entry["evidence"])}
            for (first, second), entry in sorted(pairs.items(), key=lambda pair: (depth[pair[0][0]], order[pair[0][0]],
                                                                                  order[pair[0][1]]))]


def brief(plan, capabilities, scope=None, concurrent=False, size=None, drafting=True, present=None, across=False,
          beside=None):
    """What the author of a call for ``capabilities`` is told: the capabilities, the knowledge records
    that describe them, and what to leave alone. None when the call names none.

    ``scope`` (a scope id) names the scope the call is for. For one part of a larger group the
    records are those of the part: a record that names an original file of the group belongs to
    the part that owns the file, and one that names none belongs to every part. ``concurrent``: the
    call is an implementation workspace's; when it names a scope, its author is also told that
    other scopes are written at the same time, to write only this one and to create or change no
    package-level file the scopes share (the brief's ``concurrent``). ``across``: the scopes written
    at the same time lie in more than one dependency layer (across_layers, as the tool that makes
    the calls found it). The index of the files a call is lent names text to copy for every lent
    file, also for a file of a scope it builds on (source_reference), and where that scope is
    written at the same time the call's workspace does not hold its files: such an author is told
    that the call which writes the file copies that text (the brief's ``concurrent_layers``). Only a
    call that writes a first draft (``drafting``) is told so: a repair, an optimization or a review
    starts from a candidate that holds every scope's files, and what it has to restore may lie in a
    file that no other call of its group writes, so nothing may tell it to leave that file alone.
    Calls for scopes of one layer, and a call for one scope, read the brief they always did.
    ``beside``: the other scopes of which the call's group writes a first draft at the same time (ids),
    as the tool that makes the calls names them in a job in parallel mode (job_tools.workspaces._beside); a
    first draft's brief then names them (``written_beside``), and the index of its lent files
    says which files of theirs and its own meet unseen (source_reference.unseen). No other job
    and no other call has the field.
    ``size``: what a call that
    writes the first draft of its scope is told of the scope's part of the size target (size_share,
    and what its workspace counted when the call started, where its caller measured that:
    job_tools.authoring.scope_size); the brief's ``size`` is that with the words on how to read it
    (_size_note: a share to write to, a target that does not bind the scope, or one that no size
    of the workspace meets). ``drafting``: the call writes the first draft of what it names. Only
    then is a part of a larger group told as a part (its number, its records and the rule that the
    other parts' files are other calls' to write): a repair, an optimization or a review that names
    a part's scope is for the scope's capabilities, whichever file what it deals with lies in, and
    reads what any call for capabilities reads. A part that holds other capabilities beside its
    group's (rule 2 joins a small scope to a part, _join_small) is told which of its capabilities
    are whole (``whole``: no other call writes a file of theirs), so that what the rule says of
    parts is read of the others. ``present``: how many of the part's original files
    already have a file at their path in the call's workspace, as its caller counted them
    (job_tools.authoring.part_present): the author of an earlier part wrote there. The brief then
    says so as a fact (``present``: that number, of how many files the part has) with what the
    part's work is for those files: to check them against the original and to write what is
    missing or wrong. It judges nothing, and no call is left out for it."""
    from .graph_contract import enabled as graph_contract

    chosen = [name for name in capabilities or [] if isinstance(name, str)]
    if not chosen:
        return None
    wanted, graph = set(chosen), graph_contract(plan.get("manifest"))
    contracts = [item for item in plan.get("manifest", {}).get("knowledge", {}).get("contracts", [])
                 if isinstance(item, dict) and set(item.get("capabilities") or []) & wanted]
    cut = _scopes(plan) if scope else []  # once: the scope, the parts of its group and what each holds whole
    found = next((item for item in cut if item["id"] == scope), None)
    part, own_count, entries = (found if found and found.get("parts") and drafting else None), 0, True
    # A part may hold other capabilities whole (rule 2: a small scope joined it), which no other scope holds.
    # Their records are the scope's own, whichever file they name: no other call is for those capabilities.
    held = _whole(cut, found)
    if held and not part:
        # A repair, an optimization or a review of such a scope reads the records of all its capabilities
        # under one bound: those of the capabilities it holds whole first, so that the records of a group
        # that is many times their size do not cut them (they were a scope of their own before the join).
        contracts = sorted(contracts, key=lambda item: not set(item.get("capabilities") or []) & set(held))
    if part:
        # The other parts of its group are the scopes that hold a capability of this one: a capability is
        # in one group. Before a part could hold other capabilities, the parts of a group were the scopes
        # of the same capabilities.
        others = [other for other in cut if other["id"] != part["id"]
                  and set(other["capabilities"]) & set(part["capabilities"])]
        # The group's files are those of the group's capabilities. A file of a capability that one of the
        # parts holds whole is none of them: a record of the group that names such a file and no file of
        # the group belongs to every part, as it does where that capability is a scope of its own, and it
        # is the own record of the part that holds the file (never cut by the bound, as its other own
        # records). Before, it was listed for the part that took the capability alone.
        apart = {name for other in (part, *others) for name in _whole(cut, other)}
        apart = {path for node in plan["capabilities"] if node["id"] in apart for path in node.get("files") or ()}
        group = [path for other in (part, *others) for path in other["files"] if path not in apart]
        own = set(part["files"])

        def names(item, path):
            text = str(item.get("statement", "")) + " " + " ".join(
                value for values in (item.get("details") or {}).values() if isinstance(values, list)
                for value in values if isinstance(value, str))
            return re.search(r"(?<![\w./-])" + re.escape(path) + r"(?![\w/-])", text) is not None
        mine, general = [], []
        for item in contracts:
            named = [path for path in group if names(item, path)]
            if (own & set(named) or set(item.get("capabilities") or []) & set(held)
                    or any(names(item, path) for path in own & apart)):
                # A record of a capability held whole that names a file of another part (what the capability
                # calls there) is this call's all the same: before, it was listed for no call.
                mine.append(item)
            elif not named:
                general.append(item)
        if graph:
            # A graph contract's records name no file, and the part is its files: every part is told
            # the records of the group, all of them (limit, below), and implements the external
            # contract entries that its own files define (rule). Before, the entries were dealt out to the parts in runs, in the
            # order the graph lists them, which said nothing of the files a part owns, while every
            # part was lent the whole group's files: in a measured run the author of part 1 of 3,
            # told a third of the entries "with the code they need", wrote all of the group, and
            # the calls for parts 2 and 3 ran 20 minutes each and changed nothing.
            mine, general = [], contracts
            # Which rule the part reads is the group's to say: a capability held whole has its entries or
            # has none whatever the group's files are for, and the note beside its name says how it is written.
            entries = any(node.get("interface") for node in plan["manifest"]["capabilities"]
                          if node["id"] in part["capabilities"] and node["id"] not in held)
        # The part's own records first and all of them: with the files the index of the lent files
        # names they tell its author what is its, so no bound cuts them (a file whose records were
        # cut would be no part's). The general records fill what is left of the bounded list.
        contracts = mine + general
        own_count = len(mine)
    records = [item["id"] for item in contracts]
    # A part on a graph contract lists every record of its group: its own are the ones its files define,
    # which no list here can pick out, so a bound would cut the same records from every part's list and
    # leave them told to none (120 of 320 in a probe, 316 of 516 on the plan of a measured run).
    bound = knowledge_bound(found["tokens"] if found else 0)
    limit = len(records) if part and graph else max(bound, own_count) if part else bound
    return {"capabilities": chosen, "knowledge_ids": records[:limit],
            **({"omitted_knowledge_ids": len(records) - limit} if len(records) > limit else {}),
            **({"scope": found["id"]} if found else {}),
            **({"part": part["part"], "parts": part["parts"]} if part else {}),
            **({"whole": {"capabilities": held, "note": prompts.text("author.scope.part_rule.whole")}}
               if part and held else {}),
            "rule": rule(part, graph, internal=graph and bool(part) and not entries),
            **({"concurrent": prompts.text("author.scope.concurrent")} if found and concurrent else {}),
            **({"concurrent_layers": prompts.text("author.scope.concurrent.layers")}
               if found and concurrent and across and drafting else {}),
            **({"written_beside": {"scopes": list(beside), "note": prompts.text("author.scope.concurrent.scopes")}}
               if found and concurrent and drafting and beside else {}),
            **({"size": {**size, "note": _size_note(size)}} if found and size else {}),
            **({"present": {"files": present, "of": len(part["files"]),
                            "note": prompts.text("author.scope.part_rule.present")}}
               if part and type(present) is int and present > 0 else {})}


def knowledge_bound(tokens):
    """How many knowledge records the brief of a scope of ``tokens`` of original source names at most:
    MAX_KNOWLEDGE_IDS for every KNOWLEDGE_TOKENS it holds, a part of them counted as the whole, and
    never fewer than MAX_KNOWLEDGE_IDS, which is also the bound of a call that names no scope. So a
    scope that holds what two scopes of KNOWLEDGE_TOKENS held names as many records as the two did."""
    return MAX_KNOWLEDGE_IDS * max(1, -(-tokens // KNOWLEDGE_TOKENS))


def _size_note(size):
    """The words beside what a call is told of its scope's size (size_share): how to write to its share,
    or that the target gives this scope no size to write to and why."""
    if "share_tokens" in size:
        return prompts.text("author.scope.size")
    return prompts.text("author.scope.size.unbound" if "target_tokens" in size else "author.scope.size.unmeetable")


def rule(part=None, graph=False, internal=False):
    """What the author of a call for some capabilities is to write and to leave alone; ``part`` is one
    part of a group that is too large for one session ({"part", "parts"}): the original files the
    index of its lent files names as its part, with what they implement, which in a job on a
    graph-contract manifest (``graph``) is the external contract entries those files define, and
    for a group that has no entry (``internal``: its capabilities are internal) what the external
    contract of others needs of them. Every part is told that the other files of the group are
    another call's to write."""
    if not part:
        return prompts.text("author.scope.rule")
    told = {"part": part["part"], "parts": part["parts"], "others": prompts.text("author.scope.part_rule.others")}
    if internal:
        return prompts.render("author.scope.part_rule.internal", **told)
    return prompts.render("author.scope.part_rule.graph", **told) if graph else prompts.render("author.scope.part_rule", **told)
