# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job reads of the original's structure, for what it tells its authors and its controller.

A job whose manifest was bound to a structure index (its plan holds the ``understanding`` block:
bound) says three things more than any other job, each from the references between two files of
the original:

- to an author call, in the index of the files it is lent (source_reference): the original files
  that the lent code of the call's own capabilities refers to and that the call is not lent
  (not_lent), and the names of that code that other kept capabilities use (relied_on);
- to its controller and in its delivery: the scopes of one dependency layer whose original files
  refer to each other (scope_references, by scopes.same_layer_references).

The references have two sources, and each one says which it is from (``by``):

- nanolize's own import table of the original (capabilities._static_evidence over a snapshot of
  the reviewed original, read by scope_check's rule): every Python import, also one written
  inside a function, with its line, resolved to the file of the imported module, and the names a
  ``from`` statement imports from that module. It does not know where a name is defined or used;
- the binding report that the bind wrote beside the index (understanding.bind_understanding, its
  ``sites``): the references between files of two different capabilities that the index resolved
  through an import or a file path, with the line and, where one leads to a definition, that
  definition's name: a call, an instantiation, a base class, an include. A report holds at most
  understanding.MAX_REPORT_SITES of them and says how many it left out, which the job's record
  repeats. Hint edges are not in ``sites`` and are never read here.

The job never opens the index and never starts the tool that built it: the binding report is a
JSON file that nanolize wrote, and the job reads the one that was made for its block (the same
graph and the same ownership, binding_report), in the stores that the boundary of the job's
sessions keeps from them (stores). It keeps what it read in its own directory (RECORD), so that
every call of the job is told from the same references, whatever happens to the store afterwards.
The job's directory is private state too: no session of the job can read it
(codex_boundary.private_paths). What reaches an author is what source_reference writes into the
index of its lent files: paths of the original's source files, lines of files the author is lent,
and names those lines import or use.

A job whose manifest has no block reads nothing here and is told what it always was (read: None).
A bound job whose binding report is not found (a job directory outside a run's state, a report
that was removed) has the import table alone: what was not lent and the scopes are told as the
imports show them, and the names others use are the ones they import. A source that could not be
read is looked for again by the next call, and the delivery says which sources the job had
(sources). Nothing here stops a job or an author call: what cannot be read is left out.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import threading
import tokenize
import uuid
from pathlib import Path, PurePosixPath

RECORD = "structure.json"   # in the job directory: the references the job read
SCHEMA = 1
STORE = "code-index"        # in a run's state: the structure indexes and their binding reports (stores)
MAX_REPORTS = 200           # binding reports of a store that are looked at for the one of the job's block
MAX_REPORT_BYTES = 256 * 1024 * 1024
MAX_REFERENCES = 500_000    # references a record keeps; it says when it left some out
MAX_NAME = 300              # characters of a name taken from a binding report or an import statement
MAX_IMPORTED = 100          # names of one import statement that a record keeps
MAX_NOT_LENT = 60           # files an author call is told it is not lent; it counts them all
MAX_SITES = 3               # places named for one such file; it counts them all
MAX_RELIED = 200            # names an author call is told other capabilities use; it counts them all
MAX_USERS = 12              # capabilities named as the users of one name
MAX_PAIRS = 40              # pairs of scopes a controller and a delivery are told; the rest is counted
KINDS = ("imports", "calls", "instantiates", "references", "extends", "decorates")  # understanding.REFERENCE_KINDS

_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAKING = threading.Lock()  # one making of a record at a time in a process: the author calls of a group start together


def _stops():
    """The stops of a job's worker (execution.WORKER_STOPS): raised wherever its main thread is,
    never something to pass over."""
    from .execution import WORKER_STOPS
    return WORKER_STOPS


def bound(plan):
    """The ``understanding`` block of ``plan`` where its manifest was bound to a structure index
    (understanding.bind_understanding), else None: a plan without a block, a block of another
    provider or of an earlier version, or one without the two digests a binding report is found by."""
    block = plan.get("understanding") if isinstance(plan, dict) else None
    if not isinstance(block, dict) or block.get("schema_version") != 2 or block.get("provider") != "codegraph":
        return None
    if not all(isinstance(block.get(key), str) and _DIGEST.fullmatch(block[key]) for key in ("graph_sha256", "ownership_sha256")):
        return None
    return block


def stores(job_dir):
    """Where the structure indexes of the state that holds the job at ``job_dir`` are kept, with
    their binding reports: the store of the review's state where the job is a review's
    (``<state>/jobs/jobs/<job id>`` and ``<state>/code-index``), and the store in the directory
    its ExecutionController keeps its jobs in (``<state>/jobs/<job id>`` and
    ``<state>/code-index``). Only for a job in a state with the controller's registry, at its
    real place: these are the conditions under which codex_boundary.private_paths keeps both
    stores from every session of the job, so nothing is read here that a session could read.
    Nothing for any other job directory (one that is no ExecutionController's, a fork's)."""
    jobs = Path(os.path.realpath(job_dir)).parent
    if jobs.name != "jobs" or not os.path.lexists(jobs.parent / "registry.lock"):
        return []
    state = jobs.parent
    return [*([state.parent / STORE] if state.name == "jobs" else []), state / STORE]


def binding_report(job_dir, block, first=()):
    """The binding report of ``block`` in the stores of the state that holds ``job_dir`` (stores:
    ``<store>/<tree>/binding-*.json``), or None: no store, or no report in one that was made for
    this graph and this ownership. A report is named by the digest of the manifest that was bound,
    which a job's own plan no longer has once its tests are designed, so it is found by what it
    says of itself; two reports of one graph and one ownership hold the same sites. ``first``:
    manifest digests whose report is looked at before the others. A file that is no report, a link
    and a file too large to be one are passed over."""
    wanted = {"binding-" + digest[:16] + ".json" for digest in first if isinstance(digest, str)}
    for store in stores(job_dir):
        try:
            found = sorted(store.glob("*/binding-*.json"),
                           key=lambda path: (path.name not in wanted, path.as_posix()))[:MAX_REPORTS]
        except OSError:
            continue
        for path in found:
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_REPORT_BYTES:
                    continue
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                continue
            if (isinstance(report, dict) and report.get("operation") == "understanding_binding"
                    and isinstance(report.get("sites"), dict)
                    and all(report.get(key) == block[key] for key in ("graph_sha256", "ownership_sha256"))):
                return report
    return None


def _reported(report, inventory):
    """The fact references of a binding report between two files of ``inventory``, each once:
    {"from", "to", "line", "kind", "name", "by": "index"} and ``symbol`` where the reference leads
    to a definition (``name`` is then that definition's name in its file). A site that is not
    shaped as a bind writes it is passed over: the file is read as data. So is a name that is
    none: an author is told a name word for word (not_lent, relied_on), so it is held to what a
    page may show of the same field and to being one word (understanding.printable: no line
    break, no control or format character, no white space, MAX_NAME characters at most). The
    reference stands without it, as one to a file."""
    from .understanding import printable
    found = {}
    for sites in report["sites"].values():
        for site in sites if isinstance(sites, list) else ():
            if not isinstance(site, dict):
                continue
            here, there, kind, name = site.get("path"), site.get("to"), site.get("kind"), site.get("name")
            if not (isinstance(here, str) and isinstance(there, str) and isinstance(kind, str)):
                continue
            line = site.get("line") if type(site.get("line")) is int and site["line"] > 0 else 0
            if here not in inventory or there not in inventory or here == there or kind not in KINDS:
                continue
            name = printable(name, MAX_NAME, word=True) or ""
            symbol = bool(name) and site.get("module") is not True
            found[(here, there, line, kind, name)] = {
                "from": here, "to": there, "line": line, "kind": kind, "name": name, "by": "index",
                **({"symbol": True} if symbol else {})}
    return [found[key] for key in sorted(found)]


# Named at a module's top level, these let its code bind names that its text does not show.
_OPEN = frozenset({"globals", "locals", "vars", "exec"})
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _top_level(tree):
    """What the text of a Python module (its parsed ``tree``) says of the names the module has
    once it is imported:

    - ``names``: what its own code binds at the top level, also inside an ``if``, a ``try`` or a
      loop: a definition, an import under the name it is bound to, a target of an assignment, a
      loop or a ``with``, an assignment expression (also one inside a comprehension, whose own
      variables are not the module's), and a name that a function declares global. Nothing else
      that a function or a class binds inside itself;
    - ``objects``: those of them that are bound otherwise than by ``from . import name``, which
      binds the submodule of that name itself;
    - ``touched``: the submodules that ``from .name import ...`` statements import, and so leave
      as attributes of a package, without binding them;
    - ``stars``: the lines of its star imports, which bind names the text does not show;
    - ``dynamic``: its code can bind names the text does not show at all: it binds
      ``__getattr__`` (a definition, an assignment or an import of it), which answers for names
      the module never binds, or it names ``globals``, ``locals``, ``vars``, ``exec`` or
      ``sys.modules`` at the top level;
    - what a star import of the module itself takes: ``exports``, the strings of its ``__all__``
      where that is written once, at the top level and as a list of them, and named nowhere
      else in the file (None where it is made in any other way), and ``public``, True where
      the file names no ``__all__``, so that every name without a leading underscore is taken."""
    objects, relative, touched, stars, opened = set(), set(), set(), [], False
    stack = [(tree, False)]
    while stack:
        parent, inner = stack.pop()  # inner: inside a comprehension
        for node in ast.iter_child_nodes(parent):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                objects.add(node.name)
                continue  # what its body binds is its own
            if isinstance(node, ast.Lambda):
                continue
            if isinstance(node, ast.Import):
                objects.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                stars.extend(node.lineno for alias in node.names if alias.name == "*")
                submodules = bool(node.level) and not node.module  # from . import name: the submodule itself
                for alias in node.names:
                    if alias.name != "*":
                        (relative if submodules and alias.asname in (None, alias.name) else objects).add(alias.asname or alias.name)
                if node.level == 1 and node.module:
                    touched.add(node.module.split(".")[0])
            elif isinstance(node, ast.NamedExpr):
                objects.add(node.target.id)
            elif isinstance(node, ast.Name):
                opened = opened or node.id in _OPEN
                if isinstance(node.ctx, ast.Store) and not inner:
                    objects.add(node.id)
            elif isinstance(node, ast.Attribute):
                opened = opened or (node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys")
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                objects.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                objects.add(node.rest)
            stack.append((node, inner or isinstance(node, _COMPREHENSIONS)))
    listed, lists, uses = None, 0, 0
    for node in ast.walk(tree):  # the whole file: also what a function says of the module's names
        if isinstance(node, ast.Global):
            objects.update(node.names)
        uses += isinstance(node, ast.Name) and node.id == "__all__"
    names = objects | relative
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id == "__all__":
                lists += 1
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    value = None
                if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
                    listed = set(value)
    return {"names": names, "objects": objects, "touched": touched, "stars": stars,
            "dynamic": opened or "__getattr__" in names, "public": not uses,
            "exports": listed if uses == 1 and lists == 1 else None}


def _binds(root, snapshot, same, rows):
    """Two questions about the original at ``root``, as (has, binds):

    ``has(target, name)``: whether the package file ``target`` (an ``__init__.py``) itself has
    ``name`` once it is imported, as far as text says. ``from pkg import name`` takes the name
    the package's file has and, where the file has none, the submodule ``pkg.name``, which the
    import system finds: a compiled extension, a module that a build generates and Git ignores,
    a package without an ``__init__.py``. Such a submodule is no name of the package's file, and
    whoever writes that file must not bind it there.

    The file has the name where its own top-level code binds it (_top_level), or where a module
    it imports with a star hands it on: by that module's ``__all__``, or without one as a name
    without a leading underscore that the module has by the same rule (for a package also a
    submodule that its own imports leave as its attribute). Where the text cannot say, the
    answer is yes, as it was before this question was asked: a file whose code can bind names
    its text does not show (``dynamic``), a star import of a module that is no file of ``same``
    (the files that hold the bytes the plan names; ``rows``, the import table's, say which file
    a star import leads to: none for a module outside the repository, for a test, for an
    extension), a file that cannot be read as the bytes the snapshot hashed. What the answer
    misses is a name that is bound in a way no text of the file shows: an attribute that
    another module sets on this one, a helper that is given the module to fill.

    ``binds(target, name)``: whether the text of the package file binds ``name`` to something
    else than its own submodule of that name (``from .main import main`` beside ``main.py``):
    the name is then the file's, whatever module has it too. No where the file cannot be read."""
    known, starred, answers = {}, {}, {}
    for row in rows:
        if row.get("names") == ["*"]:  # one entry for each star import of a line: the files of its module
            starred.setdefault((row["path"], row["line"]), []).append(
                [target for target in row.get("local_targets", ()) if target != row["path"]])

    def read(name):
        if name not in known:
            known[name] = None
            entry, path = snapshot["files"].get(name), Path(root) / name
            if name in same and isinstance(entry, dict) and "symlink_target" not in entry:
                try:
                    if path.is_symlink() or not path.is_file():
                        raise OSError("no ordinary file")
                    with path.open("rb") as stream:
                        data = stream.read(entry["size"] + 1)
                    if hashlib.sha256(data).hexdigest() == entry["sha256"]:
                        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
                        known[name] = _top_level(ast.parse(data.decode(encoding), filename=name))
                except (OSError, SyntaxError, UnicodeError, ValueError, RecursionError, MemoryError):
                    pass  # not readable as the text the snapshot analyzed: nothing is known of it
        return known[name]

    def reached(target, name, seen):
        facts = read(target)
        if facts is None or facts["dynamic"] or name in facts["names"]:
            return True
        if target in seen:
            return False  # asked already for this name (star imports may lead in a circle): nothing more from here
        seen.add(target)
        for line in facts["stars"]:
            imports = starred.get((target, line))
            # A star import whose module is no file here may bring any name; one that is brings what that file hands on.
            if not imports or not all(imports) or any(handed(source, name, seen) for sources in imports for source in sources):
                return True
        return False

    def handed(source, name, seen):
        """Whether a star import of the module file ``source`` brings ``name`` with it."""
        facts = read(source)
        if facts is None:
            return True
        if facts["exports"] is not None:
            return name in facts["exports"]
        if facts["public"] and name.startswith("_"):
            return False
        return (PurePosixPath(source).name == "__init__.py" and name in facts["touched"]) or reached(source, name, seen)

    def has(target, name):
        if (target, name) not in answers:
            answers[target, name] = reached(target, name, set())
        return answers[target, name]

    def binds(target, name):
        facts = read(target)
        return facts is not None and name in facts["objects"]

    return has, binds


def _imported(root, inventory):
    """The import table of the original at ``root`` as references between two files of
    ``inventory`` ({path: {"sha256"}}, a plan's): {"from", "to", "line", "kind": "imports", "name":
    the statement, "by": "import_table"}, and ``names`` where a ``from`` statement imports names
    from the module the file is: the file of the statement's own module, not a star, and not the
    names that are modules of their own, which the statement's other references are.

    The statement's own module is the file whose module name ends as the statement's does; where
    a package holds a module of its own name (``plugins/plugins.py`` beside
    ``plugins/__init__.py``) and both are among the statement's files, it is the package. A name
    counts for a package's ``__init__.py`` only where that file has it (_binds): one it has not
    is taken for a submodule without a source file here, which is no name of the package's file.
    A name that is a module of the inventory counts for the package's file too where the file's
    text binds it to something else (``from .main import main``). A module that is no package
    has no submodules, so every name imported from it is one of its own.

    The files are the ones scope_check reads the same table for (_table_references). Only files
    that hold the bytes the plan names are read and named: a file that differs says nothing of
    the plan's original."""
    from .capabilities import _source_inventory, _static_evidence
    from .repository import collect_snapshot
    from .scope_check import _leaf

    snapshot = collect_snapshot(root)
    same = {name for name, entry in _source_inventory(snapshot).items()
            if isinstance(inventory.get(name), dict) and inventory[name].get("sha256") == entry["sha256"]}
    rows = _static_evidence(snapshot, same, None)["static_evidence"]["imports"]
    has, binds = _binds(root, snapshot, same, rows)
    found = {}
    for row in rows:
        names = row.get("names")
        module = "." * row.get("level", 0) + row.get("module", "")
        targets = [target for target in row.get("local_targets", ()) if target != row["path"] and target in same]
        # The file of the module the statement names, and the files of the names that are modules themselves.
        last = str(row.get("resolved_module") or "").split(".")[-1]
        packages = {PurePosixPath(target).parent for target in row.get("local_targets", ())
                    if PurePosixPath(target).name == "__init__.py" and _leaf(target) == last}
        own = {target for target in targets if last and _leaf(target) == last
               and (PurePosixPath(target).name == "__init__.py" or PurePosixPath(target).parent not in packages)}
        modules = {_leaf(target) for target in targets if target not in own}
        said = ("import " + module if names is None else "from " + module + " import " + ", ".join(names))[:MAX_NAME]
        for target in targets:
            item = {"from": row["path"], "to": target, "line": row["line"], "kind": "imports", "name": said,
                    "by": "import_table"}
            if names is not None and names != ["*"] and target in own:
                package = PurePosixPath(target).name == "__init__.py"
                taken = [name for name in names if isinstance(name, str) and name != "*"
                         and (binds(target, name) if name in modules else not package or has(target, name))]
                if taken:
                    item["names"] = taken[:MAX_IMPORTED]
            found[(row["path"], target, row["line"], said)] = item
    return [found[key] for key in sorted(found)]


def build(config, plan, earlier=None):
    """The job's record of the original's references, for the block of ``plan`` (bound): what the
    import table and the binding report say, each where it can be read (``import_table`` and
    ``binding_report`` say whether it was). None for a plan without a block. ``earlier``: a record
    of the same block that lacks a source; what it holds of the other source is kept as it is, so
    that only the source that is missing is read again."""
    block = bound(plan)
    if block is None:
        return None
    inventory = plan.get("inventory") if isinstance(plan.get("inventory"), dict) else {}

    def kept(source, flag):
        """What ``earlier`` holds of one source, when it read that source."""
        if earlier is None or earlier.get(flag) is not True:
            return None
        return [item for item in earlier["references"] if isinstance(item, dict) and item.get("by") == source]

    table = kept("import_table", "import_table")
    if table is None:
        try:
            table = _imported(Path(config["root"]), inventory)
        except Exception as error:
            if isinstance(error, _stops()):
                raise
            # An original that cannot be read as a repository now (a Git call that fails or times out among
            # the reasons): the imports are not known, the record says so, and the next call tries again.
            table = None
    reported, left_out = kept("index", "binding_report"), (earlier or {}).get("report_sites_left_out")
    if reported is None:
        selection = config.get("selection") if isinstance(config.get("selection"), dict) else {}
        report = binding_report(config["job_dir"], block, (selection.get("manifest_sha256"), plan.get("manifest_sha256")))
        reported, left_out = (_reported(report, inventory), report.get("sites_left_out")) if report else (None, None)
    references = [*(reported or ()), *(table or ())]
    return {"schema_version": SCHEMA, "graph_sha256": block["graph_sha256"], "ownership_sha256": block["ownership_sha256"],
            "import_table": table is not None, "binding_report": reported is not None,
            "references": references[:MAX_REFERENCES],
            **({"references_left_out": len(references) - MAX_REFERENCES} if len(references) > MAX_REFERENCES else {}),
            # What the report itself left out for its length (understanding.MAX_REPORT_SITES).
            **({"report_sites_left_out": left_out} if type(left_out) is int and left_out > 0 else {})}


def _kept(path, block):
    """The record at ``path`` when it is a record of ``block``, else None (no file, another
    version's, another block's, or no record at all)."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return record if (isinstance(record, dict) and record.get("schema_version") == SCHEMA
                      and all(record.get(key) == block[key] for key in ("graph_sha256", "ownership_sha256"))
                      and isinstance(record.get("references"), list)) else None


def _whole(record):
    return record is not None and record.get("import_table") is True and record.get("binding_report") is True


def read(config, plan):
    """The job's record of the original's references (build), made the first time it is asked for
    and kept in the job's directory (RECORD). A kept record that read both sources is read again
    as it is. One that lacks a source (the original could not be read then, or no report was
    found) is completed where it can be now: only the missing source is looked for again, and the
    record is written again when that found something. None for a job whose plan holds no block.

    Calls of one process make the record one at a time (the author calls of a group start
    together, and each would otherwise take its own snapshot of the original); calls of several
    processes each make the same record, and the file is put in place whole."""
    block = bound(plan)
    if block is None:
        return None
    path = Path(config["job_dir"]) / RECORD
    record = _kept(path, block)
    if _whole(record):
        return record
    with _MAKING:
        earlier = _kept(path, block)  # another call of this process may have made it meanwhile
        if _whole(earlier):
            return earlier
        record = build(config, plan, earlier)
        if record != earlier:
            temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                temporary.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
                os.replace(temporary, path)
            except OSError:
                pass  # a record that cannot be kept is still this call's
            finally:
                temporary.unlink(missing_ok=True)
    return record


def told(config, plan):
    """read for a caller that must go on whatever happens here: None where the record cannot be had
    for any reason but the job's own stop, which is raised as it is."""
    try:
        return read(config, plan)
    except Exception as error:
        if isinstance(error, _stops()):
            raise
        return None


def sources(config, plan):
    """Which of its two sources a bound job could read, for its delivery: {"import_table",
    "binding_report"} as the job's record says, or {"error": the exception's name} where the record
    could not be had. None for a job whose plan holds no block. A job that lacked a source told
    its authors less than it could have, and nothing else says so to its owner."""
    if bound(plan) is None:
        return None
    try:
        record = read(config, plan)
    except Exception as error:
        if isinstance(error, _stops()):
            raise
        return {"error": type(error).__name__}
    return {"import_table": record.get("import_table") is True, "binding_report": record.get("binding_report") is True}


def places(references):
    """``references`` (a record's) as the places that refer, without the report's words for an
    import that the import table has too. The table names an import by its statement, at the line
    the statement starts on. The report names it by each imported name, at that name's line: for a
    statement written over several lines these are other lines, and none is a place of its own.
    So where the table has an import from one file to another, the report's imports between those
    two files are left out. Its calls, base classes and uses stay, and so does an import that the
    report alone has (it follows a re-exported name to the file that defines it)."""
    tabled = {(item["from"], item["to"]) for item in references if item["by"] == "import_table"}
    return [item for item in references
            if not (item["by"] == "index" and item["kind"] == "imports" and (item["from"], item["to"]) in tabled)]


def _owners(plan):
    """{file: the kept capabilities that own it} of ``plan``, and the kept capabilities."""
    kept = {name for name in (plan.get("selection") or {}).get("kept", []) if isinstance(name, str)}
    owners = {}
    for node in plan.get("capabilities", []):
        if isinstance(node, dict) and node.get("id") in kept:
            for name in node.get("files") or []:
                if isinstance(name, str):
                    owners.setdefault(name, []).append(node["id"])
    return owners, kept


def _present(plan):
    """The files of the original that a candidate of ``plan`` holds by the plan: those of the kept
    capabilities, those no capability owns, and the carried ones."""
    from .capabilities import carried_paths
    selection = plan.get("selection") or {}
    return ({name for name in selection.get("retained_files") or [] if isinstance(name, str)}
            | set(carried_paths(plan, measured=True)))


def _spoken(name, path):
    """A definition's name as the index has it, in the words of the file's language: Python's
    ``Class.method`` for the index's ``Class::method``; any other file's name as it is."""
    return name.replace("::", ".") if path.endswith((".py", ".pyi")) else name


def not_lent(record, plan, own, lent, held=(), hidden=()):
    """What an author call is told of the original files that the code it is lent refers to and that
    it is not lent: (entries, how many more there are). ``own``: the lent files of the call's own
    capabilities, whose code is the call's to write; ``lent``: every file the call is lent, and
    every other file that is the call's own (source_reference._structure). ``held``: the files the
    verifier puts into every candidate itself (the seal's protected paths); ``hidden``: the test
    modules a check runs by name, which are named to no author.

    One entry for each file that a file of ``own`` refers to and that is not in ``lent``: ``file``,
    ``kept`` (whether a candidate of the job holds the file: a kept capability owns it, it is
    carried, or the verifier puts it there; False for a file that only capabilities outside the
    selection own), ``references`` (how many places refer to it) and ``referenced_in``, the first
    MAX_SITES of those places: the lent file, the line there where the source names one, the kind
    of reference and the name that is imported or used (an import by its statement, a definition
    by its name in the words of its file's language). An import that the import table and the
    report both name is one place, told as the statement it is (places). The files the job leaves
    out come first, then by path; at most MAX_NOT_LENT."""
    present, found = _present(plan) | set(held), {}
    for item in places(record["references"]):
        if item["from"] in own and item["to"] not in lent and item["to"] not in hidden:
            found.setdefault(item["to"], {}).setdefault((item["from"], item["line"], item["kind"]), item)
    entries = []
    for name in sorted(found, key=lambda name: (name in present, name)):
        said = [found[name][key] for key in sorted(found[name])]
        entries.append({"file": name, "kept": name in present, "references": len(said), "referenced_in": [
            {"file": item["from"], **({"line": item["line"]} if item["line"] else {}), "kind": item["kind"],
             **({"name": item["name"] if item["by"] == "import_table" else _spoken(item["name"], name)} if item["name"] else {})}
            for item in said[:MAX_SITES]]})
    return entries[:MAX_NOT_LENT], max(0, len(entries) - MAX_NOT_LENT)


CARRIED = "carried files"  # in ``used_by``: the original's files the verifier carries; no capability id holds a space


def relied_on(record, plan, own, capabilities):
    """What an author call for ``capabilities`` is told of the names in the files it writes that
    other kept capabilities use: (entries, how many names more there are). ``own``: the lent files
    of the call's own capabilities.

    A name counts for a file of ``own`` when another capability's file imports it from that file
    (the import table's ``from`` statements: the name has to stay importable from there, also
    where the file only passes it on) or refers to its definition there (the binding report's
    references that lead to a definition: a call, a base class, a use). So a name that a package
    passes on is told for the package's file and for the file that defines it. A use counts when
    a kept capability that is none of ``capabilities`` owns the file it is written in and does
    not own the other file too. One entry for each file of ``own`` that holds such names:
    ``file`` and ``names``, each name with the capabilities that use it (``used_by``, the first
    MAX_USERS). By path and name; at most MAX_RELIED names in all. Without a binding report: the
    imported names alone.

    A use in a file the manifest carries counts whoever owns that file: for the capability that
    owns it where that is another one, else as CARRIED. The carried code is the original's and
    stays, so a name it uses that an author renames or drops is gone for it."""
    owners, kept = _owners(plan)
    mine, found = set(capabilities or ()), {}
    from .capabilities import carried_paths
    carried = set(carried_paths(plan))
    for item in record["references"]:
        if item["to"] not in own:
            continue
        if item.get("by") == "index" and item.get("symbol"):
            names = [_spoken(item["name"], item["to"])]
        elif item.get("by") == "import_table":
            names = [name for name in item.get("names") or () if isinstance(name, str)]
        else:
            continue
        users = [name for name in owners.get(item["from"], ())
                 if name not in mine and name not in owners.get(item["to"], ())]
        if not users and item["from"] in carried:
            # A carried file is in every candidate as the original wrote it, and no author can open it: what
            # it uses of the call's files has to stay, also where the call's own capability owns the carried
            # file or none does (another capability that owns it is named above, as for any of its files).
            users = [CARRIED]
        for name in names if users else ():
            found.setdefault(item["to"], {}).setdefault(name, set()).update(users)
    entries, left, named = [], MAX_RELIED, 0
    for name in sorted(found):
        names = sorted(found[name])
        named += len(names)
        if names[:left]:
            entries.append({"file": name, "names": [{"name": symbol, "used_by": sorted(found[name][symbol])[:MAX_USERS]}
                                                    for symbol in names[:left]]})
            left -= len(names[:left])
    return entries, named - (MAX_RELIED - left)


def scope_references(config, plan):
    """The scopes of one dependency layer of ``plan`` whose original files refer to each other, as
    the job's record of the original's references shows them (scopes.same_layer_references):
    {"pairs": [...]}, each pair with scope ids, the layer and counts, no path; at most MAX_PAIRS,
    those with the most places that refer, in the report's order, with ``omitted_pairs`` for the
    rest. {} for a job whose manifest has no block, where the record cannot be had or the plan has
    no partition yet, and where no two scopes of a layer refer to each other."""
    from .scopes import same_layer_references
    record = told(config, plan)
    if not record:
        return {}
    try:
        pairs = same_layer_references(plan, places(record["references"]))
    except Exception as error:
        if isinstance(error, _stops()):
            raise
        return {}  # a plan that has no partition yet, or a record that is not shaped as one, says nothing
    if not pairs:
        return {}
    shown = set(sorted(range(len(pairs)), key=lambda place: (-pairs[place]["references"], place))[:MAX_PAIRS])
    return {"pairs": [pair for place, pair in enumerate(pairs) if place in shown],
            **({"omitted_pairs": len(pairs) - MAX_PAIRS} if len(pairs) > MAX_PAIRS else {})}
