# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What became of each original check that does not stay in acceptance as its owner wrote it, and of
each of its tests.

A conversion to a graph contract leaves a check out whole when one of its tests certainly uses a
private name (graph_contract.convert). The tests of the same files that use only the public interface
leave acceptance with it, and until now nothing after the conversion report knew: a job could end
succeeded while behaviour that only those tests pinned had changed. This module keeps two records, so
that what left is seen where the owner decides and counted where the job is judged.

The decision record is part of the manifest (``original_checks``) and so of the plan: one entry per
check that left, with the owner's check entry unchanged (a later replay runs it), why it left, and its
test functions as a reading of the files finds them, each marked ``coupled`` or not. Nothing is run to
write it, so a number taken from it counts test functions as written: a parametrized test is one,
and it is a lower bound of the cases a test runner would report. A converter that decides by test
function adds a ``disposition`` to a test, which every reader then takes instead of ``coupled``
(public). ``deselected`` is a test of the check's files that its -k, -m or --deselect never ran: it was no
criterion of the check, so it is neither public nor coupled, no gap and no criterion again.

The outcome record is the job's (``original-checks.json`` in its directory): for every test the state
it ends in, ``kept`` (still a criterion), ``migrated`` (a designed test stands for it), ``excluded``
(judged internal, with the reason) or ``unverified``. While a test is unverified the delivery
acceptance lists the gap GAP, which is missing evidence and no failure, so the job ends
completed_with_gaps and says how many. A manifest without the record is the manifest it was: no file,
no gap.

A test function is one thing whatever number of left-out checks name it (a check of the whole suite
and one of a single file of it both hold that file's tests). Both records keep the checks as the
manifest has them, so such a test stands under each; every count is of distinct test functions
(distinct), one call settles a test under every check that names it (settle), and a replay runs
its file once.

What other views show of it names a check by its alias (``original-check-N``, in the record's order)
and gives counts; the names of tests and the commands stay in the private records.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

LEFT_OUT = ("private_structure", "outside_contract", "adapts", "split")
DISPOSITIONS = ("kept", "recovered", "migrate", "internal", "not_behavior", "deselected")
SET_ASIDE = frozenset({"internal", "not_behavior", "deselected"})  # dispositions of a test no job needs to verify
DESELECTED = "Its check's own selection (-k, -m or --deselect) deselects it: the check never ran it."  # its reason
STATES = ("kept", "migrated", "excluded", "unverified")
GAP = "original_checks_not_verified"
FILE = "original-checks.json"
MAX_TESTS = 5000   # test functions listed for one check
MAX_NAMES = 20     # names beyond the contract kept for one check
MAX_REASON = 300   # characters of a test's reason
MAX_BYTES = 2 * 1024 * 1024


def _fixture(node):
    """Whether a function is decorated as a pytest fixture, and whether it applies by itself."""
    for decorator in getattr(node, "decorator_list", []):
        call = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = call.attr if isinstance(call, ast.Attribute) else getattr(call, "id", None)
        if name in {"fixture", "yield_fixture"}:
            auto = isinstance(decorator, ast.Call) and any(
                keyword.arg == "autouse" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                for keyword in decorator.keywords)
            return True, auto
    return False, False


def functions(tree, naming=None):
    """The test functions of a parsed test file in the order pytest collects them: (id within the
    file, the function, the class that collects it or None), as repository.pytest_tests lists them
    (repository.holds_tests counts the same): a function at the file's top that is no fixture and
    whose name the project's pytest configuration takes for a test's (``naming``:
    repository.pytest_naming; ``test*`` where None), and such a method of a class pytest collects,
    those it inherits from a class of the file among them (``TestB::test_x``, with TestB)."""
    from .repository import pytest_tests
    return pytest_tests(tree, naming)


def _bound(node):
    """The names a statement at a module's top binds, or None for one that binds none there (a
    call, a condition, a loop): such a statement belongs to every test of the file."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Import):
        return {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return None if any(alias.name == "*" for alias in node.names) else {alias.asname or alias.name
                                                                             for alias in node.names}
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = {item.id for target in targets for item in ast.walk(target) if isinstance(item, ast.Name)}
        return names or None
    return None


def _named(node):
    """The names a statement reads or takes: every name in it and, for a function, its parameters,
    by which a test asks for a fixture."""
    names = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}
    for item in ast.walk(node):
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = item.args
            names |= {argument.arg for argument in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
    return names


def reduced(tree, function, owner=None, naming=None):
    """The part of a test file one test function stands on, as a module of its own: the function;
    what it names at the file's top, each with what that names in turn (an import, with only the
    names that are used; an assignment; another function or class; a fixture it takes by the name
    of a parameter); every fixture that applies by itself; every statement of the file's top that
    binds no name, which runs for all its tests; and, for a method, its class without the other
    tests (named as ``naming`` names a test: repository.pytest_naming). A method the class
    ``owner`` inherits from another class of the file stands in that class, which is without its
    other tests too.

    A reader that judges this module judges the one test: what only another test of the file
    imports or calls is not in it."""
    from .repository import pytest_function, pytest_unittest

    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)

    def alone(node):  # the class without its other tests: helpers, fixtures and set-up stay
        unittest = pytest_unittest(owner)
        body = [item for item in node.body if item is function or not pytest_function(item, naming, unittest)]
        return ast.ClassDef(name=node.name, bases=node.bases, keywords=node.keywords, body=body or [ast.Pass()],
                            decorator_list=node.decorator_list)
    holder = next((node for node in tree.body if isinstance(node, ast.ClassDef)
                   and any(item is function for item in node.body)), None)
    trimmed = {id(node): alone(node) for node in (owner, holder) if node is not None and owner is not None}
    start = function if owner is None else trimmed[id(owner)]
    chosen = {}  # position at the file's top -> the statement, or the part of an import that is used
    wanted = _named(start)
    for index, node in enumerate(tree.body):
        if node is function or node is owner:
            chosen[index] = start
        elif _bound(node) is None or (isinstance(node, kinds) and _fixture(node)[1]):
            chosen[index] = node
            wanted |= _named(node)
    grew = True
    while grew:
        grew = False
        for index, node in enumerate(tree.body):
            bound = _bound(node)
            if index in chosen and not isinstance(node, (ast.Import, ast.ImportFrom)) or not bound or not bound & wanted:
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                used = [alias for alias in node.names
                        if ((alias.asname or alias.name).split(".")[0] if isinstance(node, ast.Import)
                            else alias.asname or alias.name) in wanted]
                if index in chosen and len(chosen[index].names) == len(used):
                    continue
                part = (ast.Import(names=used) if isinstance(node, ast.Import)
                        else ast.ImportFrom(module=node.module, names=used, level=node.level))
                chosen[index] = ast.copy_location(part, node)
            else:
                chosen[index] = trimmed.get(id(node), node)
                wanted |= _named(chosen[index])
            grew = True
    return ast.fix_missing_locations(ast.Module(body=[chosen[index] for index in sorted(chosen)], type_ignores=[]))


def tests_of(sources, coupled, naming=None):
    """The ``tests`` of a decision entry: the test functions of ``sources`` ({file: text}, in the
    order of the file names; functions, by ``naming``), each with whether ``coupled(module)`` says
    the part of the file it stands on (reduced) is coupled to structure. (list, whether it was cut
    at MAX_TESTS.) A file that does not parse has no tests here."""
    found = []
    for name in sorted(sources):
        try:
            tree = ast.parse(sources[name])
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        for key, function, owner in functions(tree, naming):
            if len(found) >= MAX_TESTS:
                return found, True
            try:
                verdict = bool(coupled(reduced(tree, function, owner, naming)))
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                verdict = True  # what cannot be read is not called public
            found.append({"id": name + "::" + key, "coupled": verdict})
    return found, False


def public(test):
    """Whether a test of a decision entry uses only the public interface: by its ``disposition``
    when the converter gave one (kept and recovered are, migrate and internal are not, and
    not_behavior and deselected count on neither side: None), else by ``coupled``."""
    disposition = test.get("disposition")
    if disposition is not None:
        return None if disposition in {"not_behavior", "deselected"} else disposition in {"kept", "recovered"}
    return not test.get("coupled")


def normalized(value, clean, known, capabilities):
    """The decision record of a manifest, checked: ``value`` as the module's docstring describes it.
    ``clean(raw check)`` is the manifest's own normalization of a check entry, ``known`` the names
    of the manifest's checks, which an entry may not repeat and a test that was recovered names
    one of, and ``capabilities`` the manifest's capability ids."""
    if not isinstance(value, list) or not value:
        raise ValueError("original_checks must be a nonempty list, or absent")
    if len(json.dumps(value, ensure_ascii=False).encode()) > MAX_BYTES:
        raise ValueError("original_checks is too large")
    result, names = [], set()
    for entry in value:
        if not isinstance(entry, dict) or set(entry) - {"name", "check", "files", "left_out", "names", "tests",
                                                         "tests_truncated"}:
            raise ValueError("Unsupported original_checks fields")
        name = entry.get("name")
        check = clean(entry.get("check"))
        if not isinstance(name, str) or not name or check.get("name") != name:
            raise ValueError("An original_checks entry is named as its check")
        if name in names or name in known:
            raise ValueError("An original_checks entry repeats a check name: " + name)
        names.add(name)
        if entry.get("left_out") not in LEFT_OUT:
            raise ValueError("original_checks left_out must be one of " + ", ".join(LEFT_OUT))
        files, reasons = entry.get("files", []), entry.get("names", [])
        for label, items, most in (("files", files, 10_000), ("names", reasons, MAX_NAMES)):
            if (not isinstance(items, list) or len(items) > most
                    or any(not isinstance(item, str) or not item or len(item) > 1000 for item in items)):
                raise ValueError("original_checks " + label + " must be a short list of text")
        tests, seen = [], set()
        raw = entry.get("tests", [])
        if not isinstance(raw, list) or len(raw) > MAX_TESTS:
            raise ValueError(f"original_checks tests must be a list with at most {MAX_TESTS} entries")
        for test in raw:
            if not isinstance(test, dict) or set(test) - {"id", "coupled", "disposition", "check", "reason",
                                                             "names", "capabilities"}:
                raise ValueError("Unsupported original_checks test fields")
            if {"check", "reason", "names", "capabilities"} & set(test) and "disposition" not in test:
                raise ValueError("A test's check, reason, names and capabilities stand beside its disposition")
            key = test.get("id")
            if not isinstance(key, str) or "::" not in key or len(key) > 1000 or key in seen:
                raise ValueError("An original_checks test needs a unique id of the form file::function")
            seen.add(key)
            if type(test.get("coupled")) is not bool:
                raise ValueError("An original_checks test says whether it is coupled")
            item = {"id": key, "coupled": test["coupled"]}
            if "disposition" in test:
                if test["disposition"] not in DISPOSITIONS:
                    raise ValueError("A test's disposition must be one of " + ", ".join(DISPOSITIONS))
                item["disposition"] = test["disposition"]
            for field, most in (("check", 200), ("reason", MAX_REASON)):
                if field in test:
                    if not isinstance(test[field], str) or not test[field] or len(test[field]) > most:
                        raise ValueError("A test's " + field + " must be short text")
                    item[field] = test[field]
            if "check" in test and test["check"] not in known:
                raise ValueError("A test's check names a check of the manifest")
            # What a converter that decides by test adds: the names beyond the contract the test uses,
            # and the capabilities whose public names it uses (where a migrated test belongs).
            for field, most, length in (("names", 10, 300), ("capabilities", 100, 100)):
                if field in test:
                    items = test[field]
                    if (not isinstance(items, list) or len(items) > most
                            or any(not isinstance(text, str) or not text or len(text) > length for text in items)):
                        raise ValueError("A test's " + field + " must be a short list of text")
                    if field == "capabilities" and set(items) - set(capabilities):
                        raise ValueError("A test's capabilities must be capabilities of the manifest")
                    item[field] = list(items)
            tests.append(item)
        clean_entry = {"name": name, "check": check, "files": sorted(files), "left_out": entry["left_out"],
                       "names": list(reasons), "tests": tests}
        if entry.get("tests_truncated") is True:
            clean_entry["tests_truncated"] = True
        result.append(clean_entry)
    return result


KINDS = ("criterion", "migrate", "set_aside", "left_public", "left_coupled")


def kind(test):
    """What a conversion decided for a test of a decision entry, as a review says it before any job:
    ``criterion`` (it is in acceptance again: its file stays a check, or it was recovered into
    another), ``migrate`` (the test design is asked to write it another way, and it is unverified
    until it has), ``set_aside`` (it tests private structure alone, or nothing, or its check never
    ran it: deselected), else it left with its check and nothing judges it: ``left_public`` when it
    uses only the public interface, ``left_coupled`` otherwise."""
    disposition = test.get("disposition")
    if disposition in {"kept", "recovered"}:
        return "criterion"
    if disposition == "migrate":
        return "migrate"
    if disposition in SET_ASIDE:
        return "set_aside"
    return "left_coupled" if test.get("coupled") else "left_public"


def review(record, checks=()):
    """What a review page is given of a decision record, before anything is submitted: per check its
    alias, its capabilities, why it left and its test functions as numbers (``functions``), and
    for each number what the conversion decided (``tests``: kind). A test that two checks name has
    one number, so a page counts it once under any selection. No name of a check or a test.

    A test that is a criterion again is one while the check that runs it is in the selection
    (outcome). So that a page can count within a selection, ``runs`` gives for each number the
    place in ``runners`` of the check that runs it (None: no check does, or it is not among
    ``checks``, the manifest's), and a runner is the capabilities that check declares and
    whether it is a check of recovered tests, which leaves with any of them (classify_checks),
    where another check needs adaptation."""
    from .recovered_tests import is_recovered_check
    by_name = {check.get("name"): check for check in checks or ()}
    numbers, kinds, runs, runners, places, shown = {}, [], [], [], {}, []
    for index, entry in enumerate(record or []):
        functions = []
        for test in entry["tests"]:
            if test["id"] not in numbers:
                numbers[test["id"]] = len(kinds)
                kinds.append(kind(test))
                runner = by_name.get(test.get("check")) if kinds[-1] == "criterion" else None
                if runner is not None and test["check"] not in places:
                    places[test["check"]] = len(runners)
                    runners.append({"capabilities": list(runner.get("capabilities", [])),
                                    "recovered": bool(is_recovered_check(runner))})
                runs.append(None if runner is None else places[test["check"]])
            functions.append(numbers[test["id"]])
        shown.append({"check": "original-check-" + str(index + 1),
                      "capabilities": list(entry["check"].get("capabilities", [])), "left_out": entry["left_out"],
                      "tests": len(functions), "functions": functions})
    return {"checks": shown, "tests": kinds, "runs": runs, "runners": runners}


def published(checks, kinds, runs=None, runners=None):
    """A review's view (review) as a published plan holds it, read back and checked: the same view,
    or ValueError. A plan published before the conversion decided by test function has checks
    with a count of tests and no ``functions``, and one from before a page counted within the
    selection has no ``runs``; each stays what it was."""
    if not isinstance(checks, list) or not isinstance(kinds, list) or any(kind not in KINDS for kind in kinds):
        raise ValueError("Unsupported original_checks view")
    result = []
    for item in checks:
        if not isinstance(item, dict):
            raise ValueError("Unsupported original_checks view")
        alias, capabilities, functions = item.get("check"), item.get("capabilities"), item.get("functions")
        if (not isinstance(alias, str) or not alias.startswith("original-check-") or not alias[15:].isdecimal()
                or item.get("left_out") not in LEFT_OUT or not isinstance(capabilities, list)
                or type(item.get("tests")) is not int or item["tests"] < 0):
            raise ValueError("Unsupported original_checks view")
        entry = {"check": alias, "capabilities": capabilities, "left_out": item["left_out"], "tests": item["tests"]}
        if functions is not None:
            if (not isinstance(functions, list) or len(functions) != item["tests"]
                    or any(type(number) is not int or not 0 <= number < len(kinds) for number in functions)):
                raise ValueError("Unsupported original_checks view")
            entry["functions"] = list(functions)
        result.append(entry)
    view = {"checks": result, "tests": list(kinds)}
    if runs is not None or runners is not None:
        if (not isinstance(runs, list) or not isinstance(runners, list) or len(runs) != len(kinds)
                or any(place is not None and (type(place) is not int or not 0 <= place < len(runners)) for place in runs)
                or any(not isinstance(runner, dict) or set(runner) != {"capabilities", "recovered"}
                       or not isinstance(runner["capabilities"], list) or type(runner["recovered"]) is not bool
                       or any(not isinstance(name, str) for name in runner["capabilities"]) for runner in runners)):
            raise ValueError("Unsupported original_checks view")
        view.update(runs=list(runs), runners=[{"capabilities": list(runner["capabilities"]),
                                               "recovered": runner["recovered"]} for runner in runners])
    return view


def within(record, known):
    """The decision record for a manifest that holds only the checks ``known`` of the manifest it was
    written for: a contract that selects some of a job's checks. A test that a check outside
    ``known`` runs is no criterion there. It stands as a test that left with its check and that
    nothing judges (no disposition: unverified, public), so the record says what that contract
    leaves unjudged and stays one a plan accepts: a manifest whose record names a check it does
    not hold is refused (normalized). Every other test is as it was."""
    return [{**entry, "tests": [test if test.get("check") is None or test["check"] in known
                                else {"id": test["id"], "coupled": bool(test.get("coupled"))}
                                for test in entry["tests"]]} for entry in record or []]


def in_scope(record, kept=None):
    """The entries of a decision record that belong to a selection: those with a capability among
    ``kept``, and those that name none. A check whose capabilities are all outside the scope left
    with them, whatever the conversion did (None: every entry)."""
    return [entry for entry in record or []
            if kept is None or not entry["check"].get("capabilities") or set(entry["check"]["capabilities"]) & set(kept)]


OUTSIDE = "its check is outside the selected scope"


def outcome(record, kept=None, scope=None):
    """The outcome record a job starts from, from its plan's decision record and the capabilities
    its selection keeps (in_scope): every test unverified, except those a converter kept or
    recovered (kept, by the check that runs them) and those it judged internal or no behaviour
    test, or found that their check never ran (deselected: excluded, with the reason). A check
    keeps the alias of its place in the whole record.

    ``scope`` is the plan's classification of its checks under the selection ({"retained",
    "retired", "needs_adaptation"}: lists of checks). A recovered test is a criterion only where
    the check that runs it is retained: one whose check left with the capabilities it belongs to
    is excluded (OUTSIDE: the selection, not the conversion, took it out), and one whose check
    needs adaptation is unverified. Without ``scope`` every named check is taken as retained."""
    checks = []
    chosen = in_scope(record, kept)
    retained = None if scope is None else {check["name"] for check in scope.get("retained", [])}
    retired = set() if scope is None else {check["name"] for check in scope.get("retired", [])}
    for index, entry in enumerate(record or []):
        if not any(entry is other for other in chosen):
            continue
        tests = {}
        for test in entry["tests"]:
            disposition = test.get("disposition")
            state = ("kept" if disposition in {"kept", "recovered"} else
                     "excluded" if disposition in SET_ASIDE else "unverified")
            reason = test.get("reason") or (DESELECTED if disposition == "deselected" else None)
            if state == "kept" and retained is not None and "check" in test and test["check"] not in retained:
                state, reason = ("excluded", OUTSIDE) if test["check"] in retired else ("unverified", None)
            tests[test["id"]] = {"state": state, "public": public(test),
                                 **({"by": test["check"]} if state == "kept" and "check" in test else {}),
                                 **({"reason": reason} if state == "excluded" and reason else {})}
        checks.append({"name": entry["name"], "alias": "original-check-" + str(index + 1),
                       "capabilities": list(entry["check"].get("capabilities", [])), "left_out": entry["left_out"],
                       "tests": tests})
    return {"schema_version": 1, "checks": checks, "summary": summary({"checks": checks})}


def _counts(tests):
    """The counts of some tests of an outcome record. A test that is no behaviour test (public is
    None) is counted in ``tests`` and in its state, and on neither side of public."""
    counts = {"tests": len(tests), "public": sum(test["public"] is True for test in tests),
              **{state: sum(test["state"] == state for test in tests) for state in STATES}}
    counts["public_unverified"] = sum(test["public"] is True and test["state"] == "unverified" for test in tests)
    return counts


_LEAST = ("unverified", "excluded", "migrated", "kept")  # of two states of one test, the one that says less


def distinct(record):
    """The test functions of an outcome record, each once: {test id: its entry}. Where two checks
    that name a test disagree about it, the entry is the one whose state says less: unverified,
    then excluded, then migrated, then kept. (settle writes one state under every check, so they
    disagree only in a record that something else wrote.)"""
    found = {}
    for check in (record or {}).get("checks", []):
        for key, test in check["tests"].items():
            if key not in found or _LEAST.index(test["state"]) < _LEAST.index(found[key]["state"]):
                found[key] = test
    return found


def states(record):
    """{test id: state} of an outcome record, one state for each test function (distinct)."""
    return {key: test["state"] for key, test in distinct(record).items()}


def summary(record):
    """The totals of an outcome record: its checks, their distinct test functions, and how many of
    those are in each state."""
    return {"checks": len(record["checks"]), **_counts(list(distinct(record).values()))}


def by_capability(record):
    """Per capability of the left-out checks, the counts of their distinct tests. A check of several
    capabilities counts under each: the numbers of two capabilities are not added up."""
    held = {}
    for check in record["checks"]:
        for capability in check["capabilities"] or [""]:
            held.setdefault(capability, []).append(check)
    return {capability: _counts(list(distinct({"checks": checks}).values())) for capability, checks in sorted(held.items())}


def view(record):
    """What a result or a report shows of an outcome record: the totals, per check its alias, its
    capabilities and its counts, and the counts per capability. No name of a check or a test. A
    test that two checks name counts in each of them and once in the totals: the counts of two
    checks are not added up."""
    return {"summary": record["summary"],
            "checks": [{"check": check["alias"], "capabilities": check["capabilities"], "left_out": check["left_out"],
                        **_counts(list(check["tests"].values()))} for check in record["checks"]],
            "capabilities": by_capability(record)}


def stored(job_dir, plan):
    """The job's outcome record as it was written: the saved one, else the one its plan starts it
    from; None for a plan without a decision record. This is what the step that settles tests
    writes to and counts from; every other reader takes load, which also asks the plan."""
    decided = plan.get("manifest", {}).get("original_checks")
    kept = plan.get("selection", {}).get("kept")
    if not in_scope(decided, kept):
        return None
    path = Path(job_dir) / FILE
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    initial = outcome(decided, kept, plan.get("checks") if isinstance(plan.get("checks"), dict) else None)
    if not isinstance(saved, dict) or [check.get("name") for check in saved.get("checks", [])] != [
            check["name"] for check in initial["checks"]]:
        return initial  # none yet, or one of another plan: the plan's is the record
    return saved


def load(job_dir, plan):
    """The job's outcome record as a job is judged by it (stored), with one thing asked of the
    plan: a test is kept or migrated by a check only while that check is a check of the plan's
    manifest. One that names another check reads as unverified here (a design that settled its
    tests and was stopped before its files joined the plan; a contract that selects fewer checks
    and leaves out the one a recovered test runs in), so that a gap is never closed by a check
    nothing runs. Nothing is rewritten by reading."""
    record = stored(job_dir, plan)
    if record is None:
        return None
    known = {check.get("name") for check in plan.get("manifest", {}).get("checks", [])}
    changed, checks = False, []
    for check in record["checks"]:
        tests = {}
        for key, test in check["tests"].items():
            if test["state"] in {"kept", "migrated"} and test.get("by") is not None and test["by"] not in known:
                test, changed = {"state": "unverified", "public": test["public"]}, True
            tests[key] = test
        checks.append({**check, "tests": tests})
    return {**record, "checks": checks, "summary": summary({"checks": checks})} if changed else record


def save(job_dir, record):
    """Write the outcome record with its totals brought up to date."""
    record = {**record, "summary": summary(record)}
    path = Path(job_dir) / FILE
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)
    return record


def settle(job_dir, plan, test_id, state, *, by=None, reason=None):
    """Record the state a test ends in (the step that migrates tests calls this), under every check
    of the record that names it: ``by`` the check that stands for it (kept, migrated), ``reason``
    why it is excluded. Returns the record as it is stored (stored): ``by`` may name a check that
    joins the plan only later, which load reads as unverified until it has."""
    if state not in STATES:
        raise ValueError("A test's state must be one of " + ", ".join(STATES))
    if state in {"kept", "migrated"} and (not isinstance(by, str) or not by):
        raise ValueError("A kept or migrated test names the check that stands for it")
    if state == "excluded" and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("An excluded test says why")
    record = stored(job_dir, plan)
    holders = [check for check in (record or {}).get("checks", []) if test_id in check["tests"]]
    if not holders:
        raise ValueError("No left-out original check has this test: " + str(test_id))
    for check in holders:
        check["tests"][test_id] = {"state": state, "public": check["tests"][test_id]["public"],
                                   **({"by": by} if state in {"kept", "migrated"} else {}),
                                   **({"reason": reason[:MAX_REASON]} if state == "excluded" else {})}
    return save(job_dir, record)
