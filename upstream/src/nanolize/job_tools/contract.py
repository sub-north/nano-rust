# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts: the checks and knowledge a controller job is held to, as a chain of saved versions.

A contract is a plan (plan.json): the manifest's behavior checks and knowledge, planned on the
original source. A job starts under its owner's reviewed contract, "initial". A later contract
comes from one of two places:

- ``save_contract`` (a controller tool): a diagnostic contract. It selects some of the
  requirements' behavior checks, with a reason and notes for the author. It never changes what
  the job must deliver: the contract that carries the requirements stays the acceptance
  reference (``requirements_plan``), so choosing fewer checks cannot make a candidate acceptable.
- an owner authorization (``authorize``; not a tool): the owner appends checks or replaces the
  knowledge library as a whole. Its contract carries the new requirements.

``request_revision`` (a controller tool) only proposes what an authorization may grant: the
proposal is validated statically and saved as data. Nothing here runs a check or a recipe, and
config.json is never rewritten: what a job may execute is its configuration as the
authorizations its state head names extend it (``effective_config``).

Each contract's plan is ``plans/<contract id>.json`` and plan.json is always a copy of the
current contract's, so the stage kernels keep reading plan.json. The functions here decide and
build records; a caller saves them in the ledger (``contract``, ``revision_request`` and
``authorization`` artifacts), moves the run's state head and freezes the new contract
(``refreeze`` lists what). Whatever a caller got wrong is ``Refused`` before anything is saved;
changed records are an integrity error.

The controller sees check ids, never check names or source paths (plan.md section 5, item 8):
it selects by ``check-N`` only, and the planner's reasons for refusing its proposal reach the
owner, who authorizes, not the controller.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
from pathlib import Path
import re
import shutil
import uuid

from .. import execution as ex
from .. import records
from .. import rewrite
from .. import verification
from . import BY_HAND, OWNER, Refused, ledger, tool

PLANS = "plans"
CHANGE = "contract-change"  # the sealed bytes of the files a change of contract replaces, until it is sealed
INITIAL = "initial"  # the owner's reviewed contract, and the owner revision before any authorization
INPUTS_LOCK = "-inputs.lock"  # beside an authoring directory, after its name: see inputs_lock
CONTRACT = re.compile(r"initial|contract-[1-9][0-9]*")
ALIAS = re.compile(r"check-([1-9][0-9]{0,5})")
# Ids nanolize gives checks and contracts: a check named like one would shadow it where ids are resolved.
RESERVED = re.compile(r"(?:check|candidate-check|installation|prepare|contract)-[0-9]+|initial")
OWNER_CHECKS = ("prepare_checks", "candidate_checks", "installation_checks")
FIELDS = {"reason", "checks", "knowledge", *OWNER_CHECKS}  # of a revision
IDENTITY = ("job_id", "owner_profile", "base_commit")  # what an authorization was granted for
MAX_TEXT = 4000  # a reason, notes or the environment notes as JSON: all reach the author's feedback
MAX_REVISION = 1_000_000  # a revision as JSON (a whole knowledge library fits)
MAX_DEPTH = 32  # nesting of a revision or the environment notes
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # in text, only tabs and line breaks
LIMITS = ["Environment notes are hypotheses, not executed environment changes.",
          "Selecting fewer checks does not remove the requirements' delivery obligations."]
NO_CHANGE = ("The revision does not contain a change: append checks or replace the knowledge library "
             "(request_clarification asks a question)")
TAKEN = "A revision only appends checks under new names: {field} names a check that exists or an id nanolize reserves"
UNPLANNED = ("The proposed checks or library do not plan on the job's original source; the owner sees why when "
             "authorizing the revision")
AUTHORIZED = "The owner authorized new requirements"  # the author's reason for such a contract: no owner text
# A delivery's private records (the local copy's record, the failures it was delivered with), by the
# delivery_record field that keeps them once an authorization reopens the job.
DELIVERY = {"export": "export.json", "unresolved_failures": "unresolved-failures.json"}


def plan_path(job_dir, contract_id):
    if not isinstance(contract_id, str) or not CONTRACT.fullmatch(contract_id):
        raise ValueError("Not a contract id: " + str(contract_id)[:100])
    return Path(job_dir) / PLANS / (contract_id + ".json")


def store(job_dir, contract_id, plan):
    """Save ``plan`` as the plan of ``contract_id`` and make it plan.json. A contract's plan is
    written once, so plan.json never differs from the stored plan of the contract in force and no
    caller turns a saved contract into another one."""
    path = plan_path(job_dir, contract_id)
    if (path.exists() or path.is_symlink()) and stored(job_dir, contract_id) != plan:
        raise ValueError("Contract " + contract_id + " already has another plan")
    ex._save(path, plan)
    install(job_dir, contract_id)


def install(job_dir, contract_id):
    """Make plan.json the stored plan of ``contract_id`` again, byte for byte: what recovery does
    when a change of contract was interrupted before it was sealed. The stored plan is read as
    every record is (a regular file within the size bound, never a link)."""
    stored(job_dir, contract_id)
    records.write_bytes(Path(job_dir) / "plan.json", plan_path(job_dir, contract_id).read_bytes())


def stored(job_dir, contract_id):
    return ex._read(plan_path(job_dir, contract_id))


def adopt_initial(job_dir, frozen_hashes):
    """The initial contract's stored plan. seal_contract stores it, sealed with the first
    checkpoint; for a job sealed without it, it is written from plan.json as the job's checkpoint
    sealed it (its digest in ``frozen_hashes``) when it is first needed, and sealed by the next
    change of contract (_seal)."""
    if plan_path(job_dir, INITIAL).is_file():
        return stored(job_dir, INITIAL)
    plan = Path(job_dir) / "plan.json"
    if frozen_hashes.get(str(plan)) != ex._sha256(plan):
        raise ex.CheckpointInvalid("The job's plan is not the plan its checkpoint sealed")
    records.write_bytes(plan_path(job_dir, INITIAL), plan.read_bytes())
    return stored(job_dir, INITIAL)


def requirements_plan(job_dir, requirements_id, record=None):
    """The plan acceptance is judged against: the stored plan of the contract that carries the
    requirements, whatever the contract in force selects. ``record`` is the current contract's
    record when one was saved; a diagnostic one names the requirements it selected from and
    holds their digest, and other requirements now are changed evidence."""
    plan = stored(job_dir, requirements_id)
    if record is not None and record["requirements"] is not None and (
            record["requirements"] != requirements_id
            or records.digest(plan["manifest"]) != record["requirements_sha256"]):
        raise ex.CheckpointInvalid("The requirements a diagnostic contract selected from changed")
    return plan


def _retained(plan):
    return {check["name"] for check in plan["checks"]["retained"]}


def _ids(plan):
    """Each manifest check's id: its position, as in the author's contract (rewrite.contract)."""
    return {check["name"]: "check-" + str(index) for index, check in enumerate(plan["manifest"]["checks"], 1)}


def kind(check):
    """What a check is, for a controller that knows it by an id only: ``leaf_test`` (a test designed
    for one leaf: a contract check with its test file), ``upstream_test`` (it runs tests of the
    original repository: pytest, unittest or declared test nodes; among them the tests of the
    original that a conversion wrote into a file of their own, recovered_tests) or
    ``runtime_probe`` (any other command that observes the code as it runs, a contract its owner
    wrote among them)."""
    from ..recovered_tests import is_recovered_check

    if check.get("role") == "contract" and check.get("test_nodes"):
        return "upstream_test" if is_recovered_check(check) else "leaf_test"
    argv = [value for value in check.get("argv") or [] if isinstance(value, str)]
    unittest = any(first == "-m" and second == "unittest" for first, second in zip(argv, argv[1:]))
    tests = "test_nodes" in check or unittest or (bool(argv) and ex.checks_api.pytest_program(argv) is not None)
    return "upstream_test" if tests else "runtime_probe"


def obligations(requirements, plan, durations=None):
    """The requirements' behavior checks under the ids ``save_contract`` selects them by. These
    count the requirements' manifest, where a revision only appends, so they never renumber.
    ``current`` is the same check's id under the contract in force (the one the evidence tools
    and the issue handoff use), None while that contract does not select the check.

    An id says nothing of what a check is, so each also has its ``kind`` (see kind), ``adapted``
    when it is an adaptation of an original check, and, with ``durations`` (the frozen baseline's
    seconds by check name), how long it ran on the original: what tells a controller which
    failures are cheap to look at again. Never a name, a path or a command."""
    retained, selected, current = _retained(requirements), _retained(plan), _ids(plan)
    durations = durations or {}
    return [{"id": "check-" + str(index), "capabilities": list(check["capabilities"]),
             "comparison": check.get("compare", "exit"),
             "current": current[check["name"]] if check["name"] in selected else None,
             "kind": kind(check), **({"adapted": True} if check.get("role") == "adapted" else {}),
             **({"original_seconds": round(durations[check["name"]], 1)}
                if type(durations.get(check["name"])) in (int, float) else {})}
            for index, check in enumerate(requirements["manifest"]["checks"], 1) if check["name"] in retained]


def baseline_durations(job_dir):
    """Seconds each check ran on the original, by name, from the job's frozen baseline; {} before one."""
    try:
        checks = ex._read(Path(job_dir) / "baseline-result.json").get("checks", [])
    except (OSError, ValueError):
        return {}
    return {check.get("name"): check.get("duration_seconds") for check in checks
            if isinstance(check, dict) and type(check.get("duration_seconds")) in (int, float)}


def _selected(requirements, check_names):
    """The names of the requirement checks that ``check_names`` select, given as the ids of
    ``obligations``, never as names: whoever calls, a name the job has and one it lacks are
    refused alike. Only what the owner already authorized can be selected, so a contract never
    introduces a command."""
    checks, retained = requirements["manifest"]["checks"], _retained(requirements)
    if not isinstance(check_names, list) or any(not isinstance(value, str) for value in check_names):
        raise Refused("check_names is a list of check ids (check-N)")
    names = []
    for value in check_names:
        alias = ALIAS.fullmatch(value)
        name = checks[int(alias[1]) - 1]["name"] if alias and int(alias[1]) <= len(checks) else None
        if name not in retained:
            raise Refused("Not a behavior check of the job's requirements: " + value[:100] + " (a contract selects "
                          "among the obligations' check-N ids; a new check needs request_revision and the owner's "
                          "authorization)")
        names.append(name)
    if len(set(names)) != len(names):
        raise Refused("A contract names each check once")
    return set(names)


def _subset(requirements, names):
    """The requirements' manifest with ``names`` as its only retained checks. Checks outside the
    selected scope are no contract's obligations and stay as the planner classified them."""
    manifest, ids = copy.deepcopy(requirements["manifest"]), _ids(requirements)
    removed = _retained(requirements) - names
    # An adaptation outside the scope goes with the original it adapts; a selected one needs it.
    removed |= {check["name"] for check in manifest["checks"]
                if check.get("adapts") in removed and check["name"] not in names}
    alone = next((check for check in manifest["checks"]
                  if check["name"] in names and check.get("adapts") in removed), None)
    if alone:
        raise Refused(ids[alone["name"]] + " adapts " + ids[alone["adapts"]] + ": select both")
    manifest["checks"] = [check for check in manifest["checks"] if check["name"] not in removed]
    # An original test that a check outside the selection runs (a recovered one) is no criterion of
    # this contract: the record of the checks that left acceptance says so, instead of naming a
    # check the manifest no longer holds, which no plan accepts.
    if manifest.get("original_checks"):
        from .. import original_checks
        manifest["original_checks"] = original_checks.within(manifest["original_checks"],
                                                             {check["name"] for check in manifest["checks"]})
    return manifest


def _planned(config, source, manifest, requirements):
    """``manifest`` planned as the job plans (plugin's plan_capabilities under the reviewed
    selection) on ``source``, a directory that holds the original the requirements were planned
    on. Planning is static inspection: it reads the source and runs nothing of it. The planner's
    refusal is raised as it is; the caller decides whose fault it is."""
    plan = ex._replan(config, source, manifest, like=requirements)
    if any(plan[key] != requirements[key] for key in ("git_head", "inventory", "size_measurement", "root")):
        raise ex.SourceVersionChanged("A contract is planned on the original source its requirements were planned on")
    # A contract changes checks and knowledge, never which files a scope holds. The scopes are cut from the
    # plan in force (scopes.partition), by the original's import table where the plan carries one
    # (file_imports) and as before where it does not: the plan of a job that was started before plans
    # carried a table has none, and its later contracts are planned without one too, so that the scopes
    # its authors have written keep their files. (With a table, this plan's is the requirements' own:
    # both are made from the same source.)
    if "file_imports" not in requirements:
        plan.pop("file_imports", None)
    return plan


def _text(value, name, *, required=False):
    if (not isinstance(value, str) or len(value) > MAX_TEXT or CONTROL.search(value)
            or required and not value.strip()):
        raise Refused(name + " is text of " + ("1 to " if required else "at most ") + str(MAX_TEXT)
                      + " characters without control characters")
    return value.strip()


def _bounded(value, limit):
    """Whether ``value`` is JSON data nested at most MAX_DEPTH deep and at most ``limit``
    characters long. The depth is checked first, without recursion, so nothing deeper reaches an
    encoder, a copy or the planner."""
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > MAX_DEPTH:
                return False
            stack.extend((child, depth + 1) for child in (item.values() if isinstance(item, dict) else item))
    try:
        return len(records.canonical(value)) <= limit
    except (TypeError, ValueError, RecursionError):
        return False


def save_contract(config, source, requirements, reason, notes="", check_names=None, environment=None, *,
                  parent=INITIAL, requirements_id=INITIAL):
    """A diagnostic contract over the requirements: ``(record, plan)``, nothing saved yet.

    ``requirements`` is the plan of ``requirements_id``, the contract that carries what the job
    must deliver; ``check_names`` selects some of its behavior checks (None: all of them, [] :
    none) and the rest of its manifest, knowledge included, is kept. The record names the same
    requirements contract, so a selection never becomes the acceptance reference. ``parent`` is
    the contract in force. ``environment`` holds notes for the author, never executed.

    Nothing the caller passes reaches the planner but a selection of planned checks, so a
    planner refusal means the requirements no longer plan on their source: an integrity error,
    with a text of its own (the planner's would name the source's paths).
    """
    reason, notes = _text(reason, "reason", required=True), _text(notes, "notes")
    environment = {} if environment is None else environment
    if not isinstance(environment, dict) or not _bounded(environment, MAX_TEXT):
        raise Refused("environment is an object of notes, at most " + str(MAX_TEXT) + " characters as JSON")
    names = _retained(requirements) if check_names is None else _selected(requirements, check_names)
    try:
        plan = _planned(config, source, _subset(requirements, names), requirements)
    except ex.SourceVersionChanged:
        raise
    except (ValueError, OSError) as error:
        raise ex.SourceVersionChanged("The requirements no longer plan on the original source they were "
                                      "planned on") from error
    try:
        rewrite.contract(plan)  # the change of contract compiles it for the author
    except ValueError:
        raise Refused("The author's contract cannot be compiled under this selection; select other checks") from None
    ids = _ids(requirements)
    record = {"schema_version": 1, "parent": parent, "requirements": requirements_id,
              "requirements_sha256": records.digest(requirements["manifest"]),
              "reason": reason, "notes": notes, "environment": copy.deepcopy(environment),
              "checks": None if check_names is None else sorted((ids[name] for name in names), key=_number),
              "authorization": None, "limits": list(LIMITS)}
    return record, plan


def _number(alias):
    return int(alias.rsplit("-", 1)[1])


def refinement(record=None):
    """The author's ``contract_refinement``: why the contract in force was saved, its notes and
    its environment notes (``record`` is None under the owner's reviewed contract)."""
    record = record or {"reason": "Owner-selected input", "notes": "", "environment": {}}
    return {key: copy.deepcopy(record[key]) for key in ("reason", "notes", "environment")}


def _additions(revision, field, existing):
    """The checks a revision appends to ``existing``. A name that repeats an existing one (also
    with other surrounding spaces) would replace a check, and one shaped like an id nanolize
    gives would shadow that id; both are refused with one text, which does not say which."""
    additions = revision.get(field, [])
    if not isinstance(additions, list) or any(not isinstance(check, dict) for check in additions):
        raise Refused(field + " is a list of check definitions to append")
    names = {check["name"].strip() for check in existing}
    if any(isinstance(check.get("name"), str) and (check["name"].strip() in names
                                                   or RESERVED.fullmatch(check["name"].strip()))
           for check in additions):
        raise Refused(TAKEN.format(field=field))
    return copy.deepcopy(additions)


def validate_revision(config, source, requirements, revision, *, owner=True):
    """What authorizing ``revision`` would save: ``(plan, grant)``, or Refused.

    A revision has a reason and appends behavior checks (``checks``), owner preparation,
    delivery or installation checks, or replaces the knowledge library as a whole; a library
    must be bound to the same source and scope as the one it replaces (the planner refuses one
    that lacks a record an existing check names). A check of an existing or reserved name, any
    other field, a reason alone or nothing to append is not a revision. ``config`` is the
    configuration the job runs under (its
    owner's, with every authorization in force) and ``requirements`` the current requirements
    plan.

    The validation is static: the proposed argv are data, checked for form and planned, never
    run, and a valid proposal grants nothing. ``grant`` holds only what is added, normalized.
    The planner's reason for a refusal reaches the ``owner``, scrubbed and bounded; the
    controller gets one text, since the reason can say which paths and names the source has.
    """
    if not isinstance(revision, dict) or set(revision) - FIELDS:
        raise Refused("A revision has a reason and may append checks (checks, " + ", ".join(OWNER_CHECKS)
                      + ") or replace the knowledge library as a whole; nothing else")
    if not _bounded(revision, MAX_REVISION):
        raise Refused("A revision is JSON data of at most " + str(MAX_REVISION) + " characters, nested at most "
                      + str(MAX_DEPTH) + " deep")
    _text(revision.get("reason"), "reason", required=True)
    manifest = copy.deepcopy(requirements["manifest"])
    count = len(manifest["checks"])
    additions = _additions(revision, "checks", manifest["checks"])
    current = manifest.get("knowledge")
    if "knowledge" in revision:
        library = revision["knowledge"]
        if not isinstance(library, dict):
            raise Refused("knowledge is a whole knowledge library")
        if current is not None and any(library.get(key) != current[key]
                                       for key in ("source_binding", "capabilities_sha256")):
            raise Refused("A replacement knowledge library must be bound to the same source and scope as the "
                          "library it replaces")
        manifest["knowledge"] = copy.deepcopy(library)
    manifest["checks"] += additions
    try:
        plan = _planned(config, source, manifest, requirements)
        rewrite.contract(plan)  # the change of contract compiles it for the author: a plan it cannot compile is no contract
    except ex.SourceVersionChanged:
        raise
    except (ValueError, OSError) as error:  # the planner's refusal of the proposed checks or knowledge
        raise Refused((ex._owner_text(config, str(error)) or UNPLANNED) if owner else UNPLANNED) from None
    grant = {"checks": plan["manifest"]["checks"][count:]}
    if "knowledge" in revision:
        grant["knowledge"] = plan["manifest"]["knowledge"]
    for field in OWNER_CHECKS:
        added = _additions(revision, field, config[field])
        normalize = ex._installation_checks if field == "installation_checks" else verification._checks
        try:
            grant[field] = normalize([*config[field], *added])[len(config[field]):] if added else []
        except ValueError as error:
            raise Refused(field + ": " + (ex._owner_text(config, str(error)) or "not a valid check")) from None
    if not any(grant[field] for field in ("checks", *OWNER_CHECKS)) and grant.get("knowledge", current) == current:
        raise Refused(NO_CHANGE)
    return plan, grant


def request_revision(config, source, requirements, revision, owner_revision=INITIAL):
    """The record of the controller's proposal (a ``revision_request`` artifact): the revision as
    proposed and the owner revision it was proposed under. Saving it changes nothing the job may
    execute; only the owner's authorization does."""
    validate_revision(config, source, requirements, revision, owner=False)
    return {"schema_version": 1, "revision": copy.deepcopy(revision), "owner_revision": owner_revision}


def authorize(config, chain, source, requirements, revision, *, owner_revision=INITIAL, allow_execution=False,
              request=None):
    """The owner's grant of ``revision``: ``(record, plan)``, nothing saved and nothing run.

    ``config`` is the job's config.json and ``chain`` its saved authorizations: the revision is
    validated under the configuration they give at ``owner_revision`` (the state head's), which
    the record names as its parent. The record (an ``authorization`` artifact; its id is the
    job's next owner revision) says which job, owner and source it was granted for, the plan it
    was validated as and what it adds. ``plan`` is the plan of the contract that carries the
    new requirements. ``request`` is ``(id, record)`` of a saved revision request the owner
    approves: the approval must be of that revision as proposed, under the owner revision it was
    proposed under. Only the owner calls this (it is no tool), and explicitly: the checks it adds
    may run from then on.
    """
    if allow_execution is not True:
        raise PermissionError("An authorization lets the checks it adds run later; it requires allow_execution=True")
    effective = effective_config(config, chain, owner_revision)
    if request is not None and (request[1]["revision"] != revision or request[1]["owner_revision"] != owner_revision):
        raise Refused("The approval does not match the requested revision and its owner revision")
    plan, grant = validate_revision(effective, source, requirements, revision)
    record = {"schema_version": 1, **{key: config[key] for key in IDENTITY}, "parent": owner_revision,
              "reason": revision["reason"].strip(), "request_id": request[0] if request else None,
              "manifest_sha256": plan["manifest_sha256"], "grant": grant}
    return record, plan


def authorized_contract(authorization_id, parent=INITIAL):
    """The record of the contract an authorization brings: it carries the requirements itself.
    The owner's reason stays in the authorization; the author is told only that the owner
    authorized new requirements (the owner's text may name checks or paths)."""
    return {"schema_version": 1, "parent": parent, "requirements": None, "reason": AUTHORIZED,
            "notes": "", "environment": {}, "checks": None, "authorization": authorization_id}


def authorizations(job_dir, history):
    """The job's authorizations, oldest first, as ``(id, record)``: the ``authorization``
    artifacts that the journal's lines of the owner's authorize name (no tool writes such a
    line), their bytes verified (a changed one is an integrity error). ``history`` is the job's
    operations or its raw journal entries."""
    return [(reference["id"], ledger.get(job_dir, history, reference["id"]))
            for line in history if line.get("kind") == OWNER and line.get("tool") == "authorize"
            for reference in line.get("artifacts") or [] if reference["kind"] == "authorization"]


def lineage(chain, revision):
    """The authorizations in force at owner revision ``revision``, which the job's sealed state
    head names: that authorization and the ones it follows, oldest first. An authorization whose
    owner command ended before its seal stays on record and grants nothing. A head that names no
    authorization on record, or a broken chain of parents, is an integrity error."""
    saved, found = dict(chain), []
    while revision != INITIAL:
        if not isinstance(revision, str) or revision not in saved or len(found) >= len(saved):
            raise ex.CheckpointInvalid("The job's owner revision names no chain of authorizations on record")
        found.append((revision, saved[revision]))
        revision = saved[revision].get("parent")
    return found[::-1]


def owner_revision(chain):
    """The owner revision a lineage ends in: its latest authorization, "initial" before any."""
    return chain[-1][0] if chain else INITIAL


def _extended(checks, additions):
    if {check["name"] for check in checks} & {check["name"] for check in additions}:
        raise ex.CheckpointInvalid("An owner authorization replaces an existing check")
    return [*checks, *copy.deepcopy(additions)]


def effective_config(config, chain, revision):
    """The job's configuration at owner revision ``revision``, as its owner's authorizations
    extend it.

    config.json is what the owner started the job with and is never rewritten; ``chain`` is the
    saved authorizations as ``(id, record)`` and ``revision`` the state head's owner revision
    (see lineage). Each authorization in force must be this job's, owner's and source's and can
    only add: the result's manifest is the reviewed manifest with every authorized check appended
    and the latest authorized library, and the owner's check lists grow the same way. (The plan
    of the requirements contract also holds what the job's own freeze added: its designed tests.)
    """
    effective = copy.deepcopy(config)
    for _, record in lineage(chain, revision):
        if any(record.get(key) != config[key] for key in IDENTITY):
            raise ex.CheckpointInvalid("An owner authorization belongs to another job, owner, source or revision")
        grant = record["grant"]
        effective["manifest"]["checks"] = _extended(effective["manifest"]["checks"], grant["checks"])
        if "knowledge" in grant:
            effective["manifest"]["knowledge"] = copy.deepcopy(grant["knowledge"])
        for field in OWNER_CHECKS:
            effective[field] = _extended(effective[field], grant[field])
    return effective


def advance(head, authorization_id, contract_id):
    """The run's state head once an authorization and its contract are saved.

    The owner revision, the contract and both environment revisions advance, so every earlier
    observation stays on record and stops supporting acceptance, the original baseline
    included, and the candidate selected under the old requirements is no longer selected. A
    delivered job is open again: its candidate is judged against the new requirements before it
    can be delivered again. A wait for an authorization ends; a question the owner has not
    answered is still waited for. Written code and the current candidate are kept.
    """
    awaiting = head.get("awaiting")
    return {**head, "owner_revision": authorization_id, "contract": contract_id, "requirements_contract": contract_id,
            "environment_revision": head.get("environment_revision", 0) + 1,
            "original_environment_revision": head.get("original_environment_revision", 0) + 1,
            "selected": None, "delivered": False,
            "awaiting": None if (awaiting or {}).get("kind") == "authorization" else awaiting}


def whole(record):
    """Whether a contract (its record; None for the owner's reviewed one) holds every requirement:
    the owner's, an authorization's, or a selection of no checks in particular (all of them).
    Only evidence under such a contract can be acceptance; a proper selection's is diagnostic."""
    return record is None or record["authorization"] is not None or record["checks"] is None


def baseline_contract(state):
    """The contract an original baseline of the contract in force belongs to: what a capture is bound
    to (freeze._bound) and what a saved baseline is asked for (freeze.stale, advice._baseline).

    It is the contract in force, with one exception: a contract that save_contract made over the
    requirements with no selection of its own (its record's ``checks`` is None, and it is no
    authorization) belongs with the contract that carries those requirements (its
    ``requirements``: the owner's reviewed one, or an authorization's). Its manifest is the
    requirements' manifest, so a baseline of that contract observed exactly its checks: the
    capture after such a save finds that baseline by its fingerprint and runs nothing, and the
    verification bundle that was exported for it stays the delivery's. Before, the complete
    contract a controller restores after a diagnosis owned a baseline of its own, and every check
    ran again (793.7 seconds for 99 checks in one report).

    A contract with a selection of its own, also of every check, stays its own: its baseline is
    diagnostic and validates no leaf test, and that policy is part of the fingerprint. The rest
    of the fingerprint binds a reuse as it always did (the tree, the check definitions and their
    scopes, the inputs, the environment, the original's environment revision), and one that is
    incomplete justifies none (baseline_guard.find)."""
    current = ledger.head(state.progress)["contract"]
    if current == INITIAL:
        return current
    # The contract's record, where the journal holds the line that saved it (as freeze._contract finds it):
    # a state head that names a contract no line saved is taken at its word, as it always was.
    if not any(item["id"] == current for op in state.history for item in op.get("artifacts") or []):
        return current
    record = ledger.get(state.job_dir, state.history, current)
    if record["authorization"] is None and record["checks"] is None and record.get("requirements") is not None:
        return record["requirements"]
    return current


def refreeze(config, record):
    """What the job must observe again before it continues under a new contract (``record``): the
    freeze tools still to run, each with whether it has work to do. A decision only; nothing
    runs here. The change of contract itself already gave plan.json, the author's control inputs
    and, for new requirements, their readiness audit (save_contract, job-authorize).

    The original baseline belongs to one contract, so it is always captured again, and nothing
    else is owed. Only the baseline of a contract that holds every requirement validates leaf
    tests and is what acceptance compares with (``acceptance``); a proper selection's is
    diagnostic. Tests are designed only before the first checkpoint: leaves new requirements
    leave uncovered stay coverage gaps.
    """
    complete = whole(record)
    return [{"step": "capture_baseline", "needed": True,
             "validate_leaf_tests": bool(complete and config.get("check_validation")), "acceptance": complete}]


def protection(job_dir, source, plan, built=False):
    """What new requirements (``plan``, planned on the original in ``source``) change in the record
    of the verifier's files that the seal wrote (rewrite-state.json): the record to save, or None
    while they change nothing in it.

    The seal froze which files of every candidate are the verifier's (``protected_files``: the
    tests, what the checks read, the configuration that launches them) and which test modules a
    check runs by name (``frozen_test_modules``), from the checks the job had then. Checks an
    authorization appends freeze files too, and nothing computed the two lists again: a test
    module that a new check runs by name stayed its author's file at integration (every
    comparison then said that a frozen input had changed) and was production source to whatever
    hands the original's source to an author. So both lists grow with the requirements, by the
    rule the seal uses (rewrite.protected_files), read from the original with the checks of
    ``plan`` and what they read there now. Nothing runs, a list never loses a path, and the
    refusal of that rule (a check that would freeze production source as its own oracle) is
    raised as it is: such a check could pass on no candidate.

    What is added is what that rule freezes for the checks of ``plan`` and not for the checks the
    contract was sealed with, both read in the same tree: the original's worktree may hold files
    the sealed tree did not (ignored build output with a license notice in it), and nothing of
    that is the requirements'.

    Whoever reads the record reads it when it acts (an integration, the lending of the original's
    source, the notice an author's workspace is given: install_controls): from the seal of the
    authorization on it holds the new requirements' files, before any baseline of them is
    captured."""
    from .. import capability_verification
    job_dir, source = Path(job_dir), Path(source)
    sealed = ex._read(job_dir / "rewrite-state.json")
    held = verification._load_baseline(Path(ex._read(job_dir / "baseline-result.json")["original_baseline_path"]))
    checks = capability_verification._all_checks(plan)

    def frozen(original):
        modules = []
        from ..capabilities import carried_paths
        return set(rewrite.protected_files(source, None, plan["inventory"], modules, original=original,
                                           carried=carried_paths(plan))), modules
    before, _ = frozen(held)
    # ``built``: the job's word that its own preparation ran in the original's tree (builds): a program it
    # built there that a new check starts is listed as the baseline of those checks will list it.
    programs = verification.job_programs(source, checks, built)
    after, modules = frozen({**held, "checks": checks,
                             "verification_inputs": verification._verification_inputs(source, checks, built=programs)})
    protected = sorted({*(after - before), *sealed["protected_files"]})
    modules = sorted({*modules, *sealed.get("frozen_test_modules", ())})
    if protected == sealed["protected_files"] and modules == sorted(sealed.get("frozen_test_modules", ())):
        return None
    # What the verifier's files count in every candidate grows with them (freeze.verifier_tokens): counted again
    # for the new list, so the notice each workspace is given next names the size target that is left for it.
    from .freeze import verifier_tokens
    counted = verifier_tokens(source, protected, plan)
    return {**{key: value for key, value in sealed.items() if key != "verifier_tokens"}, "protected_files": protected,
            **({"frozen_test_modules": modules} if modules else {}), **({"verifier_tokens": counted} if counted else {})}


def _made(state, contract_id):
    """The journal sequence number of the line that saved the contract ``contract_id``."""
    return next(item["seq"] for item in ledger.index(state.history) if item["id"] == contract_id)


def pending(state):
    """The re-freeze the contract in force still needs (see refreeze): an original baseline, unless
    one was captured since that contract was saved. Nothing under the owner's reviewed contract,
    which the freeze froze."""
    run = ledger.head(state.progress)
    if run["contract"] == INITIAL:
        return []
    saved = _made(state, run["contract"])
    if any(op["tool"] == "capture_baseline" and op["status"] == "ok" and op["seq"] > saved for op in state.history):
        return []
    return [step for step in refreeze(state.config, ledger.get(state.job_dir, state.history, run["contract"]))
            if step["needed"]]


def install_controls(job_dir, plan, authoring=None):
    """Give an author's workspace the control inputs of ``plan``: its contract.json and knowledge
    package exactly as rewrite.make_workspace writes them, and the author's self-check
    (author_selfcheck.install), keeping every authored file and the feedback. The workspace is the
    job's own, at each change of contract, or ``authoring``: an implementation workspace's, before
    each of its author calls (job_tools.workspaces). Contract and knowledge are a function of the
    plan, so recovery installs a sealed contract's again after an interrupted change (see
    reconcile); for a plan that lends directories an install left, the contract also says which
    releases of the project's own packages the install holds when it is written
    (rewrite.own_releases_told), which is the same for as long as the install is.

    The self-check holds drafts to the requirements, whatever a diagnostic contract selects of them
    for a while: ``plan`` when it retains every check the requirements the state head names retain
    (their own plan, or the new requirements of an authorization, installed before the head names
    them), else those requirements. What their checks import is the job's frozen scope evidence,
    as at the freeze; a check an authorization appended was not inspected there, so it is
    inspected now, statically, on the job's original worktree (check_scope reads its test files
    and runs nothing). Without that worktree its imports stay unlisted: the self-check is a hint,
    and the comparison decides.

    An implementation workspace whose notice of the verifier's paths (verifier-files.json) is no
    longer the job's own gets it written again from the job's record of them (_install_notice):
    an authorization adds to that record and to the job's notice (protection), and a workspace
    made before it would otherwise name fewer paths than the job's own, with frozen inputs that
    are no longer the job's. Nothing is written while the two notices agree, which they do in a
    job no authorization added files to."""
    job_dir = Path(job_dir)
    authoring = job_dir / "authoring" if authoring is None else Path(authoring)
    # As plan.json holds it (its keys in order), so the files are the same bytes whoever passes the plan.
    plan = json.loads(records.canonical(plan))
    from ..knowledge import compile_knowledge, write_knowledge_package
    staging = job_dir / ("knowledge-" + uuid.uuid4().hex)  # outside every authoring tree its snapshots bind
    write_knowledge_package(compile_knowledge(plan), staging)
    with inputs_lock(authoring):
        _install_controls(job_dir, plan, authoring, staging)


def inputs_lock(authoring):
    """The lock of the control inputs of the author's workspace ``authoring`` (the job's own or an
    implementation workspace's), beside it. install_controls holds it while it replaces them, and a
    reader that runs beside the job's operation (a controller round's context, a query) takes it, so
    it never reads a knowledge folder that is half replaced or missing: such a read failed, or saw
    the workspace's frozen inputs changed while a background call installed them again."""
    authoring = Path(authoring)
    return ex._lock(authoring.parent / (authoring.name + INPUTS_LOCK))


def _install_controls(job_dir, plan, authoring, staging):
    """install_controls under the inputs lock, with the knowledge package already written at ``staging``."""
    from ..author_selfcheck import install as install_selfcheck
    from ..check_scope import inspect_check_scope
    from ..rewrite_stages import STATE
    from .freeze import ORIGINAL
    control = authoring / rewrite.CONTROL
    body = rewrite.contract(plan)
    if (control / "knowledge").is_symlink() or (control / "knowledge").is_file():
        raise ex.CheckpointInvalid("The author's knowledge directory was replaced")
    shutil.rmtree(control / "knowledge", ignore_errors=True)
    staging.rename(control / "knowledge")
    records.write_bytes(control / "contract.json",
                        (json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    mine, own = control / rewrite.VERIFIER_FILES, job_dir / "authoring" / rewrite.CONTROL / rewrite.VERIFIER_FILES
    if mine != own and mine.is_file() and own.is_file() and mine.read_bytes() != own.read_bytes():
        _install_notice(job_dir, control)
    named = ledger.head(ex._read(job_dir / STATE))["requirements_contract"]
    requirements = stored(job_dir, named) if plan_path(job_dir, named).is_file() else plan
    requirements = plan if _retained(plan) >= _retained(requirements) else requirements
    evidence = ex._read(job_dir / "baseline-result.json").get("scope_evidence") or {}
    seen = {item.get("name") for item in evidence.get("checks", []) if isinstance(item, dict)}
    unseen = [check for check in requirements["manifest"]["checks"] if check["name"] not in seen]
    if seen and unseen and (job_dir / ORIGINAL).is_dir():
        try:
            found = inspect_check_scope(ex._project_path(ex._read(job_dir / "config.json"), job_dir / ORIGINAL),
                                        {**requirements, "manifest": {**requirements["manifest"], "checks": unseen}})
        except (OSError, ValueError, KeyError, TypeError):
            found = {}
        evidence = {**evidence, **{key: [*evidence.get(key, []), *found.get(key, [])] for key in ("checks", "issues")}}
    install_selfcheck(authoring, evidence, requirements)


def _install_notice(job_dir, control):
    """Write the notice of the verifier's paths in the control directory ``control`` (the job's own
    workspace's or an implementation workspace's) from the job's record of them as it is now
    (rewrite-state.json), as a new workspace is given it (rewrite.verifier_files_text). Never
    copied from the job's own workspace, which its author can write to; and the file is replaced,
    not written through, should an author have left a link there. A workspace of a job sealed
    before there was a notice has none and gets none."""
    if not (control / rewrite.VERIFIER_FILES).is_file():
        return
    sealed = ex._read(job_dir / "rewrite-state.json")
    text, _ = rewrite.verifier_files_text(sealed["protected_files"], ex._read(job_dir / "baseline-result.json"),
                                          sealed.get("frozen_test_modules", ()), sealed.get("verifier_tokens"),
                                          sealed.get("designed_test_directories", ()))
    records.write_bytes(control / rewrite.VERIFIER_FILES, text.encode("utf-8"))


def _changed_files(job_dir, contract_id):
    """The files a change to the contract ``contract_id`` replaces before its seal, relative to the
    job's directory: plan.json, that contract's stored plan, the author's contract and knowledge,
    the readiness audit, the record of the verifier's files with the author's notice of them (new
    requirements may add to both, see protection), and the private records of a delivery an
    authorization reopens (DELIVERY, see grant)."""
    control = Path("authoring") / rewrite.CONTROL
    return [Path("plan.json"), plan_path(".", contract_id), control / "contract.json",
            *(control / "knowledge" / name for name in ("overview.md", "capabilities.json", "contracts.jsonl",
                                                        "relations.jsonl", "evidence.jsonl", "index.json")),
            Path("execution-readiness.json"), Path("rewrite-state.json"), control / rewrite.VERIFIER_FILES,
            *map(Path, DELIVERY.values())]


@contextmanager
def changing(job_dir, contract_id):
    """Change the files a change to ``contract_id`` replaces (see _changed_files) as one step with
    the seal that ends it: their sealed bytes are kept aside first, and recovery puts them back
    when the job's seal did not move since (see reconcile). The caller seals inside the block."""
    job_dir = Path(job_dir)
    reconcile(job_dir)
    folder = job_dir / CHANGE
    folder.mkdir(mode=0o700)
    kept = {}
    for index, name in enumerate(_changed_files(job_dir, contract_id)):
        path = job_dir / name
        kept[name.as_posix()] = str(index) if path.is_file() else None
        if path.is_file():
            records.write_bytes(folder / str(index), path.read_bytes())
    ex._save(folder / "change.json", {"seal": ex._read(job_dir / "checkpoint-seal.json")["sha256"], "files": kept})
    yield
    shutil.rmtree(folder)


def reconcile(job_dir):
    """Undo a change of contract whose seal never happened (a killed save_contract or
    job-authorize): the files it replaced get their sealed bytes back and the files it added go,
    so the job is again exactly what its checkpoint sealed. A change that was sealed keeps its
    files. Recovery, a resume, a call by hand, a fork and every change of contract call it first.
    The author's contract and knowledge are among the files: they are put back under the inputs
    lock (inputs_lock), as install_controls replaces them, so a reader beside the job's operation (a
    controller round's workspace, get_knowledge) never reads them half restored."""
    job_dir = Path(job_dir)
    folder = job_dir / CHANGE
    for staging in job_dir.glob("knowledge-*"):  # install_controls's, left by a kill
        shutil.rmtree(staging, ignore_errors=True)
    if not folder.exists():
        return
    record = folder / "change.json"
    if record.is_file():
        change = ex._read(record)
        if ex._read(job_dir / "checkpoint-seal.json")["sha256"] == change["seal"]:
            with inputs_lock(job_dir / "authoring"):
                for name, kept in change["files"].items():
                    path = job_dir / name
                    if kept is None:
                        path.unlink(missing_ok=True)
                    else:
                        records.write_bytes(path, (folder / kept).read_bytes())
    shutil.rmtree(folder)


def audit_readiness(config, root, plan):
    """Plugin's readiness audit of ``plan`` (the requirements) on the original in ``root``, saved
    as the job's execution-readiness.json. In a controller job it is an observation, never a
    refusal: acceptance reports incomplete coverage as a gap."""
    from ..execution_readiness import audit_execution_readiness
    from ..leaf_test_validity import exempted
    from . import builds
    # With the job's word: ``root`` is the original's worktree, in which the job's preparation has run.
    audit = audit_execution_readiness(root, plan, require_behavior_checks=True,
                                      exempted=exempted(config.get("check_validation")),
                                      policy=config.get("check_validation"), built=builds(config))
    ex._save(Path(config["job_dir"]) / "execution-readiness.json", audit)
    return audit


# The controller's tools. Both plan on the job's original
# worktree, where the freeze planned the requirements and committed its designed tests (static
# inspection; the worktree must still be the tree the state head sealed).

TEXT = {"type": "string", "maxLength": MAX_TEXT}


def _frozen(state):
    return None if state.checkpoint else "The job's contract is not frozen yet (seal_contract first)"


def _source(job_dir, progress):
    from .freeze import original_root
    return original_root(job_dir, progress)


def _requirements(job_dir, state):
    """The state head, the record of the contract in force (None for "initial") and the plan of
    the contract that carries the requirements."""
    run = ledger.head(state.progress)
    adopt_initial(job_dir, state.checkpoint["frozen_hashes"])
    record = None if run["contract"] == INITIAL else ledger.get(job_dir, state.history, run["contract"])
    return run, record, requirements_plan(job_dir, run["requirements_contract"], record)


def _seal(config, checkpoint, progress, *, contract_changed=False, files=()):
    """Seal ``progress`` (a moved state head) in a checkpoint of the job's attempt, with plan.json
    and ``files`` as they are now and, after a change of contract, the author's control inputs;
    every other frozen input stays as the last checkpoint sealed it, and so do its artifacts
    (freeze.carried). Under another contract the candidate is no longer verified: a verified
    checkpoint becomes an edited one.

    Each contract's stored plan (plans/) is sealed from the first seal after it was written, and
    then stays as sealed: acceptance is judged against the stored plan of the requirements
    contract, which nothing bound before."""
    from .freeze import carried
    job_dir, frozen = Path(config["job_dir"]), dict(checkpoint["frozen_hashes"])
    changed = [job_dir / "plan.json", *(path for path in files if Path(path).is_file())]
    if contract_changed:  # a knowledge package always has the same files: their digests change
        changed += [job_dir / "authoring" / name for name in rewrite.control_snapshot(job_dir / "authoring")
                    if name != rewrite.CONTROL + "/feedback.json"]
    frozen.update(ex._file_hashes(path for path in changed if str(path) in frozen or contract_changed))
    frozen.update(ex._file_hashes(path for path in sorted((job_dir / PLANS).glob("*.json")) if str(path) not in frozen))
    phase = "edited" if contract_changed and checkpoint["phase"] == "verified" else checkpoint["phase"]
    ex._checkpoint(config, phase, frozen, checkpoint["attempt"], carried(checkpoint), progress=progress)


@tool("save_contract", "freeze", "Save a diagnostic contract: some of the requirements' behavior checks (check_names: "
      "the obligations' check-N ids; omit for all of them, [] for none) with a reason, notes and environment notes "
      "for the author (never executed). What the job must deliver does not change; a new check needs "
      "request_revision and the owner's authorization. Earlier evidence stays on record and is no longer current.",
      params={"reason": TEXT, "notes": {"type": ["string", "null"], "maxLength": MAX_TEXT},
              "check_names": {"type": ["array", "null"], "items": {"type": "string", "maxLength": 100},
                              "maxItems": 1000},
              "environment": {"type": ["object", "null"]}},
      required=("reason",), requires=_frozen, effects="write_state")
def _save_contract_tool(ctx, reason, notes=None, check_names=None, environment=None):
    run, _, requirements = _requirements(ctx.job_dir, ctx.state)
    record, plan = save_contract(ctx.config, _source(ctx.job_dir, ctx.state.progress), requirements, reason, notes or "", check_names,
                                 environment, parent=run["contract"], requirements_id=run["requirements_contract"])
    ctx.save("contract", record)
    identity = ctx.saved[-1]["id"]
    ctx.name()  # a line names the contract before the head that names it is sealed (a kill between leaves it named)
    with changing(ctx.job_dir, identity):
        store(ctx.job_dir, identity, plan)
        install_controls(ctx.job_dir, plan)
        progress = copy.deepcopy(ctx.state.progress)
        ledger.set_head(progress, contract=identity)
        _seal(ctx.config, ctx.checkpoint, progress, contract_changed=True)
    return {"outcome": "saved", "contract": identity, "requirements_contract": run["requirements_contract"],
            "checks": record["checks"], "obligations": obligations(requirements, plan, baseline_durations(ctx.job_dir)),
            "refreeze": refreeze(ctx.config, record),
            "evidence": "Earlier observations stay on record and are no longer current"}


@tool("request_revision", "freeze", "Propose a revision for the owner to authorize: a reason and checks to append "
      "(checks, prepare_checks, candidate_checks, installation_checks) and/or a whole replacement knowledge library. "
      "It is validated statically and saved as data; nothing runs and nothing is granted. With wait, the job pauses "
      "until the owner authorizes (a job its owner does not attend only records the request and goes on). A question "
      "is request_clarification.",
      params={"revision": {"type": "object"}, "wait": {"type": "boolean"}},
      required=("revision",), requires=_frozen, effects="write_state", neutral=True)
def _request_revision_tool(ctx, revision, wait=False):
    run, _, requirements = _requirements(ctx.job_dir, ctx.state)
    record = request_revision(ctx.config, _source(ctx.job_dir, ctx.state.progress), requirements, revision, run["owner_revision"])
    ctx.save("revision_request", record)
    identity = ctx.saved[-1]["id"]
    result = {"outcome": "requested", "request_id": identity, "owner_revision": run["owner_revision"],
              "authorized": False}
    from .manage import UNATTENDED, attended
    if wait and ctx.caller != OWNER and not attended(ctx.config):
        return {**result, "note": UNATTENDED}  # nobody would authorize it while the job is held
    if wait:
        progress = copy.deepcopy(ctx.state.progress)
        awaiting = {"kind": "authorization", "id": identity}
        ledger.set_head(progress, awaiting=awaiting)
        _seal(ctx.config, ctx.checkpoint, progress)
        owner = ctx.caller == OWNER
        ex._event(ctx.job_dir, "awaiting_owner", ("The owner asked for a revision (" + identity + "); the job waits "
                                                  "for its authorization." if owner else
                                                  "The controller asked the owner to authorize a revision ("
                                                  + identity + ")."))
        if owner and BY_HAND.get():  # no worker to stop: the job is held, and its sealed head waits
            return {**result, "awaiting": awaiting}
        raise ex.AwaitingAuthorization("Waiting for the owner to authorize " + identity
                                       + " (nanolize job-authorize), then resume")
    return result


def grant(config, revision, *, request_id=None, expected_revision=None, delivered=None):
    """The owner's authorization of ``revision`` (job-authorize; never a tool): saved as records,
    nothing run. ``config`` is the job's config.json; no worker runs the job (job_debug.authorize).

    The owner names the revision request it approves (``request_id``: the revision as proposed,
    under the owner revision it was proposed under) or the owner revision it reviewed
    (``expected_revision``), so a grant never follows a stale view. The authorization and the
    contract it brings are saved as artifacts, with ``delivered`` (the public record of a
    delivered job this reopens) as a ``delivery_record``; the owner's journal line names them,
    and only then the state head advances and is sealed (an authorization whose seal never
    happened grants nothing, see lineage). The head and its seal start from the last checkpoint:
    what a delivery did after it is not the state a resume continues from. A reopened delivery's
    private records (DELIVERY) move into its delivery_record with that seal, so the job's next
    delivery makes its own local copy and failure record.

    The files the appended checks freeze become the verifier's with the same seal (protection):
    the record of the verifier's files and the job's author's notice of them grow before any
    baseline of the new requirements is captured, and a revision whose check would freeze
    production source as its own oracle is refused here, before anything is saved.
    """
    from . import _append, _now, read_state
    from .manage import expect_revision
    job_dir = Path(config["job_dir"])
    if request_id is None and expected_revision is None:
        raise ValueError("Name the revision request this approves (request id) or the owner revision you reviewed "
                         "(expected revision)")
    state = read_state(config)
    if state.checkpoint is None:
        raise ValueError("The job's contract is not frozen yet: a revision follows its first checkpoint")
    ledger.check_progress(state)
    expect_revision(job_dir, expected_revision)
    progress = copy.deepcopy(state.checkpoint["progress"])
    run, chain = ledger.head(progress), authorizations(job_dir, state.history)
    request = None
    if request_id is not None:
        if not any(item["id"] == request_id and item["kind"] == "revision_request"
                   for item in ledger.index(state.history)):
            raise ValueError("No such revision request: " + str(request_id)[:100])
        request = (request_id, ledger.get(job_dir, state.history, request_id))
    adopt_initial(job_dir, state.checkpoint["frozen_hashes"])
    current = None if run["contract"] == INITIAL else ledger.get(job_dir, state.history, run["contract"])
    requirements = requirements_plan(job_dir, run["requirements_contract"], current)
    try:
        record, plan = authorize(config, chain, _source(job_dir, state.progress), requirements, revision,
                                 owner_revision=run["owner_revision"], allow_execution=True, request=request)
    except Refused as refusal:
        raise ValueError(str(refusal)) from None
    # Before anything is saved: a check that would freeze production source as its oracle is the planner's
    # refusal of the revision, in the owner's words.
    try:
        from . import builds
        protected = protection(job_dir, _source(job_dir, state.progress), plan, built=builds(state.config))
    except ValueError as error:
        raise ValueError(ex._owner_text(config, str(error)) or UNPLANNED) from None
    references = [ledger.put(job_dir, "authorization", record)]
    saved = authorized_contract(references[0]["id"], parent=run["contract"])
    references.append(ledger.put(job_dir, "contract", saved))
    if delivered is not None:
        kept = {key: ex._read(job_dir / name) for key, name in DELIVERY.items() if (job_dir / name).is_file()}
        references.append(ledger.put(job_dir, "delivery_record", {**delivered, **kept}))
    authorization, identity = references[0]["id"], references[1]["id"]
    head = advance(run, authorization, identity)
    result = {"outcome": "authorized", "owner_revision": authorization, "contract": identity,
              "requirements_contract": identity, "environment_revision": head["environment_revision"],
              "executed_commands": 0, "reopened": references[2]["id"] if delivered is not None else None,
              "awaiting": head["awaiting"], "refreeze": refreeze(config, saved),
              "evidence": "Earlier observations stay on record and no longer support acceptance; capture the baseline "
                          "and collect the evidence again"}
    with changing(job_dir, identity):
        ex._save(plan_path(job_dir, identity), plan)  # plan.json becomes it with the seal
        _append(job_dir, {"kind": OWNER, "session": state.session, "tool": "authorize", "caller": "owner",
                          "params": {"request_id": request_id, "expected_revision": expected_revision},
                          "started_at": _now(), "status": "ok", "outcome": "authorized", "result": result,
                          "artifacts": references, "binding": ledger.binding(state)})
        install(job_dir, identity)
        install_controls(job_dir, plan)
        if protected:
            # The files the new checks freeze are the verifier's from this seal on, in the record every
            # integration and every lending reads, and in the notice the job's author is given (an
            # implementation workspace gets the job's before its next call: _install_controls).
            ex._save(job_dir / "rewrite-state.json", protected)
            with inputs_lock(job_dir / "authoring"):
                _install_notice(job_dir, job_dir / "authoring" / rewrite.CONTROL)
        audit_readiness(config, _source(job_dir, state.progress), plan)  # of the new requirements
        for name in DELIVERY.values() if delivered is not None else ():
            (job_dir / name).unlink(missing_ok=True)  # back from the change folder if the seal never happens
        ledger.set_head(progress, **head)
        _seal(config, state.checkpoint, progress, contract_changed=True,
              files=[job_dir / "execution-readiness.json", job_dir / "rewrite-state.json"])
    return result
