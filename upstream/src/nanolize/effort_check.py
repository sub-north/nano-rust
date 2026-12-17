"""Frozen standalone assertion launcher copied into private judge workspaces.

An agent or an explicitly owner-configured check runner invokes this launcher.
This detects accidental zero-test successes, not malicious Python containment.

How a check's run ends, by the launcher's exit code. 0: the check ran to its end and at least
one of its assertions was executed. UNSTARTED: the launcher could not start the check (the file
is no frozen check of this workspace, it does not compile, the interpreter optimizes assertions
away), which says nothing of any solution. Every other code: the check's code started and did
not pass, whatever ended it (a failed assertion, another error it or the code it calls raised,
an exit before its end, no executed assertion): the solution did not pass the check. A check's
own exit code is never passed on as UNSTARTED.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import uuid

UNSTARTED = 78


def _check_path(value):
    root = Path.cwd().resolve()
    path = Path(value).resolve(strict=True)
    if path.suffix != ".py" or not path.is_file() or not path.is_relative_to(root / ".task-effort/checks"):
        raise ValueError("Acceptance input must be a frozen Python check in this workspace")
    return path


def _said(reason, executed, **more):
    print(json.dumps({"nanolize_acceptance": "failed", "reason": reason, **more, "assertions": executed}), flush=True)


def _worker(path, receipt):
    if not __debug__ or sys.flags.optimize:
        raise ValueError("Optimized Python cannot validate assertion checks")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    counter_name = "__nanolize_assert_" + uuid.uuid4().hex
    executed = [0]

    class CountAssertions(ast.NodeTransformer):
        def visit_Assert(self, node):
            counted = ast.Expr(value=ast.Call(func=ast.Name(id=counter_name, ctx=ast.Load()), args=[], keywords=[]))
            return [ast.copy_location(counted, node), node]

    instrumented = ast.fix_missing_locations(CountAssertions().visit(tree))
    program = compile(instrumented, str(path), "exec", optimize=0)

    def count():
        executed[0] += 1

    # This is the assigned evaluation copy. -I removes inherited import-path shortcuts; the
    # workspace root is put back for this project's local modules, and behind it the root's src
    # directory where the project keeps its packages there: nothing of the project is installed in
    # the interpreter a check runs in, so a check could not import such a package by its name.
    root = Path.cwd().resolve()
    for place in (root / "src", root):
        if place.is_dir():
            sys.path.insert(0, str(place))
    sys.argv = [str(path)]
    namespace = {"__name__": "__main__", "__file__": str(path), "__package__": None,
                 "__cached__": None, counter_name: count}
    # From here on the check's own code runs. Whatever ends it now, it started: the launcher says
    # so before the first line of it, to the process that started it and to whoever reads its
    # output, so that an end without a pass is the solution's and not a check that could not start.
    receipt.write_text(json.dumps({"started": True}), encoding="utf-8")
    print(json.dumps({"nanolize_acceptance": "started"}), flush=True)
    try:
        exec(program, namespace)
    except AssertionError:
        _said("assertion_failed", executed[0])
        traceback.print_exc()
        raise SystemExit(1) from None
    except SystemExit as error:
        # An exit of the check, or of the code it calls (a command line that refuses its
        # arguments), before the launcher saw the check's end: no pass, whatever the code.
        if error.code not in (0, None):
            _said("check_raised", executed[0], error="SystemExit", message=" ".join(str(error.code).split())[:160])
            if not isinstance(error.code, int):
                print(error.code, file=sys.stderr)
            raise SystemExit(error.code if isinstance(error.code, int) and 0 < error.code < 256 else 1) from None
        _said("left_early", executed[0])
        print("Acceptance check not passed: it left with exit code 0 before its end", file=sys.stderr)
        raise SystemExit(1) from None
    except Exception as error:
        # The check's code, or the code it called, raised something else than a failed assertion: a
        # solution that makes a check end so (a call that no longer fits, a name that is not
        # there) did not do the task, as with a failed assertion.
        try:
            said = " ".join(str(error).split())
        except Exception:
            said = ""
        _said("check_raised", executed[0], error=type(error).__name__, message=said[:160])
        traceback.print_exc()
        raise SystemExit(1) from None
    if executed[0] == 0:
        _said("no_assertion", 0)
        print("Acceptance check not passed: no assertion was executed; definitions, skips and collection "
              "are not a pass", file=sys.stderr)
        raise SystemExit(1)
    receipt.write_text(json.dumps({"started": True, "completed": True, "assertions": executed[0]}), encoding="utf-8")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not __debug__ or sys.flags.optimize:
        raise ValueError("Optimized Python cannot validate assertion checks")
    if len(args) == 3 and args[0] == "--worker":
        _worker(_check_path(args[1]), Path(args[2]))
        return 0
    if len(args) != 1:
        raise ValueError("Use acceptance.py CHECK.py without test filters or selectors")
    path = _check_path(args[0])
    with tempfile.TemporaryDirectory(prefix="nanolize-acceptance-") as temporary:
        receipt = Path(temporary) / "completed.json"
        completed = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                    "--worker", str(path), str(receipt)], check=False)
        try:
            result = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None
        if not isinstance(result, dict) or result.get("started") is not True:
            # The worker ended before the check's first line: it has said why.
            return UNSTARTED
        code = completed.returncode
        if code == 0 and result.get("completed") is True and type(result.get("assertions")) is int and result["assertions"] >= 1:
            print(json.dumps({"nanolize_acceptance": "passed", "assertions": result["assertions"]}))
            return 0
        if code == 0:
            # A script calling os._exit(0) cannot skip the completion check and turn a run
            # without its assertions into an accepted task: it left early, which is no pass.
            _said("left_early", 0)
            print("Acceptance check not passed: it left with exit code 0 before its end", file=sys.stderr)
        # A check that started did not pass. Its exit code is passed on, except the one that is
        # the launcher's word for a check it could not start, and those of a shell that found no program.
        return code if 0 < code < 256 and code not in (UNSTARTED, 126, 127) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, SyntaxError) as error:
        print("Acceptance check rejected: " + str(error), file=sys.stderr)
        raise SystemExit(UNSTARTED)
