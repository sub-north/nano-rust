"""The program that times the benchmark functions of one file inside a check's own interpreter.

    python -c <this file's text> <benchmark file> <report> <options as JSON>

A benchmark file defines plain functions named ``bench_<name>`` that take no argument, or one
named ``data``, and only run a workload: they assert nothing, and what they return is ignored.
Where the file also defines ``setup_<name>``, that is called before every call of
``bench_<name>``, outside the timed part, and what it returns is passed as ``data``.

For every such function, in the order of the file, this program makes one call that is not
timed (it pays for what a first call pays for: imports, caches, tables built on first use), then
``calls`` timed calls, and writes two times of each to a report that the verifier reads
(performance.read): the seconds that passed (``time.perf_counter()`` around the call alone) and
the processor time the process used meanwhile (``time.process_time()``). The second does not
count the time in which the process was not allowed to run, which on a machine that others load,
or that limits processor time in short periods, is most of what two runs of the same code differ
by. ``calls`` is given by the verifier (the options' ``calls``, by function), so that a function
is repeated equally often wherever it is measured; for a function it names no number for, this
program fixes one from further calls (the shortest of up to three: a call that was held up says
nothing about the workload): so many that the timed calls take about ``sample_seconds``
together, at least MIN_CALLS (LONG_CALLS for a call that takes longer than LONG seconds) and at
most MAX_CALLS. With ``only`` in the options, the functions it does not name are
not called. The garbage collector runs once before the timed calls and is
left on. With ``max_call_seconds`` in the options, a function whose first two calls both take
longer is not timed at all (``too_slow``).

With ``device`` "gpu" in the options the file's workloads run on a GPU, where a call may return
while the device still works. This program then waits for the device before it starts each clock
and before it stops it, so that a call's time is the time of its own work: where the process has
loaded ``torch`` and CUDA is available there, by ``torch.cuda.synchronize()``; where it has not,
it does nothing, and the benchmark function itself has to return only when the device's work is
done (its designer is told). It imports nothing for this: it uses the module the workload
loaded. The first, untimed call pays for the device's start as it pays for imports. Without the
option nothing of this happens, and a file is run as it always was.

What the workload writes to standard output and standard error while it runs goes nowhere: it
is no evidence here, and megabytes of a progress display would only fill the check's output. A
function that raises is recorded with the type of what it raised and nothing else (``error``);
its traceback goes to standard error, as any program's does.

The verifier passes this file as text (``-c``), so it is no file of the tree it measures and the
code under test cannot change it. It runs in the same process as that code, like a test runner:
what it writes is evidence, not proof. It keeps to the standard library and to syntax an old
interpreter reads, since the interpreter is the project's.
"""

import gc
import json
import math
import os
import sys
import time
import types

PREFIX = "bench_"
SETUP = "setup_"
MIN_CALLS = 5      # timed calls of a function in one run, at least: a median needs them
LONG = 0.5         # seconds: a call that takes longer is a long one
LONG_CALLS = 3     # timed calls of a long call in one run, at least: being held up for a moment changes it little
TRIES = 3          # calls from which the number of calls is fixed; one for a long call
MAX_CALLS = 1000   # and at most, however short one call is


class _Quiet(object):
    """While it is entered, what the process writes to its standard output and error is dropped, at
    the level of the file descriptors: what the code prints, and what a library below Python prints."""

    def __enter__(self):
        self._flush()
        self.saved = [os.dup(1), os.dup(2)]
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.dup2(null, 2)
        os.close(null)
        return self

    def __exit__(self, *error):
        self._flush()
        for number, saved in zip((1, 2), self.saved):
            os.dup2(saved, number)
            os.close(saved)
        return False

    @staticmethod
    def _flush():
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # a stream the code under test closed or replaced
                pass


def _type(error):
    kind = type(error)
    module = getattr(kind, "__module__", "") or ""
    name = getattr(kind, "__qualname__", None) or kind.__name__
    return name if module in ("builtins", "exceptions", "__main__", "") else module + "." + name


def _importing(traceback, own):
    """Whether a traceback passes through the top level of a module's file other than ``own``:
    something was being imported when it failed."""
    while traceback is not None:
        code = traceback.tb_frame.f_code
        if code.co_name == "<module>" and not code.co_filename.startswith("<") \
                and os.path.realpath(code.co_filename) != own:
            return True
        traceback = traceback.tb_next
    return False


def _device_wait():
    """Wait until the GPU has done what it was given, where this program knows how: the process has
    loaded ``torch`` and CUDA is available there. Nothing is imported: a workload that did not
    load the module gave the device nothing through it. Whatever the module raises is passed over:
    the wait is this program's, and no fault of the function that is timed."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _once(function, setup, takes, wait=None):
    """One call of ``function``: (the seconds that passed, the processor seconds the process used,
    the seconds ``setup`` took before it). What ``setup`` builds is in neither of the first two.
    ``wait`` (_device_wait, for a file whose workloads run on a GPU; else None) is called before
    the clocks start, so that what ``setup`` or an earlier call left on the device is not this
    call's, and before they stop, so that what this call gave the device is."""
    built = time.perf_counter()
    data = setup() if setup is not None else None
    built = time.perf_counter() - built
    if wait is not None:
        wait()
    if takes:
        used = time.process_time()
        started = time.perf_counter()
        function(data)
        if wait is not None:
            wait()
        passed = time.perf_counter() - started
        return passed, time.process_time() - used, built
    used = time.process_time()
    started = time.perf_counter()
    function()
    if wait is not None:
        wait()
    passed = time.perf_counter() - started
    return passed, time.process_time() - used, built


def timed(function, setup, calls, options):
    """The record of one benchmark function: its timed calls, or why it has none."""
    takes = function.__code__.co_argcount > 0
    wait = _device_wait if options.get("device") == "gpu" else None
    first = _once(function, setup, takes, wait)[0]
    limit = options.get("max_call_seconds")
    if limit is not None and first > limit:
        # A first call pays for what only a first call pays for: the limit is held against a second.
        again = _once(function, setup, takes, wait)[0]
        if again > limit:
            return {"too_slow": again}
    if calls is None:
        # From calls after the first. What setup_<name> takes before every call counts with the call:
        # a sample is the time a run spends on the function, and a setup of milliseconds before a
        # call of microseconds would otherwise make a run of a thousand of them take seconds.
        tries = [_once(function, setup, takes, wait) for _ in range(TRIES if first < LONG else 1)]
        single, built = min(passed for passed, _, _ in tries), min(built for _, _, built in tries)
        wanted = int(math.ceil(options.get("sample_seconds", 0.2) / max(single + built, 1e-9)))
        calls = max(MIN_CALLS if single < LONG else LONG_CALLS, min(MAX_CALLS, wanted))
    gc.collect()
    times = [_once(function, setup, takes, wait) for _ in range(calls)]
    return {"calls": calls, "seconds": [passed for passed, _, _ in times],
            "processor_seconds": [used for _, used, _ in times], "first_seconds": first}


def _write(report, value):
    temporary = report + ".tmp"
    with open(temporary, "w") as stream:
        json.dump(value, stream)
    os.replace(temporary, report)


def main(arguments):
    path, report = arguments[:2]
    options = json.loads(arguments[2]) if len(arguments) > 2 else {}
    given = options.get("calls") or {}
    own = os.path.realpath(path)
    written = {"schema_version": 1, "loaded": False, "cases": []}
    _write(report, written)
    module = types.ModuleType(os.path.splitext(os.path.basename(path))[0])
    module.__file__ = own
    sys.modules.setdefault(module.__name__, module)
    sys.argv = [path]
    try:
        with open(own, "rb") as stream:
            exec(compile(stream.read(), own, "exec"), module.__dict__)
    except BaseException as error:
        # The file itself could not be run: no function exists. Said on standard error with its
        # traceback, as any program says it, and in the report without one.
        import traceback
        traceback.print_exc()
        written["error"] = {"type": _type(error), "importing": _importing(sys.exc_info()[2], own)}
        _write(report, written)
        return 1
    functions = [value for name, value in vars(module).items()
                 if name.startswith(PREFIX) and isinstance(value, types.FunctionType)
                 and os.path.realpath(value.__code__.co_filename) == own]
    functions.sort(key=lambda function: function.__code__.co_firstlineno)
    if options.get("only") is not None:  # the functions the verifier measures; the file may define more
        functions = [function for function in functions if function.__name__ in options["only"]]
    written["loaded"] = True
    failed = False
    for function in functions:
        setup = vars(module).get(SETUP + function.__name__[len(PREFIX):])
        case, raised = {"name": function.__name__}, None
        try:
            with _Quiet():
                case.update(timed(function, setup if callable(setup) else None, given.get(function.__name__), options))
        except BaseException as error:  # also SystemExit: a workload that exits did not run
            raised = sys.exc_info()
            case["error"] = {"type": _type(error), "importing": _importing(raised[2], own)}
        if raised is not None:
            import traceback
            traceback.print_exception(*raised)
            failed = True
        written["cases"].append(case)
        _write(report, written)  # after every function: a run that is stopped leaves what it reached
    written["complete"] = True
    _write(report, written)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:4]))
