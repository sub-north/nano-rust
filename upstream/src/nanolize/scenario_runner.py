"""The program that runs a scenario file inside a check's own interpreter (standard library only).

A scenario file defines functions ``scenario_<name>()`` that only give inputs: each calls the
project and returns, prints, warns or raises. This program loads the file, calls every such
function in the order of the file and writes what each call showed to a report that the verifier
reads (scenarios.read): the value it returned (its repr), what it wrote to standard output and
to standard error (a byte that is no UTF-8 as ``\\xNN``), the warnings it raised (category and
message; the first MAX_WARNINGS, and after them how many more there were) and the exception it
ended with (type and message). It records no traceback, no file name and no line number: a
rewrite of the project has other lines, and what is recorded here is compared word for word.

The verifier starts it as ``python -c <this file's text> <scenario file> <report>`` in the tree
the check runs in (scenarios.command), so it is no file of that tree and the code under test
cannot change it. It runs in the same process as that code, like a test runner: what it writes
is evidence, not proof. It keeps to syntax and modules an old interpreter has, since the
interpreter is the project's.

What two runs on the same code would show differently is normalized before it is recorded
(``normalized``): the address in a default repr (``at 0x7f...``), the path of the tree and of
the temporary directory a function was given, a date, time or epoch number that lies within
this run, and the process id of this run where a text says that it is one (``pid=4711``: the
interpreter warns so of a fork in a process with threads). A time the code computes from its
input is left as it is: that is behavior, and so is a process id it was given. So is
what a normalization would take with it: a short number after ``at`` (``at 0x10``: a register,
an offset, no address) and the zone a moment is written with (``Z``, ``+08:00``) stay as they
were written.

How a call's record is written is this file's, so a recording and the run compared with it
have to be made by the same version of it. In a job they are: only the code that created a job
resumes it. A baseline or a bundle captured by a version that wrote a record otherwise is
captured again: a case whose record changed does not match its recording.
"""

import datetime
import hashlib
import inspect
import json
import os
import re
import shutil
import sys
import tempfile
import time
import types
import warnings

MAX_TEXT = 16 * 1024  # characters kept of one text; the rest is recorded by its length and digest
MAX_WARNINGS = 50  # warnings kept of one call; the rest is recorded by its number
MORE = "<more>"  # in the place of a category: the entry after the kept warnings, which says how many more there were
PREFIX = "scenario_"
# The address of a default repr: after " at ", six hexadecimal digits at least, as an object's address
# has. A shorter number there is one the code wrote ("register at 0x10") and stays.
_ADDRESS = re.compile(r"(?<= at )0x[0-9a-fA-F]{6,}")
# A date, with its time and the zone the time is written with where it has them. The zone is a group of
# its own: it is no part of what varies with the run, and it stays behind the moment (normalized).
_MOMENT = re.compile(r"(?<![\d.:-])(\d{4})-(\d\d)-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d)(?:[.,]\d+)?)?"
                     r"(Z|[+-]\d\d:?\d\d)?)?(?![\d:-])")
_EPOCH = re.compile(r"(?<![\w.])(\d{10})(\d{3})?(?:\.\d+)?(?![\w.])")
SLACK = 2.0  # seconds around the run within which a printed moment counts as the run's own
# A process id as a text names one: the number after the word pid (pid=4711, pid 4711, PID: 4711). Only
# this run's own are replaced (normalized, ``pids``): another number there is one the code was given or
# computed (a record's field, a worker's number), and the id of a process the case started is not known
# here and stays. A number alone is never taken for one: in a sandbox this process has a small id, which
# any count the code prints may equal.
_PID = re.compile(r"(?<![A-Za-z0-9_])([Pp][Ii][Dd]\s*[=:]?\s*)(\d+)(?![A-Za-z0-9_])(?!\.\d)")
# The process ids below this one are given once in the life of a process id space, to its first
# processes: when the numbers have run out the kernel starts again above them. A run that has such
# an id is among the first processes of its space, which is then a space made for the run: a sandbox
# that gives a check process ids of its own, where this process is process 2 and the one that
# started it process 1, in every run. Such an id repeats by itself and is not replaced (varying_ids):
# after the word pid the small numbers are the ones a project's own text is most likely to hold
# ("lock held by pid=1 (init), worker pid 2 of 8"), and with a placeholder for them a candidate that
# wrote the two the other way round recorded the same text.
FIRST_IDS = 300


def varying_ids():
    """The process ids of this run that are other numbers in another run, as text: the id of this
    process and of the one that started it, each unless it is one of its space's first (FIRST_IDS)."""
    return tuple(str(number) for number in (os.getpid(), os.getppid()) if number >= FIRST_IDS)


def _local(moment):
    return datetime.datetime.fromtimestamp(moment)


def _utc(moment):
    return datetime.datetime.fromtimestamp(moment, datetime.timezone.utc).replace(tzinfo=None)


def normalized(text, places, window, pids=()):
    """``text`` as it is recorded: ``places`` ([(path, name)], longest path first) replaced by their
    names, the address of a default repr by ``0x...``, and a moment within ``window`` (start, end, in
    epoch seconds) by ``<now>``, a date of one of the window's days without a time by ``<today>``.
    The zone such a moment is written with stays after it (``<now>Z``, ``<now>+08:00``): whether the
    code writes one, and which, is not what varies between two runs. A number that the text calls
    a process id (_PID) and that is one of ``pids`` (the run's own that vary, as text:
    varying_ids) is replaced by ``<pid>``: it is another number in every run."""
    for path, name in places:
        if path:
            text = text.replace(path, name)
    text = _ADDRESS.sub("0x...", text)
    if pids:
        text = _PID.sub(lambda match: match.group(1) + "<pid>" if match.group(2) in pids else match.group(0), text)
    start, end = window[0] - SLACK, window[1] + SLACK
    days = set()
    for moment in window:
        for zone in (_local, _utc):
            days.add(zone(moment).date())

    def epoch(match):
        return "<now>" if start <= int(match.group(1)) <= end else match.group(0)

    def moment(match):
        year, month, day, hour, minute, second, written = match.groups()
        try:
            if hour is None:
                return "<today>" if datetime.date(int(year), int(month), int(day)) in days else match.group(0)
            said = datetime.datetime(int(year), int(month), int(day), int(hour), int(minute), int(second or 0))
        except ValueError:
            return match.group(0)
        slack = SLACK + (0 if second is not None else 60)
        for zone in (_local, _utc):
            if zone(window[0]) - datetime.timedelta(seconds=slack) <= said <= zone(window[1]) + datetime.timedelta(seconds=slack):
                return "<now>" + (written or "")
        return match.group(0)

    return _EPOCH.sub(epoch, _MOMENT.sub(moment, text))


def bounded(text):
    """``text``, or its first MAX_TEXT characters with the length and digest of the whole."""
    if len(text) <= MAX_TEXT:
        return text
    return {"start": text[:MAX_TEXT], "length": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()}


def _decoded(data):
    """What a stream holds, as text. A byte that is no UTF-8 is written out (``\\xNN``), so that two
    outputs that differ in such a byte are two texts; one replacement character for each of them
    would make them the same. An interpreter before 3.5 cannot write them out when it decodes: there
    they are that character, as they were."""
    try:
        return data.decode("utf-8", "backslashreplace")
    except (TypeError, LookupError):
        return data.decode("utf-8", "replace")


class _Streams(object):
    """While it is entered, what the process writes to its standard output and error goes to two
    files of its own, at the level of the file descriptors: what the code prints, what an object
    that kept the stream from an earlier import prints, and what a library below Python prints."""

    def __enter__(self):
        self._flush()
        self.saved = [os.dup(1), os.dup(2)]
        self.files = [tempfile.TemporaryFile(), tempfile.TemporaryFile()]
        for number, stream in zip((1, 2), self.files):
            os.dup2(stream.fileno(), number)
        return self

    def __exit__(self, *error):
        self._flush()
        for number, saved in zip((1, 2), self.saved):
            os.dup2(saved, number)
            os.close(saved)
        self.text = []
        for stream in self.files:
            stream.seek(0)
            self.text.append(_decoded(stream.read()))
            stream.close()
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


def _importing(traceback, own, program=False):
    """Whether a traceback passes through the top level of a module's file other than ``own``:
    something was being imported when it failed. With ``program`` (a case's own call), the top
    level that runpy's ``_run_code`` runs as ``__main__`` is not counted: it is the entry of a
    program the function started (run_path or run_module with ``run_name="__main__"``), which is
    how a designer is told to test a program, and no import. A module that the program itself
    imports is still one, and so is a file that runpy only loads under another name (run_path
    without a run name: what its top level runs is a load, as an import is). A test's traceback
    is read by its text (leaf_test_validity._pytest_modules), which does not show the name a top
    level runs under: there every top level below ``_run_code`` is taken for an entry. (Before, every such case counted as failed
    while importing: a scenario file whose cases all run a program was refused as one that only
    broke importing with its leaf knocked out, though each case had called the leaf and shown its
    error, and was accepted only where a case happened to catch the error.)"""
    entered = False  # the frame before this one is runpy's _run_code
    while traceback is not None:
        code = traceback.tb_frame.f_code
        if code.co_name == "<module>" and not code.co_filename.startswith("<") \
                and os.path.realpath(code.co_filename) != own \
                and not (program and entered and traceback.tb_frame.f_globals.get("__name__") == "__main__"):
            return True
        entered = code.co_name == "_run_code" and code.co_filename.replace("\\", "/").rsplit("/", 1)[-1] in (
            "<frozen runpy>", "runpy.py")
        traceback = traceback.tb_next
    return False


MAX_HANDLED = 8  # errors, each raised while the one before was being handled, that are read behind a case's own


def _handled_importing(error, own):
    """Whether an error that a case's own was raised while handling (its ``__context__``, and that
    one's, at most MAX_HANDLED) failed while a module was being imported (_importing). A program that
    catches a failed import and exits ends with SystemExit, whose own traceback holds the program's
    entry alone: what it gave up on was the import."""
    for _ in range(MAX_HANDLED):
        error = error.__context__
        if error is None:
            return False
        if _importing(error.__traceback__, own, True):
            return True
    return False


def observe(function, root, path):
    """What one call of ``function`` shows: the case's record, and whether it failed while a module
    was being imported."""
    wants = "tmp_path" in inspect.signature(function).parameters
    directory = tempfile.mkdtemp(prefix="nanolize-scenario-") if wants else None
    record, importing, started = {}, False, time.time()
    try:
        with _Streams() as streams:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    if wants:
                        import pathlib
                        value = function(tmp_path=pathlib.Path(directory))
                    else:
                        value = function()
                    try:
                        record["returned"] = repr(value)
                    except Exception as error:
                        record["returned"] = "<repr raised " + _type(error) + ">"
                except BaseException as error:  # also SystemExit: an exit is what the call showed
                    record["raised"] = {"type": _type(error), "message": str(error)}
                    importing = _importing(sys.exc_info()[2], path, True) or _handled_importing(error, path)
        record["stdout"], record["stderr"] = streams.text
        record["warnings"] = [[item.category.__name__, str(item.message)] for item in caught[:MAX_WARNINGS]]
        if len(caught) > MAX_WARNINGS:  # how often a call warns is behavior too: one more entry, of the same form
            record["warnings"].append([MORE, str(len(caught) - MAX_WARNINGS)])
    finally:
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
    places = sorted({(place, name) for name, given in (("<tmp>", directory), ("<root>", root)) if given
                     for place in (given, os.path.realpath(given))}, key=lambda item: -len(item[0]))
    window = (started, time.time())
    pids = varying_ids()  # of this process, in which the case ran, and of the one that started it

    def clean(value):
        if isinstance(value, str):
            return bounded(normalized(value, places, window, pids))
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return dict((key, clean(item)) for key, item in value.items())
        return value

    return clean(record), importing


def _write(report, value):
    temporary = report + ".tmp"
    with open(temporary, "w") as stream:
        json.dump(value, stream)
    os.replace(temporary, report)


def main(arguments):
    path, report = arguments
    root, own = os.getcwd(), os.path.realpath(path)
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
        # The file itself could not be run: no case exists. Said on standard error with its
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
    written["loaded"] = True
    for function in functions:
        record, importing = observe(function, root, own)
        written["cases"].append({"name": function.__name__, "observed": record, "importing": importing})
        _write(report, written)  # after every case: a run that is stopped leaves what it reached
    written["complete"] = True
    _write(report, written)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:3]))
