# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The slowdown of an ES module: the functions of a JavaScript or TypeScript file take longer, and do what they did.

A benchmark is a criterion only when it notices that its leaf got slower (performance). A Python file is
slowed through its syntax tree (leaf_test_validity._Slowdown). nanolize has no parser of JavaScript or
TypeScript and takes none, so here a file's text stays as it is, as in a knockout (es_knockout), and this is
added to it:

- around the body of a function of the leaf, a ``try`` with a ``finally``: a block keeps its statements,
  inside the ``try`` (after the directives that must stand first, and in a constructor after its
  ``super(...)``, which nothing may stand in front of), and an arrow whose body is an expression gets a block
  that returns that expression. A call before the ``try`` says that the function was entered and one in the
  ``finally`` that it is left, however it is left;
- at the end of the file, the functions that are called, behind a comment that turns a linter off from the
  first added call on.

The first function of the leaf that is entered marks the program and takes the time; a function of the leaf
that is called below it sees the mark and does nothing else. When the first one is left, the time the call
took is spent again, ``factor`` times, by working: a slower function uses the processor, it does not sleep.
So the time a workload computes inside the leaf is multiplied by ``1 + factor``, whatever the number of
calls, and what it spends elsewhere is not. The mark is kept in one object of the global scope
(``__nanolize_slowdown``), so that the files of one program share it: functions of the leaf that call each
other, in whatever file, are slowed once and not once for each, by the factor of the file whose function
was entered first. Beside the mark that object keeps, for each slowed file, how often a function of it was
entered, how often as the outermost one, and how many microseconds it decided to spend
(``files[path]``: ``entered``, ``outermost``, ``owed``, with the file's ``factor``).

The time is processor time, as the Python slowdown's is: what the call computed, and not how long the machine
kept the process from running. Node has no cheap clock of it. ``process.cpuUsage()`` takes a quarter of a
microsecond and counts in whole microseconds, for every thread of the process, the garbage collector's and
the compiler's among them; ``performance.now()`` takes a fifth of that and counts finer. So a call is timed
by the seconds that pass, and where more than LONG_MICROSECONDS passed (a process is held up for a
millisecond or longer, not for less) by the processor time the process used meanwhile, on all its threads:
what the collector does beside a call that allocates is the call's work, and a benchmark runner that reads
the same clock (es_benchmark_runner.js) sees a slowed leaf slower by the factor there. (Counted by the
leaf's own thread at most, a call of 17 ms that built 100,000 objects was 2.0 times as long by the seconds
and 1.31 times by the processor clock, which was the clock that decided.) On the seconds that pass such a
call is then slower by more than the factor. The processor time at the entry is
not read at the entry, which would cost every call that quarter of a microsecond: it is read at most every
STALE_MICROSECONDS and counted on from there. So a function that only waits (for a file, for another
process) is not slowed where it waits for longer than LONG_MICROSECONDS, and is slowed by its wait below that.
What a call owes is spent as processor time wherever it is more than BURN_MICROSECONDS, whichever clock
timed the call: spent by the seconds that pass, a process that is held up meanwhile would work for less
than it owes (seen where eight processes shared a machine: a function slowed to twice its time used 1.7 to
1.8 times its processor time).

**What marking costs, and the rule it makes for whoever compares.** Marking and timing take time
themselves, on every outermost call: about a tenth of a microsecond, where a call of a small function that
the compiler had built into its caller took under a nanosecond. Against the original as it is, a slowed
tree is therefore slower by the marking alone: a benchmark that spends its time elsewhere and calls a
one-line function of the leaf some thousands of times reads as slowed by a quarter and more, although the
leaf is a five-hundredth of it (measured). And what the ``try`` itself does to a function's speed is the
compiler's, and it is not nothing: measured on five small functions, a function in a ``try`` took between
0.07 and 1.43 times what it took before on Node 20 (a loop over an iterator got slower; one whose callback
the compiler then built into it got faster) and between 0.91 and 1.06 times on Node 24. So **a slowed
tree is compared with the original marked, never with the original as it is**: ``mark_tree`` writes the
same text around every body with a ``factor`` of 0, which marks and spends nothing, and the two trees then
differ by the time that is spent again alone. That time is ``factor`` times the call's own: the seconds
between its two readings of the clock less what the two readings themselves take. An empty marked
function says what that is: the program calls one MEASURED_CALLS times in each of MEASURED_ROUNDS rounds,
once (by then the compiler has built the marking into the function, as it does in a leaf's, and the
readings take a third of what they took in the first calls), and keeps what it showed on average in the
fastest round (``inside``) and at the least (``least``): the readings do not always take the same, about
40 and 30 ns. A call that took longer than the average by more than these two differ did work of its
own, and its time is counted from the least; a call that did not is counted from the average, and owes
less than nothing where it was faster. So a call owes nothing for being marked: a benchmark that only
passes through the leaf is no slower than its control, and one whose calls of the leaf are shorter than
the marking is still slower by its own share (measured on two versions of Node: calls of 7 ns owed
between -1 and 3 ns, calls of 48 ns owed 40 to 43, calls of 200 ns 190). What a call owes is added to one
account of the program (``debt``; a credit is at most SPEND_MICROSECONDS) and spent when
SPEND_MICROSECONDS or more are owed: spending
takes readings of a clock, each of which takes as long as a small call does, so a call that owes less
than that would be slowed by the reading and not by what it owes. What the marking of an
outermost call costs is measured beside it and kept for the record (``cost``); nothing is owed less for
it. A function that calls itself looks at the mark at every depth, and is slower by that in both trees.

What each form gets:

- a function, a method, a getter, a setter, an arrow with a block, a function inside a function, and a
  function without a name of its own where the reader can place it as something a module defines (what a
  knockout replaces: es_knockout): its body in the ``try``;
- an arrow whose body is an expression: a block that returns it, in the ``try``;
- a constructor: its statements behind its own ``super(...)``, where that is a statement of the body itself;
- an ``async`` function and a generator: nothing. Their bodies run across suspensions that are the event
  loop's and the consumer's, and a mark that is set there and taken off elsewhere would be another's. They
  are named (``async``, ``generator``). The functions they call are slowed as any;
- a function with an empty body: nothing, and it is not named: there is nothing to slow;
- a constructor whose ``super(...)`` stands below a statement of its body (in a branch, in a ``try``) or goes
  on as an expression (``super``, ``undecided``); a body whose ``try`` would not parse, because a function
  and a ``var`` of one name, or two functions of one name, are declared in it, which a block does not allow
  (``redeclared``); an overload signature, a declaration without a body, a place of the structure index at
  which the reader itself finds no function (a statement, a type: es_knockout._indexed), an arrow that may
  be a type: nothing, and they are named as a knockout names them;
- in a file the leaf shares with another capability (``only``): the functions of the exports a graph
  contract assigns to the leaf, and nothing else of the file;
- a file the reader could not read to its end, that is no UTF-8, or whose rewritten text the reader does not
  read as it read the original: nothing of it is changed.

What is left of these is named (``unslowed``). Not named, because the reader does not find them: a method
of an object literal that is called by a word of the language (``delete() {...}``, ``return() {...}``),
which a knockout does not replace either; a function that a slowed function returns or is handed, which
runs after its maker was left (a callback inside a slowed body is slowed while that body runs, as part of
it, and not when it is called later). What a module runs at its top level is not slowed, and a function
it calls there is. A text that is slowed already (it holds the file's own names) is left as it is and
named (``slowed``): slowed twice, an ES module would declare its functions twice and not load.

No line is added before the end of a file, so the lines of the original are the lines of a stack trace. The
added code is JavaScript that a TypeScript compiler accepts under ``strict`` without Node's types: no
parameter without a default, no name of Node's (measured on a project of 3,336 files under its own strict
settings: the compiler says of the slowed tree what it says of the original). One case is not covered: a
project whose TypeScript is compiled for ES5 is told that a function is declared in a block, the ``try``
(TS1251, TS1252), which matters where its test runner checks types.

Not reached, and what a reader of a record has to know: a callback a module registers while it loads is
named and not slowed (the functions it calls are); a program with two global scopes (a ``vm`` context) keeps
a mark in each; while a test replaces the clocks (fake timers that were on before the leaf's first module
was loaded), nothing is spent.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math

from . import es_knockout, es_modules
from .es_knockout import LINT_OFF, TYPED, UNDECIDED, UNREAD, UNWRITTEN

# Why a function that has a body was left as it is (beside es_knockout's words).
ASYNC, GENERATOR, SUPER, REDECLARED = "async", "generator", "super", "redeclared"
SLOWED = "slowed"  # why a whole file was left: its text is slowed already
MAX_UNSLOWED = 12  # names, in a record, of what a slowdown left as it is in the leaf's ES modules
STATE = "__nanolize_slowdown"  # the object of the global scope that the slowed files of one program share
# The local of a slowed function: when it was entered, or -1 below another. A constant of the block it is
# written into, so that a block that is no function's body (should one ever be taken for one) has its own
# and cannot take the start of the function around it, whose mark would then never be taken off.
STARTED = "__nanolize_started"
LONG_MICROSECONDS = 1000  # a call that took longer is counted in processor time
STALE_MICROSECONDS = 100  # how old the last reading of the processor time may be when a call is entered
BURN_MICROSECONDS = 50  # more than this is spent as processor time, less by the seconds that pass
SPEND_MICROSECONDS = 1  # less than this is not spent at once: it is owed on, and spent with what later calls owe
MEASURED_ROUNDS, MEASURED_CALLS = 5, 20000  # how often the program calls an empty marked function to measure the marking
_ORDER = {UNREAD: 0, UNWRITTEN: 0, "overload": 2, "declaration": 2}  # code that could run and was left: first

# The end of a slowed file. The names of its three functions and of its variable are the file's own
# (_names), so that two files of one scope share none.
#
# {make}: the file's own record, {{shared, factor, entered, outermost, owed}}, made by the first call that
# asks for it. ``shared`` is the object the program's slowed files share (the global scope's
# ``__nanolize_slowdown``, made by the first of them): the two clocks (microseconds), whether a function of
# the leaf is on the stack, the last reading of the processor time with the time it was read at, what
# marking an outermost call costs, what the two clock readings of a call take (``inside``), and every file's
# record by its path (``files``). ``Object(globalThis)`` is
# the global scope as a value a TypeScript compiler does not check: a project without Node's types has no
# name ``process``. The clocks are taken from it once and bound to their owners, so a test that replaces them
# later replaces nothing here, and neither does code that gives them a ``call`` of its own (a test of this
# module moves the time itself by replacing them first). The cost is the difference
# between an empty function that is marked and one that is not, the best of MEASURED_ROUNDS rounds of
# MEASURED_CALLS calls; while it is measured it is negative, nothing is spent again, what the empty marked
# function showed between its two readings is added up (in ``debt``), its average in the fastest round
# and the least it ever showed are kept (``inside``, ``least``), and what the measuring counted is taken back.
# {enter}: counts the entry; -1 below a function of the leaf, else the time, with the mark set (after the
# clock was read: a clock that throws leaves no mark behind). The file's variable is asked first: a function
# may be called before the file's last line ran.
# {exit}: nothing below another function of the leaf; else the mark off first, then the time the call took
# (less what its two readings take: their least for a call that did work of its own, their average for one
# that did not, which is less than nothing for a call that was faster than an empty one),
# {factor} times, added to what the program owes (``debt``, never less than a credit of SPEND_MICROSECONDS)
# and, from SPEND_MICROSECONDS on, spent (by ``spend``, a function of the shared object's: it stands apart so
# that what every marked call runs is short and the same text in a marked and in a slowed tree, which the
# compiler then builds into a leaf's functions alike in both): as processor time where that is more than BURN_MICROSECONDS (a
# process that is held up while it spends still does the work; reading that clock costs a quarter of a
# microsecond a turn, which only such a call pays), else by the seconds that pass. What it decided to spend
# is added to the file's record (``owed``, microseconds). The loops end with the clock, or after so many
# turns that a clock which stands still ends them too; nothing is owed on after a loop. The ``finally`` of
# a slowed body holds this call and
# nothing else: with a condition around it, a TypeScript compiler no longer sees that a body which ends in a
# ``switch`` over every case returns in each of them, and says that the function lacks a return (measured:
# 96 of 21,756 bodies of one project, under TypeScript 5.7, 5.9 and 7.0).
#
# The three counts of a file's record cost a call nothing that can be measured and say, without a clock,
# what a slowdown did: how often a function of the file was entered, how often as the outermost one, and how
# much it decided to spend. The tests read them, with clocks they move themselves.
_END = (
    "\n;var {state} = {make}();\n"
    "function {make}() {{ var all = Object(globalThis), state = all." + STATE + ", fresh = !state; if (fresh) {{ "
    "var system = all.process, timer = all.performance, wall = function () {{ return all.Date.now() * 1000; }}; "
    "if (timer && typeof timer.now === \"function\") {{ var now = timer.now.bind(timer); "
    "wall = function () {{ return now() * 1000; }}; }} var cpu = wall; "
    "if (system && typeof system.cpuUsage === \"function\") {{ var usage = system.cpuUsage.bind(system); "
    "cpu = function () {{ var used = usage(); return used.user + used.system; }}; }} "
    "state = all." + STATE + " = {{ active: false, cost: -1, inside: 1e18, least: 1e18, debt: 0, wall: wall, cpu: cpu, cpuAt: 0, "
    "wallAt: -1e18, files: {{}} }}; "
    "state.spend = function (owed = 0, cpu = -1, end = 0) {{ "
    "if (owed > " + str(BURN_MICROSECONDS) + ") {{ if (cpu < 0) {{ cpu = state.cpu(); }} "
    "for (var until = cpu + owed, spins = owed * 50 + 1000; cpu < until && spins > 0; spins -= 1) {{ cpu = state.cpu(); }} "
    "state.cpuAt = cpu; state.wallAt = state.wall(); return; }} "
    "for (var limit = end + owed, turns = owed * 500 + 1000; end < limit && turns > 0; turns -= 1) {{ end = state.wall(); }} }}; }} "
    "var own = state.files[{path}] || (state.files[{path}] = {{ shared: state, factor: {factor}, entered: 0, outermost: 0, owed: 0 }}); "
    "if (fresh) {{ var plain = function () {{ return 0; }}; "
    "var marked = function () {{ const " + STARTED + " = {enter}(); try {{ return 0; }} finally {{ {exit}(" + STARTED + "); }} }}; "
    "var took = function (run = plain) {{ var best = 1e18; "
    "for (var round = 0; round < " + str(MEASURED_ROUNDS) + "; round += 1) {{ state.debt = 0; var from = state.wall(); "
    "for (var count = 0; count < " + str(MEASURED_CALLS) + "; count += 1) {{ run(); }} "
    "best = all.Math.min(best, (state.wall() - from) / " + str(MEASURED_CALLS) + "); "
    "if (state.debt > 0) {{ state.inside = all.Math.min(state.inside, state.debt / " + str(MEASURED_CALLS) + "); }} }} "
    "state.debt = 0; return best; }}; "
    "var cost = all.Math.max(0, took(marked) - took(plain)); if (state.inside > 1e17) {{ state.inside = state.least = 0; }} "
    "state.cost = cost; own.entered = 0; own.outermost = 0; }} return own; }}\n"
    "function {enter}() {{ var own = {state} || ({state} = {make}()), state = own.shared; own.entered += 1; "
    "if (state.active) {{ return -1; }} "
    "var now = state.wall(); if (now - state.wallAt > " + str(STALE_MICROSECONDS) + ") {{ state.cpuAt = state.cpu(); "
    "state.wallAt = now = state.wall(); }} state.active = true; own.outermost += 1; return now; }}\n"
    "function {exit}(started = 0) {{ if (started < 0) {{ return; }} var own = {state}, state = own.shared; state.active = false; "
    "var end = state.wall(), passed = end - started, owed = 0, cpu = -1; "
    "if (state.cost < 0) {{ state.debt += passed; if (passed < state.least) {{ state.least = passed; }} return; }} "
    "if (passed > " + str(LONG_MICROSECONDS) + ") {{ cpu = state.cpu(); var used = cpu - state.cpuAt - (started - state.wallAt); "
    "owed = {factor} * ((used < 0 ? 0 : used) - state.inside); }} "
    "else {{ owed = {factor} * (passed - (passed - state.inside > state.inside - state.least ? state.least : state.inside)); }} "
    "own.owed += owed; owed += state.debt; "
    "if (owed < " + str(SPEND_MICROSECONDS) + ") {{ state.debt = owed < -" + str(SPEND_MICROSECONDS) + " ? -" + str(SPEND_MICROSECONDS)
    + " : owed; return; }} state.debt = 0; state.spend(owed, cpu, end); }}\n")
# What stands around a slowed body: in front of a block's statements and behind them, and in front of an
# arrow's expression and behind it.
_OPEN = " const " + STARTED + " = {enter}(); try {{"
_CLOSE = "}} finally {{ {exit}(" + STARTED + "); }} "
_OPEN_EXPRESSION = "{{ const " + STARTED + " = {enter}(); try {{ return ("
_CLOSE_EXPRESSION = "); }} finally {{ {exit}(" + STARTED + "); }} }}"


def is_source(path):
    """Whether ``path`` is a file whose functions this module slows: what a knockout replaces the functions
    of (es_knockout.is_source)."""
    return es_knockout.is_source(path)


def among(names):
    """Whether one of ``names`` (the files a slowdown rewrites) is such a file."""
    return es_knockout.among(names)


def _names(path):
    mark = hashlib.sha256(path.encode()).hexdigest()[:8]  # two files of one scope share no name
    return {"enter": "__nanolize_slow_enter_" + mark, "exit": "__nanolize_slow_exit_" + mark,
            "make": "__nanolize_slow_make_" + mark, "state": "__nanolize_slow_state_" + mark}


def _value(module, colon, body):
    """The shape (es_modules._shape) of the function that is the value of the member whose colon is the token
    ``colon``. An object's property has its value there (``key: () => ...``). A member of a class has its
    type there, which may itself read as an arrow, and its value behind the type's ``=`` (``name: (a: A) =>
    Promise<void> = async (a) => {...}``): that one, where the type is read to an ``=``. Where the body the
    reader placed is known (``body``: its offset), the function is the one whose body that is."""
    after = module._type(colon + 1)
    found = [shape for shape in (module._shape(after + 1) if after is not None and module.P(after, "=") else None,
                                 module._shape(colon + 1)) if shape is not None]
    for shape in found:
        if body is not None and shape[2] and shape[2][1] is not None and module.tokens[shape[2][1]][2] == body:
            return shape
    return found[0] if found else None


def _kind(module, j, body=None):
    """(what it is, whether it is ``async``, whether it is a generator) of the function or member whose
    first token is j, read as the reader reads one (es_modules._shape, _member). What it is: function (the
    word stands there), arrow, or of a member that is neither: constructor, getter, setter, method.
    j is where the reader has the function start, its ``async`` and its modifiers with it (a place of a
    structure index behind them is the reader's own function from its own start: es_knockout._indexed).
    ``body``: the offset at which the reader placed its body, which says which of two arrows a member
    written with its type is (_value)."""
    if j is None:
        return "function", False, False
    shape = module._shape(j)
    if shape is None:
        flags, name = set(), None
        while module.N(j, *es_modules._MODIFIERS) and not module.P(j + 1, "(", "=", ";", ":", "?", "!", "<", "}", ","):
            flags.add(module.word(j))
            j += 1
        star = bool(module.P(j, "*"))
        j += star
        if module.kind(j) in ("name", "string", "number"):
            name, j = module.word(j), j + 1
        elif module.P(j, "[") and j in module.close:
            j = module.close[j] + 1
        else:
            return "function", False, False
        j += module.P(j, "?", "!")
        if module.P(j, "(", "<"):
            what = "getter" if "get" in flags else "setter" if "set" in flags else "constructor" if name == "constructor" else "method"
            return what, "async" in flags, star
        if module.P(j, ":"):  # ``key: () => ...`` of an object, ``name: Type = () => ...`` of a class
            shape = _value(module, j, body)
        elif module.P(j, "="):
            shape = module._shape(j + 1)
        if shape is None:
            return "function", False, False
    _, is_async, _, keyword = shape
    return ("arrow" if keyword is None else "function"), bool(is_async), keyword is not None and module.P(keyword + 1, "*")


def _declared(module, j):
    """The names the ``var`` at token j declares, and more where a pattern is declared (every name in its
    brackets): a name too many leaves a function unslowed, a name too few leaves a file that does not parse."""
    names, j = [], j + 1
    while j < module.size:
        if module.kind(j) == "name":
            names.append(module.word(j))
            j += 1
        elif module.P(j, "{", "[") and j in module.close:
            names += [module.word(k) for k in range(j + 1, module.close[j]) if module.kind(k) == "name"]
            j = module.close[j] + 1
        else:
            break
        j += module.P(j, "!")
        if module.P(j, ":"):
            j = module._type(j + 1)
            if j is None:
                break
        if module.P(j, "="):
            j = module._expression(j + 1)
        if not module.P(j, ","):
            break
        j += 1
    return names


def _redeclared(module, body, closing, bodies):
    """Whether the block from token ``body`` to token ``closing`` declares a function, as one of its own
    statements, by a name that it declares a second function by, or a ``var`` inside it. A function's body
    allows that (both are the function's variables), a block does not: the function would be the block's own
    name, and a ``var`` of that name, or a second function in a module, is an error there. ``bodies``: the
    blocks that may be a function's body, [(start, end)] (es_knockout._bodies): a ``var`` in one of them, inside
    this block, is that function's own. One in a body the reader does not place counts: a function is then
    left that could have been slowed. ``bodies`` is sorted: the ones inside this block are found, not looked
    for (a file of 20,000 functions that each declare one took minutes otherwise)."""
    top, functions = module.depth[body] + 1, []
    for j in range(body + 1, closing):
        if module.N(j, "function") and module.depth[j] == top:
            first = j - bool(module.N(j - 1, "async") and not module.tokens[j][4])
            k = j + 1 + module.P(j + 1, "*")
            # A statement of its own: behind a bracket or a semicolon, or first on a line the line before does not go on to.
            if module.kind(k) == "name" and module.P(k + 1, "(", "<") and (
                    module.P(first - 1, "{", "}", ";") or module.tokens[first][4] and module._ends(first - 1)):
                functions.append(module.word(k))
    if len(set(functions)) != len(functions):
        return True
    start, end = module.tokens[body][2], module.tokens[closing][3]
    inner = [(low, high) for low, high in bodies[bisect.bisect_right(bodies, (start, math.inf)):bisect.bisect_left(bodies, (end,))]
             if high < end] if functions else []
    for j in range(body + 1, closing) if functions else ():
        if module.N(j, "var") and not module.P(j - 1, ".", "?.") and not module.P(j + 1, ":", "(", "=", ",", ")", ";") \
                and set(functions).intersection(_declared(module, j)) \
                and not any(low <= module.tokens[j][2] < high for low, high in inner):
            return True
    return False


def _after_super(module, body, closing):
    """Where the statements of a constructor's body (from token ``body`` to token ``closing``) begin behind
    its own ``super(...)``: (the token behind the call's statement, the offset behind it, whether a semicolon
    has to be written there), or the reason the constructor is left as it is: SUPER for a call that is no
    statement of the body itself (in a branch, in a ``try``, behind another word), UNDECIDED for one that
    goes on as an expression (``super(e), (this.title = e)``: a statement written behind it would stand
    inside that expression). None for a constructor without the call."""
    found = next((j for j in range(body + 1, closing) if module.N(j, "super") and module.P(j + 1, "(")
                  and j + 1 in module.close), None)
    if found is None:
        return None
    if module.depth[found] != module.depth[body] + 1 or not (module.P(found - 1, "{", ";", "}") or module.tokens[found][4]):
        return SUPER
    last = module.close[found + 1]
    if module.P(last + 1, ";"):
        return last + 2, module.tokens[last + 1][3], False
    if not module.P(last + 1, "}") and not (module.tokens[last + 1][4] and not module._continues(last + 1)):
        return UNDECIDED
    return last + 1, module.tokens[last][3], True


def _directives(module, body, closing):
    """(the token behind the directives a block begins with, the offset behind them, whether a semicolon has
    to be written there): they must stay the block's first statements. Any statement that is a string alone
    is one (``"use strict"``, ``"use client"``, another tool's)."""
    j, at, bare = body + 1, module.tokens[body][3], False
    while j < closing and module.kind(j) == "string":
        if module.P(j + 1, ";"):
            j, at, bare = j + 2, module.tokens[j + 1][3], False
        elif module.P(j + 1, "}") or module.tokens[j + 1][4] and not module._continues(j + 1):
            j, at, bare = j + 1, module.tokens[j][3], True
        else:
            break
    return j, at, bare


def _conditional(module, first, last):
    """The token at which the expression from token ``first`` to token ``last`` really ends, where the reader
    read on over the colon of a condition the expression is the middle of (``test ? (a) => a : other``: an
    arrow's expression does not end at a colon for the reader); ``last + 1`` where it read right. A colon
    counts where no ``?`` of the expression is open: a bracket's own are passed over, and so is the type an
    arrow inside it returns (``(a): Type => a``)."""
    asked, j = 0, first
    while j <= last:
        if module.P(j, "(", "[", "{") and j in module.close:
            after = module.close[j] + 1
            if module.P(j, "(") and module.P(after, ":"):
                typed = module._type(after + 1, True)
                if typed is not None and module.P(typed, "=>"):
                    after = typed
            j = after
            continue
        if module.P(j, "?"):
            asked += 1
        elif module.P(j, ":"):
            if not asked:
                return j
            asked -= 1
        j += 1
    return last + 1


def _factor(factor):
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 0:
        raise ValueError("a slowdown's factor is a number from zero on: how often a function's time is spent again")
    return float(factor)


def _plan(text, path, places=None, only=None):
    """What a slowdown does with each function of the ES module ``text`` (``slow``), before anything is
    written: None for a file the reader did not read to its end, else {"record": the reader's,
    "functions": [{"name", "what" (_kind), "form": block or expression, "span": the body as the reader
    placed it, "edits": [(offset, opening or closing)] for a function that is slowed, "why" for one that is
    left, "reader": whether the reader placed it beside a structure index's}], "left": what else is named
    as left, [(order, words)]}. The functions are the ones a knockout takes (es_knockout.knock)."""
    reader = es_modules._Module(text, path)  # one reading for the record, one for the places: read() marks what it took
    record, module = reader.read(), es_modules._Module(text, path)
    if not record["complete"]:
        return None
    starts, loose = module.starts, []

    def token(offset):
        j = bisect.bisect_left(starts, offset)
        return j if j < module.size and starts[j] == offset else None

    def placed(line, column, absent):
        j = token(module.lines[line - 1] + column) if 1 <= line <= len(module.lines) else None
        return (es_knockout._found(module, j) if j is not None else None) or {"body": absent}, j
    # A file of Flow holds types under JavaScript's suffix: an arrow that is a member's type or a type alias is
    # no function there either.
    typed = path.endswith(TYPED) or es_modules.flow(text, path)
    functions = [(function["qualified"], function, token(function["start"])) for function in record["functions"]]
    # A member of a class with a computed name, which the reader does not list.
    functions += [("line %d" % item["line"], *placed(item["line"], item["column"], "member"))
                  for item in record["undecided"] if item["what"] == "member"]
    reads = {first: function for _, function, first in functions if first is not None}  # what the reader itself reads, by where it starts
    for j, what in es_knockout._unnamed(module, typed):
        found = es_knockout._found(module, j)
        line = module._place(starts[j])[0]
        if found is None or found["body"] not in ("block", "expression"):
            continue
        if what == "member" and "=>" in text[starts[j]:found["body_start"]]:
            continue  # ``name: (value) => ...`` where the object may be a type: a property's value, or a member's type
        reads.setdefault(j, found)
        if only is not None:
            continue
        if what == "loose":
            loose.append((found, line, "function" if module.N(j, "function", "async") else "arrow"))
        else:
            functions.append(("line %d" % line, found, j))
    indexed = None
    if places is not None:
        # The index names the functions of the file; what the reader places beside them is slowed as well. A
        # place is taken as a knockout takes it (es_knockout._indexed): only where the reader itself finds a
        # function there. Every other place is named and left.
        indexed = es_knockout._indexed(module, places, reads, typed)
        known = {(function["body"], function.get("body_start"), function.get("body_end")) for _, function, _ in indexed}
        functions = indexed + [item for item in functions if item[1]["body"] in ("block", "expression")
                               and (item[1]["body"], item[1]["body_start"], item[1]["body_end"]) not in known]
    left = []
    if only is not None:
        # The names the leaf's exports have in this file, and the functions under each of them.
        local = {export["local"] or export["name"]: export["name"] for export in record["exports"]
                 if export["name"] in only and export["from"] is None}
        functions = [item for item in functions if any(item[0] == own or item[0].startswith(own + "::") for own in local)]
        reached = {own for own in local for name, _, _ in functions if name == own or name.startswith(own + "::")}
        left += [(1, path + ":" + name + " (no function)") for name in sorted(only)
                 if name not in {local[own] for own in reached}]
    opened = {close: start for start, close in module.close.items()}
    planned, seen, bodies = [], set(), []

    def blocks():
        if not bodies:  # read once, for the first body that declares a function of its own
            bodies.append(sorted(es_knockout._bodies(module, record)))
        return bodies[0]
    for number, (name, function, first) in enumerate(functions):
        form, start, end = function["body"], function.get("body_start"), function.get("body_end")
        if start is not None and (form, start, end) in seen:
            continue  # one body under two names; what has no body is named each for itself
        seen.add((form, start, end))
        what, is_async, generator = _kind(module, first, start)
        if name.endswith("::constructor") or name == "constructor":
            what = "constructor"
        entry = {"name": name, "what": what, "form": form, "span": (start, end),
                 "reader": indexed is not None and number >= len(indexed)}
        planned.append(entry)
        body = token(start) if form in ("block", "expression") else None
        if body is None:
            entry["why"] = form if form not in ("block", "expression") else UNDECIDED
        elif is_async or generator:
            entry["why"] = GENERATOR if generator else ASYNC
        elif form == "block":
            closing = module.close.get(body)
            if closing is None or not module.P(body, "{") or module.tokens[closing][3] != end:
                entry["why"] = UNDECIDED
                continue
            j, offset, semicolon = _directives(module, body, closing)
            behind = _after_super(module, body, closing) if what == "constructor" else None
            if isinstance(behind, str):
                entry["why"] = behind
                continue
            if behind is not None:
                j, offset, semicolon = behind
            if j >= closing:
                planned.pop()  # an empty body, or one of directives or of the constructor's super(...) alone: nothing to slow
            elif _redeclared(module, body, closing, blocks()):
                entry["why"] = REDECLARED
            else:
                entry["edits"] = [(offset, (";" if semicolon else "") + _OPEN), (end - 1, _CLOSE)]
        else:
            stands = es_knockout._stands_in(module, opened, body) if typed else None
            last = bisect.bisect_left(starts, end)
            ended, close = _conditional(module, body, last - 1), end
            if stands == "declare":
                entry["why"] = "declaration"  # a declared type
            elif stands == "angle" or es_knockout._cut(module, last) or ended == body:
                # The arrow stands in the ``<...>`` of a type, or the reader ended its expression at a comma of a
                # type's ``<...>``: a block written around what it took would leave a file that no longer parses.
                entry["why"] = UNDECIDED
            else:
                if ended < last:
                    close = module.tokens[ended - 1][3]  # the middle of a condition: it ends before the colon
                entry["edits"] = [(start, _OPEN_EXPRESSION), (close, _CLOSE_EXPRESSION)]
    left += [(_ORDER.get(entry["why"], 1), path + ":" + entry["name"] + " (" + entry["why"] + ")")
             for entry in planned if "why" in entry]
    # A function without a name that was not slowed and stands in no slowed body: a callback of the module's own.
    spans = [entry["span"] for entry in planned if "edits" in entry]
    left += [(1, "%s:line %d (%s)" % (path, line, what)) for found, line, what in loose
             if (found["body"], found["body_start"], found["body_end"]) not in seen
             and not any(start <= found["body_start"] < end for start, end in spans)]
    return {"record": record, "functions": planned, "left": left}


def _written(text, path, factor, entries):
    """``text`` with the bodies of ``entries`` (functions of _plan that have edits) slowed and the file's
    end added, with ``factor`` written into it."""
    names = _names(path)
    edits = sorted(((offset, added.format(**names)) for entry in entries for offset, added in entry["edits"]),
                   key=lambda edit: edit[0])  # stable: where a body's opening and closing meet, the opening stays first
    # A linter reads nothing of the file from the first added word on: behind the semicolon of a directive that
    # is written without one, and in front of an arrow's new block.
    first = edits[0][1]
    edits[0] = (edits[0][0], LINT_OFF + first if first.startswith("{") else
                first[:first.index(" ")] + " " + LINT_OFF.strip() + first[first.index(" "):])
    pieces, last = [], 0
    for offset, added in edits:
        pieces += [text[last:offset], added]
        last = offset
    return "".join(pieces) + text[last:] + _END.format(factor=repr(_factor(factor)), path=json.dumps(path), **names)


def _alike(record, written, path, entries):
    """Whether the reader reads ``written`` (_written) as it read the original (``record``): what was added
    must leave every function where the reader found it, an arrow whose expression was put into a block as
    one with a block, and beside them the functions of the file's end."""
    blocks = {entry["span"] for entry in entries if entry["form"] == "expression"}
    expected = [(function["qualified"], "block" if (function["body_start"], function["body_end"]) in blocks else function["body"])
                for function in record["functions"]]
    again = es_modules.read(written, path)
    end = es_modules.read(_END.format(factor="1.0", path=json.dumps(path), **_names(path)), path)
    return again["complete"] and sorted(es_knockout._listed(again)) == sorted(expected + es_knockout._listed(end))


def slow(text, path, places=None, only=None, factor=1.0):
    """The text of the ES module ``text`` (the file ``path`` of its tree) with every function slowed: the
    processor time used from entering the outermost function of the leaf on the stack to leaving it is used
    again ``factor`` times. {"text", "bodies": how many bodies were put into a ``try``, "unslowed": what was
    left, as ``path:name (why)`` or ``path (why)``, "slowed": the names of the functions that were slowed, as
    ``path:name``, "reader": how many of them the reader placed beside a structure index's}. A text of which
    no body was slowed is returned as it is.

    ``places`` and ``only`` are a knockout's (es_knockout.knock): where the structure index of the tree says
    the file's functions and methods start, [(line, column, name)], and the exports of the file that are the
    leaf's, where the leaf shares the file. The functions are the ones a knockout replaces; of those, an
    ``async`` function, a generator and what else this module's text names are left.

    A slowed text is compared with the same text marked (``factor`` 0: ``mark_tree``), never with ``text``
    itself: the marking costs time of its own (the module's text)."""
    factor = _factor(factor)
    if _names(path)["make"] in text:
        return {"text": text, "bodies": 0, "unslowed": [path + " (" + SLOWED + ")"], "slowed": [], "reader": 0}
    plan = _plan(text, path, places, only)
    if plan is None:
        return {"text": text, "bodies": 0, "unslowed": [path + " (" + UNREAD + ")"], "slowed": [], "reader": 0}
    entries = [entry for entry in plan["functions"] if "edits" in entry]
    unslowed = list(dict.fromkeys(item for _, item in sorted(plan["left"])))
    if not entries:
        return {"text": text, "bodies": 0, "unslowed": unslowed, "slowed": [], "reader": 0}
    written = _written(text, path, factor, entries)
    if not _alike(plan["record"], written, path, entries):
        return {"text": text, "bodies": 0, "unslowed": [path + " (" + UNWRITTEN + ")"], "slowed": [], "reader": 0}
    return {"text": written, "bodies": len(entries), "unslowed": unslowed,
            "slowed": sorted({path + ":" + entry["name"] for entry in entries}),
            "reader": sum(entry["reader"] for entry in entries)}


def rewrite(target, path, places=None, unslowed=None, only=None, slowed=None, mixed=None, factor=1.0):
    """Slow the ES module at ``target`` (the file ``path`` of its tree) where it lies, and say how many
    bodies were slowed. What was left is added to ``unslowed``, and for a file of which the leaf's exports
    alone are slowed (``only``: slow) the functions that were slowed to ``slowed``. A file that is no UTF-8
    is left as it is and said so; one that cannot be read or written raises as reading and writing do."""
    return es_knockout._rewrite(target, path, lambda text: slow(text, path, places, only, factor), "unslowed", "slowed",
                                places, unslowed, only, slowed, mixed)


def slow_tree(tree, names, placed=None, unslowed=None, exports=None, slowed=None, mixed=None, factor=1.0):
    """Slow the ES modules ``names`` of a leaf in the export ``tree``: how many bodies were slowed, 0 for a
    leaf that has nothing a slowdown can change (no_function_bodies). ``placed``: {file: its places in the
    structure index} (``slow``). ``exports``: {file: the exports of it that are the leaf's} for the files
    among them that the leaf shares, of which nothing else is slowed; the functions slowed there are added
    to ``slowed``, what was left in any file to ``unslowed``, and the files of ``placed`` in which the
    reader placed functions the index does not list to ``mixed``. No other file of the tree is touched: a
    slowed module needs nothing of the modules beside it. A name that is no regular file of the tree is
    passed over: nothing is written through a link."""
    bodies = 0
    for name in names:
        target = tree / name
        if target.is_file() and not target.is_symlink():
            bodies += rewrite(target, name, (placed or {}).get(name), unslowed, (exports or {}).get(name), slowed, mixed, factor)
    return bodies


def mark_tree(tree, names, placed=None, unslowed=None, exports=None, slowed=None, mixed=None):
    """The original, marked: the ES modules ``names`` of a leaf in the export ``tree`` rewritten as
    ``slow_tree`` rewrites them, with a factor of 0. Every body that a slowdown would slow is marked, and
    nothing is spent again: what the program does and what it costs to mark it are a slowed tree's, the time
    spent again is not.

    **Every arm that a slowed arm is compared with is made by this call**, the two arms of the original in
    a trial among them: against a tree that is not marked, the marking alone reads as a slowdown of the leaf
    (the module's text), and a benchmark that only passes through the leaf would be taken for one that
    notices it. The arguments and the answer are ``slow_tree``'s; the same arguments give the same bodies."""
    return slow_tree(tree, names, placed, unslowed, exports, slowed, mixed, factor=0.0)
