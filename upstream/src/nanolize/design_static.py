"""The rules a designed file obeys before it runs, and the same rules as a program for its designer.

Test design refuses a designed file before it runs it for what its text alone shows: it does not
parse, holds no test or no assertion, imports or calls what a test may not, uses a private name,
or, a scenario file, holds a function the runner cannot call or a case cannot be named by.
leaf_test_design applies these rules through this module.

A designer learned of such a refusal a round later, where another round asked its leaf at all.
So this module is also a program a designer runs on its drafts in its own workspace:

    python .nanolize/check_design.py tests/nanolize_contracts/<leaf>/test_<name>.py ...

The harness writes this file's text there (SCRIPT, ``script``) with what the rules need of the
project beside it (SETTINGS, ``settings``: the leaf's directory and the project's own modules).
So the module uses the standard library alone, imports nothing of nanolize, and keeps to syntax
and modules an older interpreter has: a designer runs it with the project's interpreter.

What the program prints is no verdict. The harness applies the rules itself to the files an
answer lists, then the ones only a run shows (the trial on the original, with the leaf's
knockout) and, for a graph-contract manifest, the external contract. Of that contract the
program knows one rule, the one that needs nothing but the file and the contract's names: an
attribute of a project name that is read by a name only known when the file runs
(dynamic_reads). Which other names of the project a file may use it does not judge: the
harness reads the project's modules for that. The names of the contract also say which names
that start with an underscore are no private names (static_reasons' ``listed``), for the
program as for the harness. Of a performance file the program checks the form its text shows,
where its settings name the bounds (form_reasons, description_reasons); what a docstring says,
the claims an answer names and whether the project's runner collects the file are the
harness's to check, and the program says so.
And it reads a file with the interpreter it is run with, the harness with its own: syntax that
only one of the two knows parses for one and not for the other.
"""

import ast
import io
import json
import os
import re
import sys

MAX_CONTENT_BYTES = 64 * 1024  # of one designed file
FORBIDDEN_IMPORTS = ("socket", "requests", "httpx", "urllib", "http", "subprocess", "multiprocessing",
                     "importlib", "ctypes", "unittest.mock")
# A call whose last name is one of these is refused, whatever it is called on: the builtins, os.system
# and os.popen under any alias or path, the patching methods of pytest's monkeypatch and of mock
# objects, and any other object's method of that name, since no reading of a file says what an
# object is. _forbidden_call names the only two calls that are not meant.
FORBIDDEN_CALLS = ("setattr", "delattr", "setitem", "delitem", "patch", "system", "popen", "exec", "eval", "__import__")
ALLOWED_CALLS = ("platform.system",)  # the standard library's, reached through an import the file cannot have changed
FORBIDDEN_CALLS_TEXT = ("a function or method named setattr, delattr, setitem, delitem, patch, system, popen, exec, eval "
                        "or __import__, on anything: the builtins, os.system, pytest's monkeypatch and mock objects, "
                        "and any other object alike; only platform.system() and an object's eval() or exec() without "
                        "arguments are not meant")
# The forbidden imports the standard library has: a project module of such a name may not be the one imported.
STANDARD_NAMES = ("socket", "urllib", "http", "subprocess", "multiprocessing", "importlib", "ctypes", "unittest")
MAX_NAMED = 5  # offending imports or calls a rejection names
MAX_NAME = 120  # characters of each
# Scenario functions in one file. Each is a case of the file's check, and a file had no bound but its
# size. A bound of 40 would have refused two accepted files of a real job, with 60 and 51
# functions (the other files of three jobs held 38 or fewer): a whole file is lost for a miscount, and
# its leaf is not asked again when another of its files is accepted. So the bound stands well above
# what a designer wrote, and still far below what MAX_CONTENT_BYTES lets a file hold.
MAX_SCENARIO_FUNCTIONS = 100
# The name a scenario case is known by: its function's. It is held to what a name is: ``scenario_``
# and ASCII letters, digits and underscores, at most MAX_CASE_NAME characters in all. The test design
# takes a function with any other name out of its file before it runs, and refuses a file whose run
# records a case that is no such function (leaf_test_design.STRAY_CASES).
CASE_NAME = re.compile(r"scenario_[A-Za-z0-9_]+")
MAX_CASE_NAME = 80
# What is wrong with a scenario function whose name is none a case may have (case_name).
WRONG_NAME = ("has a name that is not ASCII letters, digits and underscores, or is longer than %d characters"
              % MAX_CASE_NAME)
# A case's name carries no name of a test of the original (after_test): an author is told the name of a
# case that failed, and never the name of a test. What is wrong with a scenario function named after one,
# and the fewest characters of a test's name without its test_ that count as that name.
AFTER_TEST = "carries the name of a test of the original: name a case for the behavior it shows, not after a test"
MIN_TEST_NAME = 6
MAX_TEST_NAMES = 2000  # the names of the original's tests the program in a workspace is told (settings)
# Where the harness puts this program and what it needs in a designer's workspace: a private directory
# no file of a repository can be in.
SCRIPT = ".nanolize/check_design.py"
SETTINGS = ".nanolize/check_design.json"
# The names a designed file may have, by its kind.
FILE_KINDS = (("test", r"test_[a-z0-9_]+\.py"), ("scenario", r"scenario_[a-z0-9_]+\.py"),
              ("benchmark", r"bench_[a-z0-9_]+\.py"), ("count", r"count_[a-z0-9_]+\.py"))
# What a timed function of a benchmark file is named with, and the function that builds its input
# (performance.PREFIXES names the first for the runner).
BENCH, SETUP = "bench_", "setup_"
# What the program does not check of a performance file: each needs what only the harness has.
PERFORMANCE_UNCHECKED = ("(not checked here, of a performance file: what a docstring says, which claim the answer "
                         "names for each bench_ function, whether this job takes a count file at all, whether the "
                         "project's own patterns collect the file as a test file, and how many timed functions the "
                         "job still accepts)")


def _written(node):
    """``node`` as the file writes it. An interpreter older than ast.unparse writes a dotted name
    out and nothing else, which is all the rules ask of it."""
    unparse = getattr(ast, "unparse", None)
    if unparse is not None:
        return unparse(node)
    parts = []
    while isinstance(node, ast.Attribute):
        parts.insert(0, node.attr)
        node = node.value
    return ".".join([node.id] + parts) if isinstance(node, ast.Name) else ""


def case_name(case):
    """The name of the scenario case ``case`` (``<file>::<function>`` as a result names it, or the
    function's name alone) that may be shown outside the verifier: the function's name when it is
    one a case may have (CASE_NAME, MAX_CASE_NAME), else None. Never the file: it is a file of
    the verifier's. A scenario check an owner's manifest brought was never gated by the test
    design, so a case of it may have no such name."""
    name = case.rpartition("::")[2] if isinstance(case, str) else ""
    return name if len(name) <= MAX_CASE_NAME and CASE_NAME.fullmatch(name) else None


def test_names(tests):
    """The names of the test functions among ``tests`` (node ids or names of tests of the original,
    as the test design holds them), as a case's name is compared with them: in lower case,
    without a file, a class and a parameter. A file or a class alone names no function."""
    names = set()
    for item in tests:
        name = item.rpartition("::")[2].partition("[")[0].lower() if isinstance(item, str) else ""
        if re.match(r"test_[a-z0-9_]+\Z", name):
            names.add(name)
    return names


def after_test(name, tests):
    """Whether the scenario function ``name`` carries the name of one of ``tests`` (test_names). It
    is compared without its ``scenario_`` and in lower case, and a name is carried where it
    stands between underscores or at an end: a test's whole name (``scenario_test_load``); the
    name without its ``test_``, where that has MIN_TEST_NAME characters, when it is all of the
    case's name (``scenario_format_meter`` for ``test_format_meter``); and that name inside a
    longer one when it has three words or more (``scenario_meter_handles_wide_text_twice``).

    A name of one or two words inside a longer one is no test's name: it is as a rule the name of
    what the test tests, which an author reads in the source and a case may be named for
    (``scenario_format_meter_of_a_wide_bar``), and so is a short one (``scenario_load``)."""
    held = name[len("scenario_"):].lower()
    between = "_" + held + "_"  # a project may have thousands of tests: plain text, no pattern for each
    for test in tests:
        bare = test[len("test_"):]
        if "_" + test + "_" in between or len(bare) >= MIN_TEST_NAME and (
                held == bare or bare.count("_") >= 2 and "_" + bare + "_" in between):
            return True
    return False


def refused_import(name, owned=frozenset()):
    """Whether the module ``name`` is one of FORBIDDEN_IMPORTS or lies under one, and is not a
    module of the project itself (``owned``, leaf_test_design._own_modules): a test of the project requests
    imports requests and requests.auth. Sharing a first name is not enough: with an http.py of
    its own, a project's test still may not import http.client."""
    return name not in owned and any(name == item or name.startswith(item + ".") for item in FORBIDDEN_IMPORTS)


def refused_imports(node, owned=frozenset()):
    """The modules for which the import statement ``node`` is refused (see refused_import)."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names if refused_import(alias.name, owned)]
    if not isinstance(node, ast.ImportFrom):
        return []
    module, own = node.module or "", frozenset() if node.level else owned
    if refused_import(module, own):
        return [module]
    taken = [module + "." + alias.name for alias in node.names]
    if module in own and module.split(".")[0] not in STANDARD_NAMES:
        return []  # what the project's own module holds, a module of it or not
    # From a module named like the standard library's, which may be the one imported: only its own modules.
    return [name for name in taken if refused_import(name, own)][:1]


def collected(module):
    """The names of the tests a test runner collects from the parsed test file ``module``.

    A runner looks for tests in the module and in its classes, never inside a function. So the
    names are those of every function whose name starts with "test" (in any case) and of every
    class that is named "Test..." or has a base named ...TestCase, in the module and in the body
    of a class. Whether such a class holds a test is not asked, for this file cannot say: its
    tests may be those of a base in another file, bound by assignment (``test_one = make(1)``)
    or attached after the class statement.

    What a function defines inside itself is collected by no runner and names no test, so it is
    an ordinary word of a sentence: a command callback named ``test``, a helper class ``TestType``
    that is the object under test (click: ten sentences about the value "test" and the type name
    "TestType" were refused; both were defined in test functions). One thing a function makes
    does reach a runner: a class or function whose name the module or a class binds again by
    assignment (``TestSuite = make_suite()`` for the ``class TestSuite`` in make_suite). Such a
    name counts, and such a class's body is read as any class's.
    """
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def statements(body):
        """The statements of ``body`` and of the blocks in it that are no scope of their own (if, try,
        with, loops), in the order of the file. The blocks are walked with a stack of their own: an
        ``elif`` is a block inside the ``else`` of the one before, and a long chain of them is no
        reason to read nothing of the file."""
        pending = list(reversed(body))
        while pending:
            node = pending.pop()
            yield node
            if not isinstance(node, (*functions, ast.ClassDef)):
                for block in ("cases", "finalbody", "handlers", "orelse", "body"):  # the last one is read first
                    pending.extend(reversed(getattr(node, block, None) or []))

    def named(node):
        """Whether a definition is a test by its name, or a TestCase by a base's."""
        return node.name.lower().startswith("test") or isinstance(node, ast.ClassDef) and any(
            _written(base).endswith("TestCase") for base in node.bases)

    names, bound, made = set(), set(), []

    def read(body, module_level):
        """Add the names in ``body`` (a module's or a class's) and in the classes inside it. With
        ``module_level`` also note what its functions may make: the functions themselves (``made``)
        and the names its assignments bind (``bound``)."""
        bodies = [body]
        while bodies:
            for node in statements(bodies.pop()):
                if isinstance(node, (*functions, ast.ClassDef)):
                    if named(node):
                        names.add(node.name)
                    if isinstance(node, ast.ClassDef):
                        bodies.append(node.body)
                    elif module_level:
                        made.append(node)
                elif module_level and isinstance(node, (ast.Assign, ast.AnnAssign)):
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        bound.update(name.id for name in ast.walk(target) if isinstance(name, ast.Name))

    read(module.body, True)
    for function in made:
        for node in ast.walk(function):
            if node is not function and isinstance(node, (*functions, ast.ClassDef)) and node.name in bound and named(node):
                names.add(node.name)
                if isinstance(node, ast.ClassDef):
                    read(node.body, False)
    return names


def static_reasons(content, owned=frozenset(), listed=None):
    """Rules a test file must satisfy before it runs: parse, test and assert, no network/process/private access.

    The codes in order; a forbidden import or call and a private name are followed by the names
    they were (at most MAX_NAMED), so the designer can remove them, and a file that does not parse by the kind of
    error, the parser's message up to the first thing it quotes (a message may quote a token of
    the file) and the line. A file nested too deep to parse does not parse either. ``owned``:
    the project's own modules, which are no forbidden import (refused_import).

    A private name is one that starts with an underscore: of an import, an attribute or a
    variable. The lone ``_`` is none: it names a value that is not used (a loop that only counts,
    a result that is dropped) and reads nothing private. (Before, ``for _ in range(n)`` refused a
    file, the usual way to repeat a workload in a benchmark, and the code came without a name,
    so its designer could not tell which name was meant.)

    ``listed``: the names of the external contract, where the job has one (graph_contract.names).
    A name on that list is public whatever it starts with, and so is a module, a package or a
    class that a listed name lies in: its reviewer is told so, and may ask for a test of it. So
    such a name is no private name where the file's text shows it to be that name: written in an
    absolute import, as the name such an import binds where that is the listed name's own, or as
    an attribute of a name an import binds (_imported). Each part that starts with an underscore
    must be on the list with what it lies in: a listed ``pkg._core.load`` lets ``pkg._core`` and
    ``pkg._core.load`` pass and ``pkg._core._cache`` not, and a listed class does not stand for
    its underscore members here. What the text does not show to be a listed name stays private,
    listed or not: an attribute of an instance or of anything else the file computes, a name
    another statement binds (``core = pkg._core``), another name the file gives an import
    (``import pkg.mod as _mod``), a name a class body of the file assigns. (Before, the gate
    knew nothing of the list: a designer reached a listed underscore name only through getattr
    with the name written out, which nobody told it, and a reviewer vetoed the file that went
    round the name.)
    """
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        line = getattr(error, "lineno", None)
        said = str(getattr(error, "msg", None) or "").split("'")[0].split('"')[0].strip(" :(")[:200]
        return ["does_not_parse", type(error).__name__ + (": " + said if said else "")
                + (" (line %d)" % line if line else "")]

    def hidden(part):
        return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))

    def private(name):
        return any(hidden(part) for part in name.split("."))

    within = set()  # the listed names and what each lies in
    for name in listed or ():
        parts = name.split(".")
        within.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    bound = _imported(tree) if within else {}

    def stated(name):
        """Whether the list holds every private part of the dotted name ``name``, with what it lies in."""
        parts = name.split(".") if name else []
        return bool(parts) and all(".".join(parts[:end + 1]) in within for end, part in enumerate(parts) if hidden(part))

    def read_as(node):
        """The dotted name an attribute, or a name, is by the file's imports; None for anything else."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.insert(0, node.attr)
            node = node.value
        return ".".join([bound[node.id]] + parts) if isinstance(node, ast.Name) and node.id in bound else None

    def called(node):
        return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)

    reasons, imports, calls, privates = set(), [], [], []
    aliases, known = _import_aliases(tree), _known_imports(tree)
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
               for node in ast.walk(tree)):
        reasons.add("no_test_function")
    if not any(isinstance(node, ast.Assert) or isinstance(node, ast.Call) and (
            called(node) in {"raises", "warns"} or str(called(node)).startswith("assert")) for node in ast.walk(tree)):
        reasons.add("no_assertion")
    for node in ast.walk(tree):
        names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                 [node.module or ""] + [(node.module or "") + "." + alias.name for alias in node.names]
                 if isinstance(node, ast.ImportFrom) else [])
        imports += refused_imports(node, owned)
        # A relative import names nothing a list of dotted names could hold.
        absolute = within and not getattr(node, "level", 0)
        privates += [name for name in names if private(name) and not (absolute and stated(name))]
        if isinstance(node, ast.Attribute) and private(node.attr):
            if not (within and stated(read_as(node))):
                privates.append(_spelled(node))
        elif isinstance(node, ast.Name) and node.id != "_" and private(node.id):
            # The listed name under its own name: another name that an import gives something is the file's own.
            if not (within and bound.get(node.id, "").rpartition(".")[2] == node.id and stated(bound[node.id])):
                privates.append(node.id)
        if isinstance(node, ast.Call):
            calls += filter(None, [_forbidden_call(node, aliases, known)])
    named = {"forbidden_import": ("imports: ", imports), "forbidden_call": ("calls: ", calls),
             "private_name": ("names: ", privates)}
    reasons |= {code for code, (_, names) in named.items() if names}
    listed = []
    for code in sorted(reasons):
        listed.append(code)
        if code in named:  # each name once, in the order met
            listed.append(named[code][0] + ", ".join(
                name[:MAX_NAME] for name in list(dict.fromkeys(named[code][1]))[:MAX_NAMED]))
    return listed


def _spelled(node):
    """An attribute as the file writes it (``extra._cache``), for a reason that names it; its own
    name alone where the expression before it is no plain name."""
    try:
        text = _written(node)
    except (ValueError, RecursionError):
        return node.attr
    return text if re.fullmatch(r"[\w.]+", text) else node.attr


def _import_aliases(tree):
    """Local name -> the last names of what any import of the file, anywhere in it, binds it to:
    ``from os import system as run`` makes run a name for system. Used only to refuse more."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                found.setdefault(alias.asname or alias.name.split(".")[0], set()).add(
                    (alias.name if alias.asname or isinstance(node, ast.ImportFrom) else alias.name.split(".")[0])
                    .rsplit(".", 1)[-1])
    return found


def _known_imports(tree):
    """Local name -> the dotted name it stands for, only where the file cannot have made it stand
    for anything else: the name is bound exactly once in the whole file, by an import that is a
    statement of the module itself. Nothing is known in a file that has a star import, reads
    globals(), locals() or vars(), touches a ``__dict__``, or assigns or deletes an attribute named
    like a forbidden call (``platform.system = os.system``). Used only to allow ALLOWED_CALLS.

    Every way a name is bound counts, in any scope: an import in a function that never runs or
    under ``if 0``, an assignment, a parameter, a loop, with or except target, a definition, a
    global or nonlocal declaration, a deletion, a pattern capture, a type parameter.
    """
    count = {}

    def bind(name):
        count[name] = count.get(name, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return {}
                bind(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Name):
            if node.id in {"globals", "locals", "vars"}:
                return {}
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bind(node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr == "__dict__" or isinstance(node.ctx, (ast.Store, ast.Del)) and node.attr in FORBIDDEN_CALLS:
                return {}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bind(node.name)
        elif isinstance(node, ast.arg):
            bind(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                bind(name)
        elif isinstance(node, ast.ExceptHandler) \
                or type(node).__name__ in {"MatchAs", "MatchStar", "TypeVar", "ParamSpec", "TypeVarTuple"}:
            if node.name:  # except ... as, a pattern capture, a type parameter
                bind(node.name)
        elif type(node).__name__ == "MatchMapping" and node.rest:
            bind(node.rest)
    known = {}
    for node in tree.body:
        if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if count.get(name) == 1:
                    known[name] = (node.module + "." + alias.name if isinstance(node, ast.ImportFrom)
                                   else alias.name if alias.asname else name)
    return known


def _imported(tree):
    """Local name -> the dotted name it stands for, for the names that the absolute imports of the
    file bind, anywhere in it, and that nothing else in the file binds: ``from pkg import core``
    makes core pkg.core, ``import pkg.core`` makes pkg pkg, ``import pkg.core as c`` makes c
    pkg.core. A name that the file binds in any other way is none (an assignment, a parameter, a
    loop, a definition, a relative import, a second import that gives it another meaning): what
    it stands for where it is read is then more than this reading knows. Used only to let a
    listed name pass the rule for private names (static_reasons)."""
    found, others = {}, set()

    def bind(local, name):
        if found.setdefault(local, name) != name:
            others.add(local)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bind(alias.asname or alias.name.split(".")[0], alias.name if alias.asname else alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if node.level or not node.module:
                    others.add(alias.asname or alias.name)
                elif alias.name != "*":
                    bind(alias.asname or alias.name, node.module + "." + alias.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                others.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            others.add(node.name)
        elif isinstance(node, ast.arg):
            others.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            others.update(node.names)
        elif isinstance(node, ast.ExceptHandler) \
                or type(node).__name__ in {"MatchAs", "MatchStar", "TypeVar", "ParamSpec", "TypeVarTuple"}:
            others.add(node.name)
        elif type(node).__name__ == "MatchMapping":
            others.add(node.rest)
    return {local: name for local, name in found.items() if local not in others}


def _forbidden_call(node, aliases, known):
    """The call as it is written when it is refused, else None.

    Refused: a call whose last name is one of FORBIDDEN_CALLS, on anything, and a bare name any
    import of the file binds to such a name (``aliases``). Not meant are only a call that
    ``known`` (_known_imports) shows to be one of ALLOWED_CALLS, and ``eval()`` or ``exec()``
    without any argument on an object: the builtins take the source, a model's eval() takes
    nothing.
    """
    parts, base = [], node.func
    while isinstance(base, ast.Attribute):
        parts.insert(0, base.attr)
        base = base.value
    name = base.id if isinstance(base, ast.Name) else None
    lasts = {parts[-1]} if parts else {name} | aliases.get(name, set())
    if not lasts & set(FORBIDDEN_CALLS):
        return None
    if name in known and ".".join([known[name], *parts]) in ALLOWED_CALLS:
        return None
    if parts and parts[-1] in ("exec", "eval") and not node.args and not node.keywords:
        return None
    return ".".join([name or "(expression)", *parts])


def dynamic_reads(content, project, external=()):
    """What the file reads from a name of the project by an attribute that is only known when the
    file runs, each as the file writes it, at most MAX_NAMED: ``getattr`` or ``hasattr`` with a
    name that is not written out, ``vars()``, and ``__dict__``. ``project``: the project's
    top-level module names; ``external``: the names of the external contract. [] for a file that
    does not parse.

    In a job on a graph-contract manifest a designed file enters through the external contract
    alone, and such a read cannot be told apart from a way around it: the harness refuses the
    file for it (outside_external_contract, "(dynamic attribute)"; graph_contract.uses) unless
    what is read from is a name the contract lists, or a member of one (a listed class or module
    stands for its members). Of the refusals for the contract in one series of jobs seven of
    eight were this one, each of a leaf that had another file accepted, so no designer read why.

    A name is followed through the imports of the file alone, and not at all where the file
    binds it in any other way (an assignment, a parameter, a loop, a definition). The harness
    follows more (another name given to an import, ``core = pkg.core``), so what this names the
    harness refuses, and not everything the harness refuses is named here."""
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    names, others = {}, set()  # local name -> the project name an import binds it to; the names bound otherwise
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in project:
                    names[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            if not node.level and node.module and node.module.split(".")[0] in project:
                names.update({alias.asname or alias.name: node.module + "." + alias.name
                              for alias in node.names if alias.name != "*"})
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                others.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            others.add(node.name)
        elif isinstance(node, ast.arg):
            others.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            others.update(node.names)
        elif isinstance(node, ast.ExceptHandler) or type(node).__name__ in {"MatchAs", "MatchStar"}:
            others.add(node.name)
        elif type(node).__name__ == "MatchMapping":
            others.add(node.rest)
    listed = set(external)

    def read_from(node):
        """The project name the expression ``node`` is by the file's imports, where the contract
        covers neither it nor anything it is a member of; None for anything else."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.insert(0, node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in names or node.id in others:
            return None
        parts = names[node.id].split(".") + parts
        if any(".".join(parts[:end]) in listed for end in range(1, len(parts) + 1)):
            return None
        return ".".join(parts)

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "__dict__":
            name = read_from(node.value)
            if name:
                found.append(name + ".__dict__")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr", "vars") \
                and node.args:
            written = node.func.id != "vars" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant) \
                and isinstance(node.args[1].value, str)
            name = None if written else read_from(node.args[0])
            if name:
                found.append(node.func.id + "(" + name + (")" if node.func.id == "vars" else ", ...)"))
    return [name[:MAX_NAME] for name in dict.fromkeys(found)][:MAX_NAMED]


def scenario_functions(content, tests=()):
    """The scenario functions of a scenario file's text, in the order of the file: [(name, what is
    wrong with it or None)]; None for text that does not parse.

    A scenario function is a plain function of the module named ``scenario_<name>``. Its form is
    right when the runner can call it and record one result: no decorator, not ``async``, no
    ``yield``, and no parameter but an optional one named ``tmp_path``. Its name is its case's:
    what the owner sees the case under, and what an author is told of a case that failed, so it
    must be one a case may have (case_name: ASCII letters, digits and underscores, at
    most MAX_CASE_NAME characters), and it carries no name of a test of the original, where the
    caller knows them (``tests``, test_names; after_test). Nothing else is written about a case: a
    docstring is not read."""
    try:
        module = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    found = []
    for node in module.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("scenario_"):
            continue
        arguments = node.args
        named = [item.arg for item in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]
        inner = [item for child in node.body for item in ast.walk(child)]
        wrong = ("is async" if isinstance(node, ast.AsyncFunctionDef) else "has a decorator" if node.decorator_list
                 else "has parameters other than tmp_path" if named not in ([], ["tmp_path"]) or arguments.vararg
                 or arguments.kwarg or arguments.defaults or arguments.kw_defaults
                 else "yields" if any(isinstance(item, (ast.Yield, ast.YieldFrom)) for item in inner)
                 else WRONG_NAME if case_name(node.name) is None
                 else AFTER_TEST if after_test(node.name, tests) else None)
        found.append((node.name, wrong))
    return found


def usable_scenarios(test, tests=()):
    """The scenario file ``test`` without the scenario functions the gates would refuse the whole
    file for: one whose form is wrong, or whose name is none a case may have or carries the name
    of one of the original's ``tests`` (scenario_functions).
    The test comes back with the shorter text and ``cut`` ([{"function", "reason"}], the reason being
    the code the gate gives), or as it was given when nothing is taken out.

    The functions of a scenario file are cases of their own: each gives one input, and the
    harness records what each shows. (Before, one function the harness could not use refused the
    file with its other functions, twenty of them in one job on tqdm, and a leaf that had another
    accepted file was never asked again.) Nothing is taken out when the text does not parse,
    when no function would be left, when two functions have one name, when the file uses the
    name of a function that would go (another function calls it; the name as an attribute or
    as a text counts too), or when a function that would go declares a name global, which
    another function may read: the file is then gated whole, as before, and refused with the
    names. So is a file whose other statements are not exactly what they were once the
    functions are out."""
    functions = scenario_functions(test["content"], tests)
    if not functions or len({name for name, _ in functions}) < len(functions):
        return test
    why = {name: "scenario_named_after_test" if wrong == AFTER_TEST else "invalid_scenario_function"
           for name, wrong in functions if wrong}
    if not why or len(why) == len(functions):
        return test
    module = ast.parse(test["content"])
    going = [node for node in module.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in why]
    inside = {id(item) for node in going for item in ast.walk(node)}
    # The file uses a function that would go: by its name, as an attribute or as a text (globals()["..."]).
    # Or a function that would go sets a name of the module, which another function may read.
    for item in ast.walk(module):
        if id(item) in inside:
            if isinstance(item, (ast.Global, ast.Nonlocal)):
                return test
        elif (isinstance(item, ast.Name) and item.id in why or isinstance(item, ast.Attribute) and item.attr in why
              or isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value in why):
            return test
    # The lines as Python counts them, which the positions of a function are given in: str.splitlines also
    # ends a line at a form feed and at other separators, and the lines of the next function went instead.
    lines = io.StringIO(test["content"], newline="").readlines()
    for node in sorted(going, key=lambda node: node.lineno, reverse=True):
        first = min([node.lineno, *(item.lineno for item in node.decorator_list)])
        del lines[first - 1:node.end_lineno]
        while first - 1 < len(lines) and not lines[first - 1].strip():  # the empty lines that followed it
            del lines[first - 1]
    while lines and not lines[-1].strip():
        lines.pop()
    content = "".join(lines)
    # What is left must be the file's other statements exactly, each as it was.
    try:
        left = [ast.dump(node) for node in ast.parse(content).body]
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return test
    if left != [ast.dump(node) for node in module.body if node not in going]:
        return test
    return {**test, "content": content,
            "cut": [{"function": name, "reason": why[name]} for name, _ in functions if name in why]}



def scenario_reasons(content, owned=frozenset(), tests=(), listed=None):
    """Why the text of a scenario file is refused before it runs, whatever its path: the rules a test
    file's imports, calls and names obey (``listed``: the external contract's names, as
    static_reasons takes them), and its own form (scenario_functions). Each code is followed by
    the names it is about, for the designer who wrote them."""
    # A scenario asserts nothing and holds no test: those two codes of a test file do not apply.
    reasons = [item for item in static_reasons(content, owned, listed)
               if item not in ("no_test_function", "no_assertion")]
    functions = scenario_functions(content, tests)
    if functions is None:
        return reasons
    if collected(ast.parse(content)):
        reasons.append("test_in_scenario_file")
    if not functions:
        return reasons + ["no_scenario_function"]
    if len(functions) > MAX_SCENARIO_FUNCTIONS:
        reasons += ["too_many_scenario_functions", "%d scenario functions; a file holds at most %d: put the others into "
                    "another file" % (len(functions), MAX_SCENARIO_FUNCTIONS)]
    malformed = [name[:MAX_NAME] + " " + wrong for name, wrong in functions  # the name cut, not what is wrong
                 if wrong and wrong != AFTER_TEST]
    if malformed:
        reasons += ["invalid_scenario_function", ", ".join(malformed[:MAX_NAMED])]
    after = [name[:MAX_NAME] for name, wrong in functions if wrong == AFTER_TEST]
    if after:
        reasons += ["scenario_named_after_test", ", ".join(after[:MAX_NAMED]) + ": each " + AFTER_TEST]
    return reasons


def benchmark_functions(content):
    """The benchmark functions of a benchmark file's text, in the order of the file: [(name, docstring
    or None, what is wrong with its form or None)]; None for text that does not parse.

    A benchmark function is a plain function of the module named ``bench_<name>``. Its form is right
    when the runner can time it: no decorator, not ``async``, no ``yield``, and no parameter but an
    optional one named ``data``. It takes ``data`` exactly when the file defines ``setup_<name>``,
    a plain function without parameters whose result the runner passes on, built before every
    timed call and outside the timed part."""
    try:
        module = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def form(node, data):
        """The names of a function's parameters and what is wrong with its form, or None; data:
        it may take one parameter of that name."""
        arguments = node.args
        named = [item.arg for item in (*getattr(arguments, "posonlyargs", ()), *arguments.args, *arguments.kwonlyargs)]
        inner = [item for child in node.body for item in ast.walk(child)]
        return named, ("is async" if isinstance(node, ast.AsyncFunctionDef) else "has a decorator" if node.decorator_list
                       else "has parameters" + (" other than data" if data else "")
                       if named not in ([], ["data"])[:2 if data else 1]
                       or arguments.vararg or arguments.kwarg or arguments.defaults or arguments.kw_defaults
                       else "yields" if any(isinstance(item, (ast.Yield, ast.YieldFrom)) for item in inner) else None)

    setups = {node.name[len(SETUP):]: node for node in module.body
              if isinstance(node, functions) and node.name.startswith(SETUP)}
    found = []
    for node in module.body:
        if not isinstance(node, functions) or not node.name.startswith(BENCH):
            continue
        named, wrong = form(node, True)
        setup = setups.get(node.name[len(BENCH):])
        if wrong is None and setup is not None:
            wrong = form(setup, False)[1]
            wrong = wrong and "has a setup_ function that " + wrong
        if wrong is None and (named == ["data"]) != (setup is not None):
            wrong = ("takes data, and the file defines no setup_ function of its name" if setup is None
                     else "has a setup_ function and does not take data")
        found.append((node.name, ast.get_docstring(node), wrong))
    return found


def count_functions(content):
    """The tests of a count file's text with their docstrings, in the order of the file: [(name,
    docstring or None)], a test of a Test class as ``Class::function``; None for text that does
    not parse."""
    try:
        module = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    found = []
    for node in module.body:
        if isinstance(node, functions) and node.name.startswith("test"):
            found.append((node.name, ast.get_docstring(node)))
        elif isinstance(node, ast.ClassDef) and (node.name.startswith("Test") or any(
                _written(base).endswith("TestCase") for base in node.bases)):
            found += [(node.name + "::" + item.name, ast.get_docstring(item)) for item in node.body
                      if isinstance(item, functions) and item.name.startswith("test")]
    return found


def measured_functions(content, kind):
    """The functions a performance file of ``kind`` (time, count) measures, as its kind's reader lists
    them (benchmark_functions, count_functions); None for text that does not parse."""
    return benchmark_functions(content) if kind == "time" else count_functions(content)


# The codes of a performance file's form that are followed by the names they are about.
FORM_NAMED = ("too_many_benchmark_functions", "invalid_benchmark_function", "repeated_test_name",
              "measured_without_description")


def _named(items):
    return ", ".join(name[:MAX_NAME] for name in items[:MAX_NAMED])


def form_reasons(content, kind, functions, most, said=()):
    """Why a performance file is refused for the form of its kind, as its text shows it: each code
    followed by the names it is about. ``functions``: its measured functions (measured_functions,
    not None); ``most``: how many bench_ functions a file may hold; ``said``: the codes the rules
    every file obeys gave already (a count file without a test is told so once).

    A benchmark file (kind "time") holds no test, at least one bench_ function and at most
    ``most``, each in the runner's form (benchmark_functions). A count file is a test file, and
    its tests stand where a runner looks for one: the module, a Test class of it. The harness
    and the program a designer runs both say this of a file, from this one place. (Before, the
    program said nothing of a performance file's form, and a designer learned of a bench_
    function that is async, or of a ninth one, a round later.)"""
    reasons = []
    if kind == "time":
        if collected(ast.parse(content)):
            reasons.append("test_in_benchmark_file")
        if not functions:
            return reasons + ["no_benchmark_function"]
        if len(functions) > most:
            reasons += ["too_many_benchmark_functions", "%d bench_ functions; a file holds at most %d: put the others "
                        "into another file" % (len(functions), most)]
        malformed = [name + " " + wrong for name, _, wrong in functions if wrong]
        if malformed:
            reasons += ["invalid_benchmark_function", _named(malformed)]
    elif not functions and "no_test_function" not in said:
        reasons.append("no_test_function")  # its tests are where no runner looks for one, and none can be named
    return reasons


def description_reasons(functions, longest):
    """(why a performance file is refused for the names and the docstrings of its measured
    ``functions``, the functions without a usable docstring). A measured function is known by its
    own name in every record: two tests of one name, in two classes of a count file, would be
    one case. And each has a docstring of at most ``longest`` characters, on one line: what work
    is measured. What the docstring says is the harness's to judge, which reads it against what
    the project knows; that it is there, and how long it is, a file's text shows."""
    reasons = []
    plain = [name.rpartition("::")[2] for name, *_ in functions]
    twice = sorted({name for name in plain if plain.count(name) > 1})
    if twice:
        reasons += ["repeated_test_name", _named(twice)]
    silent = [name for name, text, *_ in functions
              if not text or not text.strip() or len(" ".join(text.split())) > longest]
    if silent:
        reasons += ["measured_without_description", "functions without a docstring of one sentence (at most %d "
                    "characters) that says what work is measured: " % longest + _named(silent)]
    return reasons, silent


# An original test that is given to a designer to migrate may advance time through something inside the
# project (clock_dependence). The names that follow say what stands for time and what replaces a name.
# What a name stands for time by, where the name is split at underscores and at the capitals of a camel-case
# name and what only says how the thing is given is left off its end (TIME_ENDINGS and digits: ``_time_fn``,
# ``time_ns``, ``_clock_2``):
# - its last word is a device that keeps time (TIME_DEVICES), whatever stands before it: ``_timer``,
#   ``_refresh_timer``, ``fakeClock``, ``DiscreteTimer``;
# - its last word is what a clock is read or made to pass by (TIME_WORDS) and every word before it says only
#   that it is the clock, or a stand-in for it (TIME_QUALIFIERS): ``_time``, ``_sleep``, ``_now``,
#   ``fake_sleep``, ``get_time``, ``time_sleep``;
# - or it holds perf_counter.
# A name that speaks of a time is none: a value that is kept or a flag (``_start_time``, ``_last_time``,
# ``_first_time``, ``_cpu_time``, ``read_at_run_time``, ``out_of_time``), a format or data (``_time_format``,
# ``_time_series``), a setting (``_sleep_interval``, ``_sleep_time``, ``timeout``), ``_now_playing``. Nor is a
# word that only holds one of them: ``timestamp``, ``times`` (a count), ``runtime``. (This is the name alone:
# a private attribute of such a name that a test gives a time is marked for what it is given.)
TIME_WORDS = frozenset({"time", "sleep", "now", "monotonic"})
TIME_DEVICES = frozenset({"timer", "clock"})
# Of TIME_WORDS, what a clock is read by. A name that ends in one may hold a time that is kept (``now``,
# ``fake_time``, ``rec.time``) and not give one: it is a time source only where the file shows that
# (may_be_kept; clock_dependence's stands_in). ``sleep`` and a device are never a time that is kept.
TIME_READS = frozenset({"time", "now", "monotonic"})
TIME_QUALIFIERS = frozenset({"fake", "faked", "mock", "mocked", "dummy", "stub", "stubbed", "manual", "virtual", "discrete",
                             "simulated", "frozen", "get", "current", "utc", "time", "monotonic"})
TIME_ENDINGS = frozenset({"fn", "func", "function", "source", "provider", "hook", "impl", "ns"})
# A name that is a source of time though no word of it says so, where a call or an assignment puts
# something in its place (``mock.patch("pkg.core.datetime")``).
REPLACED_CLOCKS = frozenset({"datetime"})
# The top-level modules of the standard library, where the interpreter names them (Python 3.10 and later;
# before that none is known, and an object a test makes of one of its classes is read like any other).
LIBRARY_MODULES = frozenset(getattr(sys, "stdlib_module_names", ()))
# The standard library's modules that give time or waiting. A name of the project that ends in one
# (``pkg.core.time`` after ``import time`` in pkg/core.py, ``pkg.net.asyncio``) is that module as the project
# imported it, as far as a test file shows: what is replaced in it is the library's clock, not one inside
# the project. (A module of the project that holds one by another name is told to the scan: ``library``.)
LIBRARY_CLOCKS = frozenset({"time", "datetime", "asyncio", "threading", "timeit", "sched", "selectors", "signal"})
# How many variables are followed from one to the next where one is bound to another.
MAX_FOLLOWED = 40
# The builtins that make a value of what they are given.
CONVERSIONS = frozenset({"int", "float", "str", "bool", "round", "abs", "len", "min", "max", "sum"})
# What reads a clock and what lets time pass, by the name of a method: a class that defines one of each
# stands in for a clock (``time`` and ``sleep`` of a simulated timer).
CLOCK_READS = frozenset({"time", "monotonic", "perf_counter", "now"})
CLOCK_PASSES = frozenset({"sleep", "tick", "advance"})
# The calls that put something in the place of an attribute or an entry, by their last name: the builtins,
# pytest's monkeypatch and mock's patch with its forms.
REPLACING_CALLS = frozenset({"setattr", "setitem", "patch", "object", "multiple"})
MAX_MARKED = 8  # names one mark of a test lists (clock_dependence)
# What runs before every test of a class or a module without the test naming it.
SETUPS = frozenset({"setUp", "setUpClass", "asyncSetUp", "setup_method", "setup_class", "setup", "setup_module",
                    "setup_function", "setUpModule"})


def _time_words(name):
    """The words of ``name``, in lower case, without what only says how the thing is given (TIME_WORDS)."""
    words = [word.lower() for part in name.strip("_").split("_")
             for word in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part)]
    while len(words) > 1 and (words[-1] in TIME_ENDINGS or words[-1].isdigit()):
        words.pop()
    return words


def stands_for_time(name):
    """Whether ``name`` (an attribute, a key, a variable or a class) is named for a clock, for what
    reads one or lets time pass, or for a device that keeps time: see TIME_WORDS."""
    words = _time_words(name)
    if "perf_counter" in name.lower():
        return True
    if not words or words[-1] in TIME_DEVICES:
        return bool(words)
    return words[-1] in TIME_WORDS and all(word in TIME_QUALIFIERS for word in words[:-1])


def may_be_kept(name):
    """Whether ``name``, one that stands for time, may hold a time that is kept and not give one:
    its last word is what a clock is read by (TIME_READS: ``now``, ``fake_time``), and it is not
    perf_counter."""
    words = _time_words(name)
    return bool(words) and words[-1] in TIME_READS and "perf_counter" not in name.lower()


def _private(name):
    """Whether an attribute's name is private: it starts with an underscore and ends with none. A
    dunder is none, and neither is a name of the form ``_x_``, a library's own word (an Enum's
    ``_value_``, the ``_target_`` of a configuration), as where a designed file's private names
    are judged (graph_contract.private_structure)."""
    return name.startswith("_") and not name.endswith("_")


def clock_dependence(source, tests, external=(), project=None, external_classes=(), library=(), beside=None,
                     _unit=False):
    """How original tests depend on a clock, or on a helper, that no public interface gives them.
    ``source`` is the text of one test file and ``tests`` the tests of it that are asked about
    (``file::function`` or ``file::Class::function``, as the test design holds them; a
    parameter in brackets is not read). Returns {test: {"internal_clock": [names],
    "internal_helper": [names], "library_clock": [names], "shared_clock": [names],
    "autouse_clock": [names]}} for the
    tests that show such a thing, each key only where it has names: at most MAX_MARKED, of at
    most MAX_NAME characters, as the file writes them. Nothing for a test the text does not
    hold, and {} for text that does not parse. Nothing is run or imported.

    A designer that rewrites such a test through public names has no way to do what the test
    does with time: the test advances a simulated clock that it put inside the project. Kept
    step by step, the rewritten test waits for real, and every later run of its file waits
    again. So the test design marks these tests before it gives them out
    (leaf_test_design.design_tests' ``migrate``).

    A mark tells a designer that the test does something no public interface gives a test, and
    lets it call the test unverifiable. So a mark is for what is private to the project and
    stands for time or a helper. What a rewritten test can still do is none, and where the file
    does not show which of the two a thing is, it is none: a missed mark costs what no mark
    ever cost (the designer finds out by failing), a false one may set a test aside.

    What is read: the test function with its decorators, and what it uses of its own file,
    followed from use to use: the functions and classes of the module it names, the methods of
    its class it calls on ``self`` or ``cls``, the fixtures of the file (and of its class) it
    takes as parameters and the ones they take, the fixtures that every test gets
    (``autouse``), and what runs before every test of its class or module (SETUPS).

    Of other files, what the caller read beside the test's file (``beside``; without it no other
    file is read, as before there was one): ``conftests``, the conftest.py files above the
    test's file, the nearest first, each as (its text, its helpers); and ``helpers``, {module:
    text} for the modules of the tests' own that the file imports, by the dotted name the import
    statement writes (a relative one with its dots: ``.helpers``). A fixture the test takes as
    a parameter, or one such a fixture takes, that its own file does not define is followed
    into the nearest conftest.py that defines it, and a function or a class the file takes
    from a helper is followed there, each read with the imports and the classes of its own
    file. A class taken from a helper counts as a class of the test's file (a simulated clock,
    an internal helper). A helper is read one import deep: what it takes from another module of
    the tests is not. (Before, neither was read, and the test of a clock that a conftest
    fixture puts inside the project was given out unmarked.)

    ``internal_clock``, the names through which the test reaches a clock inside the project:

    - a private attribute that is named for time (stands_for_time: ``bar._time``,
      ``obj._sleep``, ``self.limiter._clock``), read, called or assigned;
    - a private attribute, or an entry of one, that is given something named for time (what is
      assigned: ``monitor._hook = timer.sleep``; or the entry: ``Monitor._test["time"] = ...``).
      That is a time source, and also a time itself: one that is read there or that a name
      for time holds (``bar._last_time = time.time()``, ``cache._expires = now``,
      ``record._created = stamp.time``). The test puts no clock there; it sets the project's
      private state of time, which a rewrite does not have, so it has to be rewritten whatever
      it gives. (The line between a source and a value is drawn for public names alone.)
    - a time source of the project, outside the contract, that the test puts something in the
      place of, by an assignment or by a call (REPLACING_CALLS: setattr, monkeypatch.setattr
      and setitem, mock.patch, patch.object, patch.multiple), where the file shows whose name
      it is (a module or a class by an import, an instance by the call that made it in the
      same function):
      a name of a module of the project that is named for time or is one of REPLACED_CLOCKS.
      That is the module's clock, and whatever is put there stands in for it unless the file
      shows it to be a value (``core.time = frozen``, ``core.time = Mock(return_value=5)``,
      ``core.time = Dummy()``, ``monkeypatch.setattr(core, "time", clock)``,
      ``patch("pkg.core.time")``, ``patch("pkg.core.datetime")``);
      a name of a class or of an instance of the project that is named for time, which may
      be a field that keeps a time: where a call puts there what the file shows to stand in
      for a clock, or makes a mock for it, or an assignment gives it a function written in
      place (``monkeypatch.setattr(job, "sleep", no_sleep)``,
      ``bar.sleep = lambda seconds: None``);
      and whatever the name, where an assignment gives it a time source by its own name or
      kind, which the file shows to stand in: a function or method named for time that is
      not called there, a simulated clock of the file (``bar.wait = timer.sleep``);
    - a private name that a call puts something in the place of, where the name is named for
      time or is given something named for time (``setattr(bar, "_now", ...)``,
      ``patch.object(Bar, "_now", return_value=3)``);
    - beside any of these, or an internal helper: the simulated clocks of the test's file that
      the test uses. A class is one when it defines a method that reads a clock and a method
      that lets time pass (CLOCK_READS, CLOCK_PASSES: ``time`` and ``sleep``).

    ``internal_helper``, the classes of the test's file that the test puts inside the project
    in the place of something else (a stream, an event): one that is assigned to a private
    attribute or an entry of one, or given to one of those calls for a private name, as the
    class, an instance or a member of it. A simulated clock among them is an internal clock.

    ``library_clock``, the clocks of the standard library that the test puts something in the
    place of (see below what is not marked as a clock inside the project): a name that stands
    for time (or REPLACED_CLOCKS) of a module of LIBRARY_CLOCKS, by an assignment or by one of
    those calls, under the module's own name or the name a module of the project holds it by,
    where it is given anything but a value (``time.sleep = fake``,
    ``monkeypatch.setattr(time, "sleep", ...)``, ``patch("time.sleep")``,
    ``patch.object(core.time, "monotonic", ...)``, ``patch("pkg.net.asyncio.sleep")``). That is
    no clock inside the project, so it is no internal clock. But a designed file cannot do it
    either: the gate before a run refuses every call named setattr or patch and the import of
    unittest.mock, and a plain assignment would hold the rewritten project to the one clock
    function the original calls. So it is a mark of its own. Reading such a name is none
    (``assert threading._sleep``).

    ``shared_clock``, what a function of another file shows of any of these kinds, where the
    test reaches it: a fixture of a conftest.py that the test takes by name, a function or a
    class of a helper module that it uses. The three marks above say what the test's own file
    does. A fixture most tests of a directory take (an application with a simulated timer in
    it) or a helper that makes a client says that of every test that takes it, whether or not
    what the test asserts depends on a clock, so it is a mark of its own: nothing is decided
    for a test by it alone (leaf_test_design: no test is settled unread for it), and who reads
    it is told to look whether the test depends on it.

    ``autouse_clock``, what a fixture that every test below a conftest.py gets (``autouse``)
    shows of any of these kinds, where the test's own marks do not name it already. Such a
    fixture marks every test of its directory, whether or not the test depends on it, so it is
    kept apart from the marks above: who is told that a test with an internal clock may be
    rewritten with a short wait is not told so of a whole directory.

    A value, by what the file shows (value_like): what is written out or computed, what a read
    of a clock or a builtin's conversion gives there (``time.time()``, ``int(...)``), one of
    several values, and a variable that every plain assignment of the function, or of the
    file, binds to such a thing. A module's name that is given anything else is marked.

    What stands in for a clock, by what the file shows (stands_in; a name of a class or of an
    instance is marked for nothing else): a function written in place; a function or a class
    of the file, or one the test function defines; a module the file imports; an instance of
    a class of the file (``Dummy()``); a mock (a call whose last name ends in Mock,
    ``create_autospec``, ``DEFAULT``; a replacing call that is given nothing to put there
    makes one); a method of the test's own class (``self.frozen``); a name or an attribute
    that is named for sleeping or for a device (``fake_sleep``, ``timer.sleep``: never a time
    that is kept); one that is named for reading a clock (``now``, ``other.time``:
    may_be_kept) only where it is imported or is of a module the file imports, of a class of
    the file or of a variable that stands in; and a variable that every plain assignment of
    the function, or of the file, binds to one of these. Nothing else does: not what a call
    that is none of these returns (``datetime.datetime(2020, 1, 1)``, ``parse("2020-01-01")``,
    ``threading.Timer(...)``, a function of the file), not a parameter, a loop variable or a
    variable that is bound in any other way.

    Not marked:

    - what the external contract covers (``external``: its names; ``external_classes``: those
      of them that are classes): a private attribute whose name is the last part of a listed
      name, and a public name that is listed, or holds a listed name, or is a member of a
      listed class. A listed class stands for its members here as it does where a designed
      file is judged (``limiter.clock = fake_clock`` for a listed ``pkg.Limiter``: a designed
      test may write that), also where the file imports the class from another module of the
      project than the contract names it in (by the class's last name). So does what a call
      of a listed name returned (``job = pkg.make_job()``). A listed function has no members:
      ``pkg.retry.time`` beside a listed function ``pkg.retry`` is the clock of a module of
      that name, and neither is a module the file imports a member of a class that has its
      name (``tqdm.time`` after ``import tqdm``, beside a listed class ``tqdm.tqdm``);
    - a public name of an object the file does not show to be the project's, assigned or
      replaced by a call: an argument, a fixture, an options object the test makes and hands
      in (``args = argparse.Namespace(); args.sleep = no_sleep``). That is the public
      interface, as far as the file shows;
    - a public name that is given a value: an option that is set (``job.sleep = 0.1``,
      ``monkeypatch.setattr(job, "sleep", 0.1)``, ``delay = 0.1; job.sleep = delay``), a time
      that is kept (``record.time = time.time()``, ``rec.time = other.time``,
      ``rec.time = datetime.datetime(2020, 1, 1)``, ``rec.time = stamp`` for a parameter);
    - as a clock inside the project: anything of a module that is not the project's, read,
      assigned or replaced by a call. The standard library's clock is no clock inside the
      project (``time.sleep = fake``,
      ``monkeypatch.setattr(time, "sleep", ...)``, ``patch("time.sleep")``,
      ``threading._sleep``); where the test replaces it, that is a library clock (above). Also where the test reaches a module of the library that gives
      time or waiting through the name a module of the project imported it by
      (LIBRARY_CLOCKS: ``patch.object(core.time, "monotonic", ...)`` replaces time.monotonic,
      ``patch("pkg.net.asyncio.sleep")`` asyncio.sleep, ``patch("pkg.worker.threading.Timer")``
      threading.Timer), unless the contract lists a name under it, which shows it to be the
      project's own; and through another name a module of the project holds it by
      (``library``: the dotted names of that kind, ``pkg.log.time_mod`` for
      ``import time as time_mod`` in pkg/log.py, which only the project's source shows);
    - the test's own state: an attribute of ``self`` or ``cls`` in a class of the test's file
      that derives from no class of the project (``project``: the project's top-level module
      names; None when they are not known, and then no class of the file is taken for one of
      the project's and no public name for one of its names), an attribute of such a class
      (also one that a function defines) or of a variable that the function binds to an
      instance of one or of a class of the standard library (``mock.Mock()``,
      ``argparse.Namespace()``: a call of a capitalized name of one of LIBRARY_MODULES), also
      where a call puts something in its place, and a private name that such a class binds
      itself, on whatever it is read. An object that anything else made is not the test's own
      (``bar = BarFactory()`` of the tests' helpers: ``bar._time`` is the project's as far as
      the file shows).

    So a test that only sleeps for real, reads the clock, sets an option, keeps a time in a
    public field or passes a clock of its own through an argument shows none of these, and one
    that replaces the standard library's clock shows a library clock and no internal one.

    ``_unit`` is this function's own: asked by itself for another file (a conftest.py, a
    helper), it returns what the scan needs of that file's text in the place of marks.
    """
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}
    beside = beside or {}
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    top = {}
    for node in module.body:
        if isinstance(node, functions + (ast.ClassDef,)):
            top.setdefault(node.name, node)
    listed = set(external)
    stated = {name.rpartition(".")[2] for name in listed}
    within = {".".join(parts[:end]) for parts in (name.split(".") for name in listed) for end in range(1, len(parts) + 1)}
    listed_classes = listed & set(external_classes)
    class_names = {name.rpartition(".")[2] for name in listed_classes}
    # Local name -> the top-level module an absolute import of the file binds it to, and the dotted name
    # it stands for (``from pkg import core`` makes core pkg.core). ``modules``: the local names that an
    # ``import`` statement binds, which are modules whatever they are of.
    imported, full = {}, {}
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.setdefault(alias.asname or alias.name.split(".")[0], alias.name.split(".")[0])
                full.setdefault(alias.asname or alias.name.split(".")[0], alias.name if alias.asname else alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                imported.setdefault(alias.asname or alias.name, node.module.split(".")[0])
                full.setdefault(alias.asname or alias.name, node.module + "." + alias.name)
    modules = {alias.asname or alias.name.split(".")[0] for node in ast.walk(module) if isinstance(node, ast.Import)
               for alias in node.names}
    classes = {name: node for name, node in top.items() if isinstance(node, ast.ClassDef)}
    file_classes = {node.name for node in ast.walk(module) if isinstance(node, ast.ClassDef)}  # at any depth

    def bindings(node, body=None):
        """variable -> what the plain assignments of one name give it, in ``node`` (a function at any
        depth; with ``body``, those statements alone: the file's own)."""
        found = {}
        for item in body if body is not None else ast.walk(node):
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        found.setdefault(target.id, []).append(item.value)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
                found.setdefault(item.target.id, []).append(item.value)
        return found

    file_bound = bindings(module, module.body)

    def root(node):
        """The name an attribute, an entry or a call of them starts from; None for anything else."""
        while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
            node = node.func if isinstance(node, ast.Call) else node.value
        return node.id if isinstance(node, ast.Name) else None

    derived = {}  # id of a class of the file -> whether it derives from a class of the project

    def of_project(node):
        """Whether the class ``node`` of the file derives from a class of the project, through the
        classes of the file it derives from: each is looked at once, without recursion (a file
        may hold a chain of a thousand classes)."""
        pending, seen, found = [node], set(), False
        while pending and not found:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if id(current) in derived:  # asked before: what it derives from needs no second look
                found = derived[id(current)]
                continue
            for base in current.bases:
                name = root(base)
                if isinstance(base, ast.Name) and name in classes:
                    pending.append(classes[name])
                elif project is not None and imported.get(name) in project:
                    found = True
        if not found:  # then none of the classes it derives from does either
            derived.update(dict.fromkeys(seen, False))
        derived[id(node)] = found
        return found

    # The test's own state: what ``self`` and ``cls`` hold in a class of the file, at any depth, that
    # derives from no class of the project.
    own_state, own_names = set(), set()
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            held = {id(item) for item in ast.walk(node) if isinstance(item, ast.Attribute)
                    and isinstance(item.value, ast.Name) and item.value.id in ("self", "cls")}
            own_state = own_state - held if of_project(node) else own_state | held
            if not of_project(node):
                own_names.add(node.name)  # also a class that a function of the file defines
    # The private names such a class binds itself (what it assigns on ``self`` or in its body, its methods):
    # an attribute of that name on something the file does not show the class of may be the test's own too.
    own_bound = set()
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef) and not of_project(node):
            own_bound |= {item.name for item in node.body if isinstance(item, functions)}
            for item in ast.walk(node):
                if isinstance(item, ast.Attribute) and id(item) in own_state and isinstance(item.ctx, ast.Store):
                    own_bound.add(item.attr)
                elif isinstance(item, ast.Assign) and item in node.body:
                    own_bound |= {target.id for target in item.targets if isinstance(target, ast.Name)}
    own_bound = {name for name in own_bound if _private(name)}
    clocks = {name for name, node in classes.items()
              if {item.name for item in node.body if isinstance(item, functions)} & CLOCK_READS
              and {item.name for item in node.body if isinstance(item, functions)} & CLOCK_PASSES}
    # What the file takes from the helpers the caller read for it: local name -> (the module as the import
    # writes it, the name there), and the local names that are such a module itself.
    lent, lending = {}, {}
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom):
            written = "." * node.level + (node.module or "")
            for alias in node.names:
                lent.setdefault(alias.asname or alias.name, (written, alias.name))
                lending.setdefault(alias.asname or alias.name,
                                   written + ("" if not node.module else ".") + alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname or "." not in alias.name:
                    lending.setdefault(alias.asname or alias.name, alias.name)
    # One file as the scan reads it: its definitions, its imports, its classes, its own state. The scan
    # works on one such unit at a time (enter): the test's file, a conftest.py or a helper.
    unit = {"module": module, "top": top, "imported": imported, "full": full, "modules": modules, "classes": classes,
            "file_classes": file_classes, "file_bound": file_bound, "own_state": own_state, "own_names": own_names,
            "own_bound": own_bound, "clocks": clocks, "lent": lent, "lending": lending, "helpers": {}}
    if _unit:
        return unit

    def read(text, helpers=None):
        """The unit of another file's ``text`` (None where it does not parse), with those of the
        ``helpers`` it takes from ({module as its imports write it: text})."""
        found = clock_dependence(text, (), external, project, external_classes, library, _unit=True)
        if not found:
            return None
        for name, other in (helpers or {}).items():
            taken = clock_dependence(other, (), external, project, external_classes, library, _unit=True)
            if taken:
                found["helpers"][name] = taken
        return found

    for name, text in (beside.get("helpers") or {}).items():
        taken = clock_dependence(text, (), external, project, external_classes, library, _unit=True)
        if taken:
            unit["helpers"][name] = taken
    above = [found for found in (read(text, helpers) for text, helpers in beside.get("conftests") or ()) if found]
    for one in [unit] + above:
        # A class taken from a helper counts as a class of the file that takes it.
        for local, (written, name) in one["lent"].items():
            taken = one["helpers"].get(written, {}).get("top", {}).get(name)
            if isinstance(taken, ast.ClassDef) and local not in one["top"]:
                one["classes"].setdefault(local, taken)
                one["file_classes"].add(local)
                if name in one["helpers"][written]["clocks"]:
                    one["clocks"].add(local)

    def enter(one):
        """Make ``one`` the unit the scan reads: its names are what every rule below looks things up in."""
        nonlocal top, imported, full, modules, classes, file_classes, file_bound, own_state, own_names, own_bound, clocks
        nonlocal lent, lending
        top, imported, full, modules, classes, file_classes = (
            one[key] for key in ("top", "imported", "full", "modules", "classes", "file_classes"))
        file_bound, own_state, own_names, own_bound, clocks, lent, lending = (
            one[key] for key in ("file_bound", "own_state", "own_names", "own_bound", "clocks", "lent", "lending"))

    def fixture(node):
        """Whether the function ``node`` is a fixture, and whether every test in its reach gets it."""
        for decorator in node.decorator_list:
            call = decorator.func if isinstance(decorator, ast.Call) else decorator
            name = call.attr if isinstance(call, ast.Attribute) else getattr(call, "id", "")
            if name in ("fixture", "yield_fixture"):
                return True, isinstance(decorator, ast.Call) and any(
                    keyword.arg == "autouse" and getattr(keyword.value, "value", None) is True
                    for keyword in decorator.keywords)
        return False, False

    def spelled(node):
        try:
            text = _written(node)
        except (ValueError, RecursionError):
            text = ""
        return text if text and len(text) <= MAX_NAME else getattr(node, "attr", "")[:MAX_NAME]

    def last(node):
        """The last name of an expression (``timer.sleep``, ``fake_clock``), through its calls; "" without one."""
        while isinstance(node, ast.Call):
            node = node.func
        return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")

    def helper(node):
        """The class of the file that ``node`` is, makes or takes a member of; None for anything else."""
        name = root(node) if node is not None else None
        return name if name in classes else None

    def source_of_time(node):
        """Whether ``node`` is a time source: a function or method named for time that is not called
        here, or a simulated clock of the file (the class, an instance, a member)."""
        if node is None:
            return False
        if helper(node) in clocks:
            return True
        return isinstance(node, (ast.Name, ast.Attribute)) and stands_for_time(last(node))

    def replaces_clock(name):
        """Whether a name that something is put in the place of is a source of time."""
        return stands_for_time(name) or name in REPLACED_CLOCKS

    def dotted(node):
        """The dotted name of the project that an expression is by the file's imports (``core.time``
        after ``from pkg import core`` is pkg.core.time); None for anything else, and where the
        project's modules are not known."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.insert(0, node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or project is None or imported.get(node.id) not in project:
            return None
        return ".".join([full[node.id]] + parts)

    def covered(name, made=False, module=False):
        """Whether the contract covers the dotted ``name`` of the project: it lists it, or
        something under it, or a class it is a member of (a listed class stands for its members;
        a listed function has none, so the clock of a module that has a listed function's name is
        not covered). ``made``: what ``name`` is a member of is what a call of that name returned,
        and what a listed name returns is reached through the contract. The contract may list a
        name where another module of the project gives it, so a class also counts by its last
        name, and for ``made`` any listed name does; not where the file shows what ``name`` is a
        member of to be a module (``module``)."""
        parts = name.split(".")
        owners = [".".join(parts[:end]) for end in range(1, len(parts))]
        if name in within or any(owner in listed_classes for owner in owners) or made and owners[-1:] and owners[-1] in listed:
            return True
        return not module and len(parts) > 1 and parts[-2] in (stated if made else class_names)

    def elsewhere(node):
        """Whether ``node`` starts from a name the file imports from a module that is not the
        project's (``time``, ``os.path``, ``sleep`` after ``from time import sleep``): nothing of it
        is inside the project. Not where the project's modules are not known."""
        name = root(node)
        return project is not None and name in imported and imported[name] not in project

    def of_module(node):
        """Whether ``node`` (an expression, or the dotted text a call is given) is a module of the
        project as the file imports or names it: a name of the project none of whose parts is
        written like a class. An instance is none, whatever made it."""
        name = node if isinstance(node, str) else dotted(node)
        return name is not None and not any(part.lstrip("_")[:1].isupper() for part in name.split("."))

    renamed = set(library)

    def library_clock(name):
        """Whether the dotted ``name`` of the project is a module of the standard library that
        gives time or waiting, as a module of the project imported it: by its own name
        (LIBRARY_CLOCKS: ``pkg.core.time``) where the contract lists no name of it, or by a name
        the project's source binds it to (``library``)."""
        parts = name.split(".")
        return len(parts) > 1 and parts[-1] in LIBRARY_CLOCKS and name not in within or name in renamed

    def key(node):
        """The text an entry is taken by (``hooks["time"]``), where it is written out."""
        index = node.slice if isinstance(node, ast.Subscript) else None
        if type(index).__name__ == "Index":  # an interpreter before 3.9
            index = index.value
        value = getattr(index, "value", None)
        return value if isinstance(value, str) else None

    def library_module(node):
        """Whether ``node`` is a module of the standard library that gives time or waiting, as the
        file names it: under its own name (``time`` after ``import time``), or under the name a
        module of the project holds it by (library_clock)."""
        name = root(node)
        if isinstance(node, ast.Name) and name in modules and imported.get(name) in LIBRARY_CLOCKS \
                and (project is None or imported[name] not in project):
            return True
        return dotted(node) is not None and library_clock(dotted(node))

    def library_replaced(name, value, mock):
        """Whether ``value`` put in the place of the name ``name`` of such a module replaces the
        library's clock: the name stands for time, and what is put there is no value."""
        return (replaces_clock(name) or _private(name) and stands_for_time(name)) and (mock or not value_like_here(value))

    def value_like_here(value):
        """Whether ``value`` is written out or computed where it stands: what no clock is (the scan's
        own value_like also follows the variables of the function it reads)."""
        while isinstance(value, ast.UnaryOp):
            value = value.operand
        return isinstance(value, (ast.Constant, ast.BinOp, ast.Compare, ast.JoinedStr, ast.List, ast.Tuple, ast.Set, ast.Dict))

    def scan(start, owner):
        """What the test function ``start`` (a method of the class ``owner``, or of none) shows. With
        no ``start``: what the fixtures show that every test below a conftest.py gets."""
        enter(unit)
        fixtures = {name: node for name, node in top.items() if isinstance(node, functions) and fixture(node)[0]}
        if owner is not None:
            fixtures.update({item.name: item for item in owner.body if isinstance(item, functions) and fixture(item)[0]})
        # The fixtures of the conftest.py files above, by name: the nearest file that defines one gives it.
        shared = {}
        for one in above:
            for name, node in one["top"].items():
                if isinstance(node, functions) and fixture(node)[0]:
                    shared.setdefault(name, (node, one))
        home = {}  # id of a node that is read -> the unit it is of, where that is not the test's file
        # What is read: (a function or a class, the class of the file whose method it is).
        pending = [(start, owner)] if start is not None else []
        for one in above if start is None else ():
            for node in one["top"].values():
                if isinstance(node, functions) and fixture(node)[1]:
                    pending.append((node, None))
                    home[id(node)] = one
        pending += [(node, owner if owner is not None and node in owner.body else None)
                    for node in fixtures.values() if fixture(node)[1]]
        pending += [(node, None) for name, node in top.items() if name in SETUPS and isinstance(node, functions)]
        if owner is not None:
            pending += [(item, owner) for item in owner.body if isinstance(item, functions) and item.name in SETUPS]
            pending += [(decorator, None) for decorator in owner.decorator_list]
        seen, clock, helpers, used, replaced_library = set(), [], [], [], []
        from_others = []  # what the functions of other files show, that this test reaches (shared_clock)
        timers = set(clocks)  # the simulated clocks of every unit that is read
        while pending:
            node, inside = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            current = home.get(id(node), unit)
            enter(current)
            timers |= clocks
            before = len(pending)
            sizes = [len(names) for names in (clock, helpers, used, replaced_library)]
            # What this function shows of its variables: ``own`` are the test's own state (a class of the file
            # that is none of the project's, an instance of one, an instance of a class of the standard library),
            # ``made`` the instances of the project's classes by the call that made them, ``bound`` what the
            # plain assignments of each give it, ``defined`` the functions and classes it defines, ``methods``
            # those of the class it is a method of.
            own, made, bound = set(own_names), {}, bindings(node)
            defined = {item.name for item in ast.walk(node) if isinstance(item, functions + (ast.ClassDef,)) and item is not node}
            methods = {item.name for item in getattr(inside, "body", ()) if isinstance(item, functions)}
            for item in ast.walk(node):
                if isinstance(item, ast.Assign) and isinstance(item.value, ast.Call):
                    names = [target.id for target in item.targets if isinstance(target, ast.Name)]
                    called, start_of = item.value.func, root(item.value.func)
                    if isinstance(called, ast.Name) and called.id in own_names:
                        own.update(names)
                    elif dotted(called) is not None:
                        made.update(dict.fromkeys(names, dotted(called)))
                    elif start_of in imported and imported[start_of] in LIBRARY_MODULES and last(called)[:1].isupper() \
                            and (project is None or imported[start_of] not in project):
                        # Of a class of the standard library, by the capital its name starts with (a Namespace,
                        # a Mock). What a factory of the tests' helpers or of a plug-in made is no such thing.
                        own.update(names)

            def value_like(value, seen=()):
                """Whether the file shows ``value`` to be a value, which stands in for no clock: it is
                written out or computed, a clock is read or a builtin converts for it there, or it is a
                variable that every plain assignment of the function, or of the file, binds to such a
                thing. See clock_dependence."""
                while isinstance(value, ast.UnaryOp):
                    value = value.operand
                if isinstance(value, (ast.IfExp, ast.BoolOp)):  # one of several: a value where each of them is
                    return all(value_like(item, seen) for item in (
                        value.values if isinstance(value, ast.BoolOp) else (value.body, value.orelse)))
                if isinstance(value, (ast.Constant, ast.BinOp, ast.Compare, ast.JoinedStr, ast.List, ast.Tuple, ast.Set, ast.Dict)):
                    return True
                if isinstance(value, ast.Call):
                    return last(value) in CLOCK_READS or isinstance(value.func, ast.Name) and value.func.id in CONVERSIONS
                if isinstance(value, ast.Name) and value.id not in top and value.id not in seen and len(seen) < MAX_FOLLOWED:
                    given = bound.get(value.id) or file_bound.get(value.id)
                    return bool(given) and all(value_like(item, seen + (value.id,)) for item in given)
                return False

            def stands_in(value, seen=()):
                """Whether the file shows ``value`` to be something that gives the time or sleeps in the
                place of a clock, and no time that is kept: see clock_dependence."""
                if isinstance(value, ast.Lambda):
                    return True
                if isinstance(value, ast.Call):
                    return root(value.func) in file_classes or last(value).endswith("Mock") or last(value) == "create_autospec"
                name = last(value) if isinstance(value, (ast.Name, ast.Attribute)) else ""
                if not name:
                    return False
                if name == "DEFAULT":  # mock's: a mock is made
                    return True
                start = root(value)

                def variable(name):
                    given = bound.get(name) or file_bound.get(name)
                    return bool(given) and name not in seen and len(seen) < MAX_FOLLOWED \
                        and all(stands_in(item, seen + (name,)) for item in given)

                if isinstance(value, ast.Name):
                    if name in bound or name in file_bound and name not in top:
                        return variable(name)
                    if name in top or name in defined or name in modules:
                        return True
                    return stands_for_time(name) and (not may_be_kept(name) or name in imported)
                if isinstance(value.value, ast.Name) and value.value.id in ("self", "cls") and name in methods:
                    return True
                if not stands_for_time(name):
                    return False
                return not may_be_kept(name) or start in modules or start in file_classes or start is not None and variable(start)

            def foreign(item):
                """The attributes on the way to ``item`` (an attribute, an entry or a call of them), the
                last first, that are the project's as far as the file shows: not one the contract
                states, not the test's own state, and none at all where it starts from a module that
                is not the project's or from no name."""
                found = []
                while isinstance(item, (ast.Attribute, ast.Subscript, ast.Call)):
                    if isinstance(item, ast.Attribute) and item.attr not in stated and item.attr not in own_bound \
                            and id(item) not in own_state and not (isinstance(item.value, ast.Name) and item.value.id in own):
                        found.append(item)
                    item = item.func if isinstance(item, ast.Call) else item.value
                if not isinstance(item, ast.Name) or project is not None and item.id in imported \
                        and imported[item.id] not in project:
                    return []
                return found

            def beyond(item, name):
                """``name`` of what ``item`` is, as a dotted name of the project outside the contract: where
                the file shows what ``item`` is (a module or a class by an import, an instance by the
                call that made it in this function) and the contract covers neither the name nor the
                class. None for anything else: a name the contract covers, an object the file does
                not show to be the project's (an argument, an options object), the test's own."""
                base, called = dotted(item), False
                if base is None and isinstance(item, ast.Name) and item.id in made:
                    base, called = made[item.id], True
                # A name that an ``import`` statement binds is a module: no class of that name stands for it.
                if base is None or library_clock(base) or covered(
                        base + "." + name, called, isinstance(item, ast.Name) and item.id in modules):
                    return None
                return base + "." + name

            def given(target, value, plain=True):
                """Note what an assignment of ``value`` to ``target`` shows; ``plain``: it puts the value
                there, where ``+=`` and its like only change what is there."""
                hidden = [item for item in foreign(target) if _private(item.attr)]
                if hidden:
                    named = key(target)
                    if any(stands_for_time(item.attr) for item in hidden) or named is not None and stands_for_time(named) \
                            or value is not None and (source_of_time(value) or stands_for_time(last(value))):
                        clock.append(spelled(target))
                    elif helper(value):
                        helpers.append(helper(value))
                elif plain and isinstance(target, ast.Attribute) and value is not None \
                        and beyond(target.value, target.attr) is not None and replaced_clock(
                            target.attr, of_module(target.value), value, False, isinstance(value, ast.Lambda)):
                    clock.append(spelled(target))
                elif plain and isinstance(target, ast.Attribute) and value is not None and library_module(target.value) \
                        and library_replaced(target.attr, value, False) and not value_like(value):
                    replaced_library.append(spelled(target))  # the library's own clock: a mark of its own

            def replaced_clock(name, module, value, mock, written):
                """Whether ``value`` put in the place of the public attribute ``name`` of something of the
                project outside the contract replaces a time source. A name of a module (``module``)
                that is named for time is the module's clock: anything put there does, but a value. A
                name of a class or of an instance that is named for time may be a field that keeps a
                time: what the file shows to stand in does, where a call puts it there or it is a
                function written in place (``written``). And a time source by its own name or kind does
                whatever the name. ``mock``: the call that puts it there makes a mock for it."""
                if replaces_clock(name) and module:
                    return mock or not value_like(value)
                if replaces_clock(name) and (mock or written and stands_in(value)):
                    return True
                return not mock and stands_in(value) and source_of_time(value)

            def replaced(call):
                """Note what a call that puts something in the place of a name shows (REPLACING_CALLS)."""
                function = call.func
                name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", None)
                if name not in REPLACING_CALLS or name in ("object", "multiple") and not (
                        isinstance(function, ast.Attribute) and last(function.value) == "patch"):
                    return
                first = call.args[0] if call.args and not isinstance(call.args[0], ast.Constant) else None
                # The library's own clock, by the module it is replaced in: noted apart, as a library clock.
                apart = first is not None and library_module(first)
                if first is not None and not apart and (root(first) in own and not foreign(first) or elsewhere(first)):
                    return  # the test's own state, or something of a module that is not the project's
                if name == "multiple":  # patch.multiple(target, name=value, ...)
                    pairs = [(keyword.arg, keyword.value, False) for keyword in call.keywords if keyword.arg]
                else:
                    texts = [argument.value for argument in call.args[:2]
                             if isinstance(argument, ast.Constant) and isinstance(argument.value, str)][:1]
                    values = [keyword.value for keyword in call.keywords
                              if keyword.arg in ("new", "value", "new_callable", "side_effect", "wraps")]
                    values += call.args[(1 if first is None else 2):][:1]
                    # Given nothing to put there, or how the mock it makes shall behave: a mock is put there.
                    mock = not any(keyword.arg in ("new", "value") for keyword in call.keywords) \
                        and not call.args[(1 if first is None else 2):]
                    pairs = [(text, values[0] if values else None, mock) for text in texts]
                for text, value, mock in pairs:
                    if not re.match(r"[\w.]+\Z", text):
                        continue
                    whole = (spelled(first) + "." if first is not None and spelled(first) else "") + text
                    # A string that names the library's clock by its module (``time.sleep``), or by the name a
                    # module of the project holds that module by (``pkg.net.asyncio.sleep``).
                    named = first is None and "." in text and (
                        text.split(".")[0] in LIBRARY_CLOCKS and (project is None or text.split(".")[0] not in project)
                        or project is not None and text.split(".")[0] in project and library_clock(text.rpartition(".")[0]))
                    if apart or named:
                        if library_replaced(text.rpartition(".")[2], value, mock) and (mock or not value_like(value)):
                            replaced_library.append(whole[:MAX_NAME])
                        continue
                    # A dotted string names a module by its first part: one that is not the project's.
                    if first is None and project is not None and text.split(".")[0] not in project:
                        continue
                    hidden = first is not None and any(_private(item.attr) for item in foreign(first)) or any(
                        _private(part) and part not in stated for part in text.split("."))
                    if hidden:
                        if stands_for_time(text.rpartition(".")[2]) or source_of_time(value) \
                                or value is not None and stands_for_time(last(value)):
                            clock.append(whole[:MAX_NAME])
                        elif helper(value):
                            helpers.append(helper(value))
                        continue
                    # A public name: one of the project outside the contract, where the file shows whose it is (a
                    # name the contract covers is one a designed file may assign), that is named for time and is
                    # given a stand-in. A value is an option that is set (a sleep of 0.1) or a time that is kept.
                    if first is not None:
                        public = beyond(first, text)
                    else:  # the string's own first part is a module of the project, and so is a string of two parts
                        public = None if project is None or "." not in text or library_clock(text.rpartition(".")[0]) \
                            or covered(text, module=text.count(".") == 1) else text
                    if public is not None and replaces_clock(text.rpartition(".")[2]) and replaced_clock(
                            text.rpartition(".")[2], of_module(first if first is not None else text.rpartition(".")[0]),
                            value, mock, True):
                        clock.append(whole[:MAX_NAME])

            for item in ast.walk(node):
                if isinstance(item, ast.Attribute) and _private(item.attr) and stands_for_time(item.attr) \
                        and any(found is item for found in foreign(item)):
                    clock.append(spelled(item))
                elif isinstance(item, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                        for single in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
                            given(single, item.value, not isinstance(item, ast.AugAssign))
                elif isinstance(item, ast.Call):
                    replaced(item)
                # What it uses of its file: followed, each once.
                if isinstance(item, ast.Name) and item.id in top and not item.id.startswith("test") \
                        and top[item.id] is not node:
                    if item.id in clocks:
                        used.append(item.id)
                    pending.append((top[item.id], None))
                elif isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name) \
                        and item.value.id in ("self", "cls") and inside is not None:
                    pending += [(method, inside) for method in inside.body if isinstance(method, functions)
                                and method.name == item.attr and not method.name.startswith("test")]
                # What it takes from a helper of the tests: followed there, each once, as a function or a
                # class of its own file is.
                taken = lent.get(item.id) if isinstance(item, ast.Name) and item.id not in top else (
                    (lending[item.value.id], item.attr) if isinstance(item, ast.Attribute)
                    and isinstance(item.value, ast.Name) and item.value.id in lending else None)
                other = current["helpers"].get(taken[0]) if taken else None
                if other is not None and isinstance(other["top"].get(taken[1]), functions + (ast.ClassDef,)) \
                        and not taken[1].startswith("test"):
                    if taken[1] in other["clocks"]:
                        used.append(taken[1])
                    pending.append((other["top"][taken[1]], None))
                    home[id(other["top"][taken[1]])] = other
            if isinstance(node, functions):
                arguments = node.args
                # The fixtures of the file it is of; one that file does not define is a conftest.py's.
                named = fixtures if current is unit else {
                    name: item for name, item in top.items() if isinstance(item, functions) and fixture(item)[0]}
                fixture_names = [argument.arg for argument in
                                 list(getattr(arguments, "posonlyargs", ())) + arguments.args + arguments.kwonlyargs]
                # And the fixtures it asks for by name without taking them (pytest.mark.usefixtures on the
                # function or on its class): its own choice, like an argument.
                for decorator in node.decorator_list + list(getattr(inside, "decorator_list", ())):
                    if isinstance(decorator, ast.Call) and last(decorator) == "usefixtures":
                        fixture_names += [given_name.value for given_name in decorator.args
                                          if isinstance(given_name, ast.Constant) and isinstance(given_name.value, str)]
                for wanted in fixture_names:
                    if wanted in named:
                        pending.append((named[wanted], inside if named[wanted] in getattr(inside, "body", ()) else None))
                    elif wanted in shared and shared[wanted][0] is not node:
                        pending.append((shared[wanted][0], None))
                        home[id(shared[wanted][0])] = shared[wanted][1]
            # What this node made the scan read is of its own file, unless it was said to be another's.
            for other, _ in pending[before:]:
                home.setdefault(id(other), current)
            # What a function of another file shows is said apart: the test took a fixture or used a helper,
            # which does not show that what it asserts depends on a clock. (Not for the fixtures every
            # test gets, read with no test: those are said apart by the caller.)
            if current is not unit and start is not None:
                for names, size in zip((clock, helpers, used, replaced_library), sizes):
                    from_others += names[size:]
                    del names[size:]
        if not clock and not helpers and not replaced_library and not from_others:
            return {}
        if clock or helpers:  # the simulated clocks it uses are said beside an internal clock or helper alone
            clock += [name for name in helpers if name in timers] + used
        found = {}
        for label, names in (("internal_clock", clock), ("internal_helper", [name for name in helpers if name not in timers]),
                             ("library_clock", replaced_library), ("shared_clock", from_others)):
            names = [name for name in dict.fromkeys(names) if name][:MAX_MARKED]
            if names:
                found[label] = names
        return found

    # What the fixtures show that every test below a conftest.py gets: the same for every test of the file.
    everywhere = [name for names in (scan(None, None) if above else {}).values() for name in names]
    marks = {}
    for test in tests:
        enter(unit)
        parts = [part.partition("[")[0] for part in test.split("::")[1:]] if isinstance(test, str) else []
        owner = top.get(parts[0]) if len(parts) == 2 else None
        if len(parts) not in (1, 2) or len(parts) == 2 and not isinstance(owner, ast.ClassDef):
            continue
        start = next((item for item in (owner.body if owner is not None else module.body)
                      if isinstance(item, functions) and item.name == parts[-1]), None)
        if start is None:
            continue
        found = scan(start, owner)
        own = {name for names in found.values() for name in names}
        ambient = [name for name in dict.fromkeys(everywhere) if name not in own][:MAX_MARKED]
        if ambient:
            found["autouse_clock"] = ambient
        if found:
            marks[test] = found
    return marks


def script():
    """The text of this module: the program the harness writes at SCRIPT in a designer's workspace.
    OSError where the installation gives no source to read."""
    import inspect
    return inspect.getsource(sys.modules[__name__])


def settings(directory, owned=frozenset(), tests=(), project=None, contract=None, measured=None):
    """What the program is told of the project, as the text of SETTINGS: the ``directory`` a leaf's
    files are written in, the project's ``owned`` modules, which are no forbidden import, and the
    names of the original's ``tests`` no scenario case is named after (test_names; the first
    MAX_TEST_NAMES of them: of a name beyond those the program says nothing, the harness does).
    For a job on a graph-contract manifest also ``project``, the project's top-level module
    names, and ``contract``, the file of the workspace that lists the names of the external
    contract, one a line: what dynamic_reads and the rule for private names need. For a session
    that is asked for performance files also ``measured``, the two bounds their form is held to
    (form_reasons, description_reasons): how many bench_ functions a file may hold, and how many
    characters a measured function's docstring."""
    return json.dumps({"directory": directory, "owned": sorted(owned),
                       **({"tests": sorted(tests)[:MAX_TEST_NAMES]} if tests else {}),
                       **({"project": sorted(project), "contract": contract} if project and contract else {}),
                       **({"performance": {"max_functions": measured[0], "max_description": measured[1]}}
                          if measured else {})},
                      indent=1) + "\n"


def report(path, directory=None, owned=frozenset(), root=None, tests=(), project=None, external=None, measured=None):
    """What the rules before a run say of the file at ``path``: (whether nothing refuses it, the
    lines that say so). ``directory`` is the one its leaf's files are written in, where that is
    known, as a path from ``root`` (the workspace: a path is then read from there, however it is
    written and wherever the program is run); ``owned`` the project's own modules; ``tests`` the
    names of the original's tests, where they are known (test_names). ``project`` and
    ``external`` (the project's top-level module names and the names of the external contract,
    where the job has one and its names could be read): the file is then also refused for what
    it reads from the project by a name only known when it runs (dynamic_reads), and a name the
    contract lists is no private name where the file's imports show it (static_reasons).
    ``measured``: the two bounds the form of a performance file is held to, where the settings
    name them (settings); the form of such a file is then checked as the harness checks it, and
    without them it is not."""
    name = path if root is None else os.path.relpath(os.path.abspath(path), root)
    name = name.replace(os.sep, "/")
    while name.startswith("./"):
        name = name[2:]
    kind = next((kind for kind, pattern in FILE_KINDS if re.match(pattern + r"\Z", name.rpartition("/")[2])), None)
    if kind is None:
        return False, ["invalid_path: a designed file is named test_<name>.py, or scenario_<name>.py for a scenario "
                       "file, with lowercase letters, digits and underscores"]
    if directory and (not name.startswith(directory) or "/" in name[len(directory):]):
        return False, ["invalid_path: write the file directly in " + directory]
    try:
        with open(path, "rb") as stream:
            data = stream.read(MAX_CONTENT_BYTES + 1)
        if len(data) > MAX_CONTENT_BYTES:
            return False, ["too_large: a file holds at most %d bytes" % MAX_CONTENT_BYTES]
        content = data.decode("utf-8")
    except (OSError, ValueError) as error:
        return False, ["unreadable: " + type(error).__name__]
    lines, form = [], []
    if kind == "scenario":
        wrong = dict(scenario_functions(content, tests) or ())
        usable = usable_scenarios({"path": name, "content": content}, tests)
        for item in usable.get("cut", ()):
            lines.append("goes on without " + item["function"][:MAX_NAME] + ", which " + wrong[item["function"]]
                         + ": the harness takes it out of the file")
        reasons = scenario_reasons(usable["content"], owned, tests, external)
    else:
        reasons = static_reasons(content, owned, external)
        if kind == "benchmark":  # it asserts nothing and holds no test
            reasons = [item for item in reasons if item not in ("no_test_function", "no_assertion")]
        if kind in ("benchmark", "count") and measured:
            # The form of its kind, as far as the text shows it: what the harness says of the same file.
            timed = "time" if kind == "benchmark" else "count"
            functions = measured_functions(content, timed)
            if functions is not None:
                form = form_reasons(content, timed, functions, measured[0], reasons)
                form += description_reasons(functions, measured[1])[0] if functions else []
    for item in reasons:  # a code, and after some codes the names it is about
        if re.match(r"[a-z_]+\Z", item) or not lines:
            lines.append(item)
        else:
            lines[-1] += ": " + item
    following = iter(form)  # a code of the form, with its names where it has some (a name may read like a code)
    for item in following:
        lines.append(item + (": " + next(following) if item in FORM_NAMED else ""))
    dynamic = dynamic_reads(content, project, external) if project and external is not None else []
    if dynamic:
        lines.append("outside_external_contract: " + ", ".join(dynamic) + ": an attribute of a project name that is read "
                     "by a name only known when the file runs (getattr or hasattr with a name that is not written out, "
                     "vars(), __dict__) is covered by the external contract only where it is read from a listed name")
    if kind in ("benchmark", "count"):
        lines.append(PERFORMANCE_UNCHECKED if measured else
                     "(the form of a performance file is not checked here: its functions, their docstrings, its name)")
    return not reasons and not form and not dynamic, lines


def main(arguments=None):
    """Print what the rules before a run say of the files named on the command line; 0 when none is refused."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if not arguments:
        print("usage: python %s FILE ...   (the designed files to check, by their paths in this workspace)" % SCRIPT)
        return 2
    found = {}
    try:
        with io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(SETTINGS)),
                     encoding="utf-8") as stream:
            found = json.load(stream)
    except (OSError, ValueError):
        pass  # run somewhere else: the rules that need nothing of the project still hold
    found = found if isinstance(found, dict) else {}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the workspace this program lies in
    refused = 0
    tests = test_names(found["tests"] if isinstance(found.get("tests"), list) else ())
    # The names of the external contract, where the job has one: without them nothing is said of it.
    project, external = found.get("project") if isinstance(found.get("project"), list) else None, None
    if project and isinstance(found.get("contract"), str):
        try:
            with io.open(os.path.join(root, found["contract"]), encoding="utf-8") as stream:
                external = set(line.strip() for line in stream if line.strip())
        except (OSError, ValueError):
            pass
    # The bounds a performance file's form is held to, where this session is asked for such files.
    bounds = found.get("performance") if isinstance(found.get("performance"), dict) else {}
    measured = (bounds.get("max_functions"), bounds.get("max_description"))
    measured = measured if all(isinstance(bound, int) and bound > 0 for bound in measured) else None
    for path in arguments:
        passes, lines = report(path, found.get("directory"), frozenset(found.get("owned") or ()), root, tests,
                               project, external, measured)
        refused += not passes
        print(path + ": " + ("passes the rules before a run" if passes else "REFUSED before it would run"))
        for line in lines:
            print("    " + line)
    print("These are the rules the harness applies to a file before it runs it; it applies them itself to what "
          "you answer with. They say nothing of what only a run shows (passing on the original, repeating, the "
          "time, the knockout of the leaf), and of an external contract only what a file reads from the project "
          "by a name that is known when it runs and not before.")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
