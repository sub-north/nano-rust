"""Opt-in Python module provenance auditing and interpreter metadata (stdlib only).

The guard is a regression check, not a sandbox. Python startup hooks run before
it; existing target modules are inspected, and target imports made through the
normal import machinery are checked before their loaders execute.

The audit is the first finder when the check starts. For a target module it asks
the finders that stand after it and looks at what they find. A finder the check
puts before it is asked by the import system first: where that finder forwards
to the finders after itself, the audit still sees the spec; where it answers by
itself, the module is looked at when the check ends, with every loaded module.

This file is also the program a guarded check runs (passed as ``-c`` text), so
everything the audit needs is imported above the entry point.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
import platform
import re
import runpy
import sys
import types
from pathlib import Path
from urllib.parse import unquote, urlparse

MAX_MODULES = 4096
MAX_REPORT_BYTES = 4 * 1024 * 1024
MODULE_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\Z")
ENV_NAME = re.compile(r"[A-Za-z_]\w*\Z")
PYTHON_NAME = re.compile(r"(?:python(?:\d+(?:\.\d+)*)?|pypy\d*)\Z", re.I)


def validate_runtime(value):
    if not isinstance(value, dict) or set(value) - {
        "python",
        "modules",
        "allowed_roots",
        "forbid_native_modules",
    }:
        raise ValueError("runtime needs only python/modules/allowed_roots/forbid_native_modules")
    if value.get("python") is not True:
        raise ValueError("runtime.python must be true for the Python provenance guard")
    result = {"python": True}
    for field in ("modules", "forbid_native_modules"):
        values = value.get(field, [])
        if (
            not isinstance(values, list)
            or not all(isinstance(item, str) and MODULE_NAME.fullmatch(item) for item in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("runtime." + field + " must contain unique dotted module names")
        if field == "modules" and not values:
            raise ValueError("runtime.modules must name at least one target namespace")
        result[field] = list(values)
    roots = value.get("allowed_roots", ["."])
    if (
        not isinstance(roots, list)
        or not roots
        or not all(
            isinstance(item, str)
            and item
            and "\x00" not in item
            and (Path(item).is_absolute() or ".." not in Path(item).parts)
            for item in roots
        )
    ):
        raise ValueError(
            "runtime.allowed_roots must be explicit absolute or repository-relative directories"
        )
    result["allowed_roots"] = list(roots)
    # Every native restriction must belong to an audited target namespace.
    if any(not matches(name, result["modules"]) for name in result["forbid_native_modules"]):
        raise ValueError("forbid_native_modules must belong to runtime.modules")
    return result


def matches(name, namespaces):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in namespaces)


def check_environment(check):
    """Build the child's environment; inheritance is unchanged unless explicitly limited.

    nanolize's own import root and runtime marker are not the checks' environment, so a check
    runs the same from a plugin session's pinned copy, a job worker or the CLI as far as those two
    go, and a baseline captured through one compares with a verification through another where
    the processes that start them give the same values to the variables a fingerprint holds
    (FIXED_NAMES and what the check declares).

    A job's worker does not give a shell's. It starts from the system variables alone
    (execution.SYSTEM_ENV), sets PYTHONNOUSERSITE=1, and has no VIRTUAL_ENV, PYTHONHOME or
    PYTHONSAFEPATH and no PYTHONPATH but nanolize's own root, which is taken out here. So what a
    job froze, its bundle too, is environment_changed when it is verified from a shell that does
    not give those variables the worker's values. Nothing here changes that. It is no longer
    silent: the issue names the variables that differ (verification.environment_difference),
    where it used to say only that the environment did.
    """
    allowlist, base = check.get("env_allowlist"), inherited()
    env = (
        dict(base)
        if allowlist is None
        else {key: base[key] for key in allowlist if key in base}
    )
    env.pop("NANOLIZE_RUNTIME", None)
    env.pop("NANOLIZE_SCHEDULER_ENVIRONMENT", None)  # a job worker's, for its scheduler's commands (check_executor.CARRIED)
    env.pop("NANOLIZE_PRIVATE_PATHS", None), env.pop("NANOLIZE_PRIVATE_PATHS_JSON", None)  # what the job hides: no check's
    env.pop("NANOLIZE_CHECK_SANDBOX", None), env.pop("NANOLIZE_CHECK_SIDE", None)  # check_sandbox's own (SWITCH, TOLD)
    if "PYTHONPATH" in env:
        own = Path(__file__).resolve().parent.parent  # nanolize's services add it for themselves
        kept = [part for part in env["PYTHONPATH"].split(os.pathsep) if part and Path(part).resolve() != own]
        if kept:
            env["PYTHONPATH"] = os.pathsep.join(kept)
        else:
            del env["PYTHONPATH"]
    env.update(check.get("env", {}))
    return env


def environment_fingerprint(check, root, values=None):
    """``values`` (a dict) is given what the digest is made of, for the record of which values differ (fixed_variables)."""
    env = check_environment(check)
    names = sorted(
        set(check.get("env_allowlist", []))
        | set(check.get("env", {}))
        | set(FIXED_NAMES)
    )
    values = {} if values is None else values
    for name in names:
        value = env.get(name)
        if value is not None and name in {"PATH", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}:
            value = os.pathsep.join(
                _path(part, Path(root).resolve()) for part in value.split(os.pathsep)
            )
        values[name] = value
    return {
        "inheritance": "all" if "env_allowlist" not in check else list(check["env_allowlist"]),
        "names": names,
        "sha256": hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest(),
    }


def is_python_check(check):
    return bool(check.get("runtime", {}).get("python")) or bool(
        PYTHON_NAME.fullmatch(re.sub(r"(?i)\.exe$", "", Path(check["argv"][0]).name))
    )


def invocation(argv):
    """Split documented non-interactive Python launch forms without changing their argv."""
    flags = []
    index = 1
    while index < len(argv):
        item = argv[index]
        if item == "--":
            index += 1
            break
        if item in {"-c", "-m"}:
            if index + 1 >= len(argv):
                raise ValueError("Missing Python command/module argument")
            return flags, {"mode": item[1:], "value": argv[index + 1], "args": argv[index + 2 :]}
        if item.startswith(("-c", "-m")) and len(item) > 2:
            return flags, {"mode": item[1], "value": item[2:], "args": argv[index + 1 :]}
        if item == "-" or not item.startswith("-"):
            break
        if item in {"-W", "-X", "--check-hash-based-pycs"}:
            if index + 1 >= len(argv):
                raise ValueError("Missing Python interpreter option argument")
            flags.extend(argv[index : index + 2])
            index += 2
            continue
        if item.startswith(("-W", "-X", "--check-hash-based-pycs=")) or re.fullmatch(
            r"-[bBdEIOPqRsSuv]+", item
        ):
            flags.append(item)
            index += 1
            continue
        raise ValueError("Unsupported Python launch option for provenance auditing: " + item)
    if index == len(argv):
        return flags, {"mode": "stdin", "value": "", "args": []}
    if argv[index] == "-":
        return flags, {"mode": "stdin", "value": "-", "args": argv[index + 1 :]}
    return flags, {"mode": "script", "value": argv[index], "args": argv[index + 1 :]}


def child_command(check, mode, *arguments):
    flags, launch = invocation(check["argv"])
    source = Path(__file__).read_text(encoding="utf-8")
    argv = [check["argv"][0], *flags, "-c", source, mode, *arguments]
    if mode in {"audit", "probe"}:
        argv.append(json.dumps(launch, ensure_ascii=False))
    return argv


def resolved_policy(root, runtime):
    root = Path(root).resolve()
    roots = []
    for value in runtime["allowed_roots"]:
        path = Path(value)
        absolute = path.is_absolute()
        path = path if absolute else root / path
        path = path.resolve(strict=True)
        if not path.is_dir() or (not absolute and not path.is_relative_to(root)):
            raise ValueError(
                "Runtime root must be an explicit directory; relative roots cannot escape the repository"
            )
        roots.append(str(path))
    return {**runtime, "allowed_roots": roots}


def _path(value, root):
    path = None
    try:
        # Resolved, so a directory reached through a link (lib64 -> lib) has one spelling. A check runs
        # in the repository's root: an entry that is relative, or empty, is read from there, wherever the
        # process that takes the fingerprint runs (a job's worker in its job directory, a shell, a CI
        # step), so PYTHONPATH=src is the same environment in each of them and in every checkout.
        path = (Path(root) / value).resolve()
        relative = path.relative_to(root)
        # A shared interpreter may live in the original checkout's .venv.
        # Keep its stable absolute identity when comparing another worktree;
        # only repository import/search paths should relocate with the source.
        for ancestor in (path, *path.parents):
            if (ancestor / "pyvenv.cfg").is_file():
                return str(path)
            if ancestor == root:
                break
        return "<repository>/" + relative.as_posix()
    except (ValueError, OSError):
        return str(path or value)


def _site_directories():
    """Where Python processes .pth files: site-packages (a venv's own inside a venv) and,
    when enabled, the user site; never a repository root or PYTHONPATH entry."""
    import site

    directories = site.getsitepackages()
    if site.ENABLE_USER_SITE:
        directories.append(site.getusersitepackages())
    return sorted({os.path.realpath(directory) for directory in directories})


def interpreter_metadata(root):
    root = Path(root).resolve()
    distributions = []
    for distribution in importlib.metadata.distributions():
        record = {
            "name": distribution.metadata.get("Name", ""),
            "version": distribution.version,
            "location": _path(str(distribution.locate_file("")), root),
        }
        raw = distribution.read_text("direct_url.json")
        if raw:
            try:
                direct = json.loads(raw)
                if direct.get("dir_info", {}).get("editable") is True:
                    record["editable"] = True
                    url = urlparse(direct.get("url", ""))
                    if url.scheme == "file" and not url.netloc:
                        record["editable_root"] = _path(unquote(url.path), root)
            except (ValueError, TypeError):
                record["editable_metadata_invalid"] = True
        distributions.append(record)
    pth = []
    for directory in _site_directories():
        path = Path(directory)
        if not path.is_dir():
            continue
        for item in sorted(path.glob("*.pth")):
            try:
                if item.stat().st_size <= 1024 * 1024:
                    pth.append(
                        {
                            "path": _path(str(item), root),
                            "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
                        }
                    )
            except OSError:
                pth.append({"path": _path(str(item), root), "unavailable": True})
    return {
        "implementation": platform.python_implementation(),
        "version": platform.python_version(),
        "executable": str(Path(sys.executable).resolve()),
        "prefix": str(Path(sys.prefix).resolve()),
        "base_prefix": str(Path(sys.base_prefix).resolve()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "sys_path": [_path(value, root) for value in sys.path],
        "distributions": sorted(
            distributions,
            key=lambda item: (item["name"].lower(), item["version"], item["location"]),
        ),
        "meta_path": [
            getattr(item, "__module__", type(item).__module__)
            + "."
            + getattr(item, "__qualname__", type(item).__qualname__)
            for item in sys.meta_path
        ],
        "pth_files": pth,
    }


class RuntimeOriginError(ImportError):
    pass


def own(module, name, default=None):
    """What a loaded module holds under ``name`` (__file__, __path__, __spec__), read without running
    anything of the module's: ``default`` when its own namespace has no such name.

    getattr would ask the module's own ``__getattr__`` (PEP 562) for a name the module does not
    have, and a plain module has no ``__path__``: the audit then ran code of the target for every
    module it looked at. Such a hook may import lazily, and one whose functions were knocked out
    raises, which left the run's audit incomplete and the knockout without a measurement. The
    import system writes these names into the module's namespace, so that is where they are read.
    What stands in sys.modules and is no module (an object a package put there in its own place)
    has no namespace of that kind and is asked as before.
    """
    if not isinstance(module, types.ModuleType):
        return getattr(module, name, default)
    try:
        return object.__getattribute__(module, "__dict__").get(name, default)
    except (AttributeError, TypeError):
        return default


class OriginAudit:
    def __init__(self, policy, report):
        self.policy = policy
        self.report = Path(report)
        self.origins = {}
        self.violations = []
        self.failures = []
        self.complete = False
        self.write()

    def write(self):
        value = {
            "status": (
                "violated"
                if self.violations
                else "incomplete" if self.failures or not self.complete else "passed"
            ),
            "complete": self.complete,
            "modules": [self.origins[name] for name in sorted(self.origins)],
            "violations": self.violations,
            "failures": self.failures,
            "unobserved_namespaces": [
                name
                for name in self.policy["modules"]
                if not any(matches(observed, [name]) for observed in self.origins)
            ],
        }
        data = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if len(data.encode()) > MAX_REPORT_BYTES:
            data = json.dumps(
                {
                    "status": "incomplete",
                    "complete": False,
                    "failures": ["runtime_report_limit_exceeded"],
                }
            )
        temporary = self.report.with_suffix(".tmp")
        temporary.write_text(data, encoding="utf-8")
        temporary.replace(self.report)

    def reject(self, name, origin, reason):
        item = {"module": name, "origin": origin, "reason": reason}
        if item not in self.violations:
            self.violations.append(item)
        self.write()
        raise RuntimeOriginError("nanolize runtime provenance violation: " + name + " (" + reason + ")")

    def inspect(self, name, spec, module=None):
        if not matches(name, self.policy["modules"]):
            return
        origin = getattr(spec, "origin", None) if spec else None
        locations = getattr(spec, "submodule_search_locations", None) if spec else None
        if module is not None:
            # What the module itself says, where it says it (own): a package's __path__ is the list
            # imports search now, whatever the spec held when it was loaded.
            origin = own(module, "__file__") or origin
            locations = own(module, "__path__", locations)
        locations = list(locations or ())
        paths = ([origin] if origin and origin not in {"built-in", "frozen"} else []) + locations
        if not paths:
            self.reject(name, origin, "unverifiable_module_origin")
        resolved = []
        for value in paths:
            try:
                path = Path(value).resolve(strict=True)
            except (OSError, ValueError, TypeError):
                self.reject(name, str(value), "unverifiable_module_origin")
            if not any(path.is_relative_to(Path(root)) for root in self.policy["allowed_roots"]):
                self.reject(name, str(path), "outside_allowed_roots")
            resolved.append(str(path))
        native = isinstance(
            getattr(spec, "loader", None), importlib.machinery.ExtensionFileLoader
        ) or bool(
            origin
            and any(
                str(origin).endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES
            )
        )
        if native and matches(name, self.policy["forbid_native_modules"]):
            self.reject(name, str(origin), "forbidden_native_module")
        self.origins[name] = {
            "name": name,
            "origin": str(origin) if origin else None,
            "paths": sorted(set(resolved)),
            "native": native,
        }
        if len(self.origins) > MAX_MODULES:
            self.failures.append("runtime_module_limit_exceeded")
            self.write()
            raise RuntimeOriginError("nanolize runtime module audit limit exceeded")

    def find_spec(self, fullname, path=None, target=None):
        """The spec of a target module as the finders after the audit give it, looked at before its
        loader runs; None for any other module.

        Only the finders that stand after the audit in sys.meta_path are asked (every other one
        when the audit is no longer in the list): the import system has asked the ones before it.
        A finder placed first that asks the finders after itself, as a coverage or fuzzing hook
        does to wrap what they find, asks the audit; asked back, it would ask the audit again
        without end. A finder without find_spec is refused wherever it stands, as before.

        Whoever asks, every finder behind the audit is asked and what it gives is looked at, as
        before. A finder behind the audit that asks every other finder therefore still asks the
        audit, which asks it, without end. Answering nothing to a lookup that comes back would end
        that, and would let a finder behind the audit that imports the name again while it is asked
        answer the inner lookup itself, unseen: so the audit does not."""
        if not matches(fullname, self.policy["modules"]):
            return None
        finders = list(sys.meta_path)
        after = self not in finders
        for finder in finders:
            if finder is self:
                after = True
                continue
            method = getattr(finder, "find_spec", None)
            if method is None:
                self.failures.append("legacy_finder_without_find_spec")
                self.write()
                raise RuntimeOriginError("Cannot audit a legacy module finder")
            if not after:
                continue
            spec = method(fullname, path, target)
            if spec is not None:
                self.inspect(fullname, spec)
                return spec
        return None

    def finish(self):
        try:
            for name, module in list(sys.modules.items()):
                if module is not None and matches(name, self.policy["modules"]):
                    try:
                        self.inspect(name, own(module, "__spec__"), module)
                    except RuntimeOriginError:
                        pass
            if self not in sys.meta_path:
                self.failures.append("runtime_audit_hook_removed")
            self.complete = True
            self.write()
        except BaseException as error:
            self.failures.append(type(error).__name__ + ": runtime finalization failed")
            self.write()


def launch_path(launch):
    if not bool(getattr(sys.flags, "safe_path", False)):
        mode, value = launch["mode"], launch["value"]
        sys.path[0] = (
            str(Path(value).resolve().parent)
            if mode == "script"
            else str(Path.cwd()) if mode == "m" else ""
        )


def execute_launch(launch):
    mode, value, args = launch["mode"], launch["value"], launch["args"]
    launch_path(launch)
    if mode == "m":
        sys.argv = ["-m", *args]
        runpy.run_module(value, run_name="__main__", alter_sys=True)
    elif mode == "script":
        sys.argv = [value, *args]
        filename = str(Path(value).resolve())
        if not Path(filename).is_file() or filename.endswith((".pyc", ".zip", ".pyz")):
            raise ValueError(
                "Provenance auditing supports source scripts; use -m for package/zip entrypoints"
            )
        module = types.ModuleType("__main__")
        module.__file__ = filename
        module.__cached__ = None
        module.__package__ = None
        module.__loader__ = importlib.machinery.SourceFileLoader("__main__", filename)
        module.__dict__["__builtins__"] = __builtins__
        sys.modules["__main__"] = module
        exec(compile(Path(filename).read_bytes(), filename, "exec"), module.__dict__)
    else:
        sys.argv = ["-c" if mode == "c" else value, *args]
        module = types.ModuleType("__main__")
        module.__dict__["__builtins__"] = __builtins__
        if mode == "stdin":
            module.__file__ = "<stdin>"
        sys.modules["__main__"] = module
        code = value if mode == "c" else sys.stdin.read()
        exec(compile(code, "<string>" if mode == "c" else "<stdin>", "exec"), module.__dict__)


def main():
    mode = sys.argv[1]
    if mode == "probe":
        root = sys.argv[2]
        if len(sys.argv) > 3:
            launch_path(json.loads(sys.argv[3]))
        print(json.dumps(interpreter_metadata(root), sort_keys=True))
    elif mode == "audit":
        report, policy, launch = sys.argv[2:5]
        audit = OriginAudit(json.loads(policy), report)
        sys.meta_path.insert(0, audit)
        atexit.register(audit.finish)
        for name, module in list(sys.modules.items()):
            if module is not None and matches(name, audit.policy["modules"]):
                audit.inspect(name, own(module, "__spec__"), module)
        execute_launch(json.loads(launch))
    else:
        raise ValueError("Unknown nanolize runtime helper mode")


if __name__ == "__main__":
    main()


# Below the entry point: a check's traceback through this guard (run as a script) names its lines.
# A check's interpreter is given this file as its -c program (child_command), so the traceback of a check that
# fails names the line of the call just above, of the call in main and of the exec in execute_launch. A comparison
# keeps that stderr and, for an output check, holds it against the baseline's, which another version of this file
# may have captured; the fixed pipeline's golden holds it too. One statement added on a line of its own in
# check_environment moved the three by one in the record of every failed check
# (tests/test_runtime_verification.py pins them). So what is new goes here, or onto a line that is there; a change
# that does move them changes that output and is to be made knowingly. That statement is now on the line of the
# one before it: NANOLIZE_CHECK_SANDBOX is the switch of the process that runs the checks (check_sandbox.SWITCH),
# NANOLIZE_CHECK_SIDE what a check's block is told of its side and directories (check_sandbox.TOLD); neither is a
# check's to see.
import contextlib  # noqa: E402
import contextvars  # noqa: E402

_INHERITED = contextvars.ContextVar("nanolize_inherited_environment", default=None)


def inherited():
    """The environment a child process started from this context inherits: this process's, or
    the one a caller set for its context (a tool called by hand runs its checks in a job worker's,
    see job_debug._as_worker). Per context, so a thread that sets one changes no other thread's
    children, as changing os.environ would; a pool takes it along with ``inheriting``."""
    value = _INHERITED.get()
    return os.environ if value is None else value


@contextlib.contextmanager
def inheriting_environment(values):
    """Children started from this context (see inherited) inherit ``values`` until it ends."""
    token = _INHERITED.set(dict(values))
    try:
        yield
    finally:
        _INHERITED.reset(token)


def inheriting(function):
    """``function``, run in another thread (a pool's) with the environment this context's
    children inherit."""
    values = _INHERITED.get()

    def run(*args, **kwargs):
        token = _INHERITED.set(values)
        try:
            return function(*args, **kwargs)
        finally:
            _INHERITED.reset(token)
    return run


# The variables every check's fingerprint holds, whatever the check declares (environment_fingerprint).
FIXED_NAMES = ("PATH", "PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE", "PYTHONSAFEPATH", "VIRTUAL_ENV",
               "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")


def fixed_variables(check, root):
    """{name: digest} of the values ``check`` runs with under FIXED_NAMES, as its fingerprint states them; a
    name without a value has no entry.

    A fingerprint is one digest over all of a check's values: it says that an environment is not the
    baseline's and nothing of which variable moved. A baseline keeps this record beside the fingerprints
    (verification.environment_variables) and a comparison that differs names the variables whose digests
    differ (verification.environment_difference). The fingerprint itself is left as it was, in its form
    and in what it holds, so a baseline is compared the same by every version of nanolize.

    Only these names. A digest of a short value is found by trying a few values, and one of a list of
    directories by whoever guesses the list, so nothing a check declares itself (its env_allowlist, its
    env: a token) is committed alone. Of these ten, a reader of a baseline or a bundle can therefore learn
    the short ones (a flag, thread counts, the GPUs' numbers), confirm a guessed PATH and see which of the
    ten have a value; before, one digest covered them together, which held only as long as the others could
    not be guessed either. A bundle carries the record as it is, although nothing where it is verified
    verifies these digests (a verification only compares them, to name what differs).
    """
    values = {}
    environment_fingerprint(check, root, values)
    return {name: hashlib.sha256(json.dumps([name, values[name]]).encode()).hexdigest()
            for name in FIXED_NAMES if values[name] is not None}
