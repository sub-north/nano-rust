# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One frozen tokenizer for source and configuration; never execute the target.

Counts are independent per-file tokenizations of the original decoded bytes.
Incomplete observations are visible subtotals and can never satisfy a budget.
"""
from __future__ import annotations

import base64
import codecs
import hashlib
import io
import os
import re
import tokenize
import types
from functools import lru_cache
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

from .repository import (MAX_MESSAGES, MAX_TOTAL_BYTES, collect_snapshot, is_source,
                         stops_every_reader)
from .verification import LAUNCHER_CONFIG_NAMES, TEST_RUNNER_FILES, declared_ecosystems, verifier_file

TOKENIZER = {
    "library": "tiktoken", "version": "0.12.0", "encoding": "cl100k_base",
    "ranks_sha256": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "text_policy": "raw_decoded_text_per_file", "classification": "source_and_configuration_v2",
    "special_tokens": "ordinary_text", "file_boundaries": "independent_sum",
    "decoding": "python_encoding_cookie_else_utf8_strict",
    "exclusion_policy": "unchanged_original_tests_documentation_launcher_configuration_binary_assets",
}
DOCUMENT_SUFFIXES = {".md", ".rst", ".adoc", ".rstx"}
DOCUMENT_NAMES = {"readme", "license", "licence", "copying", "notice", "changelog", "authors", "contributors"}
# Excluded when unchanged from the original; anything new or changed counts. ``carried`` files are
# the ones the owner has the verifier carry into every candidate byte for byte (the manifest's
# ``carry``): no author writes them, so they are on neither side of the size comparison.
# ``tool_file`` files are source by their suffix at a path where other tools run or obey what
# they find (rewrite.acted_on: a script under .devcontainer): no capability owns such a file and
# no candidate holds an author's, so it is no production source to compare. Only those: a tool's
# file that is configuration by its name (a workflow under .github, .pre-commit-config.yaml) is
# measured as configuration like any other, and one that is documentation is documentation.
# ``verifier_configuration`` files are the test-runner, build and lock files of an ecosystem the tree
# declares (verification.verifier_file: a package.json, a lock file, a tsconfig.json, a vitest.config.ts).
# Every candidate holds the original's, so they count on neither side: one lock file can hold many times
# the tokens of the source, and no author can make it smaller.
FREE_CATEGORIES = {"test", "documentation", "launcher_configuration", "binary_asset", "carried", "tool_file",
                   "verifier_configuration"}
CARRY_SHARE = 0.2  # a file holding this share of the measured tokens is worth carrying (carry_candidates)
# Suffixes of images, fonts, design files, media and compiled objects. On an original such a file
# is left out when it is not text and counted as configuration when it is (an old Illustrator or
# EPS file is PostScript text). Archives, .bin and .dat are not here: they can hold runtime data,
# and runtime data that cannot be decoded must leave the measurement incomplete.
# .wasm is a compiled object like .so: what a compiler made of source that is not in the tree, which no
# author rewrites and no token count measures. (A project's one .wasm, the build of a library it shows
# diagrams with, left the measurement of its original incomplete, and a Submit of it was refused.) Model
# weights and other data a program loads when it runs (.gguf, .safetensors, .onnx, .pt, .npy, .parquet)
# are not here, for the reason archives are not: they are runtime data. Such a file is named by the
# plan (unmeasured_files), and its owner says what becomes of it: carried, or removed.
# Left out is only the original's file as it is: in a candidate a file of these suffixes is free only
# where its bytes are the original's (_category). One that an author adds or changes is read as text,
# and where it is none the candidate's size is incomplete, which no delivery passes with.
BINARY_ASSETS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".icns", ".avif", ".heic",
                 ".pdf", ".ai", ".eps", ".psd", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".wav", ".mp4", ".mov",
                 ".so", ".dylib", ".dll", ".a", ".o", ".pyc", ".pyo", ".wasm"}


# In the package: the encoding's rank file, byte for byte the one tiktoken downloads on first use
# (tokenizer/README.md says where it is from). Its SHA-256 is TOKENIZER["ranks_sha256"].
RANKS = ("tokenizer", TOKENIZER["encoding"] + ".tiktoken")


def _ranks():
    """The ranks of the rank file that ships with nanolize, {token bytes: rank}, once its digest is
    checked. A file that is missing or has other bytes is an error that names it: nothing is
    downloaded in its place and no other vocabulary is used."""
    source = files(__package__).joinpath(*RANKS)
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise RuntimeError("The tokenizer vocabulary that ships with nanolize cannot be read: " + str(source)
                           + " (" + type(exc).__name__ + "). Reinstall nanolize; no fallback tokenizer is allowed.") from exc
    found = hashlib.sha256(data).hexdigest()
    if found != TOKENIZER["ranks_sha256"]:
        raise RuntimeError("The tokenizer vocabulary that ships with nanolize is not the pinned one: " + str(source)
                           + " has SHA-256 " + found + ", expected " + TOKENIZER["ranks_sha256"]
                           + ". Reinstall nanolize; no fallback tokenizer is allowed.")
    return {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in data.splitlines() if line)}


@lru_cache(maxsize=1)
def _tokenizer():
    """The pinned encoder, built with no network and no cache: tiktoken's own definition of the
    encoding (its pattern and special tokens) over the rank file that ships with nanolize (_ranks).

    tiktoken.get_encoding would download that file on first use and keep it in a cache directory
    named by an environment variable. So tiktoken's constructor of the encoding is run with our
    ranks where it calls its loader: in a copy of its globals, so that neither tiktoken nor the
    environment of this process changes and nothing reads or writes that cache. The constructor
    must ask for exactly one rank file, with the digest that is pinned here."""
    try:
        import tiktoken
        from tiktoken_ext import openai_public
        if version("tiktoken") != TOKENIZER["version"]:
            raise RuntimeError("Code-size measurement requires tiktoken==0.12.0")
        constructor, ranks, asked = openai_public.ENCODING_CONSTRUCTORS[TOKENIZER["encoding"]], _ranks(), []

        def shipped(source, expected_hash=None):
            asked.append(expected_hash)
            return ranks

        definition = types.FunctionType(constructor.__code__, {**constructor.__globals__, "load_tiktoken_bpe": shipped},
                                        constructor.__name__, constructor.__defaults__, constructor.__closure__)()
        if asked != [TOKENIZER["ranks_sha256"]]:
            raise RuntimeError("tiktoken's " + TOKENIZER["encoding"] + " does not load the one pinned rank file; "
                               "code-size measurement requires tiktoken==0.12.0")
        return tiktoken.Encoding(**definition)
    except (ImportError, OSError, ValueError, LookupError, AttributeError, TypeError) as exc:
        raise RuntimeError("Cannot load the pinned code-size tokenizer; install tiktoken==0.12.0. "
                           "No fallback tokenizer is allowed.") from exc


def _category(name, snapshot, original, declared=()):
    """The category of the file ``name`` of ``snapshot``. ``declared``: the ecosystems the
    snapshot's tree declares (verification.declared_ecosystems), which a caller that asks for
    many files works out once."""
    from .capabilities import _test_file
    path = Path(name)
    if original is not None:
        old = original["excluded_files"].get(name, {})
        if old.get("category") in FREE_CATEGORIES and old.get("sha256") == snapshot["files"][name]["sha256"]:
            return old["category"]
        # Only unchanged frozen exclusions remain free. A rewritten JSON table
        # must not disappear by moving into README.md, tests/, or image.png.
        return "source" if is_source(name, snapshot["files"].get(name)) else "configuration"
    if _test_file(name, snapshot):
        return "test"
    if path.name in LAUNCHER_CONFIG_NAMES:
        # Check orchestration (noxfile.py, Makefile, tox.ini), not production code.
        return "launcher_configuration"
    if verifier_file(name, declared) and path.name not in TEST_RUNNER_FILES:
        # A dedicated pytest file is counted as it always was; these are another ecosystem's.
        return "verifier_configuration"
    if is_source(name, snapshot["files"].get(name)):
        from .rewrite import acted_on
        # What would be production source, at a path where other tools run or obey it: no part of the
        # production inventory (capabilities._source_inventory), so no part of the size either.
        return "tool_file" if acted_on(name) else "source"
    if (path.suffix.lower() in DOCUMENT_SUFFIXES
            or path.suffix.lower() in {"", ".txt"} and path.stem.lower() in DOCUMENT_NAMES):
        return "documentation"
    if path.suffix.lower() in BINARY_ASSETS:
        return "binary_asset"
    # Unknown text and extensionless files count, including JSON serialized into
    # .txt/.lock/custom data files. Undecodable runtime data fails closed.
    return "configuration"


def _hashed_text(stream, prefix, size, keep):
    """Read an open file block by block, as a snapshot reads a file it only hashes
    (repository.MAX_TOTAL_BYTES: one that is neither source, a test nor a dependency file):
    ``(bytes read, sha256, why it is no text, its bytes)``.

    The sha256 is the snapshot's fingerprint of the bytes after ``prefix`` (a link's text). What
    says that the file is no text is the error that decoding the whole file would have raised: a
    UnicodeDecodeError where it is no UTF-8, else a UnicodeError where it holds a NUL, else None.
    The bytes are returned only of a file that is text and that the caller wants to ``keep``:
    a video is never held whole to learn that it is no text, and neither is a text that will not
    be counted. Reading stops once more than ``size`` bytes came, which says that the file grew."""
    digest, decoder = hashlib.sha256(prefix), codecs.getincrementaldecoder("utf-8")("strict")
    read, null, undecodable, kept = 0, False, None, []

    def decoded(data, final=False):
        try:
            decoder.decode(data, final)
        except UnicodeDecodeError as error:
            # The same error without the bytes it was raised for, which it would keep alive.
            return UnicodeDecodeError(error.encoding, b"", 0, 0, error.reason)

    while read <= size:
        block = stream.read(1024 * 1024)
        if not block:
            break
        read += len(block)
        digest.update(block)
        if undecodable is None:
            undecodable = decoded(block)
            null = null or b"\0" in block
        if keep and undecodable is None and not null:
            kept.append(block)
        else:
            kept = []
    if undecodable is None:
        undecodable = decoded(b"", True)
    if undecodable is not None or null:
        return read, digest.hexdigest(), undecodable or UnicodeError("binary content"), b""
    return read, digest.hexdigest(), None, b"".join(kept)


def _count(value):
    return type(value) is int and value >= 0


def validate_measurement(value, *, snapshot=None):
    if (not isinstance(value, dict) or value.get("schema_version") != 1
            or value.get("metric") != "tokens" or value.get("tokenizer") != TOKENIZER
            or type(value.get("complete")) is not bool
            or not isinstance(value.get("inventory"), dict) or not isinstance(value.get("excluded_files"), dict)
            or not isinstance(value.get("warnings"), list)):
        raise ValueError("Missing or changed frozen source/configuration token policy")
    totals = {"source": 0, "configuration": 0}
    for name, entry in value["inventory"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts or entry.get("category") not in totals:
            raise ValueError("Invalid token inventory path/category")
        if not all(_count(entry.get(key)) for key in ("tokens", "lines", "bytes")):
            raise ValueError("Invalid token inventory count")
        if not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("Missing token inventory source digest")
        totals[entry["category"]] += entry["tokens"]
    if (not all(_count(value.get(key)) for key in ("source_tokens", "configuration_tokens", "total_tokens"))
            or value.get("source_tokens") != totals["source"] or value.get("configuration_tokens") != totals["configuration"]
            or value.get("total_tokens") != sum(totals.values())):
        raise ValueError("Token inventory totals do not match frozen file observations")
    if value["complete"] and value["warnings"]:
        raise ValueError("Incomplete token observations cannot claim completeness")
    for name, entry in value["excluded_files"].items():
        path = Path(name)
        if (path.is_absolute() or ".." in path.parts or not path.parts
                or entry.get("category") not in FREE_CATEGORIES | {"unmeasured"}
                or not _count(entry.get("bytes")) or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                or entry["category"] == "unmeasured" and value["complete"]):
            raise ValueError("Invalid excluded or unmeasured token file")
    if snapshot is not None:
        observed = {**value["inventory"], **value["excluded_files"]}
        if set(value["inventory"]) & set(value["excluded_files"]) or set(observed) != set(snapshot["files"]):
            raise ValueError("Token inventory does not cover the frozen repository snapshot")
        if any(entry.get("sha256") != snapshot["files"][name]["sha256"] for name, entry in observed.items()):
            raise ValueError("Token inventory file digest differs from the frozen snapshot")
        if any(entry["bytes"] != snapshot["files"][name]["size"] for name, entry in observed.items()):
            raise ValueError("Token inventory file size differs from the frozen snapshot")
        declared = declared_ecosystems(snapshot["files"])
        for name, entry in value["excluded_files"].items():
            # ``carried`` is the owner's choice (the manifest's carry list), not a property of the file.
            if entry["category"] not in {"unmeasured", "carried"} and entry["category"] != _category(
                    name, snapshot, None, declared):
                raise ValueError("Token inventory changes the frozen file classification")
        for name, entry in value["inventory"].items():
            expected = "source" if is_source(name, snapshot["files"].get(name)) else "configuration"
            if entry["category"] != expected:
                raise ValueError("Token inventory changes source/configuration classification")
        if value["complete"] and stops_every_reader(snapshot):
            raise ValueError("Incomplete repository cannot claim complete token measurement")
    return value


def carried_files(measurement):
    """The files a measurement of an original left out as carried, sorted."""
    return sorted(name for name, entry in (measurement or {}).get("excluded_files", {}).items()
                  if entry.get("category") == "carried")


def carried_tokens(root, measurement, only=None, each=False):
    """What the carried files of a measured original hold, for a reader who asks how much the size
    comparison leaves out (``only``: of these files alone, for a reader who asks about those a
    selection carries; ``each``: with ``by_file``, the tokens of every counted file by its path,
    for a reader who counts them by reason): ``{"tokens": n, "files": k}``,
    the tokens of the ``k`` carried files that
    are text and are in ``root`` as they were measured (by their hash; the original's root, or a
    candidate's, where the verifier put them unchanged). A measurement records a carried file
    unread, so this is counted apart and is no part of it: a file that is not text, is missing or
    differs counts nothing, and neither does text beyond what a measurement holds of files that
    are no Python source (repository.MAX_TOTAL_BYTES in all, in the order of the paths: such a
    file is read block by block and never held whole). None when nothing is carried or no
    tokenizer is here."""
    carried = {name: entry for name, entry in ((measurement or {}).get("excluded_files") or {}).items()
               if isinstance(entry, dict) and entry.get("category") == "carried"
               and (only is None or name in only)}
    if not carried:
        return None
    try:
        encoder = _tokenizer()
    except RuntimeError:
        return None
    root, tokens, files, room, by_file = Path(root), 0, 0, MAX_TOTAL_BYTES, {}
    for name, entry in sorted(carried.items()):
        try:
            target = root / name
            if target.is_symlink() or not target.resolve(strict=True).is_relative_to(root.resolve()):
                continue
            if Path(name).suffix.lower() in {".py", ".pyi"}:
                data = target.read_bytes()
                if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                    continue
                text = data.decode(tokenize.detect_encoding(io.BytesIO(data).readline)[0])
                if "\0" in text:
                    continue
            else:
                # What is carried is often what could not be measured or is large (a checkpoint, a data
                # table): read block by block, and held whole only where it is text, of which this count
                # holds as much in all as a measurement does (measure_code_size). A text beyond that
                # counts nothing.
                size = entry.get("bytes")
                if not _count(size):
                    continue
                with target.open("rb") as stream:
                    read, found, binary, data = _hashed_text(stream, b"", size, size <= room)
                if read != size or found != entry.get("sha256") or binary is not None or len(data) != read:
                    continue
                room -= read
                text = data.decode("utf-8")
            by_file[name] = len(encoder.encode_ordinary(text))
            tokens += by_file[name]
            files += 1
        except (OSError, UnicodeError, SyntaxError, ValueError, LookupError):
            continue
    return {"tokens": tokens, "files": files, **({"by_file": by_file} if each else {})}


MAX_UNMEASURED = 20  # the files an answer names of those whose size cannot be measured (unmeasured_files)


def _unmeasured(entry):
    """What a measurement holds of a file whose size cannot be measured (``entry``: the snapshot's),
    with ``link`` where the snapshot holds it as a symbolic link: what it is told to do with such a
    file (carry it) cannot be done with a link (capabilities._carried_in), and whoever names the
    file to its owner has to say so."""
    return {"category": "unmeasured", "sha256": entry["sha256"], "bytes": entry["size"],
            **({"link": True} if "symlink_target" in entry else {})}


LINK_WAY_OUT = ("a symbolic link cannot be carried, and carrying the file it points at does not clear it (the link is "
                "read as a file of its own): it is the owner's to replace by that file, which can then be carried, "
                "or to remove from the reviewed tree")


def unmeasured_refusal(measurement):
    """The sentence a Submit is refused with for an original that holds files nobody can measure
    (``measurement``: a plan's size_measurement), or None where it holds none: the first five by
    size, how many more, and the two ways out; and, where some of them are symbolic links, which
    (the first three), since the first way out is closed to a link. A job of such an original
    would run its authors and its comparisons and end with its size unverified."""
    found = [item for item in carry_candidates(measurement) if item["reason"] == "unmeasured"]
    unmeasured, links = [item["path"] for item in found], [item["path"] for item in found if item.get("link")]
    if not unmeasured:
        return None
    return ("The size of these files of the original cannot be measured (they are not text, or "
            "hold more text than a measurement reads), so no "
            "candidate's size could be compared with it: " + ", ".join(unmeasured[:5])
            + ("" if len(unmeasured) <= 5 else " and " + str(len(unmeasured) - 5) + " more")
            + ". Name them in carry to have them carried into every candidate unchanged and "
              "uncounted, or remove them from the reviewed tree."
            + ("" if not links else " Of them, " + ", ".join(links[:3])
               + ("" if len(links) <= 3 else " and " + str(len(links) - 3) + " more")
               + (" is a symbolic link: " if len(links) == 1 else " are symbolic links: ") + LINK_WAY_OUT + "."))


def unmeasured_files(measurement, most=MAX_UNMEASURED):
    """What the answer of a plan says of the original's files whose size cannot be measured, or None
    where there is none: how many (``count``) and how large together (``bytes``), the first ``most``
    of them, the largest first, each with its ``path`` and ``bytes`` (``files``; ``more`` says how
    many the list leaves out), what follows from them (``consequence``) and what the host does
    (``ways_out``, the two the Submit's refusal names). A file that is a symbolic link says
    ``link``, and the ways out then end with what clears a link, which the first one does not: a
    host that carried every listed path was refused by the plan for the link, and had no word of
    what to do next.

    Before, a plan said of such a file one warning in the measurement's words ("Token measurement
    unavailable for ...: UnicodeDecodeError") and nothing of what it costs: the file was named as
    a reason only when the review was up and its Submit was refused, and the correction (the
    manifest's carry) ends that review."""
    found = [item for item in carry_candidates(measurement) if item["reason"] == "unmeasured"]
    if not found:
        return None
    return {"count": len(found), "bytes": sum(item["bytes"] for item in found),
            "files": [{"path": item["path"], "bytes": item["bytes"], **({"link": True} if item.get("link") else {})}
                      for item in found[:most]],
            **({"more": len(found) - most} if len(found) > most else {}),
            "consequence": "A Submit of a review of this plan is refused while these files are in it: they are not "
                           "text, or hold more text than a measurement reads, so the original's size is not known "
                           "and no candidate's size could be compared with it.",
            "ways_out": ["Name them in the manifest's carry list and plan again: a carried file is put into every "
                         "candidate unchanged and counted on neither side.",
                         "Or remove them from the reviewed tree, where the project does not need them.",
                         *(["A file marked link is not named in carry: " + LINK_WAY_OUT + "."]
                           if any(item.get("link") for item in found) else [])]}


def carry_candidates(measurement, share=CARRY_SHARE):
    """Files of a measured original its owner may want carried rather than rewritten: the ones that
    could not be measured (no candidate can meet a size comparison with them), and counted files
    that are not source and hold ``share`` of the measured tokens or more (one data file then
    decides the size result). Each: path, reason, bytes and, when measured, tokens."""
    total = measurement.get("total_tokens") or 0
    found = [{"path": name, "reason": "unmeasured", "bytes": entry["bytes"], **({"link": True} if entry.get("link") else {})}
             for name, entry in measurement.get("excluded_files", {}).items() if entry.get("category") == "unmeasured"]
    found += [{"path": name, "reason": "large_share", "bytes": entry["bytes"], "tokens": entry["tokens"],
               "share_percent": round(100 * entry["tokens"] / total, 1)}
              for name, entry in measurement.get("inventory", {}).items()
              if entry["category"] == "configuration" and total and entry["tokens"] >= share * total]
    return sorted(found, key=lambda item: (-item["bytes"], item["path"]))


def measure_code_size(path, *, snapshot=None, original=None, carried=None):
    """Measure source plus all non-document text resources with one fixed policy.

    Candidate calls pass ``original`` to exclude only unchanged frozen tests,
    documentation, launcher configuration, binary assets, carried files and source files that other
    tools run or obey (which a candidate holds only as the original's). New or changed text is
    counted regardless of its filename; unsupported new binary resources make the count incomplete.
    ``carried`` (measuring an original) names the files its owner has carried into every candidate:
    they are recorded as such and neither read nor counted, whatever they hold.

    A file that the snapshot only hashed (one that is neither source, a test nor a dependency
    file, which counts nothing against the snapshot's byte limit) is read here as it was there,
    block by block (_hashed_text), and held whole only where it is text that is counted. Of such
    text a measurement holds repository.MAX_TOTAL_BYTES in all, in the order of the paths, which
    is the bound the snapshot gave every reader before those files were exempted from it; a text
    file beyond that is unmeasured, said by its name, like a file that is no text.
    """
    root = Path(path).resolve(strict=True)
    snapshot = collect_snapshot(root) if snapshot is None else snapshot
    if Path(snapshot["root"]).resolve() != root:
        raise ValueError("Token snapshot belongs to another repository")
    if original is not None:
        validate_measurement(original)
    encoder = _tokenizer()
    inventory, excluded = {}, {}
    # A count is a subtotal where the tree was not listed or not read as it is. Two findings about one
    # file say nothing of bytes to count (repository.SELECTABLE): a Python file that does not parse was
    # read and is counted, and a link that leads nowhere holds none.
    warnings = [finding["message"] for finding in stops_every_reader(snapshot)][:MAX_MESSAGES]
    carried = set(carried or ()) if original is None else set()
    declared = declared_ecosystems(snapshot["files"])
    room = MAX_TOTAL_BYTES  # of the text held whole of files the snapshot only hashed
    for name, entry in sorted(snapshot["files"].items()):
        if name in carried:
            excluded[name] = {"category": "carried", "sha256": entry["sha256"], "bytes": entry["size"]}
            continue
        category = _category(name, snapshot, original, declared)
        binary_candidate = category == "binary_asset" and original is None
        if category not in {"source", "configuration"} and not binary_candidate:
            excluded[name] = {"category": category, "sha256": entry["sha256"], "bytes": entry["size"]}
            continue
        target = root / name
        try:
            if not target.resolve(strict=True).is_relative_to(root):
                raise ValueError("outside repository")
            link, binary = b"", None
            if "symlink_target" in entry:
                if not target.is_symlink() or os.readlink(target) != entry["symlink_target"]:
                    raise ValueError("changed symbolic link")
                link = b"symlink\0" + os.fsencode(entry["symlink_target"]) + b"\0"
            if entry.get("directory") is True and target.is_dir():
                # A link to a directory, which the snapshot holds as its link text (collect_snapshot): the
                # entry has no bytes of its own, and the files it leads to are measured where they are.
                data, read, found = b"", 0, hashlib.sha256(link).hexdigest()
            elif entry.get("kind") == "other" and Path(name).suffix.lower() not in {".py", ".pyi"}:
                # A file the snapshot only hashed, which may be of any size: read the same way.
                with target.open("rb") as stream:
                    read, found, binary, data = _hashed_text(stream, link, entry["size"], entry["size"] <= room)
            else:
                with target.open("rb") as stream:
                    data = stream.read(entry["size"] + 1)
                read, found = len(data), hashlib.sha256(link + data).hexdigest()
            if read > entry["size"]:
                raise ValueError("file grew since the snapshot")
            if found != entry["sha256"]:
                raise ValueError("changed during measurement")
            if binary is None and len(data) != read:
                # Text, and more of it than this measurement still holds: not read into memory, not counted.
                warnings.append("Token measurement unavailable for " + name + ": more text than a measurement "
                                "holds of files that are neither source, tests nor dependency files ("
                                + str(MAX_TOTAL_BYTES) + " bytes in all)")
                excluded[name] = _unmeasured(entry)
                continue
            encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0] if Path(name).suffix.lower() in {".py", ".pyi"} else "utf-8"
            try:
                if binary is not None:
                    raise binary
                text = data.decode(encoding)
                if "\0" in text:
                    raise UnicodeError("binary content")
            except UnicodeError:
                if not binary_candidate:
                    raise
                excluded[name] = {"category": "binary_asset", "sha256": entry["sha256"], "bytes": entry["size"]}
                continue
            if binary_candidate:
                category = "configuration"
            if entry.get("kind") == "other":
                room -= len(data)
            tokens = len(encoder.encode_ordinary(text))
        except (OSError, UnicodeError, SyntaxError, ValueError, LookupError) as exc:
            warnings.append("Token measurement unavailable for " + name + ": " + type(exc).__name__)
            # Explicit unmeasured exclusion preserves file coverage without
            # pretending an unreadable resource has zero measured tokens.
            excluded[name] = _unmeasured(entry)
            continue
        inventory[name] = {"category": category, "tokens": tokens, "lines": len(data.splitlines()),
                           "sha256": entry["sha256"], "bytes": len(data)}
    source = sum(entry["tokens"] for entry in inventory.values() if entry["category"] == "source")
    configuration = sum(entry["tokens"] for entry in inventory.values() if entry["category"] == "configuration")
    result = {"schema_version": 1, "metric": "tokens", "tokenizer": dict(TOKENIZER), "inventory": inventory,
              "excluded_files": excluded, "source_tokens": source, "configuration_tokens": configuration,
              "total_tokens": source + configuration, "complete": not warnings,
              "warnings": warnings, "incomplete_counts_are_observed_subtotals": True}
    return validate_measurement(result, snapshot=snapshot)
