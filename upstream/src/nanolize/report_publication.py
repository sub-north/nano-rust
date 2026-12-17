# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish only a generated report's allowlisted bytes to public GitHub Pages.

Hosting uses the owner's existing GitHub CLI login. A report is immutable at its
prefix; other reports and branches are retained. No target source tree is pushed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
import urllib.error
import urllib.request

MANIFEST = "nanolize-report-site.json"
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_SITE_BYTES = 128 * 1024 * 1024
_HASH = re.compile(r"[a-f0-9]{64}")
_ASSETS = {".html", ".css", ".js", ".json", ".csv", ".png", ".svg", ".webp", ".jpg"}


def _relative(value):
    return (isinstance(value, str) and bool(value) and len(value) <= 240
            and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", part)
                    and not part.endswith(".") for part in value.split("/")))


def validate_report_publication(repository, branch="gh-pages", prefix=None):
    """Validate owner-configured hosting without reading credentials or networking."""
    if (not isinstance(repository, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repository)
            or repository.endswith((".git", "."))):
        raise ValueError("Report repository must be GitHub OWNER/NAME")
    if (not _relative(branch) or ".." in branch or "@{" in branch
            or any(part.endswith(".lock") for part in branch.split("/"))):
        raise ValueError("Invalid report publication branch")
    if prefix is not None and not _relative(prefix):
        raise ValueError("Report prefix must be a relative directory without traversal")
    return {"repository": repository, "branch": branch, "prefix": prefix}


def _regular_bytes(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Report assets must be regular files, never symlinks")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Report asset changed into a non-regular file")
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Report asset exceeds the 32 MiB limit")
    return raw


def _snapshot(site_dir):
    root = Path(site_dir).expanduser().absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Report site must be a real directory")
    raw = _regular_bytes(root / MANIFEST)
    try:
        manifest = json.loads(raw)
    except (UnicodeError, ValueError):
        raise ValueError("Invalid report site manifest") from None
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest.get("schema_version") != 1
            or manifest.get("operation") != "report_site" or manifest.get("public_safe") is not True
            or not _relative(manifest.get("report_id")) or "/" in manifest["report_id"]
            or not isinstance(manifest.get("files"), list) or not manifest["files"]):
        raise ValueError("Expected a generated public-safe report site manifest")
    files = {MANIFEST: raw}
    total_bytes = len(raw)
    for item in manifest["files"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid report asset record")
        name, expected = item.get("path"), item.get("sha256")
        if ((name != ".nojekyll" and (not _relative(name) or PurePosixPath(name).suffix not in _ASSETS))
                or name in files
                or not isinstance(expected, str) or not _HASH.fullmatch(expected)):
            raise ValueError("Invalid or duplicate report asset path/hash")
        target = root / name
        if any(parent.is_symlink() for parent in target.parents if parent != root and root in parent.parents):
            raise ValueError("Report asset directories cannot be symlinks")
        content = _regular_bytes(target)
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Report asset changed after generation: " + name)
        total_bytes += len(content)
        if total_bytes > MAX_SITE_BYTES or (name == ".nojekyll" and content):
            raise ValueError("Report site is too large or has an invalid .nojekyll marker")
        files[name] = content
    if "index.html" not in files:
        raise ValueError("Report site requires index.html and must not exceed 128 MiB")
    return manifest, files


def _run(argv, *, cwd=None, input=None, check=True):
    try:
        result = subprocess.run(argv, cwd=cwd, input=input, text=True, capture_output=True,
                                timeout=120, env={**os.environ, "GIT_TERMINAL_PROMPT": "0",
                                                "GH_PROMPT_DISABLED": "1", "GH_HOST": "github.com"})
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("Public report command unavailable or timed out: " + argv[0]) from None
    if check and result.returncode:
        # Provider stderr can include credentials or private user configuration.
        raise RuntimeError("Public report command failed: " + argv[0])
    return result


def _api(endpoint, *, method="GET", data=None, missing=False):
    argv = ["gh", "api", endpoint, "--method", method,
            "-H", "Accept: application/vnd.github+json", "-H", "X-GitHub-Api-Version: 2026-03-10"]
    if data is not None:
        argv.extend(["--input", "-"])
    result = _run(argv, input=json.dumps(data) if data is not None else None, check=False)
    try:
        value = json.loads(result.stdout) if result.stdout.strip() else {}
    except ValueError:
        value = {}
    if result.returncode:
        if missing and isinstance(value, dict) and str(value.get("status")) == "404":
            return None
        raise RuntimeError("GitHub report request failed; check gh login and repository permissions")
    return value


def _git(directory, *args, check=True):
    return _run(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
                 "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                 *args], cwd=directory, check=check)


def _pages_config(pages, branch):
    if pages is not None and (pages.get("source") != {"branch": branch, "path": "/"}
                              or pages.get("build_type", "legacy") != "legacy"):
        raise ValueError("Existing Pages configuration differs; choose a dedicated report repository")


def _verify_url(url, expected):
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    request = urllib.request.Request(url, headers={"User-Agent": "nanolize-report-verifier", "Cache-Control": "no-cache"})
    try:
        with urllib.request.build_opener().open(request, timeout=10) as response:
            return (response.status == 200 and response.url.startswith("https://")
                    and hashlib.sha256(response.read(MAX_FILE_BYTES + 1)).hexdigest() == expected)
    except (OSError, urllib.error.URLError, ValueError):
        return False


def report_publication_status(receipt):
    """Refresh deployment evidence using read-only API and anonymous HTTPS requests.

    ``pending`` and ``failed`` come with a ``reason``: what is still missing, or what went wrong."""
    config = validate_report_publication(receipt.get("repository"), receipt.get("branch"), receipt.get("prefix"))
    if (not config["prefix"] or not re.fullmatch(r"[a-f0-9]{40,64}", str(receipt.get("commit")))
            or not _HASH.fullmatch(str(receipt.get("index_sha256")))):
        raise ValueError("Invalid report publication receipt")
    result = {key: receipt[key] for key in ("schema_version", "operation", "provider", "repository",
              "branch", "prefix", "commit", "report_id", "index_sha256", "manifest_sha256") if key in receipt}
    result["status"] = "pending"
    endpoint = "repos/" + config["repository"]
    repository = _api(endpoint)
    if repository.get("private") is not False:
        result.update(status="failed", reason="report_repository_not_public")
        return result
    pages = _api(endpoint + "/pages", missing=True)
    _pages_config(pages, config["branch"])
    if not pages:
        result["reason"] = "github_pages_not_enabled"
        return result
    base_url = pages.get("html_url", "")
    # An account whose Pages use a domain of its own is told http:// for a new project site, though the
    # site answers over HTTPS. The address is tried over HTTPS either way: the anonymous request decides.
    if isinstance(base_url, str) and base_url[:len("http://")].lower() == "http://":
        base_url = "https://" + base_url[len("http://"):]
    if isinstance(base_url, str) and base_url.startswith("https://"):
        result["expected_url"] = base_url.rstrip("/") + "/" + config["prefix"] + "/"
    build = _api(endpoint + "/pages/builds/latest", missing=True)
    if build and build.get("commit") == receipt["commit"] and build.get("status") == "errored":
        result.update(status="failed", reason="github_pages_build_failed")
    elif "expected_url" not in result:
        result["reason"] = "github_pages_address_unknown"
    elif pages.get("public") is not True:
        result["reason"] = "github_pages_site_not_public"
    elif build and build.get("status") == "errored":
        result["reason"] = "github_pages_latest_build_failed"  # of another commit: this one has not been built
    elif not build or build.get("status") != "built":
        result["reason"] = "github_pages_build_not_finished"
    elif _verify_url(result["expected_url"], receipt["index_sha256"]):
        result.update(status="published", url=result["expected_url"],
                      deployed_commit=build.get("commit"), anonymous_access_verified=True)
    else:
        result["reason"] = "report_not_served_at_expected_url"  # not there yet, or other bytes than were published
    return result


def publish_report_site(site_dir, repository, *, branch="gh-pages", prefix=None, allow_publication=False):
    """Publish an immutable report using explicit owner authorization and gh login.

    Repository creation is public; an existing private repository is refused.
    Pending means the branch was pushed, not that a public URL is already live.
    Repeat the same call or use report_publication_status to finish verification.
    """
    if allow_publication is not True:
        raise PermissionError("Public report hosting requires allow_publication=True")
    config = validate_report_publication(repository, branch, prefix)
    manifest, files = _snapshot(site_dir)
    prefix = config["prefix"] or "reports/" + manifest["report_id"]
    endpoint = "repos/" + repository
    info = _api(endpoint, missing=True)
    if info is None:
        _run(["gh", "repo", "create", repository, "--public"])
        info = _api(endpoint)
    if info.get("private") is not False:
        raise ValueError("Reports require a public repository; existing visibility is never changed")
    pages = _api(endpoint + "/pages", missing=True)
    _pages_config(pages, branch)
    with tempfile.TemporaryDirectory(prefix="nanolize-public-report-") as directory:
        checkout = Path(directory)
        _git(checkout, "init", "-q", "-b", branch)
        _git(checkout, "remote", "add", "origin", "https://github.com/" + repository + ".git")
        found = _git(checkout, "ls-remote", "--exit-code", "--heads", "origin", "refs/heads/" + branch, check=False)
        if found.returncode not in {0, 2}:
            raise RuntimeError("Unable to inspect the public report branch")
        if found.returncode == 0:
            _git(checkout, "fetch", "-q", "--depth=1", "origin", "refs/heads/" + branch)
            _git(checkout, "checkout", "-q", "-B", branch, "FETCH_HEAD")
        target = checkout / prefix
        for part in [target, *target.parents]:
            if part == checkout:
                break
            if part.is_symlink():
                raise ValueError("Remote report prefix cannot traverse a symlink")
        if target.exists():
            # An immutable prefix never overwrites an earlier report or unrelated content.
            existing = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file() or p.is_symlink())
            if existing != sorted(files) or any(_regular_bytes(target / name) != body for name, body in files.items()):
                raise ValueError("Report prefix already contains different content; use a new prefix")
        else:
            target.mkdir(parents=True)
            for name, body in files.items():
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(body)
        nojekyll = checkout / ".nojekyll"
        if nojekyll.exists() and not nojekyll.is_file() or nojekyll.is_symlink():
            raise ValueError("Remote .nojekyll must be a regular file")
        if not nojekyll.exists():
            nojekyll.write_bytes(b"")
        _git(checkout, "add", "--", prefix, ".nojekyll")
        if _git(checkout, "diff", "--cached", "--quiet", check=False).returncode != 0:
            _git(checkout, "-c", "user.name=nanolize", "-c", "user.email=nanolize@localhost", "commit", "-q",
                 "-m", "Publish nanolize report " + manifest["report_id"])
            _git(checkout, "push", "origin", "HEAD:refs/heads/" + branch)
        commit = _git(checkout, "rev-parse", "HEAD").stdout.strip()
    if pages is None:
        _api(endpoint + "/pages", method="POST", data={"build_type": "legacy", "source": {"branch": branch, "path": "/"}})
    receipt = {"schema_version": 1, "operation": "report_publication", "provider": "github-pages",
               "repository": repository, "branch": branch, "prefix": prefix, "commit": commit,
               "report_id": manifest["report_id"], "index_sha256": hashlib.sha256(files["index.html"]).hexdigest(),
               "manifest_sha256": hashlib.sha256(files[MANIFEST]).hexdigest()}
    return report_publication_status(receipt)
