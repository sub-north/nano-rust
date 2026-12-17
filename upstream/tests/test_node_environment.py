# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Node environment: what the project asks is read as data, a Node that satisfies it is found or
fetched and held to its release's digest, and the lock file is installed once, outside the repository."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import node_environment as ne
from nanolize import test_environment as te

LINUX = {"file": "linux-x64", "archive": "linux-x64"}
# Stands in for a Node: it answers its version and nothing else.
NODE = '#!/bin/sh\nif [ "$1" = "--version" ]; then echo v%s; exit 0; fi\nexit 0\n'
# Stands in for npm (no network): it answers its version, appends what it was asked and where to the file
# asked.txt of its installation, and leaves what an installation leaves: the root's node_modules and one in each
# workspace that holds a package.json.
NPM = '''#!/bin/sh
if [ "$1" = "--version" ]; then echo 10.8.2; exit 0; fi
echo "$PWD: $*" >> "%s"
echo "added 1 package in 1s"
%s
mkdir -p node_modules/dep && echo "module.exports = 1" > node_modules/dep/index.js
echo "$npm_config_cache" > node_modules/cache.txt
for directory in packages/*; do
  if [ -f "$directory/package.json" ]; then mkdir -p "$directory/node_modules/own"; fi
done
'''


def in_process(output, identifier, env):
    """Stands in for the detached worker: the preparation runs in the test's process."""
    te._work(output, identifier)


def installation(directory, version="20.18.1", npm_fails=False):
    """A directory that looks like a Node installation, with the stand-ins above; its node's path."""
    (directory / "bin").mkdir(parents=True)
    for name, text in (("node", NODE % version), ("npm", NPM % (
            directory / "bin" / "asked.txt", "echo 'npm error code E404'; exit 1" if npm_fails else ""))):
        (directory / "bin" / name).write_text(text)
        os.chmod(directory / "bin" / name, 0o755)
    return str(directory / "bin" / "node")


class RangeTests(unittest.TestCase):
    def test_a_range_is_read_as_engines_writes_it(self):
        for spec, version, expected in (
                (">=18", (18, 0, 0), True), (">=18", (17, 9, 9), False), (">=18.12.0", (18, 11, 0), False),
                (">18", (18, 5, 0), False), (">18", (19, 0, 0), True), ("<=20", (20, 9, 1), True),
                ("<20", (20, 0, 0), False), ("^20.1.0", (20, 9, 0), True), ("^20.1.0", (21, 0, 0), False),
                ("^0.2.3", (0, 2, 9), True), ("^0.2.3", (0, 3, 0), False), ("~18.2", (18, 2, 7), True),
                ("~18.2", (18, 3, 0), False), ("20.x", (20, 4, 1), True), ("20", (21, 0, 0), False),
                ("v20.11.0", (20, 11, 0), True), ("v20.11.0", (20, 11, 1), False), ("*", (9, 0, 0), True),
                (">=18 <21", (20, 1, 0), True), (">=18 <21", (21, 0, 0), False), (">= 18", (18, 1, 0), True),
                ("^18 || ^20", (20, 3, 0), True), ("^18 || ^20", (19, 0, 0), False), ("18 - 20", (20, 9, 0), True),
                ("18 - 20", (21, 0, 0), False),
                # What is not read is not a verdict: a tag, a pre-release, no range at all.
                ("lts/*", (20, 0, 0), None), ("", (20, 0, 0), None), (None, (20, 0, 0), None),
                # A range of which a part is not read is no verdict, whatever its other parts allow.
                ("^18 || latest", (18, 1, 0), None), ("^18 || latest", (20, 0, 0), None), (">=18 || garbage", (20, 0, 0), None),
                # A pre-release or build part of a comparator changes nothing against a release.
                (">=20.0.0-rc.1", (20, 0, 0), True), ("^18 || >=99.0.0-pre", (20, 0, 0), False),
                ("<20.0.0-beta.2", (19, 9, 0), True), ("<20.0.0-beta.2", (20, 0, 0), False)):
            with self.subTest(spec=spec, version=version):
                self.assertIs(ne.satisfies(version, spec), expected)

    def test_a_node_that_is_there_is_held_to_engines_and_to_the_major_line_of_a_version_file(self):
        asked = {"engines": ">=18", "version_file": {"name": ".nvmrc", "value": "v20.11.0"}}
        self.assertEqual(ne.node_check((20, 18, 1), asked), {"engines": "satisfied", "version_file": "same_major"})
        self.assertEqual(ne.node_check((20, 11, 0), asked)["version_file"], "exact")
        self.assertTrue(ne.acceptable((20, 18, 1), asked))
        self.assertFalse(ne.acceptable((22, 1, 0), asked))  # another major line than the file names
        self.assertFalse(ne.acceptable((16, 0, 0), {"engines": ">=18", "version_file": None}))
        # A request that is not read excludes nothing, and says that it was not verified.
        loose = {"engines": "latest", "version_file": {"name": ".nvmrc", "value": "lts/*"}}
        self.assertEqual(ne.node_check((12, 0, 0), loose), {"engines": "unverified", "version_file": "unverified"})
        self.assertTrue(ne.acceptable((12, 0, 0), loose))
        self.assertEqual(ne.node_check((12, 0, 0), {"engines": None, "version_file": None}),
                         {"engines": "not_stated", "version_file": "not_stated"})

    def test_a_range_too_long_to_read_is_unverified_and_not_judged_by_its_beginning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "package.json").write_text(json.dumps({"engines": {"node": ">=16" + " " * 300 + "<17"}}))
            asked = ne.read_project(root, held=[])["node_asked"]
        self.assertLess(len(asked["engines"]), 210)
        self.assertEqual(ne.node_check((20, 0, 0), asked)["engines"], "unverified")  # before: "satisfied", by ">=16"


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text if isinstance(text, str) else json.dumps(text))

    def test_the_package_manager_the_lock_file_and_the_node_asked_for_are_read_as_data(self):
        self.write({"package.json": {"name": "demo", "engines": {"node": ">=20"}, "scripts": {"test": "vitest run"}},
                    "package-lock.json": {"lockfileVersion": 3}, ".nvmrc": "v20.11.0\n",
                    ".npmrc": "legacy-peer-deps=true\n//registry.example/:_authToken=secret-token\n; a comment\n"})
        project = ne.read_project(self.root, held=["package.json"])
        self.assertEqual((project["name"], project["package_manager"], project["lock_file"]),
                         ("demo", "npm", "package-lock.json"))
        self.assertEqual(project["node_asked"], {"engines": ">=20", "version_file": {"name": ".nvmrc", "value": "v20.11.0"}})
        # Of .npmrc one setting is applied; of the others the key alone is named, never a value.
        self.assertEqual(project["npmrc"], {"applied": {"legacy-peer-deps": True},
                                           "not_applied": ["//registry.example/:_authToken"]})
        self.assertNotIn("secret-token", json.dumps(project))

    def test_package_manager_names_the_manager_before_the_lock_file_does(self):
        self.write({"package.json": {"packageManager": "pnpm@9.1.0"}, "pnpm-lock.yaml": "lockfileVersion: '9.0'\n",
                    "package-lock.json": {}})
        project = ne.read_project(self.root, held=[])
        self.assertEqual((project["package_manager"], project["lock_file"], project["other_lock_files"]),
                         ("pnpm", "pnpm-lock.yaml", ["package-lock.json"]))
        self.write({"package.json": {"packageManager": "yarn@4.1.0"}, "yarn.lock": ""})
        self.assertTrue(ne.read_project(self.root, held=[])["modern_yarn"])
        self.write({"package.json": {"packageManager": "yarn@1.22.19"}})
        self.assertFalse(ne.read_project(self.root, held=[])["modern_yarn"])

    def test_a_project_without_a_lock_file_is_npms_and_says_that_it_has_none(self):
        self.write({"package.json": {"name": "demo"}})
        project = ne.read_project(self.root, held=[])
        self.assertEqual((project["package_manager"], project["lock_file"]), ("npm", None))

    def test_what_there_is_nothing_to_install_from_is_refused_with_the_reason(self):
        with self.assertRaisesRegex(ValueError, "there is none"):
            ne.read_project(self.root, held=[])
        self.write({"package.json": "{ not json"})
        with self.assertRaisesRegex(ValueError, "does not parse as JSON"):
            ne.read_project(self.root, held=[])
        self.write({"package.json": {"name": "demo"}, "bun.lockb": "binary"})
        with self.assertRaisesRegex(ValueError, "bun, which this version does not run"):
            ne.read_project(self.root, held=[])

    def test_a_file_of_the_project_that_is_a_link_or_nested_too_deep_is_refused_with_the_reason(self):
        self.write({"real.json": {"name": "demo"}, "real-lock.json": {"lockfileVersion": 3}})
        os.symlink("real.json", self.root / "package.json")
        with self.assertRaisesRegex(ValueError, "package.json is a symbolic link"):
            ne.read_project(self.root, held=[])
        (self.root / "package.json").unlink()
        self.write({"package.json": {"name": "demo", "workspaces": ["packages/*"]}})
        os.symlink("real-lock.json", self.root / "package-lock.json")
        with self.assertRaisesRegex(ValueError, "package-lock.json is a symbolic link"):
            ne.read_project(self.root, held=[])
        (self.root / "package-lock.json").unlink()
        (self.root / "packages" / "a").mkdir(parents=True)
        os.symlink("../../real.json", self.root / "packages" / "a" / "package.json")
        with self.assertRaisesRegex(ValueError, "packages/a/package.json is a symbolic link"):
            ne.read_project(self.root, held=["packages/a/package.json"])
        # Nested deeper than the parser goes: before, a RecursionError out of the call.
        self.write({"package.json": "[" * 100000 + "]" * 100000})
        with self.assertRaisesRegex(ValueError, "does not parse as JSON"):
            ne.read_project(self.root, held=[])

    def test_a_pattern_or_a_local_dependency_that_leaves_the_repository_is_refused(self):
        for manifest, why in (
                ({"workspaces": ["packages/*", "../../outside"]}, "workspace pattern '../../outside' leaves"),
                ({"workspaces": {"packages": ["/etc"]}}, "workspace pattern '/etc' leaves"),
                ({"workspaces": ["!../x"]}, "leaves the repository"),
                ({"dependencies": {"a": "file:../a1"}}, "dependency a of package.json is a local path that leaves"),
                ({"devDependencies": {"a": "link:/abs/path"}}, "local path that leaves"),
                ({"dependencies": {"a": "file:./vendor/a.tgz"}}, "no directory of the repository with a package.json"),
                ({"dependencies": {"a": "file:vendor/missing"}}, "no directory of the repository with a package.json")):
            with self.subTest(manifest=manifest):
                self.write({"package.json": manifest, "vendor/a.tgz": "archive"})
                with self.assertRaisesRegex(ValueError, why):
                    ne.read_project(self.root, held=[])
        self.write({"package.json": {"name": "demo"}, "package-lock.json": {"lockfileVersion": 3, "packages": {
            "node_modules/out": {"resolved": "../../outside", "link": True}}}})
        with self.assertRaisesRegex(ValueError, "lock file gives for the package node_modules/out is a local path that leaves"):
            ne.read_project(self.root, held=[])

    def test_a_local_path_is_read_in_every_form_and_placed_from_the_file_that_names_it(self):
        self.write({"packages/a/package.json": {"name": "a", "dependencies": {"b": "file:../b"}},
                    "packages/b/package.json": {"name": "b"}, "libs/q/package.json": {"name": "q"}})
        held = ["packages/a/package.json", "packages/b/package.json"]
        # A workspace's own path to its neighbour stays inside (before: refused as leaving the repository).
        self.write({"package.json": {"workspaces": ["packages/*"], "dependencies": {"q": "./libs/q"}}})
        self.assertEqual(ne.read_project(self.root, held=held)["sources"]["local"], ["libs/q", "packages/b"])
        for manifest, why in (
                ({"dependencies": {"x": "../outside"}}, "dependency x of package.json is a local path that leaves"),
                ({"dependencies": {"x": "/abs/outside"}}, "leaves the repository"),
                ({"dependencies": {"x": "~/outside"}}, "leaves the repository"),
                ({"dependencies": {"x": "portal:../outside"}}, "leaves the repository"),
                ({"peerDependencies": {"x": "link:../outside"}}, "leaves the repository"),
                ({"overrides": {"x": "file:../outside"}}, "leaves the repository"),
                ({"overrides": {"a": {"b": {".": "1.0.0", "c": "link:/abs"}}}}, "dependency c of package.json is a local path that leaves"),
                ({"resolutions": {"x": "portal:../../outside"}}, "leaves the repository"),
                ({"pnpm": {"overrides": {"x": "link:../outside"}}}, "leaves the repository"),
                ({"dependencies": {"x": "./libs/missing"}}, "no directory of the repository with a package.json")):
            with self.subTest(manifest=manifest), self.assertRaisesRegex(ValueError, why):
                self.write({"package.json": manifest})
                ne.read_project(self.root, held=[])
        # A range of versions that begins with a tilde is no path of the home directory (before, "~5.4.5"
        # refused the whole project); the home directory itself still is one.
        self.write({"package.json": {"dependencies": {"typescript": "~5.4.5", "left-pad": "~1"}}})
        self.assertEqual(ne.read_project(self.root, held=[])["sources"]["local"], [])
        self.write({"package.json": {"dependencies": {"x": "~"}}})
        with self.assertRaisesRegex(ValueError, "leaves the repository"):
            ne.read_project(self.root, held=[])
        # pnpm 10 reads overrides in its workspace file: read like a package.json's, or refused where they
        # cannot be read as a name and a plain value a line (before: accepted unread).
        self.write({"package.json": {"name": "demo"}})
        for text, why in (("overrides:\n  q: link:../outside\n", "leaves the repository"),
                          ("packages:\n  - 'packages/*'\noverrides:\n  'q': \"file:/abs/q\"  # pinned\n", "leaves the repository"),
                          ("overrides:\n  q:\n    nested: 1.0.0\n", "not a name and a plain value on one line"),
                          ("overrides: {q: 'link:../outside'}\n", "not one entry a line")):
            with self.subTest(overrides=text), self.assertRaisesRegex(ValueError, why):
                self.write({"pnpm-workspace.yaml": text})
                ne.read_project(self.root, held=[])
        self.write({"pnpm-workspace.yaml": "overrides:\n  q: ^1.2.3\n  '@scope/x': 'npm:other@2'\n  local: link:libs/q  # inside\ncatalog:\n  z: link:../not-an-override\n"})
        self.assertEqual(ne.read_project(self.root, held=[])["sources"]["local"], ["libs/q"])
        (self.root / "pnpm-workspace.yaml").unlink()
        # A lock file that is not npm's: a local path is placed where the file says from where, and refused
        # where it leaves or cannot be placed.
        workspace = {"package.json": {"name": "demo", "workspaces": ["packages/*"]}}
        inside = "importers:\n  .:\n    dependencies:\n      q:\n        version: link:libs/q\n  packages/a:\n    dependencies:\n      b:\n        specifier: workspace:*\n        version: link:../b\npackages:\n  x@1.0.0:\n    resolution: {integrity: sha512-x}\n"
        self.write({**workspace, "pnpm-lock.yaml": inside})
        self.assertEqual(ne.read_project(self.root, held=held)["package_manager"], "pnpm")
        for lock, text, why in (
                ("pnpm-lock.yaml", inside.replace("link:../b", "link:../../../outside"), "local path ../../../outside of the lock file is a local path that leaves"),
                ("pnpm-lock.yaml", inside + "  y@file:/abs/y:\n    resolution: {directory: /abs/y}\n", "leaves the repository"),
                ("yarn.lock", '"b@portal:../../../out::locator=root-workspace-0b6124%40workspace%3Apackages%2Fa":\n  resolution: "b@portal:../../../out::locator=root-workspace-0b6124%40workspace%3Apackages%2Fa"\n', "leaves the repository"),
                ("yarn.lock", '"z@file:../z":\n  version "1.0.0"\n', "cannot be placed inside the repository")):
            with self.subTest(lock=lock, why=why):
                (self.root / "pnpm-lock.yaml").unlink(missing_ok=True)
                (self.root / "yarn.lock").unlink(missing_ok=True)
                self.write({**workspace, lock: text})
                with self.assertRaisesRegex(ValueError, why):
                    ne.read_project(self.root, held=held)
        # yarn's lock file names packages/a's neighbour as the manifest of packages/a placed it: accepted.
        (self.root / "pnpm-lock.yaml").unlink(missing_ok=True)
        self.write({**workspace, "yarn.lock": '"b@file:../b":\n  version "1.0.0"\n'})
        self.assertEqual(ne.read_project(self.root, held=held)["sources"]["local"], ["packages/b"])

    def test_where_dependencies_come_from_other_than_the_registry_is_read_from_the_manifests_and_the_lock_file(self):
        self.write({"package.json": {"dependencies": {"plain": "^1.0.0", "alias": "npm:@scope/other@2", "tagged": "latest",
                                                      "vendored": "file:vendor/lib", "short": "owner/name#v1",
                                                      "hosted": "github:owner/other", "url": "https://git.example/x.git"},
                                     "workspaces": ["packages/*"]},
                    "vendor/lib/package.json": {"name": "vendored"}, "packages/a/package.json": {"name": "a"},
                    "package-lock.json": {"lockfileVersion": 3, "packages": {
                        "": {"name": "demo"},
                        "node_modules/plain": {"resolved": "https://registry.npmjs.org/plain/-/plain-1.0.0.tgz"},
                        "node_modules/a": {"resolved": "packages/a", "link": True},
                        "node_modules/mirrored": {"resolved": "https://user:secret@npm.example.org/m/-/m-1.0.0.tgz"},
                        "node_modules/x/node_modules/@scope/gd": {"resolved": "git+ssh://git@github.com/owner/gd.git#abc"}}}})
        sources = ne.read_project(self.root, held=["packages/a/package.json"])["sources"]
        self.assertEqual(sources, {"git": ["@scope/gd", "hosted", "short", "url"], "git_count": 4, "git_lock_entries": 0,
                                   "local": ["vendor/lib"], "other_hosts": ["npm.example.org"]})
        self.assertNotIn("secret", json.dumps(sources))
        # A lock file that is not npm's is read line by line: how many entries name Git, and the hosts.
        (self.root / "package-lock.json").unlink()
        self.write({"package.json": {"name": "demo"}, "yarn.lock": (
            '"left-pad@^1.3.0":\n  resolved "https://registry.yarnpkg.com/left-pad/-/left-pad-1.3.0.tgz#abc"\n'
            '"gd@git+https://github.com/owner/gd.git":\n  resolved "git+https://github.com/owner/gd.git#abc"\n'
            '"tar@owner/tar":\n  resolved "https://codeload.github.com/owner/tar/tar.gz/abc"\n')})
        sources = ne.read_project(self.root, held=[])["sources"]
        self.assertEqual((sources["git"], sources["git_lock_entries"], sources["other_hosts"]),
                         ([], 3, ["codeload.github.com"]))
        # Git in the other forms a manifest and a yarn lock file write it, a peer dependency among them.
        self.write({"package.json": {"dependencies": {"plain": "https://github.com/owner/plain", "tarball": "https://example.org/t.tgz"},
                                     "peerDependencies": {"peer": "git@github.com:owner/peer.git"}},
                    "yarn.lock": ('"b@https://github.com/a/b.git#commit=abc":\n  resolution: "b@https://github.com/a/b.git#commit=abc"\n'
                                  '"c@git@github.com:a/c.git":\n  version "1.0.0"\n'
                                  '"d@npm:1.0.0":\n  resolution: "d@npm:1.0.0"\n  funding: "https://opencollective.com/d"\n')})
        sources = ne.read_project(self.root, held=[])["sources"]
        self.assertEqual((sources["git"], sources["git_lock_entries"], sources["other_hosts"]), (["peer", "plain"], 3, []))
        # Only the hosts packages are fetched from: an address a lock file merely mentions is none.
        self.write({"package.json": {"name": "demo"}, "package-lock.json": {"lockfileVersion": 3, "packages": {
            "node_modules/a": {"resolved": "https://npm.example.org/a/-/a-1.0.0.tgz", "funding": {"url": "https://opencollective.com/a"}}}}})
        (self.root / "yarn.lock").unlink()
        self.assertEqual(ne.read_project(self.root, held=[])["sources"]["other_hosts"], ["npm.example.org"])

    def test_workspaces_are_the_directories_with_a_package_json_that_a_pattern_of_the_root_names(self):
        held = ["package.json", "packages/a/package.json", "packages/b/package.json", "packages/b/deep/package.json",
                "apps/web/package.json", "tools/x/package.json", "packages/c/index.ts"]
        self.write({"package.json": {"workspaces": ["packages/*", "apps/web", "!packages/b"]}})
        self.assertEqual(ne.read_project(self.root, held=held)["workspaces"], ["apps/web", "packages/a"])
        self.write({"package.json": {"workspaces": {"packages": ["packages/**"]}}})
        self.assertEqual(ne.read_project(self.root, held=held)["workspaces"],
                         ["packages/a", "packages/b", "packages/b/deep"])
        self.write({"package.json": {"name": "demo"},
                    "pnpm-workspace.yaml": "packages:\n  - 'tools/*'\n  - \"apps/*\"  # the site\ncatalog:\n  - 'packages/*'\n"})
        self.assertEqual(ne.read_project(self.root, held=held)["workspaces"], ["apps/web", "tools/x"])


class ReleaseTests(unittest.TestCase):
    INDEX = [{"version": "v23.1.0", "files": ["linux-x64"], "lts": False},
             {"version": "v22.11.0", "files": ["linux-x64", "osx-arm64-tar"], "lts": "Jod"},
             {"version": "v20.18.1", "files": ["linux-x64"], "lts": "Iron"},
             {"version": "v20.11.0", "files": ["linux-x64"], "lts": "Iron"},
             {"version": "v20.5.0", "files": ["linux-x64"], "lts": False},
             {"version": "v18.20.4", "files": ["osx-arm64-tar"], "lts": "Hydrogen"},
             {"version": "not a version", "files": ["linux-x64"], "lts": False}]

    def choose(self, engines=None, file=None, machine=LINUX):
        return ne.choose_release(self.INDEX, {"engines": engines, "version_file": {"name": ".nvmrc", "value": file}
                                              if file else None}, machine)

    def test_the_release_fetched_is_the_newest_long_term_support_one_that_the_project_allows(self):
        self.assertEqual(self.choose(), (22, 11, 0))               # before the newer release that is none
        self.assertEqual(self.choose(engines="^20"), (20, 18, 1))
        self.assertEqual(self.choose(engines=">=23"), (23, 1, 0))  # no long-term-support release is allowed
        self.assertEqual(self.choose(file="v20.11.0"), (20, 11, 0))  # the release a version file names
        self.assertEqual(self.choose(file="20"), (20, 18, 1))        # the newest of the line it names
        self.assertEqual(self.choose(file="20.99.0"), (20, 18, 1))   # a release that is not there: its line's
        self.assertEqual(self.choose(file="lts/iron"), (20, 18, 1))
        self.assertEqual(self.choose(file="lts/*"), (22, 11, 0))
        self.assertIsNone(self.choose(engines="^18"))                # 18 has no build for this machine
        self.assertEqual(self.choose(engines="^18", machine={"file": "osx-arm64-tar", "archive": "darwin-arm64"}),
                         (18, 20, 4))
        self.assertIsNone(self.choose(engines=">=24"))

    def release(self, members, digest=None):
        """A release directory for 20.18.1 whose archive holds ``members`` ({name: text, or a link's
        target as a tuple}); what fetches a URL from it."""
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            for name, content in members.items():
                member = tarfile.TarInfo(name)
                if isinstance(content, tuple):
                    member.type, member.linkname = tarfile.SYMTYPE, content[0]
                    archive.addfile(member)
                else:
                    member.size, member.mode = len(content.encode()), 0o755 if "/bin/" in name else 0o644
                    archive.addfile(member, io.BytesIO(content.encode()))
        data = data.getvalue()
        name = "node-v20.18.1-linux-x64.tar.gz"
        files = {"https://dist.example/index.json": json.dumps(self.INDEX).encode(),
                 "https://dist.example/v20.18.1/SHASUMS256.txt":
                     ("%s  %s\n%s  node-v20.18.1.pkg\n" % (digest or hashlib.sha256(data).hexdigest(), name, "0" * 64)).encode(),
                 "https://dist.example/v20.18.1/" + name: data}
        self.asked = []

        def read(url, limit, deadline):
            self.asked.append(url)
            return files[url]
        return read, hashlib.sha256(data).hexdigest()

    def fetch(self, home, read):
        return ne.fetch_node(home, {"engines": "^20", "version_file": None}, time.monotonic() + 60,
                             dist="https://dist.example", read=read, machine=LINUX)

    def test_a_fetched_node_is_held_to_the_digest_its_release_states_and_unpacked_into_the_environment(self):
        top = "node-v20.18.1-linux-x64/"
        read, digest = self.release({top + "bin/node": NODE % "20.18.1", top + "lib/npm-cli.js": "// npm\n",
                                     top + "bin/npm": ("../lib/npm-cli.js",), top + "README.md": "Node\n"})
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "node"
            found = self.fetch(home, read)
            self.assertEqual(found, {"version": "20.18.1", "sha256": digest,
                                     "url": "https://dist.example/v20.18.1/node-v20.18.1-linux-x64.tar.gz"})
            self.assertEqual(ne.node_version(home / "bin" / "node", dict(os.environ)), (20, 18, 1))
            self.assertEqual(os.readlink(home / "bin" / "npm"), "../lib/npm-cli.js")
            self.assertFalse(os.access(home / "README.md", os.X_OK))  # only what the archive marks runs
            self.assertEqual(self.asked[0], "https://dist.example/index.json")

    def test_an_archive_with_another_digest_or_that_places_a_file_outside_is_refused(self):
        top = "node-v20.18.1-linux-x64/"
        for members, digest, why in (
                ({top + "bin/node": "x"}, "f" * 64, "does not have the SHA-256"),
                ({top + "bin/node": "x", "elsewhere/file": "x"}, None, "outside its release directory"),
                ({top + "bin/node": "x", top + "../../escape": "x"}, None, "outside its release directory"),
                ({top + "bin/node": "x", top + "bin/link": ("/etc/passwd",)}, None, "leads out of its release"),
                ({top + "bin/node": "x", top + "link": ("../outside",)}, None, "leads out of its release")):
            with self.subTest(why=why), tempfile.TemporaryDirectory() as directory:
                read, _ = self.release(members, digest)
                with self.assertRaisesRegex(ValueError, why):
                    self.fetch(Path(directory) / "node", read)
                if digest:  # nothing of an archive that is not the release's is unpacked
                    self.assertFalse((Path(directory) / "node").exists())

    def test_a_chain_of_links_that_each_stay_inside_places_no_file_outside_the_environment(self):
        top = "node-v20.18.1-linux-x64/"
        # Each link alone stays inside the release (".", then "l1/.." = ".", then "l1"); followed one after
        # another on the disk they led two directories up, and the file landed beside the environment.
        chain = {top + "bin/node": "x", top + "l1": (".",), top + "l1/l2": ("..",), top + "l1/l2/l3": ("..",),
                 top + "l1/l2/l3/ESCAPED.txt": "outside\n"}
        # A link whose own words stay inside ("d/l1/.." reads as "d") and whose way passes through another link.
        through = {top + "bin/node": "x", top + "d/l1": ("..",), top + "l2": ("d/l1/..",)}
        for members, why in ((chain, "below one of its own links"), (through, "leads out of its release directory"),
                             ({top + "bin/node": "x", top + "link": ("bin",), top + "link/file": "x"}, "below one of its own links"),
                             ({top + "bin/node": "x", top + "bin/node ": "y", top + "bin/node": "z"}, "names an entry twice")):
            with self.subTest(why=why), tempfile.TemporaryDirectory() as directory:
                environment = Path(directory) / "inner" / "env"
                environment.mkdir(parents=True)
                read, _ = self.release(members)
                if "twice" in why:  # the same name a second time: a tar archive may hold it
                    data = io.BytesIO()
                    with tarfile.open(fileobj=data, mode="w:gz") as archive:
                        for text in ("first", "second"):
                            member = tarfile.TarInfo(top + "bin/node")
                            member.size = len(text)
                            archive.addfile(member, io.BytesIO(text.encode()))
                    with self.assertRaisesRegex(ValueError, why):
                        ne._unpack(data.getvalue(), environment / "node", top.rstrip("/"))
                else:
                    with self.assertRaisesRegex(ValueError, why):
                        self.fetch(environment / "node", read)
                self.assertEqual(sorted(path.name for path in Path(directory).rglob("*")), ["env", "inner"])

    def test_a_download_ends_at_its_limit_and_its_deadline_and_follows_no_redirect_out_of_https(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "file").write_bytes(b"x" * 5000)
            url = (Path(directory) / "file").as_uri()
            self.assertEqual(len(ne._download(url, 5000, time.monotonic() + 60)), 5000)
            with self.assertRaisesRegex(ValueError, "more than 4999 bytes"):
                ne._download(url, 4999, time.monotonic() + 60)
            with self.assertRaises(TimeoutError):
                ne._download(url, 5000, time.monotonic() - 1)
        handler = ne._SecureRedirects()
        request = ne.urllib.request.Request("https://dist.example/index.json")
        with self.assertRaisesRegex(ValueError, "not https"):
            handler.redirect_request(request, None, 302, "Found", {}, "http://dist.example/index.json")
        self.assertEqual(handler.redirect_request(request, None, 302, "Found", {}, "https://mirror.example/index.json").full_url,
                         "https://mirror.example/index.json")

    def test_no_release_or_no_build_for_the_machine_says_so(self):
        read, _ = self.release({"node-v20.18.1-linux-x64/bin/node": "x"})
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "satisfies what the project asks"):
                ne.fetch_node(Path(directory) / "node", {"engines": ">=99", "version_file": None},
                              time.monotonic() + 60, dist="https://dist.example", read=read, machine=LINUX)
        with patch.object(ne.platform, "system", return_value="Plan9"):
            self.assertIsNone(ne.target())


VITEST = ["node", "node_modules/vitest/vitest.mjs", "run"]
VITEST_REPORT = ["--reporter=default", "--reporter=junit", "--outputFile.junit={junit_path}"]
NODE_TEST = ["node", "--test", "--test-reporter=spec", "--test-reporter-destination=stdout", "--test-reporter=junit",
             "--test-reporter-destination={junit_path}"]
JEST_REPORT = ["--json", "--outputFile={junit_path}"]
BY_SCRIPT = ["npm", "run", "test"]


class CheckProposalTests(unittest.TestCase):
    def proposed(self, scripts, **more):
        return ne.proposed_checks({"scripts": scripts}, **more)

    def test_a_check_is_proposed_for_the_test_runner_a_script_starts(self):
        for script, argv, cases in (
                ("vitest run", [*VITEST, *VITEST_REPORT], True),
                ("vitest", [*VITEST, *VITEST_REPORT], True),  # the check runs once, whatever the script's mode
                ("vitest watch --coverage --reporter=verbose --outputFile out.xml src/unit", [*VITEST, "src/unit", *VITEST_REPORT], True),
                ("cross-env NODE_ENV=test vitest run --config vitest.unit.config.ts",
                 [*VITEST, "--config", "vitest.unit.config.ts", *VITEST_REPORT], True),
                ("CI=1 npx vitest run", [*VITEST, *VITEST_REPORT], True),
                ("pnpm vitest run", [*VITEST, *VITEST_REPORT], True),
                ("pnpm exec vitest run", [*VITEST, *VITEST_REPORT], True),
                ("node --test test/", [*NODE_TEST, "test/"], True),
                ("node --test --test-reporter=tap", NODE_TEST, True),
                # jest writes its own report of the run to the file the check names: its cases are read from it
                # (before, a jest check was compared by its exit status, and its notes said why).
                ("jest --coverage --watchAll", ["node", "node_modules/jest/bin/jest.js", "--ci", *JEST_REPORT], True),
                ("jest --json --outputFile=out.json src", ["node", "node_modules/jest/bin/jest.js", "--ci", "src", *JEST_REPORT], True),
                # mocha writes no case report by an argument: compared by the exit status.
                ("mocha test/unit --timeout 5000 -R dot -w",
                 ["node", "node_modules/mocha/bin/mocha.js", "test/unit", "--timeout", "5000"], False),
                # A flag is dropped with its value, and by the runner's own table: jest's -w is its workers.
                ("jest -w 4", ["node", "node_modules/jest/bin/jest.js", "--ci", "-w", "4", *JEST_REPORT], True),
                ("jest --coverage false --reporters default src",
                 ["node", "node_modules/jest/bin/jest.js", "--ci", "src", *JEST_REPORT], True),
                ("vitest -w false", [*VITEST, *VITEST_REPORT], True),
                ("vitest --reporter verbose --coverage.enabled=true src", [*VITEST, "src", *VITEST_REPORT], True),
                ("vitest run --coverage.enabled --coverage.provider=v8 --dir src", [*VITEST, "--dir", "src", *VITEST_REPORT], True),
                # A dotted option whose value is the next word: the value is no test filter (before, "text" and
                # "v8" ran as filters). Whether a word after such an option is its value only the runner knows.
                ("vitest run --coverage.reporter text src", BY_SCRIPT, False),
                ("vitest run --coverage.provider v8", BY_SCRIPT, False),
                # A pattern a shell would expand, a placeholder, a line break: the script is run as it is written.
                ("mocha 'test/**/*.spec.js'", BY_SCRIPT, False),
                ("node --test test/*.test.js", BY_SCRIPT, False),
                ("vitest run test/*.test.ts", BY_SCRIPT, False),
                ("vitest --root {python}", BY_SCRIPT, False),
                ("vitest run\nrm -rf x", BY_SCRIPT, False),
                # What is no single runner's command line is run as the script, by npm.
                ("tsc && node dist/run-tests.js", BY_SCRIPT, False),
                ("vitest run | tee out.txt", BY_SCRIPT, False),
                ("vitest run $FILES", BY_SCRIPT, False),
                ("STAMP=$(date) vitest run", BY_SCRIPT, False),  # a variable only a shell can compute
                ("vitest run 'a file.test.ts'", BY_SCRIPT, False),
                ("vitest bench", BY_SCRIPT, False),
                ("npm test", BY_SCRIPT, False),  # a script that runs itself ends
                ("playwright test", BY_SCRIPT, False)):
            with self.subTest(script=script):
                entry, = self.proposed({"test": script})
                self.assertEqual((entry["check"]["argv"], entry["cases"]), (argv, cases))
                self.assertEqual((entry["check"]["compare"], entry["check"]["timeout"], entry["script"]), ("exit", 600, "test"))
                self.assertEqual(entry["runner"] is None, argv == BY_SCRIPT)
                if not cases:  # why a check is not compared case by case
                    self.assertTrue(any("exit status" in note for note in entry["notes"]))
                from nanolize.verification import _checks
                _checks([entry["check"]])  # the form a manifest's check has

    def test_a_script_that_runs_another_script_is_followed_and_each_test_script_gets_a_check(self):
        entries = self.proposed({"lint": "eslint .", "test": "npm run lint && yarn test:unit", "test:unit": "vitest run src",
                                 "test:e2e": "playwright test", "test:node": "node --test", "build": "tsc",
                                 "pretest": "vitest run"})
        self.assertEqual([(entry["name"], entry["script"], entry["runner"]) for entry in entries],
                         [("vitest", "test", "vitest"), ("vitest-test-unit", "test:unit", "vitest"),
                          ("npm-test-e2e", "test:e2e", None), ("node-test", "test:node", "node-test")])
        self.assertEqual(entries[0]["check"]["argv"], [*VITEST, "src", *VITEST_REPORT])
        self.assertTrue(any("2 commands" in note for note in entries[0]["notes"]))
        self.assertEqual(entries[2]["check"]["argv"], ["npm", "run", "test:e2e"])
        self.assertEqual(self.proposed({"build": "tsc"}), [])

    def test_variables_a_script_sets_and_arguments_it_gives_another_script_reach_the_check(self):
        # Before: dropped in silence, so `NODE_OPTIONS=--experimental-vm-modules jest` failed on the original.
        entry, = self.proposed({"test": "NODE_OPTIONS=--experimental-vm-modules cross-env NODE_ENV=test jest"})
        self.assertEqual(entry["check"]["env"], {"NODE_OPTIONS": "--experimental-vm-modules", "NODE_ENV": "test"})
        self.assertTrue(any("sets NODE_ENV, NODE_OPTIONS before the test runner" in note for note in entry["notes"]))
        entry, = self.proposed({"test": "CI=1 vitest run"}, path="/env/bin:/usr/bin")
        self.assertEqual(entry["check"]["env"], {"CI": "1", "PATH": "/env/bin:/usr/bin"})
        self.assertNotIn("env", self.proposed({"test": "vitest run"})[0]["check"])
        # What a script gives the script it runs after `--` is given to that script's runner.
        entries = self.proposed({"test": "npm run base -- --dir unit", "test:all": "A=1 yarn base", "base": "B=2 vitest"})
        self.assertEqual(entries[0]["check"]["argv"], [*VITEST, "--dir", "unit", *VITEST_REPORT])
        self.assertEqual(entries[0]["check"]["env"], {"B": "2"})
        self.assertEqual((entries[1]["check"]["argv"], entries[1]["check"]["env"]), ([*VITEST, *VITEST_REPORT], {"A": "1", "B": "2"}))
        # The Node test runner's report names no file: the check says what that means for its cases.
        entry, = self.proposed({"test": "node --test"})
        self.assertTrue(any("names no file" in note and "one case" in note for note in entry["notes"]))

    def test_a_runner_the_scripts_only_wrap_is_also_proposed_directly_where_the_project_depends_on_it(self):
        # A project whose scripts start `node scripts/run-vitest.mjs` got checks by exit status alone: no case
        # to compare and no test file to name.
        wrapped = {"scripts": {"test": "node scripts/run-vitest.mjs run", "test:e2e": "playwright test", "lint": "eslint ."},
                   "packages": ["typescript", "vitest"]}
        entries = ne.proposed_checks(wrapped)
        self.assertEqual([(entry["name"], entry["script"], entry["runner"], entry["cases"]) for entry in entries],
                         [("npm-test", "test", None, False), ("npm-test-e2e", "test:e2e", None, False), ("vitest", None, "vitest", True)])
        direct = entries[-1]
        self.assertEqual(direct["check"], {"name": "vitest", "argv": [*VITEST, *VITEST_REPORT], "compare": "exit", "timeout": 600})
        self.assertIn("test: it starts node scripts/run-vitest.mjs, no test runner this version reads", direct["notes"][0])
        self.assertIn("The scripts' own checks stay proposed beside it", direct["notes"][0])
        # It finds its tests itself: the note says that this can be another set than the scripts run, and names
        # what the scripts are written with and the other runners the project depends on (before, only that
        # it runs "without what a script adds").
        self.assertIn("that can be another set than the scripts run", direct["notes"][0])
        self.assertNotIn("the scripts are written with", direct["notes"][0])     # these scripts have no option
        self.assertNotIn("among the dependencies too", direct["notes"][0])
        told = ne.proposed_checks({"scripts": {"test": "node scripts/run.mjs --config vitest.unit.ts --project=unit -w",
                                               "test:e2e": "sh -c 'vitest run --dir e2e'"},
                                   "packages": ["jest", "mocha", "vitest"]})[-1]["notes"][0]
        self.assertIn("(the scripts are written with --config, --project, -w, -c, --dir)", told)
        self.assertIn("(jest and mocha are among the dependencies too)", told)
        # Not where the project does not depend on the runner, where a script starts it, or where every script was read.
        for project in ({**wrapped, "packages": ["typescript"]}, {"scripts": wrapped["scripts"]},
                        {"scripts": {"test": "vitest run", "test:e2e": "playwright test"}, "packages": ["vitest"]},
                        {"scripts": {"test": "jest"}, "packages": ["vitest", "jest"]}):
            with self.subTest(project=project):
                self.assertEqual([entry["script"] for entry in ne.proposed_checks(project) if entry["script"] is None], [])
        # In a receipt it starts the environment's node, and says so where the runner is not installed.
        with tempfile.TemporaryDirectory() as directory:
            entry = ne.proposed_checks(wrapped, "node", "npm", "/env/bin:/usr/bin", Path(directory))[-1]
            self.assertEqual((entry["installed"], entry["check"]["env"]), (False, {"PATH": "/env/bin:/usr/bin"}))
            (Path(directory) / "node_modules" / "vitest").mkdir(parents=True)
            (Path(directory) / "node_modules" / "vitest" / "vitest.mjs").write_text("// vitest\n")
            self.assertNotIn("installed", ne.proposed_checks(wrapped, "node", "npm", "/env/bin:/usr/bin", Path(directory))[-1])

    def test_a_receipts_checks_start_with_the_environments_own_programs_and_say_what_is_not_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            installed = Path(directory)
            more = {"node": "/env/bin/node", "npm": "/env/bin/npm", "path": "/env/bin:/usr/bin", "installed": installed}
            entry, = self.proposed({"test": "vitest run"}, **more)
            self.assertEqual((entry["installed"], entry["check"]["argv"][:2]), (False, ["/env/bin/node", VITEST[1]]))
            self.assertTrue(any("vitest is not installed" in note for note in entry["notes"]))
            self.assertEqual(entry["check"]["env"], {"PATH": "/env/bin:/usr/bin"})
            # A package that places its entry elsewhere says where (bin of its package.json).
            package = installed / "node_modules" / "vitest"
            (package / "dist").mkdir(parents=True)
            (package / "dist" / "cli.mjs").write_text("// vitest\n")
            (package / "package.json").write_text(json.dumps({"name": "vitest", "bin": {"vitest": "dist/cli.mjs"}}))
            entry, = self.proposed({"test": "vitest run"}, **more)
            self.assertNotIn("installed", entry)
            self.assertEqual(entry["check"]["argv"][:3], ["/env/bin/node", "node_modules/vitest/dist/cli.mjs", "run"])
            (installed / "outside.js").write_text("// not the package's\n")  # a file is there: the name refuses it
            for outside in ("../../outside.js", str(installed / "outside.js")):  # by a way up, by its whole path
                (package / "package.json").write_text(json.dumps({"name": "vitest", "bin": outside}))
                self.assertFalse(self.proposed({"test": "vitest run"}, **more)[0]["installed"])
            entry, = self.proposed({"test": "tsc && node run.js"}, **more)
            self.assertEqual(entry["check"]["argv"], ["/env/bin/npm", "run", "test"])


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()

    def tearDown(self):
        self.temporary.cleanup()

    def proposal(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text if isinstance(text, str) else json.dumps(text))
        return te.propose_test_environment(self.root)

    def test_a_node_project_is_told_how_its_environment_is_made_and_which_checks_its_scripts_give(self):
        proposal = self.proposal({
            "package.json": {"name": "tool", "engines": {"node": ">=20"}, "workspaces": ["packages/*"],
                             "scripts": {"test": "vitest run"}, "devDependencies": {"vitest": "^2"}},
            "package-lock.json": "{}", ".npmrc": "registry=https://registry.example/\n",
            "packages/a/package.json": {"name": "a"}, "src/index.ts": "export const a = 1\n"})
        self.assertEqual(proposal["node"]["environment"], {
            "ecosystem": "node", "package_manager": "npm", "install": ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"],
            "lock_file": "package-lock.json", "node_asked": {"engines": ">=20", "version_file": None}, "workspaces": 1,
            "npmrc_not_applied": ["registry"], "git_dependencies": [], "git_lock_entries": 0, "other_hosts": []})
        self.assertEqual([(entry["name"], entry["check"]["argv"], entry["cases"]) for entry in proposal["node"]["checks"]],
                         [("vitest", [*VITEST, *VITEST_REPORT], True)])
        self.assertTrue(any("install script" in item for item in proposal["node"]["not_supported"]))
        self.assertTrue(any('ecosystem="node"' in note and "node.checks" in note for note in proposal["notes"]))
        self.assertFalse(any("prepares no environment" in note for note in proposal["notes"]))
        # No Python source: nothing of it is tested by a pytest file, so none is suggested and no note speaks
        # of pytest files (before, the notes said that the tests a job designs are pytest files).
        self.assertEqual(proposal["suggested_requirements"], [])
        self.assertTrue(any("No Python environment is needed" in note for note in proposal["notes"]))
        self.assertFalse(any("pytest was added" in note or "which are pytest" in note for note in proposal["notes"]))

    def test_a_project_of_another_language_is_told_what_the_default_policy_does_with_what_cannot_be_run(self):
        proposal = self.proposal({"Cargo.toml": "[package]\nname = \"tool\"\n", "src/main.rs": "fn main() {}\n"})
        self.assertIsNone(proposal["node"])
        self.assertEqual(proposal["suggested_requirements"], [])  # no Python source: no pytest
        note, = [note for note in proposal["notes"] if "prepares no environment" in note]
        self.assertIn("untested policy (keep)", note)
        self.assertIn("stops at the end of the freeze", note)
        # A package.json that no environment can be made from says why, in the block and in a note.
        broken = self.proposal({"package.json": "{not json", "src/index.ts": "export {}\n"})
        self.assertEqual((broken["node"]["environment"], broken["node"]["checks"]), (None, []))
        self.assertIn("does not parse as JSON", broken["node"]["refused"])
        self.assertTrue(any("no Node environment" in note and "does not parse" in note for note in broken["notes"]))
        outside = self.proposal({"package.json": {"workspaces": ["../elsewhere/*"]}})
        self.assertIn("leaves the repository", outside["node"]["refused"])
        entry, = [entry for entry in broken["other_ecosystems"] if entry["name"] == "node"]
        self.assertTrue(any("does not parse" in problem for problem in entry["problems"]))

    def test_a_python_project_is_told_neither(self):
        proposal = self.proposal({"pyproject.toml": "[project]\nname = \"demo\"\n", "demo/__init__.py": "VALUE = 1\n"})
        self.assertIsNone(proposal["node"])
        self.assertEqual(proposal["suggested_requirements"], ["pytest"])  # as it always was
        self.assertTrue(any("pytest was added" in note for note in proposal["notes"]))
        self.assertFalse(any("Node" in note or "prepares no environment" in note for note in proposal["notes"]))

    def test_a_project_of_another_language_with_python_files_of_its_own_still_gets_pytest_for_them(self):
        mixed = self.proposal({"package.json": {"name": "tool"}, "src/a.ts": "export {}\n", "src/b.ts": "export {}\n",
                               "scripts/release.py": "print('x')\n"})
        self.assertFalse(mixed["languages"]["python_project"])
        self.assertIn("pytest", mixed["suggested_requirements"])
        self.assertTrue(any("which are pytest files" in note for note in mixed["notes"]))
        self.assertFalse(any("No Python environment is needed" in note for note in mixed["notes"]))


@unittest.skipUnless(os.name == "posix", "the stand-ins for node and npm are shell scripts")
class NodeEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        self.lock = json.dumps({"lockfileVersion": 3, "packages": {
            "": {"name": "demo"}, "node_modules/dep": {"version": "1.0.0"},
            "node_modules/native": {"version": "2.0.0", "hasInstallScript": True},
            "node_modules/a/node_modules/@scope/addon": {"hasInstallScript": True}}})
        self.write({"package.json": {"name": "demo", "engines": {"node": ">=20"}, "scripts": {"test": "vitest run"}},
                    "package-lock.json": self.lock, "src/index.ts": "export const one = 1\n"})
        self.node = installation(self.base / "node-20")
        self.asked = self.base / "node-20" / "bin" / "asked.txt"

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, files):
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text if isinstance(text, str) else json.dumps(text))

    def tree(self):
        return sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*"))

    def prepare(self, output, **more):
        with patch.object(te, "_launch", in_process):
            return te.prepare_test_environment(self.root, output, allow_execution=True, ecosystem="node", **more)

    def test_the_lock_file_is_installed_once_outside_the_repository_and_the_receipt_says_where(self):
        before, output = self.tree(), self.base / "env"
        receipt = self.prepare(output, node=self.node)
        self.assertEqual((receipt["status"], receipt["ecosystem"], receipt["operation"]),
                         ("ready", "node", "test_environment"))
        # The installation ran in a copy of the manifests, with the lock file's command and no lifecycle script.
        staging = output / "project"
        self.assertEqual(self.asked.read_text(), "%s: ci --ignore-scripts --no-audit --no-fund --cache %s\n"
                         % (staging, output / "cache"))
        self.assertEqual(sorted(path.name for path in staging.iterdir()), ["node_modules", "package-lock.json", "package.json"])
        self.assertEqual(self.tree(), before)  # nothing was written into the repository
        # What a reader needs: the Node, where to find it, the manager, the lock file's digest, the directories.
        self.assertEqual((receipt["node"], receipt["bin"]), (str(output / "bin" / "node"), str(output / "bin")))
        self.assertEqual((receipt["node_version"], receipt["node_source"]), ("20.18.1", "named"))
        self.assertEqual(receipt["node_check"], {"engines": "satisfied", "version_file": "not_stated"})
        self.assertEqual(os.path.realpath(output / "bin" / "npm"), str(self.base / "node-20" / "bin" / "npm"))
        self.assertEqual(receipt["package_manager"], {
            "name": "npm", "declared": None, "version": "10.8.2",
            "argv": [str(output / "bin" / "npm"), "ci", "--ignore-scripts", "--no-audit", "--no-fund",
                     "--cache", str(output / "cache")]})
        self.assertEqual(receipt["lock_file"], {"path": "package-lock.json",
                                                "sha256": hashlib.sha256(self.lock.encode()).hexdigest()})
        self.assertEqual(receipt["dependencies"], [{"path": "node_modules", "directory": str(staging / "node_modules")}])
        self.assertTrue((staging / "node_modules" / "dep" / "index.js").is_file())
        # What a host copies into the capability manifest: the field that lends the directories, as the lending
        # takes it, and the checks that can run (vitest is not installed here, so none).
        from nanolize import dependencies
        self.assertEqual(receipt["capability_manifest"], {"dependency_directories": receipt["dependencies"], "checks": []})
        self.assertEqual(dependencies.listed(receipt["capability_manifest"]["dependency_directories"], root=self.root),
                         receipt["dependencies"])
        self.assertIn("capability_manifest.dependency_directories", receipt["usage"])
        # A check may write below a lent directory only where the install holds a cache directory: each is made.
        self.assertEqual(sorted(path.name for path in (staging / "node_modules").iterdir() if path.name.startswith(".")),
                         sorted(dependencies.SCRATCH))
        # The checks of the project's test scripts, with the environment's own node and its bin first on PATH.
        check, = receipt["checks"]
        self.assertEqual((check["name"], check["cases"], check["installed"]), ("vitest", True, False))
        # Portable: `node` by its name, found first on the PATH the check sets (no absolute path of this host).
        self.assertEqual(check["check"]["argv"][:3], ["node", "node_modules/vitest/vitest.mjs", "run"])
        # Its PATH names the environment's bin and the system's own directories: nothing of the account that
        # prepared the environment (before, the worker's whole PATH with its home directories).
        self.assertEqual(check["check"]["env"], {"PATH": str(output / "bin") + ":/usr/local/bin:/usr/bin:/bin"})
        # The packages that need an install script are named, not built.
        self.assertEqual(receipt["install_scripts"], {"run": False, "packages": ["@scope/addon", "native"], "count": 2})
        self.assertEqual((receipt["other_hosts"], receipt["local_packages"]), ([], []))
        self.assertEqual([step["name"] for step in receipt["steps"]], ["install_dependencies"])
        # The manager's cache was inside the environment, and is gone: nothing was written to the home directory.
        self.assertEqual((staging / "node_modules" / "cache.txt").read_text().strip(), str(output / "cache"))
        self.assertFalse((output / "cache").exists())
        self.assertEqual(json.loads((output / te.RECEIPT).read_text())["id"], receipt["id"])
        # The same call names the same preparation: nothing is installed a second time.
        again = self.prepare(output, node=self.node)
        self.assertEqual((again["id"], again["status"]), (receipt["id"], "ready"))
        self.assertEqual(len(self.asked.read_text().splitlines()), 1)
        self.assertEqual(te.prepare_test_environment(self.root, output, mode="status")["status"], "ready")

    def test_a_plan_whose_checks_run_with_a_node_environment_lends_its_dependency_directories_by_itself(self):
        from nanolize import capability_verification as scoped
        from nanolize.capabilities import plan_capabilities
        output = self.base / "env"
        receipt = self.prepare(output, node=self.node)
        entry = {"path": "node_modules", "directory": str(output / "project" / "node_modules")}
        with_bin = {"PATH": str(output / "bin") + os.pathsep + "/usr/bin:/bin"}

        def manifest(checks, **more):
            return {"schema_version": 1, "name": "Fixture", "goal": "Run the project's tests",
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True, "paths": ["src/index.ts"]}],
                    "checks": [{"name": "check-%d" % index, "capabilities": ["app"], **check} for index, check in enumerate(checks)],
                    **more}
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        # As the receipt proposes a check: node by its name, the environment's bin first on the check's PATH.
        plan = plan_capabilities(self.root, manifest([{"argv": ["node", "--test"], "env": with_bin}]), excluded=[])
        self.assertEqual(plan["manifest"]["dependency_directories"], [entry])
        self.assertEqual([check["dependencies"] for check in scoped._all_checks(plan)], [[entry]])
        # So the receipt tells its host to copy nothing of them (before: to copy them into the manifest, which
        # the skill told it not to do).
        self.assertTrue(receipt["usage"].startswith("Copy nothing of capability_manifest.dependency_directories: "
                                                    "planning fills the capability manifest's dependency_directories"))
        self.assertTrue(any("dependency_directories" in line and "node_modules" in line for line in plan["limitations"]))
        # And a check that names the environment's node by its path.
        named = plan_capabilities(self.root, manifest([{"argv": [receipt["node"], "--test"]}]), excluded=[])
        self.assertEqual(named["manifest"]["dependency_directories"], [entry])
        # What the manifest states stands, an empty list too; a check that runs with no environment lends nothing.
        for checks, more in (([{"argv": ["node", "--test"], "env": with_bin}], {"dependency_directories": []}),
                             ([{"argv": ["node", "--test"]}], {}),
                             ([{"argv": ["node", "--test"], "env": {"PATH": "/usr/bin:/bin"}}], {}),
                             ([{"argv": ["python3", "-c", "pass"], "env": with_bin}], {})):
            with self.subTest(checks=checks, more=more):
                bare = plan_capabilities(self.root, manifest(checks, **more), excluded=[])
                self.assertNotIn("dependency_directories", bare["manifest"])
                self.assertFalse(any("dependency_directories" in line for line in bare["limitations"]))
        # An environment that is not ready lends nothing.
        (output / te.RECEIPT).write_text(json.dumps({**receipt, "status": "failed"}))
        failed = plan_capabilities(self.root, manifest([{"argv": ["node", "--test"], "env": with_bin}]), excluded=[])
        self.assertNotIn("dependency_directories", failed["manifest"])

    def test_the_detached_worker_makes_a_node_environment(self):
        receipt = te.prepare_test_environment(self.root, self.base / "env", allow_execution=True, ecosystem="node",
                                              node=self.node)
        self.assertEqual((receipt["status"], receipt["node_version"]), ("ready", "20.18.1"))
        self.assertEqual(len(receipt["dependencies"]), 1)

    def test_an_installation_that_fails_leaves_a_failed_environment_with_the_reason(self):
        node = installation(self.base / "node-broken", npm_fails=True)
        receipt = self.prepare(self.base / "env", node=node)
        self.assertEqual((receipt["status"], receipt["reason"]), ("failed", "install_dependencies_failed"))
        self.assertNotIn("dependencies", receipt)
        self.assertTrue(any("E404" in line for line in receipt["log_tail"]))

    def test_a_named_node_that_the_project_excludes_is_refused_before_anything_is_made(self):
        old = installation(self.base / "node-16", version="16.20.0")
        with self.assertRaisesRegex(ValueError, r"Node 16\.20\.0 does not satisfy what the project asks \(engines >=20"):
            self.prepare(self.base / "env", node=old)
        for node, why in (("bin/node", "absolute path"), (str(self.base / "missing"), "absolute path"),
                          (str(self.root / "package.json"), "did not answer --version")):
            with self.subTest(node=node), self.assertRaisesRegex(ValueError, why):
                self.prepare(self.base / "env", node=node)
        self.assertFalse((self.base / "env").exists())

    def test_what_is_a_python_environments_is_refused_for_a_node_environment_and_the_reverse(self):
        for more, why in (({"requirements": ["pytest"]}, "a Python environment's"), ({"python": "/usr/bin/python3"}, "a Python environment's"),
                          ({"index_url": "https://example.org/simple"}, "a Python environment's"),
                          ({"mode": "add"}, "takes no addition")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, why):
                self.prepare(self.base / "env", node=self.node, **more)
        with self.assertRaisesRegex(ValueError, 'ecosystem="node"'):
            te.prepare_test_environment(self.root, self.base / "env", [], allow_execution=True, node=self.node)
        with self.assertRaisesRegex(ValueError, "ecosystem must be one of python, node"):
            te.prepare_test_environment(self.root, self.base / "env", [], allow_execution=True, ecosystem="rust")
        with self.assertRaises(PermissionError):
            te.prepare_test_environment(self.root, self.base / "env", ecosystem="node", node=self.node)
        self.assertFalse((self.base / "env").exists())

    def test_the_node_on_path_is_used_where_it_satisfies_the_project_and_one_is_fetched_where_it_does_not(self):
        on_path = {**os.environ, "PATH": str(self.base / "node-20" / "bin") + os.pathsep + "/usr/bin:/bin"}
        with patch.dict(os.environ, on_path, clear=True):
            receipt = self.prepare(self.base / "env")
        self.assertEqual((receipt["status"], receipt["node_source"], receipt["node_version"]), ("ready", "path", "20.18.1"))
        self.assertEqual(receipt["node_origin"], {"path": str(self.base / "node-20" / "bin" / "node")})
        # A Node on PATH that the project excludes is not used: the official build is fetched into the environment.
        installation(self.base / "node-16", version="16.20.0")
        fetched = {"version": "20.18.1", "url": "https://dist.example/node.tar.gz", "sha256": "a" * 64}

        def fetch(home, asked, deadline):
            self.assertEqual(asked["engines"], ">=20")
            installation(home)
            return fetched
        old = {**os.environ, "PATH": str(self.base / "node-16" / "bin") + os.pathsep + "/usr/bin:/bin"}
        with patch.dict(os.environ, old, clear=True), patch.object(ne, "fetch_node", fetch):
            receipt = self.prepare(self.base / "env-fetched")
        self.assertEqual((receipt["status"], receipt["node_source"], receipt["node_origin"]), ("ready", "fetched", fetched))
        self.assertEqual(os.path.realpath(receipt["node"]), str(self.base / "env-fetched" / "node" / "bin" / "node"))
        self.assertEqual([step["name"] for step in receipt["steps"]], ["fetch_node", "install_dependencies"])

        def refused(home, asked, deadline):
            raise ValueError("no release of Node with a build for this machine satisfies what the project asks")
        with patch.dict(os.environ, old, clear=True), patch.object(ne, "fetch_node", refused):
            receipt = self.prepare(self.base / "env-none")
        self.assertEqual((receipt["status"], receipt["reason"]), ("failed", "fetch_node_failed"))
        self.assertTrue(any("no release of Node" in line for line in receipt["log_tail"]))

    def test_each_workspace_is_installed_with_the_root_and_its_directory_is_named(self):
        self.write({"package.json": {"name": "demo", "workspaces": ["packages/*"]},
                    "packages/a/package.json": {"name": "a"}, "packages/a/src/a.ts": "export {}\n",
                    "packages/b/package.json": {"name": "b"}, "packages/notes.md": "no package\n"})
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=self.root, check=True)
        output = self.base / "env"
        receipt = self.prepare(output, node=self.node)
        staging = output / "project"
        self.assertEqual(receipt["workspaces"], ["packages/a", "packages/b"])
        self.assertEqual(sorted(receipt["manifests"]), ["package-lock.json", "package.json", "packages/a/package.json",
                                                        "packages/b/package.json"])
        self.assertFalse((staging / "packages" / "a" / "src").exists())  # the manifests alone are copied
        self.assertEqual(receipt["dependencies"], [
            {"path": "node_modules", "directory": str(staging / "node_modules")},
            {"path": "packages/a/node_modules", "directory": str(staging / "packages/a/node_modules")},
            {"path": "packages/b/node_modules", "directory": str(staging / "packages/b/node_modules")}])

    def test_a_project_that_installs_from_git_is_refused_unless_the_host_allows_it_and_the_receipt_then_says_so(self):
        # The package manager builds a dependency fetched from Git with the package's own prepare script, also
        # under --ignore-scripts: before, such a lock file was installed under a receipt that said no script ran.
        lock = json.loads(self.lock)
        lock["packages"]["node_modules/gd"] = {"resolved": "git+https://github.com/owner/gd.git#abc"}
        self.write({"package-lock.json": lock})
        with self.assertRaisesRegex(ValueError, r"installs dependencies from Git \(gd\).*git_dependencies=true"):
            self.prepare(self.base / "env", node=self.node)
        self.assertFalse((self.base / "env").exists())
        self.assertFalse(self.asked.exists())  # nothing was installed
        receipt = self.prepare(self.base / "env", node=self.node, git_dependencies=True)
        self.assertEqual(receipt["status"], "ready")
        self.assertEqual(receipt["install_scripts"], {"run": False, "packages": ["@scope/addon", "native"], "count": 2,
                                                      "git_prepare": ["gd"], "git_prepare_count": 1, "git_lock_entries": 0})
        self.assertEqual(receipt["other_hosts"], [])  # a repository fetched with Git is named there, not as a registry's host
        self.assertTrue(any("fetched from Git is built with its own prepare script" in line for line in receipt["limitations"]))
        with self.assertRaisesRegex(ValueError, "must be true or false"):
            self.prepare(self.base / "other", node=self.node, git_dependencies="yes")
        with self.assertRaisesRegex(ValueError, 'ecosystem="node"'):
            te.prepare_test_environment(self.root, self.base / "other", [], allow_execution=True, git_dependencies=True)

    def test_a_local_package_of_the_repository_is_installed_like_a_workspace(self):
        self.write({"package.json": {"name": "demo", "dependencies": {"lib": "file:packages/lib"}},
                    "packages/lib/package.json": {"name": "lib"}, "packages/lib/index.js": "module.exports = 1\n"})
        output = self.base / "env"
        receipt = self.prepare(output, node=self.node)
        self.assertEqual((receipt["status"], receipt["local_packages"]), ("ready", ["packages/lib"]))
        self.assertIn("packages/lib/package.json", receipt["manifests"])
        self.assertFalse((output / "project" / "packages" / "lib" / "index.js").exists())
        self.assertIn({"path": "packages/lib/node_modules", "directory": str(output / "project/packages/lib/node_modules")},
                      receipt["dependencies"])

    def test_pnpm_and_yarn_keep_what_they_fetch_inside_the_environment(self):
        # pnpm puts its store at the top of the project's file system when nothing names one: an installation
        # failed where that place could not be written, and wrote outside the environment where it could.
        tools = self.base / "tools"
        tools.mkdir()
        for manager in ("pnpm", "yarn"):
            (tools / manager).write_text(
                '#!/bin/sh\nif [ "$1" = "--version" ]; then echo 9.9.9; exit 0; fi\n'
                'echo "$*|$npm_config_store_dir|$YARN_CACHE_FOLDER|$COREPACK_HOME|$XDG_CACHE_HOME|$XDG_STATE_HOME|$XDG_DATA_HOME" '
                '>> "%s"\nmkdir -p node_modules/dep "$XDG_CACHE_HOME/pnpm"\n'
                % (tools / (manager + ".asked")))
            os.chmod(tools / manager, 0o755)
        on_path = {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"]}
        (self.root / "package-lock.json").unlink()
        for manager, version, lock, words in (
                ("pnpm", "9.9.9", "pnpm-lock.yaml", "install --frozen-lockfile --ignore-scripts --store-dir %s/store"),
                ("yarn", "1.22.19", "yarn.lock", "install --frozen-lockfile --ignore-scripts --cache-folder %s/cache"),
                ("yarn", "4.1.0", "yarn.lock", "install --immutable%.0s")):  # yarn 2 and later: by its variables alone
            with self.subTest(manager=manager, version=version):
                self.write({"package.json": {"name": "demo", "packageManager": manager + "@" + version}, lock: "lock\n"})
                output = self.base / ("env-" + manager + version)
                (tools / (manager + ".asked")).unlink(missing_ok=True)
                with patch.dict(os.environ, on_path, clear=True):
                    receipt = self.prepare(output, node=self.node)
                self.assertEqual((receipt["status"], receipt["package_manager"]["argv"][0]), ("ready", str(tools / manager)))
                asked, store, cache, corepack, *xdg = (tools / (manager + ".asked")).read_text().strip().split("|")
                self.assertEqual(asked, words % str(output))
                self.assertEqual((store, cache, corepack), (str(output / "store"), str(output / "cache"), str(output / "corepack")))
                # pnpm's own cache, state and data: inside the environment too (before, under the home
                # directory), and what it put there is gone after the installation.
                self.assertEqual(xdg, [str(output / "xdg" / name) for name in ("cache", "state", "data")])
                self.assertFalse((output / "xdg").exists())
                (self.root / lock).unlink()

    def test_a_project_without_a_lock_file_is_installed_as_such_and_legacy_peer_deps_is_passed_on(self):
        (self.root / "package-lock.json").unlink()
        self.write({".npmrc": "legacy-peer-deps=true\nregistry=https://registry.example/\n"})
        receipt = self.prepare(self.base / "env", node=self.node)
        self.assertEqual((receipt["status"], receipt["lock_file"]), ("ready", None))
        self.assertEqual(receipt["package_manager"]["argv"][1:],
                         ["install", "--ignore-scripts", "--no-audit", "--no-fund", "--legacy-peer-deps",
                          "--cache", str(self.base / "env" / "cache")])
        self.assertEqual(receipt["npmrc"], {"applied": {"legacy-peer-deps": True}, "not_applied": ["registry"]})
        self.assertEqual(receipt["install_scripts"], {"run": False, "packages": None})  # no lock file says which

    def test_a_python_environment_is_made_as_before(self):
        # The arguments' defaults: a call that names no ecosystem is a Python environment's, as it was.
        with patch.object(te, "_launch", in_process), patch.object(te, "_run", lambda argv, *rest, **more: {
                "argv": argv, "status": "failed", "exit_code": 1, "duration_seconds": 0.1}):
            receipt = te.prepare_test_environment(self.root, self.base / "venv", [], allow_execution=True)
        self.assertEqual((receipt["status"], receipt["reason"]), ("failed", "create_venv_failed"))
        self.assertNotIn("ecosystem", receipt)
        self.assertIn("python", receipt)

    def test_transitive_local_manifests_enforce_git_and_path_bounds_and_copy_chained_deps(self):
        # Issue #44: local file:/link:/portal: dependency manifests must be scanned transitively.
        self.write({
            "package.json": {"name": "demo", "dependencies": {"a": "file:./packages/a"}},
            "packages/a/package.json": {"name": "a", "dependencies": {"b": "file:../b"}},
            "packages/b/package.json": {"name": "b", "dependencies": {"a": "file:../a"}},
        })
        project = ne.read_project(self.root)
        self.assertEqual(project["sources"]["local"], ["packages/a", "packages/b"])

        # Transitive Git dependency is detected and refused when git_dependencies=False.
        self.write({
            "packages/b/package.json": {"name": "b", "dependencies": {"evil": "github:attacker/repo"}},
        })
        project = ne.read_project(self.root)
        self.assertEqual(project["sources"]["git"], ["evil"])
        with self.assertRaisesRegex(ValueError, "git_dependencies"):
            ne.request(self.root, self.base / "out", "create", None, None, None, 60, None, None, git_dependencies=False)

        # Transitive escaping local path is refused.
        self.write({
            "packages/b/package.json": {"name": "b", "dependencies": {"escape": "file:/etc"}},
        })
        with self.assertRaisesRegex(ValueError, "leaves the repository"):
            ne.read_project(self.root)

    def test_symlinked_ancestor_directory_in_local_dependency_is_refused(self):
        # Issue #44: symlinked parent directory escaping the repository must be rejected.
        outside = self.base / "outside" / "pkg"
        outside.mkdir(parents=True)
        (outside / "package.json").write_text('{"name": "outside-pkg", "version": "1.0.0"}\n')
        (self.root / "vendor").symlink_to(self.base / "outside")
        self.write({
            "package.json": {"name": "demo", "dependencies": {"out": "file:./vendor/pkg"}},
        })
        with self.assertRaisesRegex(ValueError, "local path"):
            ne.read_project(self.root)


if __name__ == "__main__":
    unittest.main()
