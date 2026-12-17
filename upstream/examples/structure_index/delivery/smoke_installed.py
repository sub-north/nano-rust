# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the installed sample package and its provenance outside the checkout, without a model."""
import hashlib
import importlib.metadata
import json
import os
import site
import sys
from pathlib import Path

import shapes
import shapes.registry


root, environment = (Path(value).resolve() for value in sys.argv[1:])
assert not Path.cwd().resolve().is_relative_to(root)
assert Path(sys.prefix).resolve() == environment
assert site.ENABLE_USER_SITE is False
assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
assert shapes.Square(2).area() == 4
assert shapes.create("circle", 1).describe() == "circle with area 3.14"
assert sorted(shapes.registry.REGISTRY) == ["circle", "square"]
package = Path(shapes.__file__).resolve().parent
assert package.is_relative_to(environment), str(package)
assert not package.is_relative_to(root), str(package)
modules = {}
for installed in sorted(package.rglob("*.py")):
    name = "shapes/" + installed.relative_to(package).as_posix()
    sha = hashlib.sha256(installed.read_bytes()).hexdigest()
    assert sha == hashlib.sha256((root / name).read_bytes()).hexdigest(), name
    modules[name] = {"path": str(installed), "sha256": sha}
assert sorted(modules) == sorted(path.relative_to(root).as_posix() for path in (root / "shapes").rglob("*.py"))
assert importlib.metadata.version("nanolize-shapes") == "1.0.0"
print(json.dumps({"status": "passed", "modules": modules, "prefix": sys.prefix,
                  "cwd_outside_checkout": True, "installed_source_matches_candidate": True,
                  "distribution": "nanolize-shapes", "version": "1.0.0"}, sort_keys=True))
