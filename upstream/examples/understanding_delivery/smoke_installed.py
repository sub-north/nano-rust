# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check installed code and provenance outside the checkout, without a model."""
import hashlib
import importlib.metadata
import json
import os
import site
import sys
from pathlib import Path

import core
import shared


root, environment = (Path(value).resolve() for value in sys.argv[1:])
assert not Path.cwd().resolve().is_relative_to(root)
assert Path(sys.prefix).resolve() == environment
assert site.ENABLE_USER_SITE is False
assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
assert core.word_counts("Cat cat DOG") == {"cat": 2, "dog": 1}
assert shared.words("Don't, DON'T") == ["don't", "don't"]
modules = {}
for module in (core, shared):
    installed = Path(module.__file__).resolve()
    assert installed.is_relative_to(environment), str(installed)
    assert not installed.is_relative_to(root), str(installed)
    original = root / (module.__name__ + ".py")
    sha = hashlib.sha256(installed.read_bytes()).hexdigest()
    assert sha == hashlib.sha256(original.read_bytes()).hexdigest()
    modules[module.__name__] = {"path": str(installed), "sha256": sha}
assert importlib.metadata.version("nanolize-text-workflows") == "1.0.0"
print(json.dumps({"status": "passed", "modules": modules, "prefix": sys.prefix,
                  "cwd_outside_checkout": True, "installed_source_matches_candidate": True,
                  "distribution": "nanolize-text-workflows", "version": "1.0.0"}, sort_keys=True))
