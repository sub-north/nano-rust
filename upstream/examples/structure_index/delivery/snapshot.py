# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen output observations of the sample package, with no candidate-generated expected values."""
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

what = sys.argv[1]
if what == "api":
    import shapes

    observed = [sorted(shapes.__all__), shapes.MILLIMETRES, shapes.to_metres(1500, shapes.MILLIMETRES),
                issubclass(shapes.Circle, shapes.Shape), issubclass(shapes.Square, shapes.Shape),
                shapes.create("square", 2).name]
elif what == "geometry":
    from shapes.circle import Circle
    from shapes.square import Square

    observed = [round(Circle(1).area(), 6), Square(2).area(), Circle(2).describe(), Square(3).describe()]
elif what == "registry":
    from shapes import registry

    made = registry.register("unit-circle", lambda: registry.create("circle", 1))
    observed = [sorted(registry.REGISTRY), registry.create("circle", 2).describe(),
                registry.create("square", 2).area(), registry.create("unit-circle").radius, callable(made)]
elif what == "render":
    from shapes.render import render
    from shapes.square import Square

    observed = [render(Square(2))]
elif what == "report":
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        runpy.run_path(str(ROOT / "tools" / "report.py"), run_name="__main__")
    observed = printed.getvalue().splitlines()
else:
    raise ValueError("Unknown frozen observation")
print(json.dumps(observed, ensure_ascii=True, sort_keys=True, separators=(",", ":")))
