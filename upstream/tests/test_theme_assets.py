# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pages' theme: the generated sheet (scripts/theme_assets.py), and how each page holds the theme."""
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "nanolize" / "assets"
sys.path.insert(0, str(ROOT / "src"))

from nanolize import public_preview, run_dashboard, trajectory, trajectory_site, viewer  # noqa: E402

THEME = ("theme-assets.css", "theme.css")
# The sheets each page holds after the theme.
PAGES = {"run": ("run-dashboard.css", "run-flow.css"), "overview": ("run-overview.css",),
         "selection and report": ("viewer.css", "report.css", "planner-theme.css"), "trajectory": ("trajectory.css",)}
read = lambda name: (ASSETS / name).read_text(encoding="utf-8")


class ThemeAssetsTest(unittest.TestCase):
    def test_the_generated_sheet_is_what_the_script_makes(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / "theme_assets.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # Each font's license travels with it, and the wheel carries the text (pyproject.toml names assets/*.txt).
        notice = read("theme-fonts-LICENSE.txt")
        for family in ("Source Serif 4", "DM Sans", "Geist Mono"):
            self.assertIn(family, notice)
            self.assertIn('font-family:"%s"' % family, read("theme-assets.css"))
        self.assertGreaterEqual(notice.count("SIL OPEN FONT LICENSE"), 3)
        self.assertIn('"assets/*.txt"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_no_sheet_asks_another_host_for_anything(self):
        for name in THEME + tuple(sheet for sheets in PAGES.values() for sheet in sheets):
            sheet = read(name)
            held = re.sub(r'url\("data:[^"]*"\)|url\(data:[^)]*\)', "", sheet)  # a data URL, with all that stands in it
            self.assertNotIn("url(", held, name)
            self.assertNotIn("@import", sheet, name)
        # A page that is one file names nothing outside itself, an icon included: the mark is the theme's picture.
        for page in ("viewer.html", "trajectory.html"):
            self.assertNotIn("<link", read(page), page)
        self.assertIn("--mark:url(\"data:image/svg+xml,", read("theme-assets.css"))
        # The theme holds one name that reads like an address, the SVG namespace, and no address.
        for name in THEME:
            self.assertLessEqual(set(re.findall(r"https?://[^\"' )]+", read(name))), {"http://www.w3.org/2000/svg"}, name)

    def test_every_page_holds_the_theme_before_its_own_sheets(self):
        page = read("run-dashboard.html")
        links = re.findall(r'<link rel="stylesheet" href="/([^"]+)">', page)
        self.assertEqual(links, ["theme-assets.css", "theme.css", "run-dashboard.css", "run-flow.css"])
        for link in links:
            self.assertIn("/" + link, run_dashboard._ASSETS)
        selection = viewer.render_page("demo", {"plan": {}})
        report = viewer.render_page("demo", {"plan": {}}, report=True)
        document = {"kind": trajectory.KIND, "project": "demo"}
        recorded = trajectory_site.render([document])
        for html, sheets in ((selection, ("viewer.css", "planner-theme.css")), (report, PAGES["selection and report"]), (recorded, PAGES["trajectory"])):
            places = [html.index(read(name)[:200]) for name in THEME + tuple(sheets)]
            self.assertEqual(places, sorted(places))
        # A font in a data URL is one the page's policy lets in.
        for policy in (run_dashboard.PAGE_POLICY, run_dashboard.SELECT_POLICY, read("trajectory.html"),
                       Path(public_preview.__file__).read_text(encoding="utf-8")):
            self.assertIn("font-src data:", policy)
        # The frame of stage 02 draws no sky of its own: it stands on the run page's panel.
        self.assertIn(b"body::before{display:none}", run_dashboard.EMBEDDED_STYLE)

    def test_every_name_a_sheet_reads_is_one_the_theme_or_the_page_defines(self):
        theme = "".join(read(name) for name in THEME)
        for page, sheets in PAGES.items():
            text = theme + "".join(read(name) for name in sheets)
            defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", text))
            # A name read with a fallback may be one a page's script sets on an element; one read alone is defined.
            for name in sorted(set(re.findall(r"var\((--[a-z0-9-]+)\)", text))):
                self.assertIn(name, defined, (page, name))

    def test_colors_are_named_in_the_theme_and_nowhere_else(self):
        # A page's sheet names a color by its job. The exceptions are said here: the trajectory's categorical
        # stage set, and the pure white a filled button turns to under the pointer.
        allowed = {"trajectory.css": {"#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#898781"},
                   "viewer.css": {"#fff"}, "run-flow.css": {"#fff"}}
        for sheets in PAGES.values():
            for name in sheets:
                found = {color.lower() for color in re.findall(r"#[0-9a-fA-F]{3,8}\b", read(name))}
                self.assertEqual(found - allowed.get(name, set()), set(), name)
                self.assertNotIn("prefers-color-scheme", read(name), name)


if __name__ == "__main__":
    unittest.main()
