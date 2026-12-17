#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generated part of the pages' theme: the three fonts and the quiet night sky.

    python scripts/theme_assets.py [--check]

Writes src/nanolize/assets/theme-assets.css and src/nanolize/assets/theme-fonts-LICENSE.txt.

Fonts. Nanolize's type is Source Serif 4 (headlines, big numbers), DM Sans (text, interface) and Geist Mono
(readouts, labels): open fonts under the SIL Open Font License 1.1, in the Latin files of Fontsource's variable
packages (design/fonts/, with each package's license text). A page of nanolize is served from a loopback
port or is one file, and loads nothing from another host, so the fonts travel inside the stylesheet as data
URLs; Chinese falls to the reader's own system face. ``FONTS`` names each file with its package, version and
SHA-256: a file that is not the one named stops the script.

Sky. The homepage's first screen is a sky of stars; the pages of the product stand on the same sky, turned
far down: no lines, no motion, no green, few stars and dim ones, so that it stays a ground and never a
picture. The stars keep the homepage's own look: its three tints, its share of bright stars with a soft halo.
They are drawn once here, from a fixed seed, into three tiles of different sizes (so the eye finds no
repeat), and the stylesheet lays the tiles over the page's ground.

Mark. Nanolize's mark is a thin green n, a few stars joined by a line, inside the stardust of a fat letter that
is condensing into it (the homepage's candidate "n-6-14"; until then a bold N cut down the middle, "J-2"). Its
picture is design/mark.svg: the still form as the homepage draws it for a top bar on a dense screen, written
down shape by shape (the two faint letters of the haze, every speck of the dust, the letter, its four stars and
the bright one on its shoulder). The specks are a draw of random numbers of the homepage's drawing, so the file
is kept as it was written and not made again here. It is put in as ``--mark``, the picture every page's lockup
shows. The run page, the one page a server sends, also draws the letter as its tab's icon, from the same
outline (``MARK_PATH``) and the same star (``MARK_STAR``), with the run's state beside it; a page that is one
file names no icon, as it names nothing else outside itself.

``--check`` writes nothing and fails when the files are not what the script makes (tests/test_theme_assets.py).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import random
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "design" / "fonts"
ASSETS = ROOT / "src" / "nanolize" / "assets"
SHEET, LICENSE = ASSETS / "theme-assets.css", ASSETS / "theme-fonts-LICENSE.txt"
# The stylesheet's own license header, as every stylesheet of the assets carries it.
HEADER = ("/*\n * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
          " * SPDX-License-Identifier: Apache-2.0\n */\n\n")

LATIN = ("U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,"
         "U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD")
# family, weight range, file, Fontsource package and version, SHA-256, license file. A file whose name says "italic"
# is the family's italic face (the sans's alone: it sets the project's name, "nanolize", wherever a page writes
# it: .nz-word in theme.css; the pages have no other italic and synthesise none).
FONTS = (
    ("Source Serif 4", "200 900", "source-serif-4-latin-opsz-normal.woff2", "@fontsource-variable/source-serif-4 5.3.1",
     "f2ea9c12d2fe9bd3a9589b02ad2c0909da88f30938c91adc838c4f4098f9f9e0", "source-serif-4.LICENSE.txt"),
    ("DM Sans", "100 1000", "dm-sans-latin-opsz-normal.woff2", "@fontsource-variable/dm-sans 5.3.0",
     "ca72d2bcea8f4daa783dbdfa2d9b46068c3ce38168e05918fb867aa453b4f890", "dm-sans.LICENSE.txt"),
    ("DM Sans", "100 1000", "dm-sans-latin-opsz-italic.woff2", "@fontsource-variable/dm-sans 5.3.0",
     "d5c53a50536536971ea27318a590dbf723a190dd2f608e7a92929a021cc0ebaa", "dm-sans.LICENSE.txt"),
    ("Geist Mono", "100 900", "geist-mono-latin-wght-normal.woff2", "@fontsource-variable/geist-mono 5.3.0",
     "684ad5b531f81d43c1e8c7038262d5db7cdc1f68006e04d6c7769efa8d33c8cc", "geist-mono.LICENSE.txt"),
)

# The homepage's stars: three in five a cool white, one a pale blue, one a warm white (src/star/hero.js, TINT).
TINTS = ("206,214,232", "206,214,232", "206,214,232", "176,200,255", "255,226,196")
# tile size in px, stars, radius range, opacity range, share of bright stars (they get a halo)
LAYERS = (
    ("a", 620, 96, (.32, .62), (.10, .30), 0.0),
    ("b", 910, 68, (.45, .85), (.16, .42), 0.0),
    ("c", 1370, 22, (.85, 1.25), (.34, .62), 1.0),
)
SEED = 20261126

# The mark: the thin letter is a stem and an arch that leaves it and comes down as the other stem, drawn as a line;
# on its shoulder stands a star of four points. The whole picture, with the dust, is design/mark.svg.
MARK_PATH = "M6.2 20V5.8M6.2 11.8C6.2 8.17 8.66 6.3 12.35 6.3C15.73 6.3 17.8 8.46 17.8 12.3V20"
MARK_STAR = "M15.62 4.83Q15.96 6.9 18.02 7.23Q15.96 7.57 15.62 9.63Q15.29 7.57 13.22 7.23Q15.29 6.9 15.62 4.83z"
MARK_GREEN, MARK_LIME = "#76B900", "#C4F06E"
MARK_FILE = ROOT / "design" / "mark.svg"


def mark():
    """The mark as SVG text: the file's, which must hold the letter and the star the tab's icon draws."""
    svg = MARK_FILE.read_text(encoding="utf-8").strip()
    if "\n" in svg or MARK_PATH not in svg or MARK_STAR not in svg or MARK_GREEN.lower() not in svg or MARK_LIME.lower() not in svg:
        raise SystemExit("design/mark.svg is not the mark this script knows (one line; MARK_PATH, MARK_STAR and the two greens in it)")
    return svg


def data_url(svg):
    """SVG text as a data URL for a double-quoted url() of a stylesheet: its attributes are in single quotes."""
    assert '"' not in svg
    return "data:image/svg+xml," + quote(svg, safe="/:=,.()' ")



def fonts():
    faces, notices = [], []
    for family, weight, name, package, digest, license_name in FONTS:
        raw = (FONT_DIR / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"{name} is not the file of {package}")
        faces.append('@font-face{font-family:"%s";font-style:%s;font-weight:%s;font-display:swap;'
                     'src:url(data:font/woff2;base64,%s) format("woff2");unicode-range:%s}'
                     % (family, "italic" if "italic" in name else "normal", weight, base64.b64encode(raw).decode(), LATIN))
        text = (FONT_DIR / license_name).read_text(encoding="utf-8").strip()
        if (family, package, text) not in notices:  # (a family's two faces come under one notice)
            notices.append((family, package, text))
    return faces, notices


def tile(name, size, count, radius, opacity, bright, rng):
    """One tile as an SVG data URL. A star near an edge is drawn again on the other side, so tiles join."""
    marks, halos = [], []
    for index in range(count):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        r = rng.uniform(*radius)
        alpha = rng.uniform(*opacity)
        tint = TINTS[rng.randrange(len(TINTS))]
        halo = rng.random() < bright
        for dx in (-size, 0, size):
            for dy in (-size, 0, size):
                cx, cy, reach = x + dx, y + dy, r * (7 if halo else 1)
                if cx < -reach or cx > size + reach or cy < -reach or cy > size + reach:
                    continue
                if halo:
                    halos.append("<circle cx='%.1f' cy='%.1f' r='%.1f' fill='url(#h)' fill-opacity='%.2f'/>" % (cx, cy, r * 7, alpha * .5))
                marks.append("<circle cx='%.1f' cy='%.1f' r='%.2f' fill='rgb(%s)' fill-opacity='%.2f'/>" % (cx, cy, r, tint, alpha))
    defs = ("<defs><radialGradient id='h'><stop offset='0' stop-color='rgb(206,214,232)' stop-opacity='.55'/>"
            "<stop offset='.3' stop-color='rgb(206,214,232)' stop-opacity='.16'/><stop offset='1' stop-color='rgb(206,214,232)' stop-opacity='0'/>"
            "</radialGradient></defs>") if halos else ""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>%s%s%s</svg>"
           % (size, size, size, size, defs, "".join(halos), "".join(marks)))
    return "--sky-%s:url(\"%s\");--sky-%s-size:%dpx" % (name, data_url(svg), name, size)


def sheet():
    faces, notices = fonts()
    rng = random.Random(SEED)
    tiles = [tile(*layer, rng) for layer in LAYERS]
    head = ["/* Generated by scripts/theme_assets.py: change the script, not this file.",
            "   Fonts, as data URLs (a page of nanolize loads nothing from another host):"]
    head += ["   - %s, from %s" % (family, package) for family, package, text in notices]
    head += ["   Each is licensed under the SIL Open Font License, Version 1.1; the copyright notices and the license",
             "   texts are in theme-fonts-LICENSE.txt beside this file. Then the mark, and the night sky: three tiles of stars,",
             "   drawn from a fixed seed. */"]
    return HEADER + "\n".join(head) + "\n" + "\n".join(faces) + "\n:root{--mark:url(\"" + data_url(mark()) + "\");" + ";".join(tiles) + "}\n"


def license_text():
    _, notices = fonts()
    parts = ["The stylesheet theme-assets.css holds three fonts as data URLs (the sans with its italic). Their licenses follow.\n"]
    for family, package, text in notices:
        parts.append("=" * 78 + "\n%s (%s)\n" % (family, package) + "=" * 78 + "\n\n" + text + "\n")
    return "\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    made = {SHEET: sheet(), LICENSE: license_text()}
    stale = [path for path, text in made.items() if not path.is_file() or path.read_text(encoding="utf-8") != text]
    page = (ASSETS / "run-dashboard.js").read_text(encoding="utf-8")
    if MARK_PATH not in page or MARK_STAR not in page:
        print("run-dashboard.js does not draw the mark's letter and star (MARK_PATH, MARK_STAR) in its icon")
        return 1
    if args.check:
        if stale:
            print("stale: " + ", ".join(str(path.relative_to(ROOT)) for path in stale) + "; run scripts/theme_assets.py")
            return 1
        return 0
    for path in stale:
        path.write_text(made[path], encoding="utf-8")
    print("written: " + (", ".join(str(path.relative_to(ROOT)) for path in stale) or "nothing (up to date)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
