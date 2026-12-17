"""Render a labelled proof card from a completed test invocation and saved raw log."""
from pathlib import Path
import argparse
import re
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("--title", required=True)
p.add_argument("--source", required=True)
p.add_argument("--exit-code", type=int, required=True)
p.add_argument("log", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
raw = a.log.read_text(encoding="utf-8", errors="replace")
lines = []
for line in raw.splitlines():
    # Logs stay authoritative. Show only short relevant lines and never paths.
    if re.search(r"pass|fail|unknown action|\bRan [0-9]+ tests?|^OK$|^error|^exit", line, re.I):
        line = re.sub(r"(?:[A-Za-z]:[\\/]|/workspace/|/home/)[^ '\"]+", "[local path omitted]", line)
        lines.append(line[:108])
lines = lines[-12:] or ["No matching output lines. See the raw log."]
image = Image.new("RGB", (1120, 245 + 29 * len(lines)), "#0d0b13")
draw = ImageDraw.Draw(image)
system = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
sans = ImageFont.truetype(system + ".ttf", 20)
bold = ImageFont.truetype(system + "-Bold.ttf", 30)
mono = ImageFont.truetype(system + "Mono.ttf", 15)
draw.rounded_rectangle((23, 22, image.width - 23, image.height - 22), 16, fill="#1b1425", outline="#5f4775", width=2)
draw.text((50, 44), "SUB NANO RUST  /  TEST PROOF", fill="#cbc3d9", font=sans)
draw.text((50, 85), a.title, fill="#f0edf4", font=bold)
status = "PASS" if a.exit_code == 0 else "NONZERO"
draw.text((50, 134), f"{status}  |  Exit {a.exit_code}  |  {a.source}", fill="#a8dfad" if a.exit_code == 0 else "#ffc789", font=sans)
draw.line((50, 175, image.width - 50, 175), fill="#5f4775", width=1)
for i, line in enumerate(lines):
    draw.text((50, 191+29*i), line, fill="#e5dff0", font=mono)
draw.text((50, image.height-45), "Headless proof card rendered from real test output. Raw log retained.", fill="#afa2bf", font=mono)
image.save(a.output)
