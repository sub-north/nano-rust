"""Render a headless proof card from one actual Linux check, never UI footage."""
import argparse
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--log", required=True, type=Path)
    p.add_argument("--exit", required=True, type=int, dest="status")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    log = a.log.read_text(errors="replace")
    candidates = [line.strip() for line in log.splitlines() if re.match(
        r"^\s*(PASS |Traceback|REPLAY MISMATCH|error(?:\[[^]]+\])?:|Caused by:|test result:|test .+ FAILED)",
        line
    )]
    trimmed = [re.sub(r"(/home/|/tmp/|/workspace/)\S+", "[path omitted]", line)[:133]
               for line in candidates[-13:]]
    if not trimmed:
        trimmed = ["No selected summary lines. See the unmodified raw log."]
    image = Image.new("RGB", (1250, 226 + 28 * len(trimmed)), "#191320")
    draw = ImageDraw.Draw(image)
    strong = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25)
    normal = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
    draw.text((36, 26), "SUB NANO RUST  /  LINUX CI TEST PROOF", font=normal, fill="#d3c6dc")
    draw.text((36, 67), a.name, font=strong, fill="#f4ebf6")
    draw.text((36, 113), f"{'PASS' if a.status == 0 else 'NONZERO'}  |  Exit {a.status}  |  Ubuntu GitHub Actions",
              font=normal, fill="#a8dfad" if a.status == 0 else "#ffc789")
    for i, txt in enumerate(trimmed):
        draw.text((36, 160 + 28 * i), txt, font=mono, fill="#f4ebf6")
    draw.text((36, image.height-39), "Headless card from the accompanying raw output. Not a UI screenshot.",
              font=mono, fill="#c2b7cc")
    image.save(a.output)


if __name__ == "__main__":
    main()
