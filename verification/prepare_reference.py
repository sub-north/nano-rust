"""Export only the pinned reference tree, never needed by Cargo or the app."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REV = "506bca060fc2ab2adf97c5b8c674976a054d35a0"
TREE = "1709ed6ebcc2d8f8f1ef18eba74de23871feecfe"


def git(*args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=ROOT / "upstream")
    dest = parser.parse_args().destination.absolute()
    if dest.exists() or dest.is_symlink():
        parser.error(f"Choose a new directory. Already present: {dest}")
    try:
        tree = git("rev-parse", "--verify", f"{REV}:upstream").decode().strip()
    except subprocess.CalledProcessError:
        parser.error(f"Reference history missing. Run git fetch --no-tags --depth=1 origin {REV}")
    if tree != TREE:
        parser.error("Unexpected reference tree")
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "reference.zip"
        git("archive", "--format=zip", f"--output={archive}", tree)
        with zipfile.ZipFile(archive) as source:
            dest.mkdir(parents=True)
            source.extractall(dest)
    if dest.resolve().is_relative_to(ROOT):
        # The parent ignores /upstream/. Give the oracle a separate Git boundary
        # so its git ls-files --others --exclude-standard can see the inputs.
        # No commits, remotes or changes to the parent index are needed.
        subprocess.run(["git", "init", "--quiet", str(dest)], check=True)
    print(f"Exported Nanolize verification tree {tree} to {dest}")


if __name__ == "__main__":
    main()
