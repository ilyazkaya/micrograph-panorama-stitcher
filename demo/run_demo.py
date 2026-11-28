"""Run the stitcher on the eight included retinal TIFFs and their sidecars."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("legacy", "corrected"), default="legacy")
    parser.add_argument("-o", "--output", type=Path, default=Path("demo_output"))
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    tiles = [directory / "tiles" / f"Scan_{i}_ch1.tif" for i in range(150, 158)]
    command = [sys.executable, str(directory.parent / "stitch_cell_panoramas.py"),
               "--output", str(args.output), "--mode", args.mode, *map(str, tiles)]
    return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
