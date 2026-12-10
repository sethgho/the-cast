#!/usr/bin/env python3
"""Prove that the contact sheet of `sethmoji_source.py` holds candidates of different sizes.

    python3 test_sethmoji_source_sheet.py

Two claims, run against `sethmoji_source.sheet` itself with clips that ffmpeg makes:

1. **Three candidates of three sizes give one sheet**: three rows of six cells. Before, ffmpeg
   refused to stack rows of different widths, and no sheet was written.
2. **One candidate gives a sheet of one row.**

No GPU, no network, no writes outside a temporary folder.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sethmoji_source as S  # noqa: E402

SIZES = ["200x114", "350x320", "480x270"]


def clip(path, size):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"testsrc=size={size}:rate=16:duration=2", "-pix_fmt", "yuv420p", path], check=True)


def size_of(path):
    if not os.path.exists(path):
        return None
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    return tuple(int(v) for v in out.stdout.strip().split(","))


def main():
    failed = 0

    def check(claim, got, want):
        nonlocal failed
        ok = got == want
        failed += 0 if ok else 1
        print(("ok   " if ok else "FAIL ") + claim + ("" if ok else f": got {got}, want {want}"))

    w, h = S.CELL
    with tempfile.TemporaryDirectory() as d:
        for k, size in enumerate(SIZES):
            clip(f"{d}/c{k}.mp4", size)
        S.sheet(d)
        check("three candidates of three sizes give three rows of six cells", size_of(f"{d}/sheet.png"), (6 * w, 3 * h))
    with tempfile.TemporaryDirectory() as d:
        clip(f"{d}/c0.mp4", SIZES[0])
        S.sheet(d)
        check("one candidate gives one row of six cells", size_of(f"{d}/sheet.png"), (6 * w, h))

    print("FAILED" if failed else "all claims hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
