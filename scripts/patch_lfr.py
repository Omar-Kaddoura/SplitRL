"""Patch the LFR sources (pinned commit 30e3282) before building [D28].

Four functions are declared `int` but never return a value (undefined
behaviour in C++). Clang on macOS tolerates it; GCC with -O3 on Linux can
turn it into an endless loop, so LFR hung on WSL for every seed. We add
`return 0;` before each function's closing brace. The patch checks the exact
lines first and is safe to run more than once.
"""
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/lfr_ovp/Sources")
# (file, 1-based line of the function's closing brace)
FIXES = [("print.cpp", 12), ("print.cpp", 21), ("histograms.cpp", 643), ("histograms.cpp", 672)]
MARK = "\treturn 0;  // added by scripts/patch_lfr.py"

for name in sorted({f for f, _ in FIXES}):
    path = SRC / name
    lines = path.read_text().split("\n")
    if any(MARK in l for l in lines):
        print(f"{name}: already patched")
        continue
    for _, ln in sorted((x for x in FIXES if x[0] == name), key=lambda x: -x[1]):
        assert lines[ln - 1].strip() == "}", f"{name}:{ln} is not a closing brace; source changed?"
        lines.insert(ln - 1, MARK)                     # bottom-up keeps line numbers valid
    path.write_text("\n".join(lines))
    print(f"{name}: patched")
