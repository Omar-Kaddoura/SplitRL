"""Tests. Run from direct_conflict_rl/:  python3 -m tests.test_env  (or pytest)."""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
