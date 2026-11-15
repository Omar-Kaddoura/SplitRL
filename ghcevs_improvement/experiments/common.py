"""Helpers so long experiments stay gentle on a laptop and can be resumed."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def be_gentle():
    """Lowest CPU priority: the OS serves every other app first.
    Works on Linux/macOS (nice) and Windows (IDLE priority class)."""
    try:
        if os.name == "nt":
            import ctypes
            IDLE_PRIORITY_CLASS = 0x40
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), IDLE_PRIORITY_CLASS)
        else:
            os.nice(19)
    except (OSError, AttributeError):
        pass


def load_done(path, key_fields):
    """Rows already in a results CSV, keyed by key_fields (for resuming)."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {tuple(r[k] for k in key_fields): r for r in csv.DictReader(f)}


def append_row(path, row):
    """Append one row, writing the header if the file is new."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
