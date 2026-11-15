"""Experiment entry points. Run from direct_conflict_rl/:  python3 -m experiments.<name>"""
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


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
