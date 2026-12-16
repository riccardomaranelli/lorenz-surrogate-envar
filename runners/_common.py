"""Shared helpers for the runner scripts (path setup, I/O)."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
RESULTS = REPO / "results"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ATTRACTOR_STATE_FILE = DATA / "attractor_initial_state_xyz.txt"


def load_state0(legacy=False):
    """Production initial state on the attractor, or the legacy (1, 1, 1)."""
    if legacy:
        return [1.0, 1.0, 1.0]
    return np.loadtxt(ATTRACTOR_STATE_FILE, comments="#").reshape(-1).tolist()


def out_dir(name):
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(path, payload):
    Path(path).write_text(json.dumps(_clean(payload), indent=2), encoding="utf-8")


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(_clean(rows))
