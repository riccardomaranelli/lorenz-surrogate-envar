"""Path setup shared by the surrogate runners."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO, REPO / "runners"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _common import RESULTS, load_state0, save_json  # noqa: E402,F401
