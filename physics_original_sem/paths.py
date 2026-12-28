"""Locate the pinned simulator and the external weight directory in a checkout."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
# Upstream uses absolute imports inside sem_fastgym.
sys.path.insert(0, str(ROOT / "vendor"))
