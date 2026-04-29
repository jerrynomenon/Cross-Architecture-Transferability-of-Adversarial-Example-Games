from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORE_SCRIPTS = ROOT / "core_scripts"
sys.path.insert(0, str(ROOT))
