"""Offline test configuration for Paper Agent."""

import os
import sys
from pathlib import Path

os.environ.setdefault("PAPER_AGENT_AUTO_INGEST", "false")

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
