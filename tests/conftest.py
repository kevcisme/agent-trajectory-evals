"""Shared fixtures for trajectory grading tests."""

from __future__ import annotations

# Makes `src/` imports work even if pytest is invoked without pythonpath.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
