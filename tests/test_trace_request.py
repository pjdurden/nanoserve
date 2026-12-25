"""The trace in docs/ONE_REQUEST.md is what the engine does today, not what it did once."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trace_request import trace


def test_the_walkthrough_shows_the_trace_the_script_prints():
    assert "\n".join(trace()) in (ROOT / "docs" / "ONE_REQUEST.md").read_text()
