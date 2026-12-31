"""Tests for win_fast_bridge helper logic (zero external processes needed)."""
from __future__ import annotations

import json

from quad_soma.win_fast_bridge import _want_stream


def test_want_stream_detection():
    assert _want_stream({"Accept": "text/event-stream"}, b"") is True
    assert _want_stream({}, json.dumps({"stream": True}).encode()) is True
    assert _want_stream({}, json.dumps({"stream": False}).encode()) is False
    assert _want_stream({"Content-Type": "application/json"}, b"not-json") is False
