"""Unit tests for Quad-Silicon Stack Doctor (`scripts/quad_stack_doctor.py`)."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import quad_stack_doctor as doctor  # noqa: E402


def _serve_json(payload: dict[str, Any], code: int = 200) -> tuple[ThreadingHTTPServer, int]:
    class _H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, int(srv.server_address[1])


def test_stack_doctor_passes_when_required_services_healthy_and_fails_on_down_required() -> None:
    s1, p1 = _serve_json({"status": "ok", "version": "1.9.0", "npu_engine": "rust:cascade:d3:edge+d3:nano+reflex"})
    s2, p2 = _serve_json({"status": "ok", "engine": "dense_rolm_cuda_cpp_v4", "compiler": "ftlc-cuda", "cuda_graph_buckets": [1, 4, 8, 16, 64]})
    try:
        rep_ok = doctor.run_doctor(
            [
                doctor.ProbeSpec("proxy", "Zen 5", f"http://127.0.0.1:{p1}/health", required=True),
                doctor.ProbeSpec("reflex", "RTX 5060 Ti", f"http://127.0.0.1:{p2}/health", required=True),
                doctor.ProbeSpec("npu", "XDNA2", f"http://127.0.0.1:{p1}/v1/systemone", required=True, mode="tcp"),
                doctor.ProbeSpec("optional-edge", "XDNA2", "http://127.0.0.1:1/edge", required=False, mode="tcp"),
            ],
            timeout_s=1.0,
        )
        assert rep_ok["ok"] is True
        assert rep_ok["required_healthy"] == 3
        assert rep_ok["required_total"] == 3

        rep_bad = doctor.run_doctor(
            [
                doctor.ProbeSpec("proxy", "Zen 5", f"http://127.0.0.1:{p1}/health", required=True),
                doctor.ProbeSpec("down", "Radeon", "http://127.0.0.1:1/health", required=True),
            ],
            timeout_s=0.5,
        )
        assert rep_bad["ok"] is False
        assert rep_bad["required_healthy"] == 1
        assert rep_bad["required_total"] == 2
    finally:
        s1.shutdown()
        s2.shutdown()
