"""Unit tests for npu_dreamer.py (offline mock NPU + idempotent cursor)."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import npu_dreamer  # noqa: E402


def _mock_npu():
    class H(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            reply = json.dumps({
                "ok": False,
                "failure_mode": "table_sort",
                "root_cause": "Rows not sorted numerically by Age.",
                "lesson": "Always verify numeric column sort order in markdown tables.",
                "chosen": "| Name | Age |\n|------|-----|\n| Bob | 25 |\n| Ann | 31 |\n| Cy | 40 |",
            })
            body = json.dumps({
                "choices": [{"message": {"role": "assistant", "content": reply}}]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_dream_once_is_idempotent(tmp_path: Path):
    bundle = tmp_path / "b.soma"
    (bundle / "experience").mkdir(parents=True)
    (bundle / "experience" / "2026-12-31.jsonl").write_text(
        json.dumps({"kind": "turn", "id": "t1", "data": {"prompt": "Sort table", "response": "bad table", "tool_guard": ["v"]}}) + "\n",
        encoding="utf-8",
    )
    srv, url = _mock_npu()
    try:
        r1 = npu_dreamer.dream_once(
            bundle_root=bundle,
            dpo_out=tmp_path / "dpo.jsonl",
            handbook_out=tmp_path / "hb.json",
            state_path=tmp_path / "state.json",
            extra_failures=[],
            base_url=url,
            model="mock",
            limit=5,
        )
        assert r1["processed"] == 1
        assert r1["dpo_added"] == 1
        assert r1["total_lessons"] == 1

        # Second pass skips already-seen item!
        r2 = npu_dreamer.dream_once(
            bundle_root=bundle,
            dpo_out=tmp_path / "dpo.jsonl",
            handbook_out=tmp_path / "hb.json",
            state_path=tmp_path / "state.json",
            extra_failures=[],
            base_url=url,
            model="mock",
            limit=5,
        )
        assert r2["processed"] == 0
        assert r2["dpo_added"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
