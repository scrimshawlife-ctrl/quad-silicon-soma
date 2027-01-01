"""Exercise the real loopback gate without an NPU or model weights."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

import pytest

from npu_gate import DRAFT, SCAN, bounded_npu
from quad_soma.specagent import _post_json
from qualify_scheduler import heartbeat


@contextmanager
def backend(status=200):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            with self.server.lock:
                self.server.active += 1
                self.server.peak = max(self.server.active, self.server.peak)
                self.server.paths.append(self.path)
            time.sleep(.02)
            with self.server.lock:
                self.server.active -= 1
            self.send_response(status)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.lock = threading.Lock()
        server.active = server.peak = 0
        server.paths = []
        worker = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def test_mixed_six_clients_never_overlap():
    ready = threading.Barrier(6, timeout=4)
    with backend() as server, bounded_npu(server.server_port) as gate:
        def dispatch(path):
            ready.wait()
            return _post_json(gate.url + path, {}, "", 4)

        with ThreadPoolExecutor(max_workers=6) as pool:
            assert list(pool.map(dispatch, [DRAFT, SCAN] * 3)) == [{}] * 6
        assert server.peak == 1 and len(server.paths) == 6
        assert gate.snapshot() == {"drafts": 3, "scans": 3, "peak": 1}
        assert gate.snapshot() == {"drafts": 0, "scans": 0, "peak": 0}


def test_backend_error_latches_the_gate_closed():
    with backend(503) as server, bounded_npu(server.server_port) as gate:
        for path in (DRAFT, SCAN):
            with pytest.raises(RuntimeError, match="503"):
                _post_json(gate.url + path, {}, "", 3)
        assert server.paths == [DRAFT]
        with pytest.raises(RuntimeError, match="refusing"):
            gate.snapshot()


def test_external_stop_and_stale_heartbeat(tmp_path, monkeypatch):
    signal = tmp_path / "monitor"
    signal.write_text("OK")
    heartbeat(signal)
    now = signal.stat().st_mtime
    monkeypatch.setattr(time, "time", lambda: now + 13)
    with pytest.raises(RuntimeError):
        heartbeat(signal)
    signal.write_text("STOP")
    with backend() as server, bounded_npu(server.server_port, lambda: heartbeat(signal)) as gate:
        with pytest.raises(RuntimeError, match="503"):
            _post_json(gate.url + SCAN, {}, "", 3)
        assert not server.paths
