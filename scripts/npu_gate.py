"""One loopback worker for *both* FLM endpoints in a qualification run."""
from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

DRAFT = "/v1/chat/completions"
SCAN = "/v1/systemone"


class _Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 closes each downstream socket. A keep-alive client must not
    # monopolize the worker after receiving a response.
    timeout = 5

    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path not in (DRAFT, SCAN):
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= 4 * 1024 * 1024 or "Transfer-Encoding" in self.headers:
            self.send_error(400)
            return
        body = self.rfile.read(size)
        if len(body) != size:
            self.send_error(400)
            return
        try:
            result = self.server.forward(self.path, body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)
        except (OSError, HTTPException, RuntimeError):
            # A transport timeout is ambiguous. FLM could still be processing
            # this request. Never send more traffic after losing the response.
            self.server.failed.set()
            self.send_error(503)


class NpuGate(HTTPServer):
    """Single consumer. Never run a second worker or follow upstream redirects."""
    request_queue_size = 32

    def __init__(self, port, check):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.upstream_port = port
        self.check = check
        self.failed = threading.Event()
        self.lock = threading.Lock()
        self.active = self.peak = self.drafts = self.scans = 0

    def handle_error(self, *args):
        self.failed.set()

    def healthy(self):
        if self.failed.is_set():
            raise RuntimeError("NPU request failed, refusing more work")
        self.check()

    def forward(self, path, body):
        self.healthy()
        conn = HTTPConnection("127.0.0.1", self.upstream_port, timeout=20)
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.drafts += int(path == DRAFT)
            self.scans += int(path == SCAN)
        try:
            conn.request("POST", path, body, {"Content-Type": "application/json", "Authorization": "Bearer flm"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200 or not data:
                raise RuntimeError("NPU backend failed")
            return data
        finally:
            conn.close()
            with self.lock:
                self.active -= 1

    def snapshot(self):
        self.healthy()
        with self.lock:
            if self.active:
                raise RuntimeError("NPU request still active at block boundary")
            result = {"drafts": self.drafts, "scans": self.scans, "peak": self.peak}
            self.drafts = self.scans = self.peak = 0
            return result


@contextmanager
def bounded_npu(port, check=lambda: None):
    with NpuGate(port, check) as gate:
        thread = threading.Thread(target=gate.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield gate
        finally:
            gate.shutdown()
            thread.join()
