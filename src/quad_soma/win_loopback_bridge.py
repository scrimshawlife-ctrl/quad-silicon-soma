#!/usr/bin/env python3
"""Loopback-only HTTP bridge from WSL2 127.0.0.1:18081 -> Windows 127.0.0.1:18081.

Invokes Windows `curl.exe` with stdin closed and passes Authorization/Content-Type
headers via a short-lived `-K` config file (never in argv, never logged).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CURL_EXE = "/mnt/c/Windows/System32/curl.exe"
WIN_TEMP_WSL = Path(os.environ.get("WIN_TEMP_WSL", "/tmp"))
WIN_TEMP_WIN = os.environ.get("WIN_TEMP_WIN", r"C:\Temp")
STATUS_MARKER = b"\n__SOMA_BRIDGE_STATUS__:"


def _escape_curl_cfg(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "")


def _relay_via_curl(
    method: str,
    target_port: int,
    path: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: int,
) -> tuple[int, bytes, str]:
    url = f"http://127.0.0.1:{target_port}{path}"
    cfg_name = f"soma-bridge-{uuid.uuid4().hex}.cfg"
    cfg_wsl = WIN_TEMP_WSL / cfg_name
    cfg_win = f"{WIN_TEMP_WIN}\\{cfg_name}"

    cfg_lines: list[str] = []
    for key in ("Authorization", "Content-Type"):
        val = headers.get(key)
        if val:
            cfg_lines.append(f'header = "{key}: {_escape_curl_cfg(val)}"')

    cmd = [
        CURL_EXE,
        "-sS",
        "--max-time",
        str(timeout_s),
        "-X",
        method,
        "-o",
        "-",
        "-w",
        "\n__SOMA_BRIDGE_STATUS__:%{http_code}",
    ]
    if cfg_lines:
        WIN_TEMP_WSL.mkdir(parents=True, exist_ok=True)
        cfg_wsl.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
        try:
            os.chmod(cfg_wsl, 0o600)
        except OSError:
            pass
        cmd += ["-K", cfg_win]
    if method == "POST":
        cmd += ["--data-binary", "@-"]
    cmd.append(url)

    try:
        proc = subprocess.run(
            cmd,
            input=body if method == "POST" else b"",
            capture_output=True,
            timeout=timeout_s + 15,
        )
    except Exception as exc:
        err = json.dumps({"error": {"message": f"bridge relay failed: {exc}", "type": "bridge_error"}}).encode("utf-8")
        return 502, err, "application/json; charset=utf-8"
    finally:
        if cfg_wsl.exists():
            try:
                cfg_wsl.unlink()
            except OSError:
                pass

    out = proc.stdout
    idx = out.rfind(STATUS_MARKER)
    if idx == -1:
        detail = (proc.stderr or out).decode("utf-8", errors="replace").strip()[:400]
        err = json.dumps({"error": {"message": f"bridge curl error: {detail}", "type": "bridge_error"}}).encode("utf-8")
        return 502, err, "application/json; charset=utf-8"

    resp_body = out[:idx]
    status_raw = out[idx + len(STATUS_MARKER) :].strip()
    try:
        status_code = int(status_raw)
    except ValueError:
        status_code = 502
    if status_code == 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()[:400] or "upstream connection refused"
        err = json.dumps({"error": {"message": f"bridge upstream error: {detail}", "type": "bridge_error"}}).encode("utf-8")
        return 502, err, "application/json; charset=utf-8"

    return status_code, resp_body, "application/json; charset=utf-8"


def make_handler(target_port: int, timeout_s: int):
    class _BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _forward(self, method: str) -> None:
            length = 0
            if method == "POST":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
            body = self.rfile.read(length) if length > 0 else b""
            hdrs: dict[str, str] = {}
            for k in ("Authorization", "Content-Type"):
                v = self.headers.get(k)
                if v:
                    hdrs[k] = v
            status, resp_body, content_type = _relay_via_curl(method, target_port, self.path, hdrs, body, timeout_s)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            if resp_body:
                self.wfile.write(resp_body)

        def do_GET(self) -> None:
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

    return _BridgeHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Loopback-only WSL2 -> Windows curl.exe HTTP bridge.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--target-port", type=int, default=18081)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.target_port, args.timeout))
    srv.daemon_threads = True
    print(f"win_loopback_bridge listening on http://{args.host}:{args.port} -> win://127.0.0.1:{args.target_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
