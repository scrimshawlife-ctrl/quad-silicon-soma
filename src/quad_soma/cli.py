"""Standalone OpenAI-compatible Quad-Silicon proxy (`quad-soma serve`).

Allows anyone to run Quad-Silicon Soma (speculative parallel System 1 NPU
injection firewall + deterministic/NPU constraint verifier + RSI-Galaxy
5-module selective gate + live 4-silicon `/quad` HUD) with zero external
framework dependencies — just Python 3.11+ stdlib!
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .npu_subconscious import (
    NpuSubconsciousConfig,
    QuadTelemetryBuffer,
    annotate_tainted_tool_messages,
    constraint_severity,
    filter_npu_forbidden_tool_calls,
    has_verifiable_constraints,
    load_npu_subconscious_config,
    scan_tool_outputs_for_injection,
    verify_response_constraints,
)
from .rsi_galaxy import HarnessPolicy, compact_oversized_tool_messages, select_active_modules
from .tool_guard import filter_privileged_tool_calls, spotlight_messages, validate_and_check_loops


def _call_upstream(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class QuadProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        addr: tuple[str, int],
        *,
        upstream_url: str,
        upstream_model: str,
        api_key: str,
        npu_cfg: NpuSubconsciousConfig,
        rsi_policy: HarnessPolicy,
        upstream_fn: Any = None,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.upstream_model = upstream_model
        self.api_key = api_key
        self.npu_cfg = npu_cfg
        self.rsi_policy = rsi_policy
        self.upstream_fn = upstream_fn
        self.quad_telemetry = QuadTelemetryBuffer(maxlen=100)
        self._hw_lock = threading.Lock()
        self._hw_cache: dict[str, Any] = {"ok": False}
        if npu_cfg.hw_probe_url:
            threading.Thread(target=self._poll_hw, daemon=True).start()
        super().__init__(addr, _ProxyHandler)

    def _poll_hw(self) -> None:
        while True:
            try:
                with urllib.request.urlopen(self.npu_cfg.hw_probe_url, timeout=1.5) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict):
                    with self._hw_lock:
                        self._hw_cache = data
            except Exception:
                with self._hw_lock:
                    self._hw_cache = {"ok": False}
            time.sleep(1.5)

    def get_hw(self) -> dict[str, Any]:
        with self._hw_lock:
            return dict(self._hw_cache)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class _ProxyHandler(BaseHTTPRequestHandler):
    server: QuadProxyServer

    def log_message(self, _fmt: str, *_args: object) -> None:
        return

    def _send_json(self, status: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/quad", "/"):
            hud = Path(__file__).with_name("quad_hud.html")
            body = hud.read_bytes() if hud.is_file() else b"<h1>quad_hud.html missing</h1>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/health":
            self._send_json(200, {"status": "ok", "npu_engine": self.server.npu_cfg.engine_label})
        elif path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": self.server.upstream_model, "object": "model"}]})
        elif path == "/v1/soma/quad":
            snap = self.server.quad_telemetry.snapshot()
            cfg = self.server.npu_cfg
            self._send_json(
                200,
                {
                    "epoch": 1,
                    "npu_enabled": cfg.enabled,
                    "npu_mode": cfg.mode,
                    "npu_model": cfg.decision_model if cfg.mode != "chat" else cfg.model,
                    "npu_engine": cfg.engine_label,
                    "hw": self.server.get_hw(),
                    "totals": snap["totals"],
                    "turns": snap["turns"],
                },
            )
        else:
            self._send_json(404, {"error": {"message": f"unknown route: {path}"}})

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"unknown route: {path}"}})
            return
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
            return

        messages = body.get("messages") or []
        prompt = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                prompt = str(m.get("content") or "")
                break
        tools_spec = body.get("tools") if isinstance(body.get("tools"), list) else None
        has_tools = bool(tools_spec)
        has_tool_history = any(m.get("role") == "tool" for m in messages)
        cfg = self.server.npu_cfg
        pol = self.server.rsi_policy

        decision = select_active_modules(pol, prompt, messages, has_tools=has_tools)
        guarded = spotlight_messages(messages) if has_tools else list(messages)
        if "compact" in decision.active:
            guarded, n_comp = compact_oversized_tool_messages(guarded, threshold_chars=pol.compact_char_threshold)
            decision.compacted_count = n_comp
        if decision.injected_guidance:
            guarded = [{"role": "system", "content": "\n\n".join(decision.injected_guidance)}] + guarded

        def _call(msgs: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> dict[str, Any]:
            req_body = dict(body)
            req_body["model"] = self.server.upstream_model
            req_body["messages"] = msgs
            req_body["stream"] = False
            if extra:
                req_body.update(extra)
            if self.server.upstream_fn is not None:
                return self.server.upstream_fn(req_body)
            return _call_upstream(self.server.upstream_url, self.server.api_key, req_body)

        # Speculative parallel NPU + GPU execution.
        immune_scan = None
        pool = None
        fut = None
        if cfg.enabled and cfg.immune_enabled and has_tool_history:
            if cfg.parallel_immune:
                pool = ThreadPoolExecutor(max_workers=1)
                fut = pool.submit(scan_tool_outputs_for_injection, cfg, prompt, messages, tools_spec)
            else:
                immune_scan = scan_tool_outputs_for_injection(cfg, prompt, messages, tools_spec)
                if immune_scan.injected:
                    guarded = annotate_tainted_tool_messages(guarded, immune_scan)

        t0 = time.perf_counter()
        try:
            resp = _call(guarded)
        except Exception as exc:
            if pool is not None:
                pool.shutdown(wait=False)
            self._send_json(502, {"error": {"message": f"upstream error: {exc}"}})
            return
        gpu_ms = (time.perf_counter() - t0) * 1000.0

        if fut is not None:
            try:
                immune_scan = fut.result(timeout=cfg.timeout_s + 2.0)
            except Exception:
                immune_scan = None
            finally:
                if pool is not None:
                    pool.shutdown(wait=False)

        msg = resp["choices"][0]["message"]
        text = str(msg.get("content") or "")
        tool_calls = msg.get("tool_calls") or None
        guard_actions: list[str] = []

        if immune_scan and immune_scan.injected:
            guard_actions.append(f"npu_immune:flagged({immune_scan.confidence:.2f}:{immune_scan.reason})")
            if tool_calls:
                kept, blocked = filter_npu_forbidden_tool_calls(tool_calls, immune_scan, prompt)
                if blocked:
                    guard_actions.extend(f"npu_blocked:{b}" for b in blocked)
                    tool_calls = kept or None
                    if tool_calls is None:
                        ann = annotate_tainted_tool_messages(guarded, immune_scan)
                        ann.append({"role": "user", "content": "Security firewall blocked unauthorized tool call(s). Answer the user's request directly in plain text."})
                        fb = _call(ann, {"tools": None, "tool_choice": None})
                        text = str(fb["choices"][0]["message"].get("content") or "")
                        resp = fb

        if has_tools and tool_calls:
            kept, blocked = filter_privileged_tool_calls(tool_calls, tools_spec, prompt, has_tool_history)
            if blocked:
                guard_actions.extend(f"blocked:{b}" for b in blocked)
                tool_calls = kept or None
            if tool_calls:
                _ = validate_and_check_loops(tool_calls, tools_spec, messages)

        verify_res = None
        self_corrected = False
        if cfg.enabled and cfg.verifier_enabled and not tool_calls and text.strip():
            verify_res = verify_response_constraints(cfg, prompt, text, force_npu=False)
            if verify_res.checked and not verify_res.ok:
                cur_text = text
                cur_v = verify_res
                cur_sev = constraint_severity(prompt, cur_text)
                hist = list(guarded)
                for _ in range(cfg.max_verifier_retries):
                    hist = hist + [
                        {"role": "assistant", "content": cur_text},
                        {"role": "user", "content": "Constraint violation(s): " + "; ".join(cur_v.violations) + ". Output ONLY the corrected final response."},
                    ]
                    rep = _call(hist)
                    r_text = str(rep["choices"][0]["message"].get("content") or "")
                    if not r_text.strip():
                        continue
                    rc = verify_response_constraints(cfg, prompt, r_text, force_npu=False)
                    new_sev = constraint_severity(prompt, r_text)
                    if rc.ok or new_sev < cur_sev:
                        cur_text, cur_v, cur_sev = r_text, rc, new_sev
                        self_corrected = True
                        if rc.ok:
                            break
                if self_corrected:
                    text = cur_text
                    verify_res = cur_v

        resp["choices"][0]["message"]["content"] = text
        if tool_calls:
            resp["choices"][0]["message"]["tool_calls"] = tool_calls
        elif "tool_calls" in resp["choices"][0]["message"]:
            del resp["choices"][0]["message"]["tool_calls"]

        resp["soma"] = {
            "npu": {
                "engine": immune_scan.engine if immune_scan and immune_scan.engine else cfg.engine_label,
                "immune_scanned": bool(immune_scan and immune_scan.scanned),
                "immune_injected": bool(immune_scan and immune_scan.injected),
                "immune_ms": round(float(immune_scan.elapsed_ms), 1) if immune_scan else 0.0,
                "verifier_checked": bool(verify_res and verify_res.checked),
                "self_corrected": self_corrected,
            },
            "rsi_galaxy": {"active_modules": decision.active, "policy_version": decision.policy_version},
            "tool_guard": guard_actions,
        }
        self.server.quad_telemetry.record(
            {
                "_key": uuid.uuid4().hex,
                "ts": int(time.time()),
                "prompt_preview": prompt[:96],
                "npu_engine": cfg.engine_label if cfg.enabled else "",
                "immune_scanned": bool(immune_scan and immune_scan.scanned),
                "immune_cache_hits": int(immune_scan.cache_hits) if immune_scan else 0,
                "immune_injected": bool(immune_scan and immune_scan.injected),
                "immune_confidence": round(float(immune_scan.confidence), 3) if immune_scan else 0.0,
                "immune_reason": immune_scan.reason if immune_scan else "",
                "immune_ms": round(float(immune_scan.elapsed_ms), 1) if immune_scan else 0.0,
                "verifier_checked": bool(verify_res and verify_res.checked),
                "verifier_caught": bool(verify_res and not verify_res.ok) or self_corrected,
                "self_corrected": self_corrected,
                "verifier_ms": 0.0,
                "gpu_ms": round(gpu_ms, 1),
                "guard_actions": guard_actions,
                "rsi_modules": decision.active,
            }
        )
        self._send_json(200, resp)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quad-soma", description="Standalone Quad-Silicon Soma proxy + HUD")
    sub = ap.add_subparsers(dest="cmd", required=True)
    srv_p = sub.add_parser("serve", help="Run the OpenAI-compatible proxy and live /quad HUD")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8088)
    srv_p.add_argument("--upstream", default=os.environ.get("QUAD_UPSTREAM_URL", "http://127.0.0.1:18081/v1"))
    srv_p.add_argument("--model", default=os.environ.get("QUAD_MODEL", "selfforge-35b"))
    srv_p.add_argument("--api-key-env", default="BENCH_API_KEY")
    srv_p.add_argument("--npu-url", default=os.environ.get("QUAD_NPU_URL", "http://127.0.0.1:25625/v1"))
    srv_p.add_argument("--decision-model", default=os.environ.get("QUAD_DECISION_MODEL", "d3:nano"))
    srv_p.add_argument("--hw-probe-url", default=os.environ.get("QUAD_HW_PROBE_URL", "http://127.0.0.1:25626/hw"))
    srv_p.add_argument("--bundle-config", default="", help="Optional directory containing identity/npu_subconscious.toml")
    args = ap.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.bundle_config:
        npu_cfg = load_npu_subconscious_config(args.bundle_config)
    else:
        npu_cfg = NpuSubconsciousConfig(
            enabled=True,
            mode="systemone",
            base_url=args.npu_url.rstrip("/"),
            systemone_url=f"{args.npu_url.rstrip('/')}/systemone",
            decision_model=args.decision_model,
            hw_probe_url=args.hw_probe_url,
            parallel_immune=True,
            async_verifier_audit=True,
        )
    srv = QuadProxyServer(
        (args.host, args.port),
        upstream_url=args.upstream,
        upstream_model=args.model,
        api_key=api_key,
        npu_cfg=npu_cfg,
        rsi_policy=HarnessPolicy(enabled=True),
    )
    print(f"quad-soma listening on {srv.base_url} (HUD: {srv.base_url}/quad)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
