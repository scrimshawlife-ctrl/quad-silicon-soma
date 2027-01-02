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
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .npu_subconscious import NpuSubconsciousConfig, load_npu_subconscious_config
from .rsi_galaxy import HarnessPolicy
from .telemetry import QuadTelemetryBuffer
from .budget import BudgetExceeded
from .turn import InvalidTurn, UpstreamError, request_budget, run_chat_turn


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
        self._closing = threading.Event()
        self._poller: threading.Thread | None = None
        super().__init__(addr, _ProxyHandler)
        if npu_cfg.hw_probe_url:
            self._poller = threading.Thread(target=self._poll_hw, daemon=True)
            self._poller.start()

    def server_close(self) -> None:
        self._closing.set()
        super().server_close()
        if self._poller is not None:
            self._poller.join(timeout=2.0)

    def _poll_hw(self) -> None:
        while not self._closing.is_set():
            try:
                with urllib.request.urlopen(self.npu_cfg.hw_probe_url, timeout=1.5) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict):
                    with self._hw_lock:
                        self._hw_cache = data
            except Exception:
                with self._hw_lock:
                    self._hw_cache = {"ok": False}
            self._closing.wait(1.5)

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

        try:
            budget = request_budget(body)

            def remote(payload):
                return _call_upstream(self.server.upstream_url, self.server.api_key, payload, budget.timeout(300))

            upstream = self.server.upstream_fn or remote
            response, event = run_chat_turn(
                body, self.server.upstream_model, self.server.npu_cfg, self.server.rsi_policy, upstream, budget=budget
            )
        except InvalidTurn as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
            return
        except BudgetExceeded as exc:
            self._send_json(504 if str(exc) == "deadline" else 503, {
                "error": {"message": str(exc), "type": "turn_budget", "limit": str(exc)},
            })
            return
        except UpstreamError as exc:
            self._send_json(502, {"error": {"message": f"upstream error: {exc}"}})
            return
        self.server.quad_telemetry.record(event)
        self._send_json(200, response)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quad-soma", description="Quad-Silicon Soma CLI (serve, up, hw-probe)")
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

    up_p = sub.add_parser("up", help="Launch a turnkey Quad-Silicon Soma stack profile")
    up_p.add_argument("--profile", choices=("standalone", "cpu-reflex", "swarm-4x2"), default="cpu-reflex")
    up_p.add_argument("--upstream", default=os.environ.get("QUAD_UPSTREAM_URL", "http://127.0.0.1:18081/v1"))
    up_p.add_argument("--model", default=os.environ.get("QUAD_MODEL", "selfforge-35b"))
    up_p.add_argument("--proxy-port", type=int, default=8088)
    up_p.add_argument("--reflex-port", type=int, default=18085)
    up_p.add_argument("--hw-probe-port", type=int, default=52626)
    up_p.add_argument("--npu-url", default=os.environ.get("QUAD_NPU_URL", ""))
    up_p.add_argument("--cascade-edge-url", default=os.environ.get("QUAD_CASCADE_EDGE_URL", ""))
    up_p.add_argument("--safetensors", default=os.environ.get("QUAD_BGE_SAFETENSORS", ""))
    up_p.add_argument("--tokenizer", default=os.environ.get("QUAD_BGE_TOKENIZER", ""))
    up_p.add_argument("--dry-run", action="store_true", help="Print the planned commands without launching")

    hw_p = sub.add_parser("hw-probe", help="Run the cross-platform 4-silicon hardware probe (Linux sysfs/NVML or Windows CIM)")
    hw_p.add_argument("--host", default="127.0.0.1")
    hw_p.add_argument("--port", type=int, default=52626)

    mcpfs_p = sub.add_parser("mcpfs", help="Manage openai/mcpfs integration with Hermes Agent")
    mcpfs_sub = mcpfs_p.add_subparsers(dest="mcpfs_cmd", required=True)

    m_doc = mcpfs_sub.add_parser("doctor", help="Check FUSE, mcpfs-fusefs flags, Hermes config, and Dense ROLM readiness")
    m_doc.add_argument("--hermes-home", default="")
    m_doc.add_argument("--mount", default="/mnt/mcp")
    m_doc.add_argument("--mcpfs-bin", default="")
    m_doc.add_argument("--dense-url", default="http://127.0.0.1:18085")
    m_doc.add_argument("--json", action="store_true")

    m_plan = mcpfs_sub.add_parser("plan", help="Classify Hermes mcp_servers and print the hybrid mcpfs mount plan")
    m_plan.add_argument("--hermes-home", default="")
    m_plan.add_argument("--mount", default="/mnt/mcp")
    m_plan.add_argument("--mcpfs-bin", default="")
    m_plan.add_argument("--json", action="store_true")

    m_sys = mcpfs_sub.add_parser("systemd", help="Render a hardened systemd --user unit with stale-mount cleanup")
    m_sys.add_argument("--hermes-home", default="")
    m_sys.add_argument("--mount", default="/mnt/mcp")
    m_sys.add_argument("--mcpfs-bin", default="")
    m_sys.add_argument("--out", default="")

    m_tok = mcpfs_sub.add_parser("token", help="Read or refresh a Hermes MCP OAuth token (PR #26 JSON format)")
    m_tok.add_argument("server", help="Server name matching ~/.hermes/mcp-tokens/<safe>.json")
    m_tok.add_argument("--hermes-home", default="")
    m_tok.add_argument("--server-url", default="")
    m_tok.add_argument("--no-refresh", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "up":
        from .supervisor import build_profile_plan, run_supervisor

        plan = build_profile_plan(
            args.profile,
            upstream=args.upstream,
            model=args.model,
            proxy_port=args.proxy_port,
            reflex_port=args.reflex_port,
            hw_probe_port=args.hw_probe_port,
            npu_url=args.npu_url,
            cascade_edge_url=args.cascade_edge_url,
            safetensors=args.safetensors,
            tokenizer=args.tokenizer,
        )
        return run_supervisor(plan, dry_run=args.dry_run)

    if args.cmd == "hw-probe":
        from .quad_hw_probe import main as hw_main

        return hw_main(["--host", args.host, "--port", str(args.port)])

    if args.cmd == "mcpfs":
        from .hermes_mcpfs import (
            OAuthTokenError,
            build_mcpfs_mount_plan,
            read_or_refresh_hermes_oauth_token,
            render_container_mount_snippet,
            render_systemd_unit,
            run_mcpfs_doctor,
            write_token_helper_scripts,
        )

        home = args.hermes_home or None
        if args.mcpfs_cmd == "doctor":
            report = run_mcpfs_doctor(
                hermes_home=home,
                mount_path=args.mount,
                mcpfs_bin=args.mcpfs_bin or None,
                dense_url=args.dense_url or None,
            )
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                caps = report["capabilities"]
                print(f"hermes_home: {report['hermes_home']}")
                print(f"mount_path: {report['mount_path']} (active={report['mount_active']}, entries={report['mount_entries']})")
                print(f"mcpfs_bin: {caps['mcpfs_bin'] or '(not found)'}")
                print(
                    "flags: "
                    f"--reconnect-stdio={caps['supports_reconnect_stdio']} "
                    f"--request-timeout={caps['supports_request_timeout']} "
                    f"--bearer-token-command={caps['supports_bearer_token_command']}"
                )
                print(f"fuse_ready: {caps['can_mount_fuse']}  dense_rolm_online: {report['dense_rolm_online']}")
                print(
                    f"servers: mount={len(report['classification']['mount_via_mcpfs'])} "
                    f"native={len(report['classification']['keep_native_hermes'])}"
                )
                for w in report["warnings"]:
                    print(f"warning: {w}")
            return 0 if report["ok"] else 1

        if args.mcpfs_cmd == "plan":
            plan = build_mcpfs_mount_plan(
                hermes_home=home,
                mount_path=args.mount,
                mcpfs_bin=args.mcpfs_bin or None,
            )
            payload = plan.to_dict()
            payload["containers"] = render_container_mount_snippet(args.mount)
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                import shlex

                print("mount_via_mcpfs:", [s.name for s in plan.classification.mount_via_mcpfs])
                print("keep_native_hermes:", [(s.name, s.reason) for s in plan.classification.keep_native_hermes])
                print("argv:", " ".join(shlex.quote(a) for a in plan.argv))
                for w in plan.warnings:
                    print(f"warning: {w}")
            return 0

        if args.mcpfs_cmd == "systemd":
            plan = build_mcpfs_mount_plan(
                hermes_home=home,
                mount_path=args.mount,
                mcpfs_bin=args.mcpfs_bin or None,
            )
            unit = render_systemd_unit(plan)
            if args.out:
                out_path = Path(args.out).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(unit, encoding="utf-8")
                written = write_token_helper_scripts(plan) if plan.helper_scripts else []
                print(f"wrote {out_path}")
                for sp in written:
                    print(f"wrote {sp} (0700)")
            else:
                print(unit, end="")
            return 0

        if args.mcpfs_cmd == "token":
            import sys

            try:
                result = read_or_refresh_hermes_oauth_token(
                    args.server,
                    hermes_home=home,
                    server_url=args.server_url or None,
                    allow_refresh=not args.no_refresh,
                )
            except OAuthTokenError as exc:
                print(f"quad-soma mcpfs token: {exc}", file=sys.stderr)
                return 1
            print(json.dumps(result))
            return 0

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
