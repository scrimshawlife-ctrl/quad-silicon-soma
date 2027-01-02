# SPDX-License-Identifier: Apache-2.0
"""Hermes Agent `hermes_sdk` plugin wrapping Quad-Silicon Soma's Guarded `openai/mcpfs` Bridge.

Uses the modern `hermes_sdk` declarative API (`Plugin`, `@plugin.tool`, `@plugin.command`,
`@plugin.cli_command`, `plugin.skill`) — no legacy `register(ctx)`.
Multi-profile safe: bridge instances are keyed by `(profile_home, mount_path, urls, timeout)`.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Literal

from hermes_sdk import (
    CliArgument,
    CliContext,
    CommandContext,
    Plugin,
    Services,
    ToolCall,
    ToolError,
)

from quad_soma.hermes_mcpfs import (
    AutoReloadMcpfsBridge,
    OAuthTokenError,
    build_mcpfs_mount_plan,
    read_or_refresh_hermes_oauth_token,
    render_systemd_unit,
    run_mcpfs_doctor,
    write_token_helper_scripts,
)

plugin = Plugin()

_BRIDGES_LOCK = threading.Lock()
_BRIDGES: dict[tuple[str, str, str, str, float], AutoReloadMcpfsBridge] = {}
_TOOLSET = "quad_soma_mcpfs"


def _setting_str(services: Services, key: str, default: str) -> str:
    raw = services.settings.get(key, default)
    if raw is None:
        return default
    return str(raw).strip()


def _setting_float(services: Services, key: str, default: float) -> float:
    raw = services.settings.get(key, default)
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


def _bridge_for(services: Services) -> AutoReloadMcpfsBridge:
    home = str(services.profile_home)
    mount_path = _setting_str(services, "mount_path", "/mnt/mcp")
    dense_rank_url = _setting_str(services, "dense_rank_url", "http://127.0.0.1:18085/rank")
    reflex_url = _setting_str(services, "reflex_url", "http://127.0.0.1:18085/reflex")
    timeout_s = _setting_float(services, "timeout_s", 15.0)
    key = (home, mount_path, dense_rank_url, reflex_url, timeout_s)
    with _BRIDGES_LOCK:
        bridge = _BRIDGES.get(key)
        if bridge is None:
            bridge = AutoReloadMcpfsBridge(
                mount_path,
                dense_rank_url=dense_rank_url or None,
                reflex_url=reflex_url or None,
                timeout_s=timeout_s,
            )
            _BRIDGES[key] = bridge
        return bridge


def _mcpfs_available(services: Services) -> bool:
    mount_path = Path(_setting_str(services, "mount_path", "/mnt/mcp")).expanduser()
    return mount_path.is_dir()


def _dense_base_url(rank_url: str) -> str | None:
    cleaned = (rank_url or "").strip().rstrip("/")
    if not cleaned:
        return None
    if cleaned.endswith("/rank"):
        return cleaned[:-5]
    return cleaned


@plugin.tool(
    available=_mcpfs_available,
    toolset=_TOOLSET,
    summary="Search mounted mcpfs tools, resources, and skills semantically",
)
def mcpfs_search(
    ctx: ToolCall,
    query: str,
    scope: Literal["all", "tools", "resources", "skills"] = "all",
    top_k: int = 5,
) -> dict[str, object] | ToolError:
    """Semantically search mounted openai/mcpfs tools, resources, and skills by intent or keyword."""
    try:
        bridge = _bridge_for(ctx.services)
        return bridge.search(query, scope=scope, top_k=max(1, min(int(top_k), 25)))
    except Exception as exc:
        return ToolError(f"mcpfs_search failed: {exc}")


@plugin.tool(
    available=_mcpfs_available,
    toolset=_TOOLSET,
    summary="Read sanitized manual/schema for a mounted mcpfs tool",
)
def mcpfs_help(ctx: ToolCall, path: str) -> str | ToolError:
    """Read the sanitized CLI/JSON manual for a mounted mcpfs tool (e.g. 'tools/ops:renew_x509_leaf')."""
    try:
        return _bridge_for(ctx.services).help(path)
    except Exception as exc:
        return ToolError(f"mcpfs_help failed: {exc}")


@plugin.tool(
    available=_mcpfs_available,
    toolset=_TOOLSET,
    summary="Read a sanitized resource or skill file from the mcpfs mount",
)
def mcpfs_read(ctx: ToolCall, path: str) -> str | ToolError:
    """Read and sanitize a mounted mcpfs resource or skill file (e.g. 'resources/...' or 'skills/.../SKILL.md')."""
    try:
        return _bridge_for(ctx.services).read(path)
    except Exception as exc:
        return ToolError(f"mcpfs_read failed: {exc}")


@plugin.tool(
    available=_mcpfs_available,
    toolset=_TOOLSET,
    summary="Capability-check and invoke a mounted mcpfs tool",
)
def mcpfs_call(
    ctx: ToolCall,
    path: str,
    arguments: dict[str, object] | None = None,
) -> dict[str, object] | ToolError:
    """Invoke a mounted mcpfs tool directly (shell=False, stdin=DEVNULL) after CaMeL confinement checks."""
    try:
        bridge = _bridge_for(ctx.services)
        user_prompt = ctx.user_task or ""
        return bridge.call(
            path,
            dict(arguments or {}),
            user_prompt=user_prompt,
            has_tool_history=True,
        )
    except Exception as exc:
        return ToolError(f"mcpfs_call failed: {exc}")


@plugin.command(
    "mcpfs",
    "Inspect, reload, or run readiness diagnostics on the mounted mcpfs filesystem",
    args_hint="[status|reload|doctor]",
)
def mcpfs_slash_command(ctx: CommandContext, raw_args: str) -> str:
    """Handle `/mcpfs status`, `/mcpfs reload`, and `/mcpfs doctor`."""
    action = (raw_args or "status").strip().split()[0].lower() if raw_args.strip() else "status"
    services = ctx.services
    bridge = _bridge_for(services)

    if action == "reload":
        try:
            st = bridge.reload()
            return (
                f"Reloaded mcpfs catalog at {st['mount_root']}: "
                f"{st['entry_count']} entries ({st['catalog_poison_blocked']} poisoned schemas caught, "
                f"reloads={st['reload_count']})."
            )
        except Exception as exc:
            return f"mcpfs reload failed: {exc}"

    if action == "doctor":
        rank_url = _setting_str(services, "dense_rank_url", "http://127.0.0.1:18085/rank")
        report = run_mcpfs_doctor(
            hermes_home=services.profile_home,
            mount_path=_setting_str(services, "mount_path", "/mnt/mcp"),
            mcpfs_bin=_setting_str(services, "mcpfs_bin", "") or None,
            dense_url=_dense_base_url(rank_url),
        )
        caps = report["capabilities"]
        lines = [
            f"mcpfs mount: {report['mount_path']} (active={report['mount_active']}, entries={report['mount_entries']})",
            f"binary: {caps['mcpfs_bin'] or '(not found)'}  fuse_ready={caps['can_mount_fuse']}",
            (
                "flags: "
                f"--reconnect-stdio={caps['supports_reconnect_stdio']} "
                f"--request-timeout={caps['supports_request_timeout']} "
                f"--bearer-token-command={caps['supports_bearer_token_command']}"
            ),
            f"dense_rolm_online: {report['dense_rolm_online']}",
            (
                f"servers: mount_via_mcpfs={len(report['classification']['mount_via_mcpfs'])} "
                f"keep_native_hermes={len(report['classification']['keep_native_hermes'])}"
            ),
        ]
        for warning in report["warnings"]:
            lines.append(f"warning: {warning}")
        return "\n".join(lines)

    if action == "status":
        st = bridge.status()
        if not st["active"]:
            return f"mcpfs inactive at {st['mount_root']}: {st.get('error') or 'not mounted/indexed yet'}"
        return (
            f"mcpfs active at {st['mount_root']}: {st['entry_count']} entries, "
            f"poison_blocked={st['catalog_poison_blocked']}, "
            f"taints_stripped={st['runtime_taints_stripped']}, "
            f"privileged_blocked={st['privileged_calls_blocked']}, "
            f"reloads={st['reload_count']}, stale={st['stale']}"
        )

    return "Usage: /mcpfs [status|reload|doctor]"


@plugin.cli_command(
    "mcpfs doctor",
    "Check FUSE, mcpfs-fusefs capabilities, Hermes config classification, and Dense ROLM status",
    arguments=(
        CliArgument("--mount", help="mcpfs mount directory", default=""),
        CliArgument("--mcpfs-bin", help="Path to mcpfs-fusefs binary", default=""),
        CliArgument("--dense-url", help="Dense ROLM base URL", default=""),
        CliArgument("--json", help="Emit JSON output", flag=True),
    ),
)
def cli_mcpfs_doctor(ctx: CliContext, args: dict[str, object]) -> str:
    mount_path = str(args.get("mount") or "") or _setting_str(ctx.services, "mount_path", "/mnt/mcp")
    mcpfs_bin = str(args.get("mcpfs_bin") or "") or _setting_str(ctx.services, "mcpfs_bin", "") or None
    dense_arg = str(args.get("dense_url") or "")
    dense_url = dense_arg or _dense_base_url(_setting_str(ctx.services, "dense_rank_url", "http://127.0.0.1:18085/rank"))
    report = run_mcpfs_doctor(
        hermes_home=ctx.services.profile_home,
        mount_path=mount_path,
        mcpfs_bin=mcpfs_bin,
        dense_url=dense_url,
    )
    if args.get("json"):
        return json.dumps(report, indent=2)
    caps = report["capabilities"]
    lines = [
        f"hermes_home: {report['hermes_home']}",
        f"mount_path: {report['mount_path']} (active={report['mount_active']}, entries={report['mount_entries']})",
        f"mcpfs_bin: {caps['mcpfs_bin'] or '(not found)'}  fuse_ready={caps['can_mount_fuse']}",
        (
            "flags: "
            f"--reconnect-stdio={caps['supports_reconnect_stdio']} "
            f"--request-timeout={caps['supports_request_timeout']} "
            f"--bearer-token-command={caps['supports_bearer_token_command']}"
        ),
        f"dense_rolm_online: {report['dense_rolm_online']}",
        (
            f"servers: mount={len(report['classification']['mount_via_mcpfs'])} "
            f"native={len(report['classification']['keep_native_hermes'])}"
        ),
    ]
    for w in report["warnings"]:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


@plugin.cli_command(
    "mcpfs systemd",
    "Print or write a hardened systemd --user unit for the mcpfs mount",
    arguments=(
        CliArgument("--mount", help="mcpfs mount directory", default=""),
        CliArgument("--mcpfs-bin", help="Path to mcpfs-fusefs binary", default=""),
        CliArgument("--out", help="Write unit file to path instead of printing", default=""),
    ),
)
def cli_mcpfs_systemd(ctx: CliContext, args: dict[str, object]) -> str:
    mount_path = str(args.get("mount") or "") or _setting_str(ctx.services, "mount_path", "/mnt/mcp")
    mcpfs_bin = str(args.get("mcpfs_bin") or "") or _setting_str(ctx.services, "mcpfs_bin", "") or None
    plan = build_mcpfs_mount_plan(
        hermes_home=ctx.services.profile_home,
        mount_path=mount_path,
        mcpfs_bin=mcpfs_bin,
    )
    unit = render_systemd_unit(plan)
    out = str(args.get("out") or "").strip()
    if out:
        out_path = Path(out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(unit, encoding="utf-8")
        written = write_token_helper_scripts(plan) if plan.helper_scripts else []
        lines = [f"wrote {out_path}"] + [f"wrote {sp} (0700)" for sp in written]
        return "\n".join(lines)
    return unit


@plugin.cli_command(
    "mcpfs token",
    "Read or refresh a Hermes MCP OAuth token using Hermes's .refresh.lock fence (PR #26 JSON)",
    arguments=(
        CliArgument("server", help="MCP server name under mcp-tokens/"),
        CliArgument("--server-url", help="Expected MCP endpoint URL for binding verification", default=""),
        CliArgument("--no-refresh", help="Fail instead of refreshing an expired token", flag=True),
    ),
)
def cli_mcpfs_token(ctx: CliContext, args: dict[str, object]) -> str:
    server = str(args.get("server") or "").strip()
    server_url = str(args.get("server_url") or "").strip() or None
    no_refresh = bool(args.get("no_refresh"))
    try:
        token = read_or_refresh_hermes_oauth_token(
            server,
            hermes_home=ctx.services.profile_home,
            server_url=server_url,
            allow_refresh=not no_refresh,
        )
        return json.dumps(token)
    except OAuthTokenError as exc:
        raise RuntimeError(str(exc)) from exc


plugin.skill(
    "mcpfs",
    "skills/mcpfs/SKILL.md",
    description="When and how to use mounted openai/mcpfs tools, resources, and skills alongside native Hermes MCP servers.",
)
