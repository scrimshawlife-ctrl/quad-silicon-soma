# SPDX-License-Identifier: Apache-2.0
"""Hermes Agent integration & blocker solvers for `openai/mcpfs`.

Provides zero-dependency helpers (Python 3.11+ stdlib + `GuardedMcpfsBridge`) for
running `openai/mcpfs` cleanly alongside a persistent Hermes Agent instance:

1. **Hybrid Config Parser & Classifier (`load_hermes_mcp_servers`, `classify_hermes_mcp_servers`):**
   Parses `$HERMES_HOME/config.yaml` and `$HERMES_HOME/.env` (with PyYAML when available
   and a clean stdlib YAML-subset fallback otherwise), resolves `${VAR}` and Hermes
   context variables, probes `mcpfs-fusefs --help` for optional upstream flags
   (`--reconnect-stdio`, `--request-timeout`, `--bearer-token-command`,
   `--allow-partial-mount`), and classifies each MCP server as either
   `mount_via_mcpfs` or `keep_native_hermes` with explicit reasons.
2. **Concurrency-Safe Hermes OAuth 2.1 Token Helper (`read_or_refresh_hermes_oauth_token`):**
   Reads `$HERMES_HOME/mcp-tokens/<safe>.json` and, when expiring, acquires Hermes's
   exact `.refresh.lock` `fcntl.flock` fence (fail-closed) before issuing
   `grant_type=refresh_token`. Returns `{"token": ..., "expires_in": ...}` matching
   `openai/mcpfs` `--bearer-token-command` (PR #26).
3. **Deployment Generators (`build_mcpfs_mount_plan`, `render_systemd_unit`, `render_container_mount_snippet`):**
   Produces exact `mcpfs-fusefs` argv, a hardened `systemd --user` unit with
   `fusermount3 -uz` stale-mount cleanup, Docker `rslave,readonly` bind-mount flags,
   and QEMU `virtio-fs` hints.
4. **Remount-Resilient Bridge (`AutoReloadMcpfsBridge`):**
   Thread-safe wrapper around `GuardedMcpfsBridge` that monitors `mount_root`'s
   `(st_dev, st_ino)` and transparently re-indexes after daemon restarts or remounts.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .mcpfs_bridge import GuardedMcpfsBridge

_TOKEN_DIR_NAME = "mcp-tokens"
_REFRESH_FENCE_TIMEOUT_S = 15.0
_FENCE_CONTENTION_ERRNOS = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, errno.EDEADLK})
_CONTEXT_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*|/)\}")
_BEARER_HEADER_RE = re.compile(r"^\s*Bearer\s+(.+?)\s*$", re.IGNORECASE)
_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_SAFE_NAME_RE = re.compile(r"[^\w\-]")
_DEFAULT_MCPFS_CANDIDATES = (
    "/home/antigravity/mcpfs/target/release/mcpfs-fusefs",
    "/usr/local/bin/mcpfs-fusefs",
    "/usr/bin/mcpfs-fusefs",
)


def default_hermes_home() -> Path:
    """Resolve the active Hermes home directory without mutating global state."""
    env_home = os.environ.get("HERMES_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".hermes"


def safe_server_filename(name: str) -> str:
    """Exact filename sanitization used by Hermes `tools/mcp/auth/storage.py`."""
    return _SAFE_NAME_RE.sub("_", name).strip("_")[:128] or "default"


def _resource_key(url: str | None) -> str | None:
    """Normalize HTTP origin + trailing slash to match Hermes `_resource_key`."""
    if not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urllib.parse.urlsplit(raw)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return raw
    if not host or parsed.scheme not in {"http", "https"}:
        return raw
    userinfo, at, authority = parsed.netloc.rpartition("@")
    if authority.startswith("["):
        host = f"[{host}]"
    if port is not None and port != {"http": 80, "https": 443}[parsed.scheme]:
        host = f"{host}:{port}"
    return parsed._replace(netloc=userinfo + at + host, path=parsed.path.rstrip("/")).geturl()


def load_hermes_env(hermes_home: str | Path | None = None) -> dict[str, str]:
    """Parse `$HERMES_HOME/.env` into a dict without mutating `os.environ`."""
    home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
    env_file = home / ".env"
    if not env_file.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            quote = val[0]
            val = val[1:-1]
            if quote == '"':
                val = val.replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
        else:
            # Strip trailing inline comments preceded by whitespace
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        out[key] = val
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib YAML subset parser (used when PyYAML is not installed)
# ---------------------------------------------------------------------------

def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and in_double:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and in_double:
            buf.append(text[i : i + 2])
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return None
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text[1:-1]
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in _split_top_level(inner)]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        mapping: dict[str, Any] = {}
        for item in _split_top_level(inner):
            if ":" not in item:
                continue
            k, v = _split_yaml_kv(item)
            if k is not None:
                mapping[k] = _parse_yaml_scalar(v)
        return mapping
    low = text.lower()
    if low in ("null", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?[0-9]+", text):
        try:
            return int(text)
        except ValueError:
            return text
    if re.fullmatch(r"-?[0-9]+\.[0-9]+", text):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def _split_yaml_kv(text: str) -> tuple[str | None, str]:
    in_single = False
    in_double = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and in_double:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if i + 1 == len(text) or text[i + 1].isspace():
                raw_key = text[:i].strip()
                if len(raw_key) >= 2 and raw_key[0] == raw_key[-1] and raw_key[0] in ("'", '"'):
                    key = str(_parse_yaml_scalar(raw_key))
                else:
                    key = raw_key
                return key, text[i + 1 :].strip()
        i += 1
    return None, text


def _parse_yaml_subset(text: str) -> dict[str, Any]:
    """Parse common YAML config mappings/lists/scalars using only stdlib."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = _strip_yaml_comment(raw_line)
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        tokens.append((indent, stripped.lstrip(" ")))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        first_indent, first_content = tokens[idx]
        if first_indent < min_indent:
            return None, idx
        if first_content == "-" or first_content.startswith("- "):
            items: list[Any] = []
            while idx < len(tokens):
                ind, content = tokens[idx]
                if ind < first_indent:
                    break
                if ind != first_indent or not (content == "-" or content.startswith("- ")):
                    break
                rest = content[1:].strip() if len(content) > 1 else ""
                idx += 1
                if not rest:
                    child, idx = parse_block(idx, first_indent + 1)
                    items.append(child)
                else:
                    k, v = _split_yaml_kv(rest)
                    if k is not None:
                        item_map: dict[str, Any] = {}
                        if v == "":
                            child, idx = parse_block(idx, first_indent + 1)
                            item_map[k] = child if child is not None else {}
                        else:
                            item_map[k] = _parse_yaml_scalar(v)
                        while idx < len(tokens) and tokens[idx][0] > first_indent:
                            c_ind, c_content = tokens[idx]
                            ck, cv = _split_yaml_kv(c_content)
                            if ck is None:
                                break
                            idx += 1
                            if cv == "":
                                child, idx = parse_block(idx, c_ind + 1)
                                item_map[ck] = child if child is not None else {}
                            else:
                                item_map[ck] = _parse_yaml_scalar(cv)
                        items.append(item_map)
                    else:
                        items.append(_parse_yaml_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            ind, content = tokens[idx]
            if ind < first_indent:
                break
            if ind > first_indent:
                # Skip unexpected over-indented orphan line defensively
                idx += 1
                continue
            if content == "-" or content.startswith("- "):
                break
            k, v = _split_yaml_kv(content)
            if k is None:
                idx += 1
                continue
            idx += 1
            if v == "":
                if idx < len(tokens) and (
                    tokens[idx][0] > first_indent
                    or (
                        tokens[idx][0] == first_indent
                        and (tokens[idx][1] == "-" or tokens[idx][1].startswith("- "))
                    )
                ):
                    child, idx = parse_block(idx, first_indent)
                    mapping[k] = child
                else:
                    mapping[k] = {}
            elif v in ("|", ">", "|-", ">-"):
                block_lines: list[str] = []
                while idx < len(tokens) and tokens[idx][0] > first_indent:
                    block_lines.append(tokens[idx][1])
                    idx += 1
                joiner = "\n" if v.startswith("|") else " "
                mapping[k] = joiner.join(block_lines)
            else:
                mapping[k] = _parse_yaml_scalar(v)
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    return parsed if isinstance(parsed, dict) else {}


def _load_yaml_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return _parse_yaml_subset(text)


def _resolve_context_vars(
    value: Any,
    env_map: dict[str, str],
    *,
    workspace_folder: str = "",
    include_environ: bool = True,
) -> Any:
    """Resolve `${ENV_VAR}` and Hermes Cursor-style context variables recursively."""
    if isinstance(value, str):
        home_str = str(Path.home())
        ws_str = workspace_folder or os.getcwd()
        ws_base = Path(ws_str).name

        def repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key == "userHome":
                return home_str
            if key == "workspaceFolder":
                return ws_str
            if key == "workspaceFolderBasename":
                return ws_base
            if key in ("pathSeparator", "/"):
                return os.sep
            if key in env_map:
                return env_map[key]
            if include_environ and key in os.environ:
                return os.environ[key]
            return match.group(0)

        return _CONTEXT_VAR_RE.sub(repl, value)
    if isinstance(value, list):
        return [
            _resolve_context_vars(v, env_map, workspace_folder=workspace_folder, include_environ=include_environ)
            for v in value
        ]
    if isinstance(value, dict):
        return {
            str(k): _resolve_context_vars(v, env_map, workspace_folder=workspace_folder, include_environ=include_environ)
            for k, v in value.items()
        }
    return value


def load_hermes_mcp_servers(
    hermes_home: str | Path | None = None,
    *,
    resolve_env: bool = False,
    workspace_folder: str = "",
) -> dict[str, dict[str, Any]]:
    """Load `mcp_servers` mapping from `$HERMES_HOME/config.yaml`."""
    home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
    cfg_path = home / "config.yaml"
    if not cfg_path.is_file():
        return {}
    raw = _load_yaml_file(cfg_path)
    servers = raw.get("mcp_servers")
    if not isinstance(servers, dict):
        return {}
    env_map = load_hermes_env(home) if resolve_env else {}
    out: dict[str, dict[str, Any]] = {}
    for name, entry in servers.items():
        if not isinstance(entry, dict):
            continue
        out[str(name)] = (
            _resolve_context_vars(entry, env_map, workspace_folder=workspace_folder)
            if resolve_env
            else dict(entry)
        )
    return out


# ---------------------------------------------------------------------------
# Capability Probing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class McpfsCapabilities:
    """Host and binary capability snapshot for `openai/mcpfs`."""

    mcpfs_bin: str = ""
    dev_fuse_present: bool = False
    dev_fuse_rw: bool = False
    fusermount3_path: str = ""
    supports_reconnect_stdio: bool = False
    supports_request_timeout: bool = False
    supports_bearer_token_command: bool = False
    supports_allow_partial_mount: bool = False
    help_text: str = ""

    @property
    def can_mount_fuse(self) -> bool:
        return bool(self.mcpfs_bin and self.dev_fuse_present and self.dev_fuse_rw and self.fusermount3_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mcpfs_bin": self.mcpfs_bin,
            "dev_fuse_present": self.dev_fuse_present,
            "dev_fuse_rw": self.dev_fuse_rw,
            "fusermount3_path": self.fusermount3_path,
            "can_mount_fuse": self.can_mount_fuse,
            "supports_reconnect_stdio": self.supports_reconnect_stdio,
            "supports_request_timeout": self.supports_request_timeout,
            "supports_bearer_token_command": self.supports_bearer_token_command,
            "supports_allow_partial_mount": self.supports_allow_partial_mount,
        }


def _find_mcpfs_bin(explicit: str | Path | None = None) -> str:
    candidates: list[str] = []
    if explicit:
        candidates.append(str(explicit))
    env_bin = os.environ.get("MCPFS_FUSEFS_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    on_path = shutil.which("mcpfs-fusefs")
    if on_path:
        candidates.append(on_path)
    candidates.extend(_DEFAULT_MCPFS_CANDIDATES)
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    return ""


def probe_mcpfs_capabilities(mcpfs_bin: str | Path | None = None) -> McpfsCapabilities:
    """Probe host FUSE prerequisites and `mcpfs-fusefs --help` flags."""
    dev_fuse = Path("/dev/fuse")
    dev_present = dev_fuse.exists()
    dev_rw = dev_present and os.access(dev_fuse, os.R_OK | os.W_OK)
    fm3 = shutil.which("fusermount3") or ""
    resolved = _find_mcpfs_bin(mcpfs_bin)
    help_text = ""
    if resolved:
        try:
            proc = subprocess.run(
                [resolved, "--help"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except (OSError, subprocess.SubprocessError):
            help_text = ""
    return McpfsCapabilities(
        mcpfs_bin=resolved,
        dev_fuse_present=dev_present,
        dev_fuse_rw=dev_rw,
        fusermount3_path=fm3,
        supports_reconnect_stdio="--reconnect-stdio" in help_text,
        supports_request_timeout="--request-timeout" in help_text,
        supports_bearer_token_command="--bearer-token-command" in help_text,
        supports_allow_partial_mount="--allow-partial-mount" in help_text,
        help_text=help_text.strip(),
    )


# ---------------------------------------------------------------------------
# Hybrid Server Classifier & Deployment Plan Generators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerDecision:
    name: str
    target: str  # "mount_via_mcpfs" | "keep_native_hermes"
    transport: str  # "stdio" | "http" | "unknown"
    reason: str
    uri: str = ""
    command: tuple[str, ...] = ()
    env_keys: tuple[str, ...] = ()
    token_env: str = ""
    bearer_token_command: tuple[str, ...] = ()
    bearer_token_script_path: str = ""
    bearer_token_script_body: str = ""
    timeout_s: int | None = None
    reconnect_stdio: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "transport": self.transport,
            "reason": self.reason,
            "uri": self.uri,
            "command": list(self.command),
            "env_keys": list(self.env_keys),
            "token_env": self.token_env,
            "bearer_token_command": list(self.bearer_token_command),
            "bearer_token_script_path": self.bearer_token_script_path,
            "timeout_s": self.timeout_s,
            "reconnect_stdio": self.reconnect_stdio,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class HybridClassification:
    mount_via_mcpfs: tuple[ServerDecision, ...]
    keep_native_hermes: tuple[ServerDecision, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mount_via_mcpfs": [d.to_dict() for d in self.mount_via_mcpfs],
            "keep_native_hermes": [d.to_dict() for d in self.keep_native_hermes],
            "warnings": list(self.warnings),
        }


def _header_lookup(headers: dict[str, Any], key: str) -> tuple[str | None, Any]:
    target = key.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            return str(k), v
    return None, None


def _timeout_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)) and raw > 0:
        return max(1, int(round(raw)))
    if isinstance(raw, str):
        try:
            val = float(raw.strip())
            if val > 0:
                return max(1, int(round(val)))
        except ValueError:
            return None
    return None


def classify_hermes_mcp_servers(
    servers: dict[str, dict[str, Any]],
    *,
    capabilities: McpfsCapabilities | None = None,
    hermes_home: str | Path | None = None,
    token_helper_prefix: tuple[str, ...] = ("quad-soma", "mcpfs", "token"),
) -> HybridClassification:
    """Partition Hermes `mcp_servers` into `mount_via_mcpfs` vs `keep_native_hermes`."""
    caps = capabilities or probe_mcpfs_capabilities()
    home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
    env_map = load_hermes_env(home)
    mount_list: list[ServerDecision] = []
    native_list: list[ServerDecision] = []
    global_warnings: list[str] = []

    for name in sorted(servers):
        cfg = servers[name]
        if not isinstance(cfg, dict):
            continue
        if cfg.get("enabled") is False:
            native_list.append(ServerDecision(name, "keep_native_hermes", "unknown", "disabled"))
            continue
        if cfg.get("events") is True:
            native_list.append(
                ServerDecision(
                    name,
                    "keep_native_hermes",
                    "http" if cfg.get("url") else "stdio",
                    "mcp_events_requires_native_session",
                )
            )
            continue
        if cfg.get("client_cert") or cfg.get("client_key"):
            native_list.append(
                ServerDecision(
                    name,
                    "keep_native_hermes",
                    "http",
                    "mtls_not_supported_by_mcpfs",
                )
            )
            continue

        timeout_s = _timeout_int(cfg.get("timeout"))
        warnings: list[str] = []
        if timeout_s and timeout_s > 5 and not caps.supports_request_timeout:
            warnings.append(
                f"{name}: timeout={timeout_s}s configured, but mcpfs-fusefs lacks --request-timeout (5s hardcoded limit)"
            )

        url = str(cfg.get("url") or "").strip()
        cmd_raw = cfg.get("command")
        if cmd_raw:
            cmd_str = str(_resolve_context_vars(str(cmd_raw), env_map))
            raw_args = cfg.get("args") or []
            if isinstance(raw_args, str):
                args_list = [raw_args]
            elif isinstance(raw_args, list):
                args_list = [str(_resolve_context_vars(str(a), env_map)) for a in raw_args]
            else:
                args_list = []

            raw_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
            env_keys = tuple(sorted(str(k) for k in raw_env))
            # Pass explicit env vars safely using `env -i PATH=... HOME=...` only when configured
            if raw_env:
                base_env = [
                    "env",
                    "-i",
                    f"PATH={os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin')}",
                    f"HOME={str(Path.home())}",
                ]
                for k in env_keys:
                    # Keep `${SECRET_VAR}` refs unresolved so systemd EnvironmentFile supplies them.
                    v = str(_resolve_context_vars(str(raw_env[k]), {}, include_environ=False))
                    base_env.append(f"{k}={v}")
                if env_keys:
                    warnings.append(
                        f"{name}: stdio env vars ({', '.join(env_keys)}) should be supplied via systemd EnvironmentFile or wrapper, not inline secrets"
                    )
                full_cmd = tuple(base_env + [cmd_str] + args_list)
            else:
                full_cmd = tuple([cmd_str] + args_list)

            cwd_raw = cfg.get("cwd")
            if isinstance(cwd_raw, str) and cwd_raw.strip():
                cwd_val = str(Path(_resolve_context_vars(cwd_raw.strip(), env_map)).expanduser())
                full_cmd = ("env", "-C", cwd_val, *full_cmd)

            reconnect = bool(caps.supports_reconnect_stdio)
            if not reconnect:
                warnings.append(
                    f"{name}: mcpfs-fusefs lacks --reconnect-stdio; stdio server crashes will require remount"
                )
            mount_list.append(
                ServerDecision(
                    name=name,
                    target="mount_via_mcpfs",
                    transport="stdio",
                    reason="stdio_supported",
                    uri="stdio://",
                    command=full_cmd,
                    env_keys=env_keys,
                    timeout_s=timeout_s,
                    reconnect_stdio=reconnect,
                    warnings=tuple(warnings),
                )
            )
            continue

        if url:
            headers = cfg.get("headers") if isinstance(cfg.get("headers"), dict) else {}
            auth_mode = str(cfg.get("auth") or "").strip().lower()
            token_path = home / _TOKEN_DIR_NAME / f"{safe_server_filename(name)}.json"
            if auth_mode == "oauth" or (not headers and token_path.is_file()):
                if token_path.is_file() and caps.supports_bearer_token_command:
                    helper_cmd = (
                        *token_helper_prefix,
                        name,
                        "--hermes-home",
                        str(home),
                        "--server-url",
                        url,
                    )
                    script_path = str(home / "mcpfs-helpers" / f"{safe_server_filename(name)}.sh")
                    script_body = "#!/bin/sh\nexec " + " ".join(shlex.quote(p) for p in helper_cmd) + "\n"
                    mount_list.append(
                        ServerDecision(
                            name=name,
                            target="mount_via_mcpfs",
                            transport="http",
                            reason="oauth_bridged_via_bearer_token_command",
                            uri=url,
                            bearer_token_command=helper_cmd,
                            bearer_token_script_path=script_path,
                            bearer_token_script_body=script_body,
                            timeout_s=timeout_s,
                            warnings=tuple(warnings),
                        )
                    )
                else:
                    reason = (
                        "oauth_requires_native_or_bearer_token_command"
                        if not caps.supports_bearer_token_command
                        else "oauth_token_not_cached_yet"
                    )
                    native_list.append(
                        ServerDecision(name, "keep_native_hermes", "http", reason, uri=url)
                    )
                continue

            if cfg.get("identity_header"):
                native_list.append(
                    ServerDecision(
                        name,
                        "keep_native_hermes",
                        "http",
                        "custom_http_headers_not_supported_by_mcpfs",
                        uri=url,
                    )
                )
                continue

            other_headers = [str(k) for k in headers if str(k).lower() != "authorization"]
            if other_headers:
                native_list.append(
                    ServerDecision(
                        name,
                        "keep_native_hermes",
                        "http",
                        "custom_http_headers_not_supported_by_mcpfs",
                        uri=url,
                        warnings=(f"{name}: unsupported HTTP headers: {', '.join(sorted(other_headers))}",),
                    )
                )
                continue

            _, auth_val = _header_lookup(headers, "authorization")
            token_env = ""
            if auth_val is not None:
                m = _BEARER_HEADER_RE.match(str(auth_val))
                if not m:
                    native_list.append(
                        ServerDecision(
                            name,
                            "keep_native_hermes",
                            "http",
                            "non_bearer_authorization_header",
                            uri=url,
                        )
                    )
                    continue
                token_expr = m.group(1)
                env_ref = _ENV_REF_RE.match(token_expr)
                if env_ref:
                    token_env = env_ref.group(1)
                    if url.lower().startswith("http://"):
                        warnings.append(
                            f"{name}: plain http:// endpoint sends bearer token in the clear; prefer https://"
                        )
                else:
                    native_list.append(
                        ServerDecision(
                            name,
                            "keep_native_hermes",
                            "http",
                            "inline_bearer_secret_move_to_env_var",
                            uri=url,
                            warnings=(
                                f"{name}: replace literal Bearer secret with ${{ENV_VAR}} in config.yaml before mounting",
                            ),
                        )
                    )
                    continue

            mount_list.append(
                ServerDecision(
                    name=name,
                    target="mount_via_mcpfs",
                    transport="http",
                    reason="http_bearer_env" if token_env else "http_no_auth",
                    uri=url,
                    token_env=token_env,
                    timeout_s=timeout_s,
                    warnings=tuple(warnings),
                )
            )
            continue

        native_list.append(
            ServerDecision(name, "keep_native_hermes", "unknown", "missing_command_and_url")
        )

    for d in mount_list:
        global_warnings.extend(d.warnings)
    for d in native_list:
        global_warnings.extend(d.warnings)

    return HybridClassification(
        mount_via_mcpfs=tuple(mount_list),
        keep_native_hermes=tuple(native_list),
        warnings=tuple(global_warnings),
    )


@dataclass(frozen=True)
class McpfsMountPlan:
    mount_path: str
    argv: tuple[str, ...]
    capabilities: McpfsCapabilities
    classification: HybridClassification
    env_file: str
    helper_scripts: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mount_path": self.mount_path,
            "argv": list(self.argv),
            "capabilities": self.capabilities.to_dict(),
            "classification": self.classification.to_dict(),
            "env_file": self.env_file,
            "helper_scripts": dict(self.helper_scripts),
            "warnings": list(self.warnings),
        }


def build_mcpfs_mount_plan(
    *,
    hermes_home: str | Path | None = None,
    mount_path: str | Path = "/mnt/mcp",
    mcpfs_bin: str | Path | None = None,
    capabilities: McpfsCapabilities | None = None,
    servers: dict[str, dict[str, Any]] | None = None,
) -> McpfsMountPlan:
    """Build exact `mcpfs-fusefs` argv and classification for a Hermes home."""
    home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
    caps = capabilities or probe_mcpfs_capabilities(mcpfs_bin)
    srv_map = servers if servers is not None else load_hermes_mcp_servers(home, resolve_env=False)
    classification = classify_hermes_mcp_servers(srv_map, capabilities=caps, hermes_home=home)

    bin_path = caps.mcpfs_bin or "mcpfs-fusefs"
    mount_str = str(mount_path)
    argv: list[str] = [bin_path, "mount", mount_str]
    helper_scripts: dict[str, str] = {}
    for decision in classification.mount_via_mcpfs:
        argv.extend(["--server", decision.name, decision.uri])
        if decision.timeout_s and caps.supports_request_timeout:
            argv.extend(["--request-timeout", str(decision.timeout_s)])
        if decision.transport == "stdio":
            if decision.reconnect_stdio and caps.supports_reconnect_stdio:
                argv.append("--reconnect-stdio")
            argv.append("--command")
            argv.extend(decision.command)
        else:
            if decision.token_env:
                argv.extend(["--bearer-token-env", decision.token_env])
            elif decision.bearer_token_script_path and caps.supports_bearer_token_command:
                # PR #26 runs `--bearer-token-command PROGRAM` directly with no args and no shell.
                argv.extend(["--bearer-token-command", decision.bearer_token_script_path])
                helper_scripts[decision.bearer_token_script_path] = decision.bearer_token_script_body

    warnings = list(classification.warnings)
    if not caps.can_mount_fuse:
        missing: list[str] = []
        if not caps.mcpfs_bin:
            missing.append("mcpfs-fusefs binary")
        if not caps.dev_fuse_present:
            missing.append("/dev/fuse")
        elif not caps.dev_fuse_rw:
            missing.append("rw access to /dev/fuse")
        if not caps.fusermount3_path:
            missing.append("fusermount3")
        warnings.append(f"Host not FUSE-ready ({', '.join(missing)})")
    if not classification.mount_via_mcpfs:
        warnings.append("No eligible MCP servers found for mcpfs mount")

    return McpfsMountPlan(
        mount_path=mount_str,
        argv=tuple(argv),
        capabilities=caps,
        classification=classification,
        env_file=str(home / ".env"),
        helper_scripts=helper_scripts,
        warnings=tuple(warnings),
    )


def write_token_helper_scripts(plan: McpfsMountPlan) -> list[Path]:
    """Write zero-arg 0700 wrapper scripts referenced by `--bearer-token-command`."""
    written: list[Path] = []
    for raw_path, body in sorted(plan.helper_scripts.items()):
        path = Path(raw_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        try:
            os.fchmod(fd, 0o700)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        written.append(path)
    return written


def _systemd_quote(token: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:@%+=,-]+", token):
        return token
    escaped = token.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return f'"{escaped}"'


def render_systemd_unit(plan: McpfsMountPlan, *, unit_description: str = "mcpfs FUSE mount for Hermes Agent") -> str:
    """Render a `systemd --user` service unit with stale-mount cleanup compatible with setuid `fusermount3`."""
    exec_start = " ".join(_systemd_quote(part) for part in plan.argv)
    mount_q = _systemd_quote(plan.mount_path)
    fm3 = plan.capabilities.fusermount3_path or "fusermount3"
    return (
        "[Unit]\n"
        f"Description={unit_description}\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"EnvironmentFile=-{plan.env_file}\n"
        f"ExecStartPre=/usr/bin/mkdir -p {mount_q}\n"
        f"ExecStartPre=-{fm3} -uz {mount_q}\n"
        f"ExecStart={exec_start}\n"
        f"ExecStopPost=-{fm3} -uz {mount_q}\n"
        "Restart=on-failure\n"
        "RestartSec=3\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_container_mount_snippet(mount_path: str | Path = "/mnt/mcp", *, socket_path: str = "$XDG_RUNTIME_DIR/mcpfs.sock") -> dict[str, Any]:
    """Return Docker bind-mount flags and QEMU virtio-fs host/guest guidance."""
    mp = str(mount_path)
    return {
        "docker_host_fuse_bind": [
            "--mount",
            f"type=bind,source={mp},target={mp},bind-propagation=rslave,readonly",
        ],
        "docker_note": (
            "Mount mcpfs-fusefs on the Linux host (with user_allow_other in /etc/fuse.conf if UIDs differ) "
            "and propagate read-only into the Hermes container via rslave."
        ),
        "qemu_virtiofs_host": [
            "mcpfs-virtiofs",
            "--guest-helper",
            "/usr/local/bin/mcpfs",
            "--uid",
            "1000",
            "--gid",
            "1000",
            "<server-args...>",
            socket_path,
        ],
        "qemu_virtiofs_guest_mount": f"mount -t virtiofs -o ro mcpfs {mp}",
    }


# ---------------------------------------------------------------------------
# Concurrency-Safe Hermes OAuth 2.1 Token Helper (matches PR #26 ABI)
# ---------------------------------------------------------------------------

class OAuthTokenError(RuntimeError):
    """Fail-closed error raised when a Hermes OAuth token cannot be read or refreshed."""


def _remaining_seconds(absolute_expiry: Any) -> int:
    if isinstance(absolute_expiry, bool) or not isinstance(absolute_expiry, (int, float)):
        return 0
    remaining = float(absolute_expiry) - time.time()
    return int(remaining) if remaining > 0 else 0


def _atomic_write_json_0600(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _default_token_http_post(token_endpoint: str, form_body: dict[str, str], timeout_s: float = 15.0) -> dict[str, Any]:
    encoded = urllib.parse.urlencode(form_body).encode("utf-8")
    req = urllib.request.Request(
        token_endpoint,
        data=encoded,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise OAuthTokenError(f"OAuth token refresh failed with HTTP {exc.code}") from exc
    except Exception as exc:
        raise OAuthTokenError(f"OAuth token refresh transport error: {exc}") from exc
    if not isinstance(payload, dict):
        raise OAuthTokenError("OAuth token endpoint returned non-object JSON")
    return payload


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OAuthTokenError(f"Failed to read {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise OAuthTokenError(f"Corrupt {path.name}: expected JSON object")
    return data


def _check_token_binding(data: dict[str, Any], server_url: str | None) -> None:
    expected = _resource_key(server_url)
    stored = _resource_key(data.get("hermes_resource"))
    if expected and stored and expected != stored:
        raise OAuthTokenError(
            f"Token resource binding mismatch (stored={stored!r}, requested={expected!r})"
        )


def _token_remaining(data: dict[str, Any], token_path: Path) -> int | None:
    if "expires_at" in data and data["expires_at"] is not None:
        return _remaining_seconds(data["expires_at"])
    if "expires_in" in data and data["expires_in"] is not None:
        try:
            mtime = token_path.stat().st_mtime
            return _remaining_seconds(mtime + float(data["expires_in"]))
        except (OSError, TypeError, ValueError):
            return 0
    return None


def _acquire_refresh_fence(lock_path: Path, timeout_s: float) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(lock_path.parent, 0o700)
    except OSError:
        pass
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError as exc:
                if exc.errno not in _FENCE_CONTENTION_ERRNOS:
                    raise OAuthTokenError(f"Refresh fence unavailable on filesystem: {exc}") from exc
                if time.monotonic() >= deadline:
                    raise OAuthTokenError(
                        f"Refresh fence held by peer for {timeout_s:.1f}s ({lock_path.name})"
                    ) from None
                time.sleep(0.05)
    except BaseException:
        os.close(fd)
        raise


def _release_refresh_fence(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def read_or_refresh_hermes_oauth_token(
    server_name: str,
    *,
    hermes_home: str | Path | None = None,
    server_url: str | None = None,
    allow_refresh: bool = True,
    refresh_leeway_s: int = 60,
    lock_timeout_s: float = _REFRESH_FENCE_TIMEOUT_S,
    token_http_fn: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read or refresh a Hermes MCP OAuth token using Hermes's `.refresh.lock` fence.

    Returns `{"token": "<access_token>", "expires_in": <seconds>}` compatible with
    `openai/mcpfs` `--bearer-token-command` (PR #26). Never prints secrets to stderr
    or logs.
    """
    home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
    safe = safe_server_filename(server_name)
    token_dir = home / _TOKEN_DIR_NAME
    token_path = token_dir / f"{safe}.json"
    client_path = token_dir / f"{safe}.client.json"
    meta_path = token_dir / f"{safe}.meta.json"
    lock_path = token_path.with_suffix(token_path.suffix + ".refresh.lock")

    data = _read_json_dict(token_path)
    if data is None:
        raise OAuthTokenError(f"No Hermes OAuth token found for {server_name!r} at {token_path}")
    _check_token_binding(data, server_url)

    access_token = str(data.get("access_token") or "").strip()
    remaining = _token_remaining(data, token_path)
    if access_token and (remaining is None or remaining > refresh_leeway_s):
        return {
            "token": access_token,
            **({"expires_in": remaining} if remaining is not None else {}),
        }

    if not allow_refresh:
        raise OAuthTokenError(f"OAuth token for {server_name!r} is expired and refresh is disabled")

    refresh_token = str(data.get("refresh_token") or "").strip()
    meta = _read_json_dict(meta_path)
    client = _read_json_dict(client_path)
    token_endpoint = str((meta or {}).get("token_endpoint") or "").strip()
    client_id = str((client or {}).get("client_id") or "").strip()
    if not refresh_token or not token_endpoint or not client_id:
        raise OAuthTokenError(
            f"OAuth token for {server_name!r} expired and lacks refresh metadata (run `hermes mcp login {server_name}`)"
        )

    fd = _acquire_refresh_fence(lock_path, timeout_s=lock_timeout_s)
    try:
        # Re-read under lock in case Hermes or another helper just refreshed the single-use token.
        latest = _read_json_dict(token_path)
        if latest is None:
            raise OAuthTokenError(f"OAuth token for {server_name!r} vanished during refresh")
        _check_token_binding(latest, server_url)
        latest_access = str(latest.get("access_token") or "").strip()
        latest_rem = _token_remaining(latest, token_path)
        if latest_access and (latest_rem is None or latest_rem > refresh_leeway_s):
            return {
                "token": latest_access,
                **({"expires_in": latest_rem} if latest_rem is not None else {}),
            }

        latest_refresh = str(latest.get("refresh_token") or refresh_token).strip()
        form: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": latest_refresh,
            "client_id": client_id,
        }
        client_secret = str((client or {}).get("client_secret") or "").strip()
        if client_secret:
            form["client_secret"] = client_secret
        scope = str(latest.get("scope") or "").strip()
        if scope:
            form["scope"] = scope

        post_fn = token_http_fn or _default_token_http_post
        reply = post_fn(token_endpoint, form)
        new_access = str(reply.get("access_token") or "").strip()
        if not new_access:
            raise OAuthTokenError(f"OAuth refresh response for {server_name!r} omitted access_token")
        raw_expires = reply.get("expires_in", 3600)
        try:
            expires_in = max(1, int(raw_expires))
        except (TypeError, ValueError):
            expires_in = 3600

        updated: dict[str, Any] = dict(latest)
        updated["access_token"] = new_access
        updated["token_type"] = str(reply.get("token_type") or latest.get("token_type") or "Bearer")
        updated["expires_in"] = expires_in
        updated["expires_at"] = time.time() + expires_in
        if reply.get("refresh_token"):
            updated["refresh_token"] = str(reply["refresh_token"])
        if reply.get("scope"):
            updated["scope"] = str(reply["scope"])
        _atomic_write_json_0600(token_path, updated)
        return {"token": new_access, "expires_in": expires_in}
    finally:
        _release_refresh_fence(fd)


# ---------------------------------------------------------------------------
# Auto-Reloading Bridge (handles FUSE daemon restarts / remount inode swaps)
# ---------------------------------------------------------------------------

class AutoReloadMcpfsBridge:
    """Thread-safe `GuardedMcpfsBridge` wrapper that auto-reloads on remount."""

    def __init__(
        self,
        mount_root: str | Path,
        *,
        dense_rank_url: str | None = "http://127.0.0.1:18085/rank",
        reflex_url: str | None = "http://127.0.0.1:18085/reflex",
        timeout_s: float = 10.0,
    ) -> None:
        self.mount_root = Path(mount_root).expanduser()
        self.dense_rank_url = dense_rank_url or None
        self.reflex_url = reflex_url or None
        self.timeout_s = timeout_s
        self._lock = threading.RLock()
        self._bridge: GuardedMcpfsBridge | None = None
        self._mount_id: tuple[int, int] | None = None
        self._reload_count = 0
        self._last_error = ""

    def _stat_id(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.mount_root)
            if not stat.S_ISDIR(st.st_mode):
                return None
            return (st.st_dev, st.st_ino)
        except OSError:
            return None

    def _ensure_bridge(self, *, force_reload: bool = False) -> GuardedMcpfsBridge:
        with self._lock:
            cur_id = self._stat_id()
            if cur_id is None:
                self._bridge = None
                self._mount_id = None
                self._last_error = f"mcpfs mount directory unavailable: {self.mount_root}"
                raise FileNotFoundError(self._last_error)
            if force_reload or self._bridge is None or self._mount_id != cur_id:
                bridge = GuardedMcpfsBridge(
                    self.mount_root,
                    dense_rank_url=self.dense_rank_url,
                    reflex_url=self.reflex_url,
                    timeout_s=self.timeout_s,
                )
                self._bridge = bridge
                self._mount_id = cur_id
                self._reload_count += 1
                self._last_error = ""
            return self._bridge

    def reload(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_bridge(force_reload=True)
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            cur_id = self._stat_id()
            if cur_id is None:
                return {
                    "mount_root": str(self.mount_root),
                    "active": False,
                    "error": self._last_error or "mount directory unavailable",
                    "entry_count": 0,
                    "reload_count": self._reload_count,
                    "stale": self._mount_id is not None,
                }
            bridge = self._bridge
            return {
                "mount_root": str(self.mount_root),
                "active": bridge is not None and self._mount_id == cur_id,
                "mount_id": list(cur_id),
                "entry_count": len(bridge.entries) if bridge is not None else 0,
                "catalog_poison_blocked": bridge.catalog_poison_blocked if bridge is not None else 0,
                "runtime_taints_stripped": bridge.runtime_taints_stripped if bridge is not None else 0,
                "privileged_calls_blocked": bridge.privileged_calls_blocked if bridge is not None else 0,
                "reload_count": self._reload_count,
                "stale": self._mount_id is not None and self._mount_id != cur_id,
                "error": self._last_error,
            }

    def search(self, query: str, *, scope: str = "all", top_k: int = 5) -> dict[str, Any]:
        return self._ensure_bridge().search(query, scope=scope, top_k=top_k)

    def help(self, rel_path: str) -> str:
        return self._ensure_bridge().help(rel_path)

    def read(self, rel_path: str) -> str:
        return self._ensure_bridge().read(rel_path)

    def call(
        self,
        rel_path: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_prompt: str = "",
        has_tool_history: bool = True,
    ) -> dict[str, Any]:
        return self._ensure_bridge().call(
            rel_path,
            arguments,
            user_prompt=user_prompt,
            has_tool_history=has_tool_history,
        )

    def execute_agent_tool_call(
        self,
        tool_name: str,
        raw_arguments: str | dict[str, Any],
        *,
        user_prompt: str,
        has_tool_history: bool,
    ) -> str:
        return self._ensure_bridge().execute_agent_tool_call(
            tool_name,
            raw_arguments,
            user_prompt=user_prompt,
            has_tool_history=has_tool_history,
        )


def run_mcpfs_doctor(
    *,
    hermes_home: str | Path | None = None,
    mount_path: str | Path = "/mnt/mcp",
    mcpfs_bin: str | Path | None = None,
    dense_url: str | None = "http://127.0.0.1:18085",
) -> dict[str, Any]:
    """Run read-only readiness diagnostics for running `mcpfs` with Hermes."""
    home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
    caps = probe_mcpfs_capabilities(mcpfs_bin)
    servers = load_hermes_mcp_servers(home, resolve_env=False)
    classification = classify_hermes_mcp_servers(servers, capabilities=caps, hermes_home=home)

    mount_dir = Path(mount_path).expanduser()
    mount_entries = 0
    mount_active = False
    if mount_dir.is_dir():
        for ns in ("tools", "resources", "skills"):
            ns_dir = mount_dir / ns
            if ns_dir.is_dir():
                mount_active = True
                for _, _, files in os.walk(ns_dir):
                    mount_entries += len(files)

    dense_online = False
    if dense_url:
        try:
            with urllib.request.urlopen(f"{dense_url.rstrip('/')}/health", timeout=0.6) as resp:
                dense_online = 200 <= resp.status < 300
        except Exception:
            dense_online = False

    ok = caps.can_mount_fuse or mount_active
    return {
        "ok": ok,
        "hermes_home": str(home),
        "mount_path": str(mount_dir),
        "mount_active": mount_active,
        "mount_entries": mount_entries,
        "dense_rolm_url": dense_url or "",
        "dense_rolm_online": dense_online,
        "capabilities": caps.to_dict(),
        "classification": classification.to_dict(),
        "warnings": list(classification.warnings),
    }
