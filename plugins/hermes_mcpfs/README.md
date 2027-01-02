# `quad-soma-mcpfs` — Hermes Agent Plugin for `openai/mcpfs`

Modern `hermes_sdk` plugin (no legacy `register(ctx)`) integrating `openai/mcpfs` with Hermes Agent and Quad-Silicon Soma's `GuardedMcpfsBridge`.

## What It Solves

| Blocker | Solution |
| --- | --- |
| Crashed stdio MCP servers turn the mount into a zombie | Use `mcpfs-fusefs` with `--reconnect-stdio` (auto-detected by `quad-soma mcpfs doctor`) |
| 5 s hardcoded tool timeout | Auto-passes `--request-timeout <N>` from Hermes `config.yaml` when the binary supports it (PR #31) |
| Static bearer token vs OAuth 2.1 | `quad-soma mcpfs token <server>` reads `$HERMES_HOME/mcp-tokens/<safe>.json` and refreshes safely under Hermes's `.refresh.lock` `fcntl.flock` fence (PR #26 JSON format) |
| Daemon restart invalidates cached catalog | `AutoReloadMcpfsBridge` watches `mount_root` `(st_dev, st_ino)` and transparently re-indexes |
| Prompt injection & oversized tool schemas | Mount-time & read-time sanitization (`Reflex-S1` + regex) + `CaMeL` checks using `ToolCall.user_task` |
| Multi-profile isolation | Bridge cache is keyed per `(profile_home, mount_path, urls, timeout)` |

## Install

1. Install `quad-silicon-soma` into Hermes's Python environment (zero required third-party deps):
   ```bash
   pip install -e /path/to/quad-silicon-soma
   ```
2. Symlink or copy this plugin directory into `~/.hermes/plugins/quad-soma-mcpfs` and enable it:
   ```bash
   ln -s /path/to/quad-silicon-soma/plugins/hermes_mcpfs ~/.hermes/plugins/quad-soma-mcpfs
   hermes plugins enable quad-soma-mcpfs
   ```
3. Check readiness and generate your hybrid mount plan:
   ```bash
   quad-soma mcpfs doctor --mount /mnt/mcp
   quad-soma mcpfs plan --mount /mnt/mcp
   quad-soma mcpfs systemd --mount /mnt/mcp --out ~/.config/systemd/user/mcpfs.service
   systemctl --user enable --now mcpfs.service
   ```

## Containers & VMs

- **Docker:** Mount `mcpfs-fusefs` on the Linux host (with `user_allow_other` in `/etc/fuse.conf` if UIDs differ) and pass:
  `--mount type=bind,source=/mnt/mcp,target=/mnt/mcp,bind-propagation=rslave,readonly`
- **QEMU VM:** Run `mcpfs-virtiofs --guest-helper /usr/local/bin/mcpfs ... $XDG_RUNTIME_DIR/mcpfs.sock` on the host and `mount -t virtiofs -o ro mcpfs /mnt/mcp` inside the guest so MCP credentials stay host-side.

## Optional Dense ROLM + Reflex-S1 Backend

The plugin works immediately offline using stdlib TF-IDF search and regex/CaMeL guards. To enable semantic zero-keyword discovery and `Reflex-S1` taint stripping, run `quad-soma up --profile cpu-reflex` (or the Blackwell CUDA `:18085` server).
