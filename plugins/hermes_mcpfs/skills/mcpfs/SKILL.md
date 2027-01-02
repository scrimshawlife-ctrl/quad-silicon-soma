---
name: mcpfs
description: Use mounted openai/mcpfs tools, resources, and skills safely alongside native Hermes MCP servers.
---

# Using `mcpfs` in Hermes

This instance mounts compatible MCP servers (stdio, static-bearer HTTP, and large resource/skill catalogs) as a read-only filesystem guarded by Quad-Silicon Soma.

## Prefer the Guarded Plugin Tools

1. **Discover** with `mcpfs_search(query, scope="all"|"tools"|"resources"|"skills")`.
   - Uses semantic search (Dense ROLM `:18085/rank`, with automatic TF-IDF fallback) over `user.mcp.*` metadata.
2. **Inspect** a tool before calling it with `mcpfs_help(path="tools/<server>:<tool>")`.
   - Manuals and parameter descriptions are sanitized against OWASP MCP03 prompt injections.
3. **Read** resources and skills with `mcpfs_read(path="resources/..." | "skills/.../SKILL.md")`.
   - Strips covert prompt-injection instructions before returning content.
4. **Execute** with `mcpfs_call(path="tools/<server>:<tool>", arguments={...})`.
   - Runs directly without a shell (`shell=False`, `stdin=DEVNULL`) after CaMeL capability checks.

## Direct Shell / File Rules

- If you inspect the mount directly with `terminal`, always pass explicit JSON (`"{}"` for zero-arg tools) or `< /dev/null` so tools never hang waiting on stdin.
- Use `/mcpfs status`, `/mcpfs reload`, or `/mcpfs doctor` after remounting or changing servers.
- Keep OAuth-only interactive logins, `events: true`, mTLS (`client_cert`), and `sampling/createMessage` servers on native Hermes `mcp_servers`.
