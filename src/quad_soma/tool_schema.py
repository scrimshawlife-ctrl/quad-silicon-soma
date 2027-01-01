# SPDX-License-Identifier: GPL-3.0-or-later
"""One interpretation of flat and nested function schemas for both consumers."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def functions(tools: list[dict[str, Any]] | None) -> Iterator[dict[str, Any]]:
    for item in tools or []:
        if isinstance(item, dict):
            spec = item.get("function", item)
            if isinstance(spec, dict) and spec.get("name"):
                yield spec
