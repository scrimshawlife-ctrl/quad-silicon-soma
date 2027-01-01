# SPDX-License-Identifier: GPL-3.0-or-later
"""A compact first model action for explicitly scoped file tools."""
from __future__ import annotations

import json
import re

from .tool_schema import functions

# Candidates come only from the user's literal file names. A candidate grants
# nothing. The model must select each read and the executor authorizes it.
_FILE = re.compile(r"(?<!\S)/(?:[\w-][\w.-]*/)*[\w-][\w.-]*\.[\w-]+(?=[.,]?(?:\s|$))", re.ASCII)


def candidates(prompt, tools, destination):
    if len(prompt) > 8192:
        return ()
    specs = [spec for spec in functions(tools) if spec["name"] == "read_file"]
    if len(specs) != 1 or specs[0].get("parameters") != {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]
    }:
        return ()
    paths = tuple(dict.fromkeys(p for p in _FILE.findall(prompt) if p != destination))
    if not 1 <= len(paths) <= 4 or any(len(p) > 512 for p in paths):
        return ()
    return paths


def request(paths, prompt, *, draft=False):
    choices = "\n".join(f"{i}: {p}" for i, p in enumerate(paths, 1))
    if draft:
        # Keep the serialized accelerator available for safety scans. The
        # draft is a single, strictly parsed selection, never free-form code.
        return {
            "messages": [
                {"role": "system", "content": "Select only the files to read now. Return R followed by "
                 "their numbers, comma separated, like R1 or R1,2. Include all independent inputs. "
                 "Skip outputs, conditional or forbidden reads. Return NONE if unsure. No other text."},
                {"role": "user", "content": prompt + "\nInput choices:\n" + choices},
            ],
            "max_tokens": 12,
        }
    return {
        "messages": [
            {"role": "system", "content": "Plan the first read only. Select the input files needed now "
             "by calling read_inputs once. Include all independent inputs. Never select an output, "
             "a forbidden file or a conditional read. If no file is needed now, reply NONE."},
            {"role": "user", "content": prompt},
        ],
        "tools": [{"type": "function", "function": {
            "name": "read_inputs",
            "description": "Read selected inputs. Choose file numbers from:\n" + choices,
            "parameters": {"type": "object", "properties": {"ids": {
                "type": "string", "description": "Comma-separated file numbers, e.g. 1,2"}},
                "required": ["ids"], "additionalProperties": False},
        }}],
        "max_tokens": 64,
    }


def selected(paths, response, *, draft=False):
    """Reject the whole selection if any item is malformed or undeclared."""
    if response.get("finish_reason") not in (None, "stop", "tool_calls"):
        return []
    message = response.get("message") or {}
    if not isinstance(message, dict):
        return []
    calls = message.get("tool_calls")
    if draft:
        text = message.get("content")
        if calls or not isinstance(text, str) or not text.strip().startswith("R"):
            return []
        return _expand(paths, text.strip()[1:])
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return []
    if calls[0].get("type", "function") != "function":
        return []
    fn = calls[0].get("function")
    if not isinstance(fn, dict) or fn.get("name") != "read_inputs":
        return []
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return []
    if not isinstance(args, dict) or set(args) != {"ids"} or not isinstance(args["ids"], str):
        return []
    return _expand(paths, args["ids"])


def _expand(paths, selection):
    if not re.fullmatch(r"[1-4](?:, *[1-4]){0,3}", selection):
        return []
    ids = [int(i) for i in selection.split(",")]
    if max(ids) > len(paths) or len(set(ids)) != len(ids):
        return []
    return [{"type": "function", "id": f"input_{i}", "function": {
        "name": "read_file", "arguments": json.dumps({"path": paths[i - 1]})}} for i in ids]
