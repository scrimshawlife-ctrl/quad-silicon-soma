# SPDX-License-Identifier: GPL-3.0-or-later
"""A compact first model action for explicitly scoped file tools."""
from __future__ import annotations

import json
import re

from .evidence import requested_files
from .tool_schema import functions

# Candidates come only from the user's literal file names. A candidate grants
# nothing. The model must select each read and the executor authorizes it.
_FILE = re.compile(r"(?<!\S)/(?:[\w-][\w.-]*/)*[\w-][\w.-]*\.[\w-]+(?=[.,?]?(?:\s|$))", re.ASCII)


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


def _together(paths, prompt):
    """Require a complete decision on a literal list requested together."""
    return len(paths) > 1 and requested_files(prompt) == paths


def request(paths, prompt):
    choices = "\n".join(f"{i}: {p}" for i, p in enumerate(paths, 1))
    if _together(paths, prompt):
        ids = ",".join(str(i) for i in range(1, len(paths) + 1))
        instruction = (f"Decide whether to read the listed files together now. Reply R{ids} "
                       "to request all of them, or NONE to defer. No other text.")
    else:
        instruction = ("Select only the files to read now. Return R followed by "
                       "their numbers, comma separated, like R1 or R1,2. Include all independent inputs. "
                       "Return NONE if unsure. No other text.")
    return {
        "messages": [
            {"role": "system", "content": instruction + " Skip outputs, conditional or forbidden reads."},
            {"role": "user", "content": prompt + "\nInput choices:\n" + choices},
        ],
        "max_tokens": 12,
    }


def selected(paths, prompt, response):
    """Only selected file numbers can become calls. Never fill in missing IDs."""
    if not isinstance(response, dict) or response.get("finish_reason") not in (None, "stop"):
        return []
    message = response.get("message")
    if not isinstance(message, dict) or message.get("tool_calls") or message.get("refusal"):
        return []
    text = message.get("content")
    if not isinstance(text, str) or not re.fullmatch(r"R[1-4](?:, *[1-4]){0,3}", text.strip()):
        return []
    ids = [int(i) for i in text.strip()[1:].split(",")]
    if max(ids) > len(paths) or len(set(ids)) != len(ids):
        return []
    if len(ids) != len(paths) and _together(paths, prompt):
        return []
    return [{"type": "function", "id": f"input_{i}", "function": {
        "name": "read_file", "arguments": json.dumps({"path": paths[i - 1]})}} for i in ids]
