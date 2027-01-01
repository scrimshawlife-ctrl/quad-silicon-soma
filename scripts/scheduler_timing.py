"""Attribute a dedicated one-slot llama.cpp timing log to a complete scheduler run."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

from verify_qualification import validate
from verify_scheduler import require

_TIMING = re.compile(
    r"slot print_timing:\s+id\s+\d+\s+\|\s+task\s+(\d+)\s+\|\s+"
    r"(prompt eval|eval) time\s*=\s*([\d.]+) ms / +(\d+) tokens"
)


@dataclass(frozen=True)
class Call:
    prompt_ms: float
    prompt_tokens: int
    decode_ms: float
    completion_tokens: int


def read_calls(lines):
    """Retain numeric timings only. Never export prompt or server log text."""
    pending = None
    for line in lines:
        m = _TIMING.search(line)
        if not m:
            continue
        task, phase, duration, count = m.groups()
        if phase == "prompt eval":
            require(pending is None, "overlapping or incomplete timing records")
            pending = (task, float(duration), int(count))
        else:
            require(pending is not None and pending[0] == task, "unpaired decode")
            yield Call(pending[1], pending[2], float(duration), int(count))
            pending = None
    require(pending is None, "missing final decode")


def attribute(batches, calls):
    """Align all blocks jointly. Refuse ambiguous, incomplete or reordered traces."""
    groups = []
    for b in batches:
        rows = b["trials"]
        require(all(t["status"] == "complete" and "completion_tokens" in t for t in rows),
                "need complete trials with completion usage")
        groups.append((sum(t["strong_calls"] for t in rows), sum(t["completion_tokens"] for t in rows)))
    require(groups and all(n > 0 for n, _ in groups), "empty timing group")
    prefix = [0]
    for call in calls:
        prefix.append(prefix[-1] + call.completion_tokens)

    starts = []
    for start in range(len(calls) - sum(n for n, _ in groups) + 1):
        pos = start
        for n, tokens in groups:
            if prefix[pos + n] - prefix[pos] != tokens:
                break
            pos += n
        else:
            starts.append(start)
    require(len(starts) == 1, "need one unique full-run timing match")

    pos = starts[0]
    output = []
    for b, (n, tokens) in zip(batches, groups):
        block = calls[pos:pos + n]
        pos += n
        prompt = sum(c.prompt_ms for c in block)
        decode = sum(c.decode_ms for c in block)
        require(prompt + decode <= b["wall_s"] * 1000 + 1, "server time exceeds one-slot wall time")
        output.append({
            "clients": b["clients"], "block": b["block"], "mode": b["mode"], "cache": b["cache"],
            "calls": n, "prompt_tokens": sum(c.prompt_tokens for c in block), "completion_tokens": tokens,
            "prompt_ms": round(prompt, 2), "decode_ms": round(decode, 2), "wall_s": b["wall_s"],
        })
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("log", type=Path, help="stderr from a dedicated one-slot llama.cpp instance")
    args = parser.parse_args()
    report = json.loads(args.receipt.read_bytes())
    validate(report)
    with args.log.open(encoding="utf-8", errors="replace") as source:
        calls = list(read_calls(source))
    print(json.dumps(attribute(report["batches"], calls), indent=2))
