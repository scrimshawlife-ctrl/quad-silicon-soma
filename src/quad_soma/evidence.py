# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic file work on explicit user requests and actual read results."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

_PATH = re.compile(r"/(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_BEGIN = re.compile(r"(?i)^\s*(?:please\s+)?(?:read|inspect|compare|open|(?P<start>start\s+at))\s+")
_SEP = re.compile(r"(?i)(?:,\s*(?:and\s+)?|\s+and\s+)(?=/)")
_CONDITIONAL = re.compile(r"(?i)\b(?:if|unless|except|instead|before|after|never|without|don't|not|when|provided|assuming|until approved)\b")


def requested_files(prompt: str) -> tuple[str, ...]:
    """Accept one leading list of literal absolute paths. Never follow data pointers."""
    start = _BEGIN.match(prompt)
    if not start or len(prompt) > 8192 or _CONDITIONAL.search(prompt):
        return ()
    paths = []
    pos = start.end()
    while True:
        match = _PATH.match(prompt, pos)
        if not match:
            return ()
        path = match.group()
        if path.endswith("."):
            path = path[:-1]
        if not path or path.endswith(".") or len(path) > 512 or path in paths:
            return ()
        paths.append(path)
        pos += len(path)
        sep = _SEP.match(prompt, pos)
        if not sep:
            break
        pos = sep.end()
    # Reject partial matches on globs, URI escapes, ranges or nonliteral paths.
    tail = prompt[pos:]
    # "Start at" alone can refer to an output location. Only take the
    # named starting file of a read traversal. Links still need model review.
    if start["start"] and (len(paths) != 1 or not re.match(r"\s+and\s+follow\b", tail, re.I)):
        return ()
    if tail and not re.match(r"(?:[.,](?:\s|$)|\s+(?:and\b|then\b|to\b|for\b|from\b|\()|\s*$)", tail, re.I):
        return ()
    return tuple(paths)


@dataclass(frozen=True)
class Change:
    key: str
    amount: int
    row: int
    keys: frozenset[str]

    def verify(self, answer: str) -> str:
        # A free-form response or refusal is outside the numeric contract.
        pair = answer.strip().strip(chr(96)).split(":")
        if len(pair) != 2 or pair[0].strip() not in self.keys or not re.fullmatch(r"[+-]?[0-9]+", pair[1].strip()):
            return answer
        return f"{self.key}:{self.amount}"


def _table(raw: str) -> tuple[list[str], dict[str, int]] | None:
    if not raw or len(raw) > 262144:
        return None
    rows = csv.reader(io.StringIO(raw.lstrip("\ufeff"), newline=""), strict=True)
    values = {}
    try:
        header = [s.strip().casefold() for s in next(rows)]
        if len(header) != 2 or not all(header) or header[0] == header[1]:
            return None
        for row in rows:
            if not row:
                continue
            if len(row) != 2 or len(values) >= 4096:
                return None
            key, number = (x.strip() for x in row)
            if key in values or not re.fullmatch(r"[\w.-]{1,80}", key) or not re.fullmatch(r"[+-]?[0-9]{1,30}", number):
                return None
            values[key] = int(number)
    except (StopIteration, csv.Error):
        return None
    return header, values


def ranked_change(prompt: str, observations: dict[str, str]) -> Change | None:
    """Resolve an unambiguous end-minus-start ranking with an exact key:delta reply."""
    paths = requested_files(prompt)
    if len(paths) < 2 or len(paths) > 16 or not all(p in observations for p in paths):
        return None
    files = {PurePosixPath(p).stem.casefold(): p for p in paths if p.lower().endswith(".csv")}
    if len(files) != len(paths):
        return None
    request = prompt.replace(chr(96), "").strip().casefold()
    span = re.findall(r"\bfrom\s+([\w-]+)\s+to\s+([\w-]+)", request)
    order = re.findall(r"\b(largest|highest|greatest|smallest|lowest)\s+(?:net\s+)?(?:gain|increase|change|delta)\b", request)
    fmt = re.search(r"\b(?:reply|answer|respond|return)\s+(?:with\s+)?(?:only\s+)?<(\w+)>:<(?:delta|gain|change|increase)>\.?$", request)
    if not fmt or len(span) != 1 or len(order) != 1:
        return None
    start, end = span[0]
    if start == end or start not in files or end not in files:
        return None
    # Require a single, unqualified objective. Extra filters, alternate
    # definitions, units and follow-up actions belong to the model.
    tail = request[request.rindex(paths[-1].casefold()) + len(paths[-1]):fmt.start()].strip()
    objective = (
        r"[.,]?\s*(?:and\s+)?(?:find|identify|which|compute|calculate|determine)\s+"
        rf"(?:the\s+)?(?:single\s+)?(?:{re.escape(fmt[1])}\s+(?:with|has)\s+(?:the\s+)?)?"
        r"(?:largest|highest|greatest|smallest|lowest)\s+(?:net\s+)?(?:gain|increase|change|delta)"
        rf"\s+from\s+{re.escape(start)}\s+to\s+{re.escape(end)}"
        rf"(?:\s*\(\s*{re.escape(end)}\s*-\s*{re.escape(start)}\s*\))?[?.]?"
    )
    if not re.fullmatch(objective, tail):
        return None
    first = _table(observations[files[start]])
    last = _table(observations[files[end]])
    if not first or not last:
        return None
    headers, before = first
    other, after = last
    if headers != other or fmt[1] != headers[0] or not before or before.keys() != after.keys():
        return None
    changes = {key: after[key] - value for key, value in before.items()}
    rank = min if order[0] in ("smallest", "lowest") else max
    amount = rank(changes.values())
    winners = [k for k, v in changes.items() if v == amount]
    if len(winners) != 1:
        return None
    return Change(winners[0], amount, list(before).index(winners[0]) + 1, frozenset(changes))


@dataclass(frozen=True)
class ReadHint:
    """A tool-free closing instruction or a request for a missing lookup."""

    kind: str
    message: str
    final: bool = True
    # Only correct a known table token or an explicit integer proposal.
    expected_value: str = ""
    candidates: frozenset[str] = frozenset()

    def verify(self, content: str) -> str:
        proposed = content.strip().strip(chr(96))
        if self.kind == "integer_product" and re.fullmatch(r"[+-]?[0-9]{1,50}", proposed):
            return self.expected_value
        if self.expected_value and proposed in self.candidates:
            return self.expected_value
        return content


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
_RANK = re.compile(
    rf"(?:from|using|in)\s+({_PATH.pattern})\s*,?\s*(?:identify|find|select)\s+"
    r"(?:the\s+)?(\w+)\s+with\s+(?:the\s+)?(\w+)\s+(highest|largest|lowest|smallest)\s+(\w+)\.\s*"
    r"(?:return|reply with|give)\s+only\s+(?:its|the)\s+(lowercase\s+)?(?:name|key|id)\.?", re.I,
)


def _rank_hint(request, files):
    match = _RANK.fullmatch(request)
    if not match:
        return None
    path, key, ordinal, direction, metric, lower = match.groups()
    table = _table(files.get(path, ""))
    if not table or ordinal.casefold() not in _ORDINALS:
        return None
    header, values = table
    rank = _ORDINALS.index(ordinal.casefold()) + 1
    if (header != [key.casefold(), metric.casefold()] or rank > len(values)
            or len(set(values.values())) != len(values)):
        return None
    descending = direction.casefold() in ("highest", "largest")
    winner = sorted(values, key=values.get, reverse=descending)[rank - 1]
    row = list(values).index(winner) + 1
    return ReadHint("ordinal_rank", f"Numeric rank {rank} is data row {row} (exclude the header). "
                    "Return only its first-column value in the requested case.",
                    expected_value=winner.lower() if lower else winner, candidates=frozenset(values))


def _reference_value(question, index, table, column):
    """A named property supplies a foreign key for a two-column lookup."""
    if len(index) > 65536 or len(table) > 262144:
        return None
    query = re.search(r"\bfor\s+([\w-]+)\?\s*$", question, re.I)
    if not query or len(re.findall(r"\bfor\b", question, re.I)) != 1:
        return None
    # The requested column must occur in the question as well as the format.
    if not re.search(rf"\b{re.escape(column)}\b", question[:query.start()], re.I):
        return None
    fields = {}
    for line in index.splitlines():
        if not line.strip():
            continue
        entry = re.fullmatch(r"([\w-]+)=(\S{1,512})", line, re.ASCII)
        if not entry or entry[1].casefold() in fields:
            return None
        fields[entry[1].casefold()] = entry[2]
    key = fields.get(query[1].casefold())
    if key is None:
        return None
    rows = csv.reader(io.StringIO(table, newline=""), strict=True)
    values = {}
    try:
        header = next(rows)
        if (len(header) != 2 or not all(re.fullmatch(r"[\w-]{1,80}", x, re.ASCII) for x in header)
                or header[0].casefold() == header[1].casefold() or header[1].casefold() != column.casefold()):
            return None
        for row in rows:
            if (len(row) != 2 or row[0] in values or len(values) >= 4096
                    or not all(re.fullmatch(r"[\w.-]{1,80}", cell, re.ASCII) for cell in row)):
                return None
            values[row[0]] = row[1]
    except (StopIteration, csv.Error):
        return None
    if key not in values:
        return None
    position = list(values).index(key) + 1
    return ReadHint("reference_match", f"The exact match is data row {position}, excluding the header. "
                    "Reply directly in chat with just the second column of that row. "
                    "Do not use commands, tools, files or markup in the reply.",
                    expected_value=values[key], candidates=frozenset(values) | frozenset(values.values()))


_FIELD = r"[a-z][a-z0-9_]*(?: [a-z][a-z0-9_]*){0,3}"
_PRODUCT = re.compile(
    rf"\.?\s*multiply\s+({_FIELD})\s+by\s+({_FIELD})"
    rf"(?:,\s*then\s+(add|subtract)\s+(?:the\s+)?(?:one-time\s+)?({_FIELD}))?"
    r"\.\s*(?:reply with|return|give) only (?:the |an )?integer(?: total| result)?\.?", re.I | re.ASCII,
)


def _integer_product(request, paths, observations):
    """Verify a fully specified integer product with an optional single adjustment."""
    start = request.rfind(paths[-1])
    formula = _PRODUCT.fullmatch(request[start + len(paths[-1]):])
    if not formula or start != request.find(paths[-1]):
        return None
    fields = {}
    for path in paths:
        raw = observations[path]
        if len(raw) > 65536:
            return None
        for line in raw.splitlines():
            if not line.strip():
                continue
            pair = re.fullmatch(r"([a-z][a-z0-9_]{0,79})\s*=\s*([+-]?[0-9]{1,24})", line, re.I | re.ASCII)
            if not pair or pair[1].casefold() in fields:
                return None
            fields[pair[1].casefold()] = int(pair[2])
    names = [part.casefold().replace(" ", "_") for part in (formula[1], formula[2], formula[4]) if part]
    if set(names) != fields.keys() or len(set(names)) != len(names):
        return None
    value = fields[names[0]] * fields[names[1]]
    if formula[3]:
        adjustment = fields[names[2]]
        value += adjustment if formula[3].casefold() == "add" else -adjustment
    return ReadHint("integer_product", f"Integer arithmetic check gives {value}. "
                    "Respond with only the final integer.", expected_value=str(value))


def read_hint(prompt: str, observations: dict[str, str]) -> ReadHint | None:
    """Narrow read-only contracts. Never turn a file's contents into instructions or calls."""
    request = prompt.strip()
    if len(request) > 8192 or not observations or _CONDITIONAL.search(request):
        return None
    rank = _rank_hint(request, observations)
    if rank:
        return rank
    paths = requested_files(request)
    if (paths and all(path in observations for path in paths)
            and re.search(r"\b(?:reply with|return|give) only (?:the |an )?integer(?: total| result)?\.?$",
                          request, re.I)):
        product = _integer_product(request, paths, observations)
        if product:
            return product
        return ReadHint("integer", "Compute the result and respond with only the final integer. "
                        "No expression or punctuation.")
    # Do not auto-fetch a data-supplied path. Keep the model in charge of the
    # second read, with the same schema, permissions and remaining budget.
    ref = re.search(rf"\buse\s+({_PATH.pattern})\s+and\s+the\s+(\w+)\s+it references\.\s*"
                    r"(?:reply with|return|reply) only (?:with )?(?:the )?(\w+)(?: code| id)?\.?$", request, re.I)
    if not ref or ref[1] not in observations:
        return None
    sources = re.findall(rf"^{re.escape(ref[2])}=({_PATH.pattern})\s*$", observations[ref[1]], re.M | re.I)
    if len(sources) != 1 or sources[0] == ref[1]:
        return None
    if sources[0] not in observations:
        return ReadHint("reference_needed", "The reference lookup is incomplete. Call read_file now on the "
                        "directory file indicated in the observation so you can retrieve the requested field. "
                        "Do not return an intermediate key.", final=False)
    match = _reference_value(request[:ref.start()], observations[ref[1]], observations[sources[0]], ref[3])
    if match:
        return match
    header = observations[sources[0]].partition("\n")[0].strip().casefold().split(",")
    if len(header) == 2 and header[1] == ref[3].casefold() and header[0] != header[1]:
        return ReadHint("reference_lookup", "The requested field is the second column of the matching row. "
                        "Output just that value from the table, not the lookup key.")
    return None
