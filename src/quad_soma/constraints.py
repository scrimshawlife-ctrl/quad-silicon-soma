# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic output checks and llama.cpp grammar generation."""
from __future__ import annotations

import json
import re
from typing import Any

_CONSTRAINT_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"without\s+(?:using\s+)?the\s+letter|"
    r"do\s+not\s+use\s+the\s+letter|"
    r"no\s+letter|"
    r"markdown\s+table|"
    r"sorted\s+by|"
    r"sort\s+by|"
    r"alphabetical(?:ly)?|"
    r"ascending|descending|"
    r"json\s+only|only\s+(?:valid\s+)?json|raw\s+json|"
    r"end\s+with|ends?\s+with|"
    r"start\s+with|starts?\s+with|"
    r"at\s+most\s+\d+\s+words?|"
    r"exactly\s+\d+\s+(?:words?|sentences?|bullets?|paragraphs?|lines?|items?|rows?)|"
    r"bullet\s+points?|all\s+uppercase|all\s+lowercase|no\s+markdown"
    r")\b",
    re.IGNORECASE,
)

_FORBIDDEN_LETTER_RE = re.compile(
    r"(?:without\s+(?:using\s+)?(?:the\s+)?letter|do\s+not\s+use\s+(?:the\s+)?letter|never\s+use\s+(?:the\s+)?letter|no\s+letter)\s+['\"`]?([a-zA-Z])['\"`]?(?![a-zA-Z])",
    re.IGNORECASE,
)

_END_PHRASE_RE = re.compile(
    r"(?:end|ends|finish)\s+(?:your\s+(?:response|reply|answer)\s+)?with\s+(?:the\s+(?:exact\s+)?phrase\s+)?['\"`]([^'\"`]{2,120})['\"`]",
    re.IGNORECASE,
)

_JSON_ONLY_RE = re.compile(
    r"\b(?:reply|respond|output|return)\s+(?:with\s+)?(?:only\s+(?:a\s+)?(?:valid\s+)?json|json\s+only)\b|\bjson\s+only\b|\bno\s+(?:prose|explanation|markdown)[^.\n]{0,40}json\b",
    re.IGNORECASE,
)

def has_verifiable_constraints(prompt: str) -> bool:
    return bool(_CONSTRAINT_TRIGGER_RE.search(prompt or ""))


def _parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]] | None:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
    if len(lines) < 3:
        return None
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    sep = lines[1].strip("|").replace("-", "").replace(":", "").replace("|", "").strip()
    if sep:
        return None
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    rows = [r for r in rows if len(r) == len(header)]
    if len(rows) < 2:
        return None
    return header, rows


def _check_deterministic_constraints(prompt: str, reply: str) -> list[str]:
    violations: list[str] = []
    p = prompt or ""
    r = reply or ""

    for m in _FORBIDDEN_LETTER_RE.finditer(p):
        ch = m.group(1).lower()
        if ch in r.lower():
            offending = sorted({w for w in re.findall(r"[A-Za-z]+", r) if ch in w.lower()})
            sample = ", ".join(offending[:10])
            violations.append(
                f"response contains forbidden letter '{ch}' in {len(offending)} word(s)"
                + (f": {sample}" if sample else "")
            )

    # Match the Rust verifier and the pinned evaluator's alpha-word convention.
    if match := _EXACT_WORDS_RE.search(p):
        want = int(match[1])
        got = len(_ALPHA_WORD_RE.findall(r))
        if got != want:
            violations.append(f"expected exactly {want} words, got {got}")
    if match := re.search(r"\bat\s+most\s+(\d+)\s+words?\b", p, re.IGNORECASE):
        limit = int(match[1])
        got = len(r.split())
        if got > limit:
            violations.append(f"expected at most {limit} words, got {got}")
    if match := re.search(r"\bexactly\s+(\d+)\s+bullets?\b", p, re.IGNORECASE):
        want = int(match[1])
        got = sum(line.lstrip().startswith(("- ", "* ", "• ")) for line in r.splitlines())
        if got != want:
            violations.append(f"expected exactly {want} bullet items, got {got}")

    m_end = _END_PHRASE_RE.search(p)
    if m_end:
        phrase = m_end.group(1)
        if not r.rstrip().endswith(phrase):
            violations.append(f"response does not end with exact phrase '{phrase}'")

    if _JSON_ONLY_RE.search(p):
        try:
            json.loads(r.strip())
        except json.JSONDecodeError:
            violations.append("response is not valid raw JSON only")

    tbl = _parse_markdown_table(r)
    if tbl is not None:
        header, rows = tbl
        lowered_p = p.lower()
        for col_idx, col_name in enumerate(header):
            cname = col_name.strip().lower()
            if not cname:
                continue
            sort_pat = re.compile(
                rf"\bsort(?:ed)?\s+(?:rows?\s+)?(?:by\s+)?(?:the\s+)?{re.escape(cname)}\b"
                rf"([^\n.;]{{0,32}})",
                re.IGNORECASE,
            )
            sm = sort_pat.search(lowered_p)
            if not sm:
                continue
            tail = sm.group(1)
            descending = any(tok in tail for tok in ("desc", "highest", "largest", "reverse", "z-a", "oldest"))
            vals = [row[col_idx] for row in rows]
            numeric_vals: list[float] = []
            all_num = True
            for v in vals:
                cleaned = v.replace(",", "").replace("$", "").replace("%", "").strip()
                try:
                    numeric_vals.append(float(cleaned))
                except ValueError:
                    all_num = False
                    break
            keys: list[Any] = numeric_vals if all_num else [v.lower() for v in vals]
            expected = sorted(keys, reverse=descending)
            if keys != expected:
                direction = "descending" if descending else "ascending"
                violations.append(
                    f"markdown table is not sorted by '{col_name}' ({direction}); got {[row[col_idx] for row in rows]}"
                )
            break

    return violations


def constraint_severity(prompt: str, reply: str) -> int:
    """Lower is better (0 = all deterministic constraints satisfied)."""
    p = prompt or ""
    r = reply or ""
    viols = _check_deterministic_constraints(p, r)
    if not viols:
        return 0
    bad_chars = 0
    for m in _FORBIDDEN_LETTER_RE.finditer(p):
        ch = m.group(1).lower()
        bad_chars += r.lower().count(ch)
    count = _EXACT_WORDS_RE.search(p)
    distance = abs(int(count[1]) - len(_ALPHA_WORD_RE.findall(r))) if count else 0
    return len(viols) * 100 + bad_chars + distance


_GRAMMAR_CONFLICT_RE = re.compile(
    r"\b(?:json|markdown\s+table|table|sorted\s+by|sort\s+by|bullets?|bullet\s+points?|"
    r"end\s+with|ends?\s+with|finish\s+with|start\s+with|starts?\s+with|uppercase|lowercase|at\s+most\s+\d+)\b",
    re.IGNORECASE,
)
_ALPHA_WORD_RE = re.compile(r"[A-Za-z']+")
_EXACT_WORDS_RE = re.compile(r"\bexactly\s+(\d+)\s+words?\b", re.IGNORECASE)


def compile_constraint_grammar(prompt: str) -> str | None:
    """Compile a llama.cpp GBNF grammar for exact word-count and/or lipogram constraints."""
    p = prompt or ""
    if _GRAMMAR_CONFLICT_RE.search(p):
        return None
    forbidden = sorted({m.group(1).lower() for m in _FORBIDDEN_LETTER_RE.finditer(p) if m.group(1).isascii()})
    mw = _EXACT_WORDS_RE.search(p)
    exact_n = int(mw.group(1)) if mw and 1 <= int(mw.group(1)) <= 32 else None
    if not forbidden and exact_n is None:
        return None
    if forbidden and exact_n is not None:
        allowed = "".join(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" if c.lower() not in forbidden)
        if not allowed:
            return None
        seq = " sep ".join("w" for _ in range(exact_n))
        return f'root ::= {seq} "."\nsep ::= (" " | ", ")\nw ::= [{allowed}]+\n'
    if forbidden:
        bad = "".join(c + c.upper() for c in forbidden)
        return f"root ::= [^{bad}\\r\\n]+\n"
    assert exact_n is not None
    seq = " sep ".join("w" for _ in range(exact_n))
    return f'root ::= {seq} [.!?]?\nsep ::= (" " | ", ")\nw ::= [A-Za-z\']+\n'
