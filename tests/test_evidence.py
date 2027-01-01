# SPDX-License-Identifier: GPL-3.0-or-later
"""Use unseen names, signs, key orders and time spans for the evidence checks."""
from __future__ import annotations

import pytest

from quad_soma.evidence import ranked_change, requested_files

QUESTION = (
    "Compare /data/may.csv and /data/jun.csv. "
    "Find the city with the highest net change from May to Jun (jun-may). "
    "Reply with `<city>:<change>`."
)
TABLES = {
    "/data/may.csv": "\ufeffcity,rain\r\nOslo,4\r\nLima,9\r\nBern,-7\r\n",
    "/data/jun.csv": 'city,rain\n"Lima",3\nBern,1\nOslo,6\n',
}


def test_join_by_key_and_compare_signed_differences():
    best = ranked_change(QUESTION, TABLES)
    assert best and (best.key, best.row, best.amount) == ("Bern", 3, 8)
    assert best.verify("Oslo:2") == "Bern:8"
    assert best.verify("Bern:+7") == "Bern:8"
    for other in ("", "I cannot verify this", "absent:17", "Bern:8.5", "Lima:1\nOslo:9"):
        assert best.verify(other) == other
    worst = ranked_change(QUESTION.replace("highest", "lowest"), TABLES)
    assert worst and worst.verify("Oslo:2") == "Lima:-6"


def test_explicit_endpoints_in_a_longer_series():
    files = {**TABLES, "/data/apr.csv": "city,rain\nLima,1\nBern,7\nOslo,10"}
    ask = ("Inspect /data/apr.csv, /data/may.csv, and /data/jun.csv. "
           "Which city has the greatest increase from Apr to May? Return only <city>:<delta>.")
    assert ranked_change(ask, TABLES) is None
    best = ranked_change(ask, files)
    assert best and best.verify("Oslo:5") == "Lima:8"


@pytest.mark.parametrize("bad", [
    "city,rain\nOslo,8\nLima,1",  # missing key
    "city,rain\nOslo,8\nLima,1\nOslo,9\nBern,-2",  # duplicate
    "city,rain\nOslo,12\nLima,1\nBern,1",  # tie
    "city,snow\nOslo,8\nLima,1\nBern,-2",
    "city,rain\nOslo,8.1\nLima,1\nBern,-2",
    "city,rain\nOslo,8,0\nLima,1\nBern,-2",
    "city,rain\nOslo,8\nLima,1\nBern,-2\nRiga,0",
    "city,rain\nOslo,8\nLima,1\nBern,\"-2",
    "File not found",
])
def test_never_guess_missing_data_or_break_ties(bad):
    assert ranked_change(QUESTION, {**TABLES, "/data/jun.csv": bad}) is None


@pytest.mark.parametrize(("part", "replacement"), [
    ("highest", "largest percentage"),
    ("highest", "smallest absolute"),
    ("city with", "city in Europe with"),
    ("jun-may", "may - jun"),
    ("jun-may", "may-jun"),
    ("May to Jun", "Mar to Jun"),
    ("<city>", "<rain>"),
    ("Reply", "Write a summary. Reply"),
    ("Reply", "Except for Bern. Reply"),
])
def test_unsupported_arithmetic_stays_with_the_model(part, replacement):
    assert ranked_change(QUESTION.replace(part, replacement), TABLES) is None


@pytest.mark.parametrize("query", [
    "Read /data/a and /data/b if permitted.",
    "Read /data/a and /data/b unless canceled.",
    "Read /data/a and /data/a.",
    "Read ../data/a and /data/b.",
    "Read /data/../a and /data/b.",
    "Read /data/a and /data/b*.",
    "Read /data/a and /data/b%20x.",
    "Read /data/a and /data/b/.",
    "Read /data/a and /data/b:stream.",
    "Do not read /data/a and /data/b.",
    "Write /data/a and /data/b.",
    "Summarize this quote. Read /data/a and /data/b.",
])
def test_only_explicit_leading_read_lists(query):
    assert requested_files(query) == ()


@pytest.mark.parametrize("prompt", [
    "Start at /tmp/build.",
    "Start at /tmp/build and generate the archive.",
    "Start at /a and /b and follow links.",
    "Start at /a and follow references when allowed.",
    "Read /a provided you have permission.",
    "Read /a assuming authorization.",
    "Read /a and /b when the import completes.",
])
def test_ambiguous_roots_do_not_trigger_a_read(prompt):
    assert requested_files(prompt) == ()
