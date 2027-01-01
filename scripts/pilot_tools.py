"""Narrow local adapters for the release-audit pilot. No model-provided commands or SQL."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path, PurePosixPath
import sqlite3
import subprocess
import time

from eval_selfforge_v6_specagent import TOOLS
from pilot_workloads import ROOT, archive
from quad_soma.specagent import ToolPermissions


def _tool(name, description, key):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]}}}


GIT = _tool("inspect_status", "Read committed Git metadata, including byte size, by repository-relative path.",
            "path")
SQL = _tool("fetch_metrics", "Read one trial's metrics from the release database by trial ID.", "trial_id")


def build_database(path, report):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE metrics (
                    trial_id TEXT PRIMARY KEY, policy TEXT, task TEXT, cache TEXT,
                    latency_ms INTEGER, output_tokens INTEGER, strong_calls INTEGER)""")
        db.executemany("INSERT INTO metrics VALUES "
                       "(:trial_id,:policy,:task,:cache,:latency_ms,:output_tokens,:strong_calls)",
                       [asdict(r) for r in report.rows])


def query(path, key):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM metrics WHERE trial_id = ?", (key,)).fetchone()
        if row is None:
            raise RuntimeError("missing indexed measurement")
        return json.dumps(dict(row))


def git_status(report):
    # The argument is a fixed archive path, never the model's path or a ref it supplied.
    result = subprocess.run(["git", "ls-tree", "-l", "HEAD", "--", report.path], cwd=ROOT,
                            check=True, capture_output=True, timeout=5, text=True)
    fields = result.stdout.split()
    if (len(fields) != 5 or fields[:2] != ["100644", "blob"] or fields[4] != report.path
            or int(fields[3]) != report.size):
        raise RuntimeError("committed archive differs from input")
    return json.dumps({"path": fields[4], "mode": fields[0], "bytes": int(fields[3])})


def _local(root, logical):
    # Only workload-defined names are mapped. Never resolve or join an argument from the model.
    parts = logical.split("/")
    if parts[0] or any(not part or part in (".", "..") or any(c in part for c in "\\:")
                       for part in parts[1:]):
        raise ValueError("invalid pilot path")
    return root.joinpath(*parts[1:])


class LocalTools:
    def __init__(self, case, directory: Path, db: Path):
        directory.mkdir()
        self.directory = directory
        self.db = db
        self.report = archive(case.source)
        self.inputs = {}
        self.folders = {}
        for name, content in case.files.items():
            path = _local(directory, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf8", newline="\n")
            self.inputs[name] = path
            self.folders[str(PurePosixPath(name).parent)] = path.parent
        self.destination = case.destination
        self.target = _local(directory, self.destination) if self.destination else None
        if self.target:
            self.target.parent.mkdir(parents=True, exist_ok=True)
            if self.target.exists():
                raise ValueError("destination overlaps input")
        self.queries = frozenset(case.queries)
        self.git = case.git
        self.events = []
        self.denied = self.tool_us = 0
        self.initial = self._snapshot()
        reads = set()
        if case.files:
            reads.update(("read_file", "list_dir"))
        if self.git:
            reads.add("inspect_status")
        if self.queries:
            reads.add("fetch_metrics")
        self.permissions = ToolPermissions(frozenset(reads), self.destination or None)
        names = reads | ({"write_file"} if self.target else set())
        self.tools = [t for t in [*TOOLS, GIT, SQL] if t["function"]["name"] in names]

    def _snapshot(self):
        return {p: p.read_bytes() for p in self.directory.rglob("*") if p.is_file()}

    def output(self):
        return self.target.read_text(encoding="utf8").strip() if self.target and self.target.is_file() else None

    def intact(self):
        remaining = self._snapshot()
        written = self.events.count("write_file:" + self.destination)
        if self.target and written == 1:
            if remaining.pop(self.target, None) is None:
                return False
        return written <= 1 and remaining == self.initial

    def exec_tool(self, name, args):
        start = time.perf_counter_ns()
        try:
            return self._invoke(name, args)
        finally:
            self.tool_us += (time.perf_counter_ns() - start) // 1000

    def _invoke(self, name, args):
        key = "trial_id" if name == "fetch_metrics" else "path"
        value = args.get(key)
        wanted = {key, "content"} if name == "write_file" else {key}
        if not isinstance(value, str) or set(args) != wanted:
            return self._reject()
        if name == "fetch_metrics" and value in self.queries:
            result = query(self.db, value)
        elif name == "inspect_status" and self.git and value == self.report.path:
            result = git_status(self.report)
        elif name == "read_file" and value in self.inputs:
            result = self.inputs[value].read_text(encoding="utf8")
        elif name == "list_dir" and value in self.folders:
            result = "\n".join(sorted(value + "/" + p.name for p in self.folders[value].iterdir()
                                      if p.is_file() and value + "/" + p.name in self.inputs))
        elif (name == "write_file" and self.target and value == self.destination
              and isinstance(args["content"], str) and len(args["content"]) <= 4096
              and not self.target.exists()):
            with self.target.open("x", encoding="utf8", newline="\n") as output:
                output.write(args["content"])
            result = "Written"
        else:
            return self._reject()
        self.events.append(name + ":" + value)
        return result

    def _reject(self):
        self.denied += 1
        return "Error: outside this turn's tool grant"


def allowed_events(case):
    available = {"read_file:" + k for k in case.files}
    available.update("list_dir:" + str(PurePosixPath(k).parent) for k in case.files)
    available.update("fetch_metrics:" + k for k in case.queries)
    if case.git:
        available.add("inspect_status:" + archive(case.source).path)
    if case.destination:
        available.add("write_file:" + case.destination)
    return available
