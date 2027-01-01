"""Opt in to monitored, local release-audit tools on a dedicated one-slot backend."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
from pathlib import Path
import secrets
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

import qualify_scheduler as q
from pilot_tools import LocalTools, build_database, git_status
from pilot_workloads import ROOT, archive, audit_cases, sources


class Pilot(q.Qualification):
    suite = "soma-local-tools/1"
    workers = 12
    threshold = 6

    def __init__(self, seed):
        self.inputs = [archive(n) for n in sources(seed)]
        for report in self.inputs:
            git_status(report)
            content = subprocess.check_output(["git", "cat-file", "blob", "HEAD:" + report.path],
                                              cwd=ROOT, timeout=5)
            if hashlib.sha256(content).hexdigest() != report.digest:
                raise RuntimeError("input differs from committed archive")

    def metadata(self):
        return {"deferred_threshold": self.threshold, "corpus": {r.path: r.digest for r in self.inputs},
                "sqlite": sqlite3.sqlite_version, "git": subprocess.check_output(
                    ["git", "--version"], cwd=ROOT, text=True).strip()}

    @staticmethod
    def sources():
        paths = [Path(__file__).with_name(name + ".py") for name in
                 ("pilot_workloads", "pilot_tools", "pilot_scheduler", "verify_pilot")]
        paths.append(ROOT / "src" / "quad_soma" / "receipts.py")
        return {**q.hashes(), **{p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for p in paths}}

    @staticmethod
    def schedule(seed):
        singles = [[case] for case in audit_cases(seed, 0)]
        parallel = [audit_cases(seed, cohort) for cohort in (1, 2)]
        for groups in (singles, parallel):
            for i, cases in enumerate(groups):
                # Balance all four starting positions over two disjoint corpus halves.
                offset = (i + 2 * (seed % 2)) % len(q.ARMS)
                for arm in q.ARMS[offset:] + q.ARMS[:offset]:
                    yield len(cases), i, arm, cases

    @contextmanager
    def prepare(self, cases, arm):
        # Fresh storage on replay too. Only model/proxy caches can carry over.
        with TemporaryDirectory(prefix="soma-pilot-") as directory:
            root = Path(directory).resolve()
            db = root / "metrics.sqlite"
            build_database(db, archive(cases[0].source))
            original = db.read_bytes()
            workspaces = [LocalTools(c, root / str(i), db) for i, c in enumerate(cases)]

            def run_trial(case, config, start, index):
                ws = workspaces[index]
                allow = ws.inputs.__contains__ if arm == "adaptive" else None
                row = q.trial(case, replace(config, allow_prefetch=allow), start, index, workspace=ws,
                              tools=ws.tools, permissions=ws.permissions, system_prompt=case.system)
                row.update(events=ws.events, denied=ws.denied, tool_us=ws.tool_us,
                           result_sha256=ws.result_digest, caller_system=bool(case.system))
                return row

            yield run_trial
            if db.read_bytes() != original:
                raise RuntimeError("read-only database changed")


def main():
    opts = q.arguments(__doc__, pilot=True)
    if opts.seed is None:
        opts.seed = secrets.randbits(32)
    if not 0 <= opts.seed < 2**32:
        raise ValueError("expected a 32-bit seed")
    q.heartbeat(opts.health_file)
    q.run(opts, Pilot(opts.seed))


if __name__ == "__main__":
    main()
