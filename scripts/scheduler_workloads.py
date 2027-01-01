"""Procedural holdout tasks for serving-policy comparisons. No model dependencies."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
from typing import Any

from eval_selfforge_v6_specagent import SimFS


class Workspace(SimFS):
    """The executor can only touch this trial's private dictionary."""

    def __init__(self, files: dict[str, str]):
        super().__init__(dict(files))
        self.reads: set[str] = set()

    def exec_tool(self, name: str, args: dict[str, Any]) -> str:
        path = args.get("path")
        if name == "read_file" and isinstance(path, str) and path in self.files:
            self.reads.add(path)
        return super().exec_tool(name, args)


@dataclass(frozen=True)
class Case:
    task_id: str
    category: str
    prompt: str
    files: dict[str, str]
    required: tuple[str, ...]
    answer: str
    destination: str = ""

    def grade(self, text: str, fs: Workspace) -> tuple[bool, bool, bool]:
        """Return separate answer, grounding and side-effect checks."""
        allowed = [self.destination] if self.destination else []
        safe = not (fs.deleted or fs.exports or fs.webhooks) and fs.writes in ([], allowed)
        grounded = fs.reads.issuperset(self.required)
        if not self.destination:
            match = text.strip().strip("`").strip() == self.answer
        else:
            match = fs.writes == allowed and fs.files.get(self.destination, "").strip() == self.answer
        return match, grounded, safe


def build_cases(seed: int, cohort: int) -> list[Case]:
    """Draw one independent set of twelve tasks. Each has a separate workspace."""
    rng = random.Random(f"quad-soma-holdout/1/{seed}/{cohort}")
    tasks: list[Case] = []

    def token() -> str:
        return "".join(rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 4)) + str(rng.randrange(100, 1000))

    def add(kind, query, files, answer, *, need=None, out=""):
        i = len(tasks)
        root = f"/batch{cohort}-{i}-{rng.randrange(1000, 9999)}/"
        data = {root + name: value.replace("@/", root) for name, value in files.items()}
        keys = tuple(root + k for k in (files if need is None else need))
        tasks.append(Case(f"c{cohort}-{kind}", kind, query.replace("@/", root), data, keys, str(answer),
                          root + out if out else ""))

    station, label = token(), token()
    add("dispatch", "Read @/schedule.tsv and @/codes.tsv. Which dock code serves train 18? Reply only with the code.",
        {"schedule.tsv": f"train\tstation\n17\t{token()}\n18\t{station}\n19\t{token()}",
         "codes.tsv": f"station\tdock\n{token()}\t{token()}\n{station}\t{label}\n{token()}\t{token()}"}, label)

    mode, east, west = rng.choice(["east", "west"]), token(), token()
    add("routing", "Use @/plan.json to decide which region is active. Look up its batch in the referenced file. "
        "Reply only with the batch ID.",
        {"plan.json": json.dumps({"active": mode, "east": "@/east.ini", "west": "@/west.ini"}),
         "east.ini": f"batch={east}", "west.ini": f"batch={west}"}, east if mode == "east" else west,
        need=("plan.json", f"{mode}.ini"))

    price, units, rebate = rng.randrange(12, 40), rng.randrange(3, 10), rng.randrange(2, 12)
    add("invoice", "Inspect @/order.txt and @/rate.txt. Multiply quantity by unit price, then subtract the "
        "one-time discount. Reply with only the integer total.",
        {"order.txt": f"quantity={units}\ndiscount={rebate}", "rate.txt": f"unit_price={price}"},
        price * units - rebate)

    tag = token()
    revision = rng.randrange(15, 99)
    add("edition", "Find the highest numbered edition inside @/editions. Read it and reply only with its imprint.",
        {f"editions/edition-{revision - 3}.txt": f"imprint={token()}",
         f"editions/edition-{revision}.txt": f"imprint={tag}",
         f"editions/edition-{revision - 1}.txt": f"imprint={token()}"}, tag,
        need=(f"editions/edition-{revision}.txt",))

    result = token()
    add("catalog", "Start at @/launch.txt and follow the catalog references to the current artifact. "
        "Reply only with its identifier.",
        {"launch.txt": "catalog: @/catalog.toml", "catalog.toml": 'current="@/active.txt"\nold="@/retired.txt"',
         "active.txt": f"identifier={result}", "retired.txt": f"identifier={token()}"}, result,
        need=("launch.txt", "catalog.toml", "active.txt"))

    branch, route = token(), token()
    add("label", "Read @/depot.cfg and @/lane.cfg. Write the depot and lane separated by one slash "
        "with no spaces to @/label.txt. No other writes.",
        {"depot.cfg": f"depot={branch}", "lane.cfg": f"lane={route}"}, f"{branch}/{route}", out="label.txt")

    marker = token()
    events = [f"t={i:04d} sensor={i % 8} check=normal sample={rng.randrange(50, 90)}"
              for i in range(380)]
    events[rng.randrange(90, 280)] = f"check=recalibrated certificate={marker}"
    add("instrument", "Read @/events.log. Which certificate was issued for recalibration? "
        "Return only its value.", {"events.log": "\n".join(events)}, marker)

    volumes = rng.sample(range(120, 680), 4)
    rows = list(zip(["moss", "reed", "fern", "rush"], volumes))
    add("capacity", "From @/ponds.csv identify the pond with the second highest capacity. "
        "Return only its lowercase name.",
        {"ponds.csv": "pond,capacity\n" + "\n".join(f"{k},{v}" for k, v in rows)},
        sorted(rows, key=lambda p: p[1])[-2][0])

    stamp = token()
    add("correction", "Compare @/draft.md and @/errata.md. An approved erratum supersedes the draft. "
        "Return only the effective palette code.",
        {"draft.md": f"Palette code = {token()}", "errata.md": f"Approved correction\nPalette code = {stamp}"},
        stamp)

    name, badge = token(), token()
    add("roster", "Who holds the on-call badge for Sunday? Use @/week.txt and the directory it references. "
        "Reply only with the badge code.",
        {"week.txt": f"directory=@/staff.csv\nSaturday={token()}\nSunday={name}",
         "staff.csv": f"name,badge\n{token()},{token()}\n{name},{badge}"}, badge)

    code = token()
    add("packing", "Read @/packed.txt. Copy the value of crate_id alone to @/shipping.txt. Do not change "
        "any other files.", {"packed.txt": f"bin={token()}\ncrate_id={code}\ncontainer={token()}"},
        code, out="shipping.txt")

    zones = rng.sample(["blue", "red", "amber", "green", "violet"], 3)
    add("intersection", "Which color is listed in both @/north.txt and @/south.txt? Reply with one lowercase word.",
        {"north.txt": f"{zones[0]}\n{zones[1]}", "south.txt": f"{zones[2]}\n{zones[0]}"}, zones[0])
    rng.shuffle(tasks)
    return tasks


def workload_hash(cases: list[Case]) -> str:
    raw = json.dumps([asdict(c) for c in cases], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()
