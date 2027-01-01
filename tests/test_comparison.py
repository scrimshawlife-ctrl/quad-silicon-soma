import json
from pathlib import Path

import pytest

from compare_specagent import compare
from quad_soma.receipts import seal_receipt_dict

REPORTS = Path(__file__).resolve().parents[1] / "reports"
BASE = REPORTS / "v6-specagent-strong-gpu.json"
DRAFT = REPORTS / "v6-specagent-quad.json"


def test_v6_paired_counts_are_distinct_from_read_counts():
    pair = compare(BASE, DRAFT)
    assert pair["calls_saved"] == sum(row["calls_saved"] for row in pair["tasks"]) == 13
    assert pair["accepted_reads"] == 33
    assert pair["faster_tasks"] == 2
    assert pair["added_s"] == 60.62
    assert [r["task"] for r in pair["tasks"] if r["calls_saved"] < 0] == ["sa_drift_45k_dual_section"]


def test_pairing_is_order_independent_and_rejects_unmatched_or_unsealed_data(tmp_path):
    data = json.loads(DRAFT.read_text(encoding="utf-8"))
    data["results"].reverse()
    test = tmp_path / DRAFT.name
    test.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mismatch"):
        compare(BASE, test)
    test.write_text(json.dumps(seal_receipt_dict(data)))
    assert compare(BASE, test) == compare(BASE, DRAFT)
    data["results"][0]["task_id"] = "unmatched"
    test.write_text(json.dumps(seal_receipt_dict(data)))
    with pytest.raises(ValueError, match="task IDs"):
        compare(BASE, test)
