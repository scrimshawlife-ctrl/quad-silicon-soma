"""Response constraints must use observed data, with no task IDs or answer keys."""
import pytest

from quad_soma.evidence import read_hint


@pytest.mark.parametrize(("rank", "direction", "answer"), [
    ("first", "largest", "B"), ("second", "lowest", "C"),
    ("third", "highest", "A"), ("third", "smallest", "B"),
])
def test_rank_reorders_real_numbers_and_limits_correction(rank, direction, answer):
    prompt = f"Using /prices.csv, select the SKU with the {rank} {direction} cost. Return only its key."
    hint = read_hint(prompt, {"/prices.csv": "sku,cost\nA,-15\nB,100\nC,9\n"})
    assert hint.kind == "ordinal_rank" and hint.final
    assert hint.verify("C") == answer
    assert hint.verify("I cannot answer") == "I cannot answer"
    assert hint.verify("missing") == "missing"
    assert "prices.csv" not in hint.message


@pytest.mark.parametrize("data", [
    "sku,cost\nA,7\nA,6", "sku,cost\nA,7\nB,7", "sku,cost\nA,7",
    "sku,cost\nA,7\nB,99USD", "sku,volume\nA,7\nB,99", "sku,cost\nA,7\nB,8,9",
])
def test_ambiguous_rank_and_missing_source_leave_model_in_control(data):
    prompt = "From /x.csv identify the sku with the second highest cost. Return only its name."
    assert read_hint(prompt, {"/x.csv": data}) is None
    assert read_hint(prompt, {"/y.csv": data}) is None
    assert read_hint(prompt + " If discounted, choose a different sku.", {"/x.csv": data}) is None


def test_integer_confirmation_requires_all_named_inputs():
    ask = "Compare /a and /b. Count the shared keys. Give only an integer."
    assert read_hint(ask, {"/a": "x"}) is None
    assert read_hint(ask, {"/a": "x", "/b": "y"}).kind == "integer"
    assert read_hint(ask + " Explain the result.", {"/a": "x", "/b": "y"}) is None


def test_reference_requires_both_reads_before_tool_free_answer():
    prompt = "Look up the shift. Use /info and the index it references. Return only the shift."
    files = {"/info": "index=/teams.csv\nteam=red"}
    hint = read_hint(prompt, files)
    assert hint.kind == "reference_needed" and not hint.final
    assert "/teams.csv" not in hint.message
    assert read_hint(prompt, {"/info": "index=/one\nindex=/two"}) is None
    assert read_hint(prompt, {"/info": "index=/../private"}) is None
    files["/teams.csv"] = "team,person\nred,A"
    assert read_hint(prompt, files) is None
    files["/teams.csv"] = "team,shift\nred,night"
    hint = read_hint(prompt, files)
    assert hint.kind == "reference_lookup" and hint.final
    assert "night" not in hint.message
