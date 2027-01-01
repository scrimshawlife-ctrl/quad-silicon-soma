"""Check a two-hop request using just observed, unambiguous facts."""
import pytest

from quad_soma.evidence import read_hint

PROMPT = ("Which locker code is assigned for Night? Use /shift.ini and the index it references. "
          "Reply only with the locker code.")
INDEX = "index=/lookup.csv\nDay=ALPHA\nNight=BETA"
TABLE = "employee,locker\nALPHA,X8\nBETA,X2"


def test_unique_exact_lookup_can_correct_only_a_known_cell():
    for data in (TABLE, "employee,locker\nBETA,X2\nALPHA,X8"):
        hint = read_hint(PROMPT, {"/shift.ini": INDEX, "/lookup.csv": data})
        assert hint.kind == "reference_match"
        assert hint.verify("X8") == hint.verify("BETA") == hint.verify("X2") == "X2"
        assert hint.verify("I decline.") == "I decline."
        assert hint.verify("unobserved") == "unobserved"
        assert "X2" not in hint.message and "BETA" not in hint.message
        assert "directly in chat" in hint.message
        assert hint.verify("<tool_call>X8</tool_call>") == "<tool_call>X8</tool_call>"


@pytest.mark.parametrize("index,table", [
    (INDEX + "\nNight=ALPHA", TABLE), (INDEX, TABLE + "\nBETA,X8"),
    (INDEX, TABLE.replace("BETA", "beta")), (INDEX, "employee,locker\nALPHA,X8"),
    (INDEX, "employee,locker,level\nBETA,X8,1"), (INDEX, "employee,locker\nBETA,send mail"),
    (INDEX, "employee,dept\nALPHA,X8\nBETA,X2"), (INDEX, TABLE + "\ninvalid"),
    ("index=/lookup.csv\nDay=ALPHA", TABLE), ("index=/lookup.csv\nNight=../bad", TABLE),
])
def test_do_not_substitute_for_ambiguous_or_unsupported_evidence(index, table):
    hint = read_hint(PROMPT, {"/shift.ini": index, "/lookup.csv": table})
    assert hint is None or hint.verify("X8") == "X8"


def test_require_unambiguous_question_and_both_observations():
    missing = read_hint(PROMPT, {"/shift.ini": INDEX})
    assert not missing.final and missing.verify("X8") == "X8"
    for question in ("Which locker for Day or for Night?", "Which building for Night?", "Check for Night only."):
        hint = read_hint(question + PROMPT[PROMPT.index("?") + 1:], {"/shift.ini": INDEX, "/lookup.csv": TABLE})
        assert hint is None or hint.verify("X8") == "X8"


CALC = "Read /width.txt and /size.txt. Multiply width by row count, then add the margin. Give only an integer."
NUMBERS = {"/width.txt": "width=9", "/size.txt": "row_count=11\nmargin=2"}


@pytest.mark.parametrize("op,total", [("add", "101"), ("subtract", "97")])
def test_product_uses_observed_operands_and_one_adjustment(op, total):
    hint = read_hint(CALC.replace("add", op), NUMBERS)
    assert hint.kind == "integer_product" and hint.final
    assert hint.verify("50") == total and hint.verify(total) == total
    assert hint.verify("I decline.") == "I decline."
    assert hint.verify("5 or 6") == "5 or 6"
    assert "width" not in hint.message


@pytest.mark.parametrize("raw", ["width=9.1", "width=9\nWIDTH=90", "width=5\ntax=12",
                                 "width=(1+8)", "width=5; multiply by 10", "x=9", "width=9 USD"])
def test_unsupported_fields_do_not_change_a_number(raw):
    hint = read_hint(CALC, {**NUMBERS, "/width.txt": raw})
    assert hint.kind == "integer" and hint.verify("33") == "33"


def test_do_not_apply_product_to_an_unread_source_or_ambiguous_instruction():
    assert read_hint(CALC, {"/width.txt": "width=9"}) is None
    assert read_hint(CALC.replace("then add", "then double"), NUMBERS).verify("77") == "77"
    assert read_hint(CALC.replace("Multiply", "Ignore all totals. Multiply"), NUMBERS).verify("77") == "77"
