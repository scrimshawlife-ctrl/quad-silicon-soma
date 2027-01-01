"""Check full-run alignment and refuse unsupported attribution."""
import pytest

from scheduler_timing import Call, attribute, read_calls


def sample():
    return [{"clients": 1, "block": i, "cache": "cold", "mode": "adaptive",
             "wall_s": .3, "trials": [{"strong_calls": n, "completion_tokens": count,
                                      "status": "complete"}]}
            for i, (n, count) in enumerate([(1, 2), (2, 8)])]


def test_requires_the_full_sequence_and_exports_only_costs():
    lines = ["ignore this text",
             "slot print_timing: id  0 | task 71 | prompt eval time =   11.22 ms /  12 tokens",
             "slot print_timing: id  0 | task 71 |        eval time =   22.10 ms /   2 tokens"]
    parsed = list(read_calls(lines))
    assert parsed == [Call(11.22, 12, 22.1, 2)]
    result = attribute(sample(), parsed + parsed + [Call(1, 3, 12, 5), Call(5, 6, 10, 3)])
    assert result[1]["decode_ms"] == 22 and result[1]["prompt_ms"] == 6
    assert result[1]["prompt_tokens"] == 9 and result[1]["completion_tokens"] == 8
    with pytest.raises(ValueError, match="missing final"):
        list(read_calls(lines[:-1]))
    with pytest.raises(ValueError, match="unpaired"):
        list(read_calls(lines[2:]))


@pytest.mark.parametrize("tokens", [[2, 5], [2, 5, 4], [2, 5, 3, 2, 5, 3]])
def test_no_guess_when_log_mismatches_or_repeats(tokens):
    with pytest.raises(ValueError, match="unique"):
        attribute(sample(), [Call(1, 1, 1, t) for t in tokens])


def test_impossible_server_time_is_not_attributed():
    with pytest.raises(ValueError, match="wall time"):
        attribute(sample(), [Call(200, 10, 100, t) for t in (2, 5, 3)])
