import pytest

from adaptai.answer import (
    extract_boxed,
    extract_flexible,
    extract_strict,
    format_number,
    gold_answer,
    is_correct,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("She pays 5 + 13 = 18 dollars.\n#### 18", 18.0),
        ("Total is 1,234 apples.\n#### 1,234", 1234.0),
        ("#### $18.00", 18.0),
        ("#### -3", -3.0),
        ("#### 0.5", 0.5),
        ("#### 72.", 72.0),
        ("first try\n#### 10\nwait, recount\n#### 12", 12.0),
        ("#### 15 dollars", 15.0),
        ("no marker here, the answer is 7", None),
        ("####\nthe line after the marker is empty", None),
    ],
)
def test_extract_strict(text, expected):
    assert extract_strict(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("So the answer is \\boxed{18}.", 18.0),
        ("\\boxed{1,000}", 1000.0),
        ("\\boxed{\\$42}", 42.0),
        ("\\boxed{\\frac{3}{4}}", 0.75),
        ("\\boxed{12} then \\boxed{14}", 14.0),
        ("no box", None),
    ],
)
def test_extract_boxed(text, expected):
    assert extract_boxed(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("reasoning... \\boxed{20}\n#### 18", 18.0),  # #### wins over \boxed
        ("Therefore \\boxed{20}. Check: 4 * 5 = 20", 20.0),  # \boxed wins over last number
        ("She has 3 apples and buys 4 more, so 7.", 7.0),  # last number fallback
        ("$18.00 per day", 18.0),
        ("I cannot solve this.", None),
    ],
)
def test_extract_flexible(text, expected):
    assert extract_flexible(text) == expected


def test_is_correct():
    assert is_correct(18.0, 18.0)
    assert is_correct(18.0000000001, 18.0)
    assert not is_correct(18.01, 18.0)
    assert not is_correct(None, 18.0)


def test_gold_answer_and_format():
    assert gold_answer("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72") == 72.0
    with pytest.raises(ValueError):
        gold_answer("no final answer")
    assert format_number(72.0) == "72"
    assert format_number(0.5) == "0.5"
    assert format_number(1_000_000.0) == "1000000"
    assert format_number(-3.0) == "-3"
