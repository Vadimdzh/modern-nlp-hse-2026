import pytest
from target_keep_last import keep_last


def test_keep_last_happy_path():
    assert keep_last([1, 2], 1) == [2]


def test_keep_last_zero_limit():
    assert keep_last([1, 2], 0) == []


def test_keep_last_negative_limit():
    with pytest.raises(ValueError):
        keep_last([1, 2], -1)
