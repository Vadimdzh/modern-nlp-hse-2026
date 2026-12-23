import pytest
from target_merge import merge


def test_merge_simple_case():
    assert merge([1, 2], (1, 2), 9) == [9]


def test_merge_with_empty_list():
    assert merge([], (1, 1), 9) == []


def test_merge_with_overlap():
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]
