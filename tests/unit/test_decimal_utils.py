"""Unit tests for DECIMAL(18,4) ROUND_HALF_EVEN precision utilities."""

from __future__ import annotations

from decimal import Decimal

import pytest

from rfd_engine.shield.decimal_utils import safe_divide_decimal_18_4, to_decimal_18_4


def test_to_decimal_18_4_round_half_even() -> None:
    assert to_decimal_18_4("10.12345") == Decimal("10.1234")
    assert to_decimal_18_4("10.12355") == Decimal("10.1236")
    assert to_decimal_18_4(42) == Decimal("42.0000")
    assert to_decimal_18_4(Decimal("99.5")) == Decimal("99.5000")


@pytest.mark.parametrize("bad_value", [1.5, 0.1, True, False, object()])
def test_to_decimal_18_4_rejects_float_bool_and_unknown(bad_value: object) -> None:
    with pytest.raises(TypeError):
        to_decimal_18_4(bad_value)


@pytest.mark.parametrize("bad_str", ["", "NaN", "Infinity", "-Infinity", "1" * 29, "not-a-num"])
def test_to_decimal_18_4_rejects_invalid_or_overflow(bad_str: str) -> None:
    with pytest.raises(ValueError):
        to_decimal_18_4(bad_str)


def test_safe_divide_decimal_18_4() -> None:
    assert safe_divide_decimal_18_4(Decimal("10.0000"), 0) == Decimal("0.0000")
    assert safe_divide_decimal_18_4(Decimal("10.0000"), 3) == Decimal("3.3333")
    with pytest.raises(ValueError):
        safe_divide_decimal_18_4(Decimal("10.0000"), -1)
