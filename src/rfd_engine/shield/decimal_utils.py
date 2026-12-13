"""Deterministic DECIMAL(18,4) arithmetic utilities avoiding IEEE 754 float skew."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

DECIMAL_QUANT = Decimal("0.0001")
MAX_DECIMAL_DIGITS = 28
MAX_ABS_DECIMAL_18_4 = Decimal("100000000000000")


def to_decimal_18_4(value: object) -> Decimal:
    """Parse and quantize an exact value into DECIMAL(18,4) with ROUND_HALF_EVEN.

    Rejects binary ``float``, ``bool``, non-finite values, and values exceeding
    28 input characters or ``DECIMAL(18,4)`` bounds.
    """
    if isinstance(value, (bool, float)):
        raise TypeError("Binary float and bool are forbidden for DECIMAL(18,4) values.")

    if isinstance(value, Decimal):
        raw_decimal = value
    elif isinstance(value, int):
        raw_decimal = Decimal(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or len(cleaned) > MAX_DECIMAL_DIGITS:
            raise ValueError(
                f"Decimal string must be 1..{MAX_DECIMAL_DIGITS} chars; got length {len(cleaned)}."
            )
        try:
            raw_decimal = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal string: {value!r}") from exc
    else:
        raise TypeError(f"Unsupported type for DECIMAL(18,4): {type(value).__name__}")

    if not raw_decimal.is_finite():
        raise ValueError("Non-finite decimal value (NaN/Infinity) is not allowed.")

    try:
        quantized = raw_decimal.quantize(DECIMAL_QUANT, rounding=ROUND_HALF_EVEN)
    except InvalidOperation as exc:
        raise ValueError(f"Decimal quantization overflow for value: {raw_decimal}") from exc

    if abs(quantized) >= MAX_ABS_DECIMAL_18_4:
        raise ValueError(f"Value exceeds DECIMAL(18,4) bounds: {quantized}")

    return quantized


def safe_divide_decimal_18_4(numerator: Decimal, count: int) -> Decimal:
    """Divide a DECIMAL(18,4) numerator by an integer count with ROUND_HALF_EVEN."""
    if count < 0:
        raise ValueError("Count cannot be negative.")
    if count == 0:
        return Decimal("0.0000")
    safe_num = to_decimal_18_4(numerator)
    try:
        quotient = safe_num / Decimal(count)
        return quotient.quantize(DECIMAL_QUANT, rounding=ROUND_HALF_EVEN)
    except InvalidOperation as exc:
        raise ValueError(f"Decimal division overflow: {safe_num} / {count}") from exc
