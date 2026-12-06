"""Utilities for math functions."""

from numpy import all as np_all, any as np_any, array as np_array, isfinite as np_isfinite


def normalize(an_array: list[float]) -> list[float]:
    if not an_array:
        return []
    values = np_array(an_array, dtype=float)
    if not np_all(np_isfinite(values)) or np_any(values < 0):
        raise ValueError("Weights must be finite and non-negative.")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("Cannot normalize weights with zero total.")
    computed_return_value = values / total
    result_list = computed_return_value.tolist()
    return result_list
