"""Small deterministic series and equivalent forecast requests."""

from itertools import permutations

import numpy as np
from hypothesis import strategies as st

HORIZON = 4
MODES = ("single", "shuffled", "formats", "nan", "constant")
RECIPES = st.tuples(st.integers(-5, 5), st.integers(-5, 5), st.integers(0, 7))
ORDERS = st.sampled_from([p for p in permutations(range(3)) if p != (0, 1, 2)])
FIXED_RECIPE = (2, -1, 3)
FIXED_ORDER = (2, 0, 1)


def make_series(recipe, mode, lengths):
    gain, level, shift = recipe
    series = []
    for index, length in enumerate(lengths):
        t = np.arange(length, dtype=np.float32)
        row = (gain + index + 0.5) * np.sin((t + shift) / (3.5 + index))
        row += level + index * 0.25 + t / (length + 1)
        if mode == "nan" and index == 0:
            row[[1, length // 2, length - 3]] = np.nan
        if mode == "constant" and index == 0:
            row.fill(level)
        series.append(row)
    return series


def equivalent(forecast, alternative, rows, mode, order):
    expected = forecast(rows)
    if mode == "formats":
        return expected, alternative(rows)
    if mode == "shuffled":
        shuffled = forecast([rows[i] for i in order])
        return expected, shuffled[np.argsort(order)]
    singles = np.stack([forecast([row])[0] for row in rows])
    return singles, expected
