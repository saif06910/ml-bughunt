"""Numerical comparisons using an independent, bounded roundoff sample."""

from dataclasses import dataclass

import numpy as np

CALIBRATIONS = {}


def portable(value):
    if isinstance(value, dict):
        return {str(key): portable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [portable(item) for item in value]
    if isinstance(value, np.ndarray):
        return portable(value.tolist())
    if isinstance(value, np.generic):
        return portable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, complex):
        return {"real": portable(value.real), "imag": portable(value.imag)}
    return value


@dataclass(frozen=True)
class Noise:
    observed: float = 0.0
    tolerance: float = 0.0


def normalize_error(expected, actual):
    difference = np.abs(expected - actual)
    return difference / np.maximum(1.0, np.abs(expected))


def measure(reference, rounded, *, maximum):
    """Use fixed, independent data. Reject unexpected calibration drift."""
    reference, rounded = np.asarray(reference), np.asarray(rounded)
    observed = float(np.max(normalize_error(reference, rounded), initial=0.0))
    if not np.isfinite(observed) or observed > maximum / 4:
        raise AssertionError("Independent roundoff calibration exceeded its ceiling")
    return Noise(observed, min(maximum, max(4 * observed, maximum / 32)))


class Difference(AssertionError):
    def __init__(self, label, expected, actual, case, noise, source):
        super().__init__(f"Numerical disagreement in {label}")
        self.details = {
            "oracle": label,
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
            "expected": portable(expected),
            "actual": portable(actual),
            "input": portable(case),
            "roundoff": noise.observed,
            "tolerance": noise.tolerance,
            "source": source,
        }


def check(label, expected, actual, *, case, source, noise=Noise()):
    """Compare array shape, values, NaN placement and signed infinity."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    key = (label, str(case.get('dtype', expected.dtype)))
    previous = CALIBRATIONS.get(key)
    if previous is None or previous['roundoff'] < noise.observed:
        environment = {field: case[field] for field in ("checkpoint", "revision", "backend") if field in case}
        CALIBRATIONS[key] = {"source": source, "roundoff": noise.observed,
                             "tolerance": noise.tolerance, **environment}
    same_shape = expected.shape == actual.shape
    if same_shape and (noise.tolerance == 0 or expected.dtype == np.bool_):
        equal = np.array_equal(expected, actual, equal_nan=True)
    elif same_shape:
        with np.errstate(invalid="ignore", over="ignore"):
            equal = np.all(
                (expected == actual)
                | (np.isnan(expected) & np.isnan(actual))
                | (normalize_error(expected, actual) <= noise.tolerance)
                & np.isfinite(expected)
                & np.isfinite(actual)
            )
    else:
        equal = False
    if not equal:
        raise Difference(label, expected, actual, case, noise, source)
