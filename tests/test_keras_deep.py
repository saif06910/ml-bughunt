"""Keras differential probes over public operation and layer families."""
import os

import numpy as np
import pytest
from hypothesis import Phase, given, settings, strategies as st

from bughunt.keras_cases import LAYERS, OPS, recipe
from bughunt.oracle import Difference, Noise, check, normalize_error
from test_keras import workers

DOC = "https://keras.io/keras_3/#q-do-keras-3-models-behave-the-same-when-run-with-different-backends"
CASES = int(os.environ.get("BUGHUNT_KERAS_CASES", "200"))
SHARD = int(os.environ.get("BUGHUNT_KERAS_SHARD", "0"))
SHARDS = int(os.environ.get("BUGHUNT_KERAS_SHARDS", "1"))
TARGETS = sorted([(n, False) for n in OPS] + [(n, True) for n in LAYERS])[SHARD::SHARDS]


def numeric(value):
    def convert(item):
        if isinstance(item, list):
            return [convert(part) for part in item]
        return float(item)
    return np.array(convert(value), dtype=np.float64)


@pytest.fixture(scope="session")
def backends(workers):
    return workers, {}


def compare_case(backends, name, layer, seed):
    backends, calibrations = backends
    request = recipe(name, layer, seed)
    case = {"recipe_seed": seed, "name": name, "layer": layer, "dtypes": request["dtypes"],
            "shapes": request["shapes"], "constructor": request["constructor"], "kwargs": request["kwargs"]}
    records = {backend: worker.request("probe", request=request) for backend, worker in backends.items()}
    baseline = records["torch"]
    dtype = request["dtypes"][0]
    key = (name, layer, dtype)
    if key not in calibrations:
        budget = {"float16": 0.012, "float32": 3e-6, "float64": 3e-6}.get(dtype, 0)
        sample = recipe(name, layer, 41)
        sample["grad"] = False
        sample["dtypes"] = [dtype if x.startswith("float") else x for x in sample["dtypes"]]
        control = [worker.request("probe", request=sample) for worker in backends.values()]
        observed = 0.0
        if all("value" in c for c in control):
            base = numeric(control[0]["value"])
            for item in control[1:]:
                value = numeric(item["value"])
                if base.shape == value.shape:
                    valid = np.isfinite(base) & np.isfinite(value)
                    observed = max(observed, float(np.max(normalize_error(base[valid], value[valid]), initial=0)))
        calibrations[key] = Noise(observed, min(budget, max(budget / 4, 4 * observed)))
    noise = calibrations[key]
    for backend in ("jax", "tensorflow"):
        actual = records[backend]
        label = f"Keras {name} torch/{backend}"
        check(label + " success", "error" not in baseline, "error" not in actual, case=case, source=DOC)
        if "error" in baseline:
            continue
        check(label + " dtype", True, baseline["dtype"] == actual["dtype"], case={
            **case, "expected_dtype": baseline["dtype"], "actual_dtype": actual["dtype"]}, source=DOC)
        check(label + " shape", baseline["shape"], actual["shape"], case=case, source=DOC)
        for backend_name, result in (("torch", baseline), (backend, actual)):
            spec = result["spec"]
            if spec is not None:
                resolved = [result["shape"][i] if d is None and i < len(result["shape"]) else (-1 if d is None else d)
                            for i, d in enumerate(spec)]
                check(f"Keras {name} {backend_name} output spec", result["shape"], resolved,
                      case=case, source="https://keras.io/api/ops/operation/")
        left, right = numeric(baseline["value"]), numeric(actual["value"])
        check(label + " values", left, right, case=case, source=DOC, noise=noise)
        if request["grad"]:
            x, y = baseline.get("gradient"), actual.get("gradient")
            check(label + " gradient support", x is not None, y is not None, case=case, source=DOC)
            if x is not None:
                check(label + " gradient", numeric(x), numeric(y), case=case, source=DOC,
                      noise=Noise(noise.observed, 2 * noise.tolerance))


@pytest.mark.unsure
@pytest.mark.parametrize(("name", "layer"), TARGETS)
@settings(max_examples=1, phases=(Phase.generate,), deadline=None)
@given(seeds=st.lists(st.integers(0, 2**32 - 1), min_size=CASES, max_size=CASES, unique=True))
def test_public_api(backends, name, layer, seeds):
    first = None
    for seed in seeds:
        try:
            compare_case(backends, name, layer, seed)
        except Difference as error:
            if first is None:
                first = error
    if first is not None:
        raise first
