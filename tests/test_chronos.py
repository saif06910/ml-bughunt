import numpy as np
import pytest
import torch
from chronos import ChronosPipeline
from hypothesis import given, settings

from bughunt.forecast import FIXED_ORDER, FIXED_RECIPE, HORIZON, MODES, ORDERS, RECIPES
from bughunt.forecast import equivalent, make_series
from bughunt.oracle import check, measure

MODEL = "amazon/chronos-t5-tiny"
REVISION = "29d808298f1a62493e7b9a5e08529d0d930fa189"
SOURCE = "https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos.py"
FORMATS = "https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/base.py"
LENGTHS = (48, 64, 80)
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def chronos():
    pipeline = ChronosPipeline.from_pretrained(
        MODEL, revision=REVISION, device_map="cpu", dtype=torch.float32, use_safetensors=True,
    )

    def predict(inputs):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(644)
            return pipeline.predict(
                inputs, prediction_length=HORIZON, num_samples=1, top_k=1
            ).numpy()[:, 0]

    def list_input(rows):
        tensors = [torch.from_numpy(row) for row in rows]
        return predict(tensors[0] if len(tensors) == 1 else tensors)

    def padded_input(rows):
        width = max(len(row) for row in rows)
        padded = np.full((len(rows), width), np.nan, dtype=np.float32)
        for index, row in enumerate(rows):
            padded[index, -len(row):] = row
        return predict(torch.from_numpy(padded))

    return list_input, padded_input


@pytest.fixture(scope="module")
def calibration(chronos):
    rows = make_series(FIXED_RECIPE, "single", LENGTHS)
    return {
        mode: measure(*equivalent(*chronos, rows, mode, FIXED_ORDER), maximum=1e-5)
        for mode in ("single", "shuffled", "formats")
    }


@pytest.mark.parametrize("mode", [
    mode if mode == "formats" else pytest.param(mode, marks=pytest.mark.unsure)
    for mode in MODES
])
@settings(max_examples=6, deadline=None)
@given(recipe=RECIPES, order=ORDERS)
def test_forecast(chronos, calibration, mode, recipe, order):
    rows = make_series(recipe, mode, LENGTHS)
    expected, actual = equivalent(*chronos, rows, mode, order)
    check(f"Chronos {mode}", expected, actual,
          case={"series": rows, "order": order, "checkpoint": MODEL, "revision": REVISION,
                "horizon": HORIZON, "top_k": 1, "num_samples": 1},
          source=FORMATS if mode == "formats" else SOURCE,
          noise=calibration.get(mode, calibration["single"]))
