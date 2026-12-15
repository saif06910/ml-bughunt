import numpy as np
import pytest
import timesfm
import torch
from hypothesis import given, settings

from bughunt.forecast import FIXED_ORDER, FIXED_RECIPE, HORIZON, MODES, ORDERS, RECIPES
from bughunt.forecast import equivalent, make_series
from bughunt.oracle import check, measure

MODEL = "google/timesfm-2.5-200m-pytorch"
REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
SOURCE = "https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py"
DOC = "https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/references/data_preparation.md"
API = "https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/references/api_reference.md"
LENGTHS = (48, 64, 80)
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def timesfm_model():
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        MODEL, revision=REVISION, token=False, torch_compile=False,
    )
    model.compile(timesfm.ForecastConfig(
        max_context=96, max_horizon=HORIZON, per_core_batch_size=3,
        normalize_inputs=True, infer_is_positive=False, force_flip_invariance=False,
    ))
    return model


@pytest.fixture(scope="module")
def functions(timesfm_model):
    def forecast(rows):
        points, _ = timesfm_model.forecast(horizon=HORIZON, inputs=list(rows))
        return points

    def from_lists(rows):
        return forecast([row.tolist() for row in rows])

    return forecast, from_lists


def explicit_interpolation(row):
    indices = np.arange(len(row))
    valid = np.isfinite(row)
    return np.interp(indices, indices[valid], row[valid]).astype(row.dtype)


@pytest.fixture(scope="module")
def calibration(functions):
    rows = make_series(FIXED_RECIPE, "single", LENGTHS)
    return {
        mode: measure(*equivalent(*functions, rows, mode, FIXED_ORDER), maximum=2e-4)
        for mode in ("single", "shuffled", "formats")
    }


@pytest.mark.parametrize("mode", [
    mode if mode in {"formats", "nan"} else pytest.param(mode, marks=pytest.mark.unsure)
    for mode in MODES
])
@settings(max_examples=5, deadline=None)
@given(recipe=RECIPES, order=ORDERS)
def test_forecast(functions, calibration, mode, recipe, order):
    rows = make_series(recipe, mode, LENGTHS)
    if mode == "nan":
        forecast, _ = functions
        expected = forecast([explicit_interpolation(row) for row in rows])
        actual = forecast(rows)
    else:
        expected, actual = equivalent(*functions, rows, mode, order)
    check(f"TimesFM {mode}", expected, actual,
          case={"series": rows, "order": order, "checkpoint": MODEL, "revision": REVISION,
                "horizon": HORIZON},
          source=DOC if mode == "nan" else SOURCE,
          noise=calibration.get(mode, calibration["formats"] if mode == "nan" else calibration["single"]))


@pytest.mark.unsure
@settings(max_examples=5, deadline=None)
@given(recipe=RECIPES)
def test_reused_input_list(timesfm_model, calibration, recipe):
    rows = make_series(recipe, "single", LENGTHS)[:1]
    request = list(rows)
    expected, _ = timesfm_model.forecast(horizon=HORIZON, inputs=request)
    actual, _ = timesfm_model.forecast(horizon=HORIZON, inputs=request)
    check("TimesFM fresh/reused input list", expected, actual,
          case={"series": rows, "checkpoint": MODEL, "revision": REVISION, "horizon": HORIZON},
          source=API, noise=calibration["single"])
