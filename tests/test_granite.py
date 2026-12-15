import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import given, settings
from tsfm_public import TimeSeriesForecastingPipeline, TimeSeriesPreprocessor
from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

from bughunt.forecast import FIXED_ORDER, FIXED_RECIPE, HORIZON, MODES, ORDERS, RECIPES
from bughunt.forecast import equivalent, make_series
from bughunt.oracle import check, measure

MODEL = "ibm-granite/granite-timeseries-ttm-r2"
REVISION = "8c9c1d742ec5893d6419e3aa2ab21ed23e28df85"
SOURCE = "https://github.com/ibm-granite/granite-tsfm/blob/main/tsfm_public/models/tinytimemixer/modeling_tinytimemixer.py"
PIPELINE = "https://github.com/ibm-granite/granite-tsfm/blob/main/tsfm_public/toolkit/time_series_forecasting_pipeline.py"
LENGTHS = (52, 52, 52)
torch.set_num_threads(1)


def frame_of(rows):
    return pd.concat([
        pd.DataFrame({"series": index, "time": pd.date_range("2025-01-01", periods=len(row), freq="h"),
                      "value": row})
        for index, row in enumerate(rows)
    ], ignore_index=True)


@pytest.fixture(scope="module")
def granite():
    model = TinyTimeMixerForPrediction.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True
    ).cpu().eval()
    preprocessor = TimeSeriesPreprocessor(
        id_columns=["series"], timestamp_column="time", target_columns=["value"],
        context_length=model.config.context_length, prediction_length=model.config.prediction_length,
        freq="h", scaling=False,
    )
    preprocessor.train(frame_of(make_series(FIXED_RECIPE, "single", LENGTHS)))
    token = preprocessor.get_frequency_token("h")
    pipeline = TimeSeriesForecastingPipeline(
        model, feature_extractor=preprocessor, device=-1, batch_size=3,
        explode_forecasts=False, add_known_ground_truth=False, inverse_scale_outputs=False,
    )

    def forecast(rows):
        x = np.stack(rows)[..., None]
        observed = np.isfinite(x)
        with torch.inference_mode():
            result = model(
                past_values=torch.from_numpy(np.where(observed, x, 0)),
                past_observed_mask=torch.from_numpy(observed),
                freq_token=torch.full((len(rows),), token, dtype=torch.long),
            )
        return result.prediction_outputs.numpy()[:, :HORIZON, 0]

    def from_frame(rows):
        values = pipeline(frame_of(rows), num_workers=0).sort_values("series")["value"]
        return np.stack(values.to_list())[:, :HORIZON]

    return forecast, from_frame


@pytest.fixture(scope="module")
def calibration(granite):
    rows = make_series(FIXED_RECIPE, "single", LENGTHS)
    return {
        mode: measure(*equivalent(*granite, rows, mode, FIXED_ORDER), maximum=2e-5)
        for mode in ("single", "shuffled", "formats")
    }


@pytest.mark.unsure
@pytest.mark.parametrize("mode", MODES)
@settings(max_examples=5, deadline=None)
@given(recipe=RECIPES, order=ORDERS)
def test_forecast(granite, calibration, mode, recipe, order):
    rows = make_series(recipe, mode, LENGTHS)
    compare = "formats" if mode == "nan" else mode
    expected, actual = equivalent(*granite, rows, compare, order)
    check(f"Granite {mode}", expected, actual,
          case={"series": rows, "order": order, "checkpoint": MODEL, "revision": REVISION,
                "horizon": HORIZON, "frequency": "h"},
          source=PIPELINE if compare == "formats" else SOURCE,
          noise=calibration.get(compare, calibration["single"]))
