# Findings

## Confirmed · TimesFM adds forecast inputs to the caller’s list

TimesFM 3.0.2 with its 2.5 200M PyTorch checkpoint reproduced the mismatch three times on CPU. With an internal batch size of three, a call with one input series returned one forecast and added two padding series to the caller's list. A second call on that list returned three forecasts. The pytest seed for the first observation was `121512`. The test remains marked `unsure` because the API reference describes the input and result shapes without explicitly promising that the input list is preserved. [TimesFM forecast implementation](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py) · [TimesFM API reference](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/references/api_reference.md)

Each attempt used identical values and settings for a fresh one-item list. That control returned one forecast and matched the first forecast exactly on each attempt. The shape difference arises when the caller's list survives internal batch padding, independently of rounding or forecast randomness. The result is relevant to callers that reuse a list or pass it to other processing.

I searched open and closed issues and pull requests for forecast input mutation, input-list padding, and appending to reach the internal batch size. No matching report or fix appeared in the search results. [TimesFM issues](https://github.com/google-research/timesfm/issues?q=is%3Aissue+forecast+input+padding) · [TimesFM pull requests](https://github.com/google-research/timesfm/pulls?q=is%3Apr+forecast+input+padding)

```python
import numpy as np
import timesfm
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch",
    revision="1d952420fba87f3c6dee4f240de0f1a0fbc790e3", torch_compile=False,
)
model.compile(timesfm.ForecastConfig(max_context=96, max_horizon=4, per_core_batch_size=3))
context = [np.linspace(-1, 1, 48, dtype=np.float32)]
first, _ = model.forecast(4, context)
second, _ = model.forecast(4, context)
control, _ = model.forecast(4, context[:1])
print(len(context), first.shape, second.shape, np.array_equal(first, control))
```

## First complete Linux run

The results will be recorded here once the release and upstream matrix has run.
