# Findings

s’s list

TimesFM 3.0.2 with its 2.5 200M PyTorch checkpoint reproduced the mismatch three times on CPU. With an internal batch size of three, a call with one input series returned one forecast and added two padding series to the caller's list. A second call on that list returned three forecasts. The pytest seed for the first observation was `121512`. The test remains marked `unsure` because the API reference describes the input and result shapes without explicitly promising that the input list is preserved. [TimesFM forecast implementation](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py) · [TimesFM API reference](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/references/api_reference.md)

Each attempt used identical values and settings for a fresh one-item list. That control returned one forecast and matched the first forecast exactly on each attempt. The shape difference arises when the caller's list survives internal batch padding, independently of rounding or forecast randomness. The result is relevant to callers that reuse a list or pass it to other processing.

The first Linux run reproduced this on the release at seed `1966826215`. The upstream master job passed. The fix merged on 13 November 2026 as [TimesFM PR #468](https://github.com/google-research/timesfm/pull/468).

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

[Run 49639639218](https://github.com/saif06910/ml-bughunt/actions/runs/49639639218) passed 14 of 16 library jobs. TimesFM release reproduced the duplicate above. ONNX Runtime main failed while installing the CPU development wheel, before pytest. This is a setup failure, rejected as a numerical bug. The report job still uploaded the JSON.

## Confirmation process

Retest the minimized reproducer three times on the latest upstream default branch and record its commit SHA. Read the current function and its path-specific git log. Search open issues and open and merged pull requests for the behavior, function and affected backend. Record the queries and results and try an independent control before marking a finding confirmed. Treat release-only failures that match a merged fix as duplicates. Use unsure when the contract or upstream reproduction is unresolved.

## Expanded Keras run

[Run 49641986555](https://github.com/saif06910/ml-bughunt/actions/runs/49641986555) published the JSON to the reports branch. The expanded Keras results are unsure. They include shared dtype policy mismatches, backend errors, shape or value discrepancies, and unclassified test exceptions. The probe now passes its intended dtype explicitly to tensor construction, so these reports alone cannot establish a new upstream defect. No new Keras candidate has completed source review, duplicate searches, and three reproductions on master.

The ONNX Runtime feed advertised newer nightly wheels whose download endpoints returned HTTP 410. A retained, checksum-pinned CPU development wheel was reachable. The installer tries the live nightly indexes first and uses that wheel if both indexes fail on Linux.

[Verification run 50143871948](https://github.com/saif06910/ml-bughunt/actions/runs/50143871948) passed ONNX Runtime main and published both reports to the [reports branch](https://github.com/saif06910/ml-bughunt/tree/reports/reports). The exact reported Keras add dtype case also returned float64 on all three local backends after explicit input dtype construction. Other expanded Keras differences remain unsure. No Keras finding is confirmed.
