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

## Keras shard 1 triage

The first two failed Keras jobs in [run 50143871948](https://github.com/saif06910/ml-bughunt/actions/runs/50143871948) were shard 1 release and master. They shared five failures at recipe seed 0. Each reproduced three times on CPU with Keras master commit [7970e620](https://github.com/keras-team/keras/commit/7970e62021ff01b9a091f1c9ed0c237b4ca22561). The backend versions included JAX 0.12.1 and TensorFlow CPU 2.22.0. The corrected Normalization probe passed 200 inputs across all three backends with Hypothesis seed 24128.

| Failure | Classification | Reason |
| --- | --- | --- |
| AveragePooling3D | Known difference | TensorFlow's eager CPU kernel does not register float64, and the channels-last float32 control passed. |
| Conv1DTranspose | Duplicate | Keras passes the channels-first layout to a TensorFlow CPU kernel that rejects it, as already reproduced in [Keras issue #23894](https://github.com/keras-team/keras/issues/23894). |
| MaxPooling3D | Known difference | TensorFlow's MaxPool3D op rejects float64 at the op definition, and the channels-last float32 control passed. |
| Normalization | Test mistake | The harness assigned weights after the layer had cached its statistics, so the test now passes mean and variance to the constructor. |
| log10 | New bug | Keras delegates to JAX, where explicit float64 input produces a float64 logarithm and the multiplication receives a float32 constant. |

### Short reproducers

For the two pooling limits, run the following with the TensorFlow backend. The float32 control succeeds and the float64 call raises for each class. The two failure paths come from TensorFlow's [CPU pooling kernels](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/pooling_ops_3d.cc) and [pooling op definitions](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/ops/nn_ops.cc). Searches of open issues and open and merged PRs for both class names plus channels-first found [Keras PR #13467](https://github.com/keras-team/keras/pull/13467), a documentation edit.

```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
for cls in (keras.layers.AveragePooling3D, keras.layers.MaxPooling3D):
    for dtype in ("float32", "float64"):
        x = keras.ops.ones((1, 4, 4, 4, 1), dtype=dtype)
        try:
            print(cls.__name__, dtype, cls(2, dtype=dtype)(x).shape)
        except Exception as error:
            print(cls.__name__, dtype, type(error).__name__)
```

The following isolates the already reported transpose-convolution layout failure. The channels-last control passed on all three backends. The duplicate search covered open issues and open and merged PRs, including the linked issue's reproduction of the one-dimensional case. [Keras TensorFlow backend source](https://github.com/keras-team/keras/blob/7970e62021ff01b9a091f1c9ed0c237b4ca22561/keras/src/backend/tensorflow/ops/nn.py)

```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import keras
layer = keras.layers.Conv1DTranspose(2, 2, data_format="channels_first")
print(layer(keras.ops.ones((1, 2, 5))).shape)
```

The new log10 bug affects Keras users who call the operation with float64 tensors on the JAX 0.12.1 backend under explicit x64 mode. The same TypeError occurs through native jax.numpy.log10 in the same process. Keras's natural log succeeds on the same float64 tensor. The installed JAX implementation creates a NumPy constant for the reciprocal of log(10) and passes it into lax.mul, where it reaches the primitive as float32. Searches for log10, JAX and explicit x64 across open issues and open and merged PRs in both repositories found no matching exception. [Keras JAX implementation](https://github.com/keras-team/keras/blob/7970e62021ff01b9a091f1c9ed0c237b4ca22561/keras/src/backend/jax/ops/numpy.py) · [JAX 0.12.1 implementation](https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/numpy/ufuncs.py)

```python
import os
os.environ["KERAS_BACKEND"] = "jax"
os.environ["KERAS_X64_MODE"] = "explicit_x64"
import keras
x = keras.ops.convert_to_tensor([10.0], dtype="float64")
print(keras.ops.log10(x))
```
