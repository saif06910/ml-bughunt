import numpy as np
import onnxruntime as ort
import pytest
import torch
from hypothesis import given, settings, strategies as st

from bughunt.oracle import check, measure

EXPORT = "https://docs.pytorch.org/docs/stable/onnx.html"
OPTIMIZATIONS = "https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html"
torch.set_num_threads(1)

row = st.lists(st.floats(-3, 3, width=32), min_size=4, max_size=4)
batch = st.lists(row, min_size=1, max_size=8)


def session(serialized, level):
    options = ort.SessionOptions()
    options.graph_optimization_level = level
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(serialized, sess_options=options, providers=["CPUExecutionProvider"])


def predictions(model, x):
    with torch.inference_mode():
        return model(torch.from_numpy(x)).numpy()


def ort_predictions(runtime, x):
    return runtime.run(["prediction"], {"values": x})[0]


@pytest.fixture(scope="module")
def model_and_sessions():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Sigmoid()).eval()
    program = torch.onnx.export(
        model, (torch.zeros((3, 4), dtype=torch.float32),), dynamo=True,
        input_names=["values"], output_names=["prediction"], opset_version=18,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=8)},),
    )
    graph = program.model_proto.SerializeToString()
    unoptimized = session(graph, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    optimized = session(graph, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    fixed = np.random.default_rng(790).uniform(-3, 3, (7, 4)).astype(np.float32)
    dense = model[0]
    weights = dense.weight.detach().numpy().astype(np.float64)
    bias = dense.bias.detach().numpy().astype(np.float64)
    reference = 1 / (1 + np.exp(-np.maximum(fixed.astype(np.float64) @ weights.T + bias, 0)))
    baselines = [predictions(model, fixed), ort_predictions(unoptimized, fixed),
                 ort_predictions(optimized, fixed)]
    noise = max((measure(reference, value, maximum=1.6e-6) for value in baselines),
                key=lambda value: value.tolerance)
    return model, unoptimized, optimized, noise


@settings(max_examples=18, deadline=None)
@given(values=batch)
def test_export(model_and_sessions, values):
    model, unoptimized, _, noise = model_and_sessions
    x = np.asarray(values, dtype=np.float32)
    check("Torch/original ONNX graph", predictions(model, x), ort_predictions(unoptimized, x),
          case={"values": values, "dtype": "float32"}, source=EXPORT, noise=noise)


@settings(max_examples=18, deadline=None)
@given(values=batch)
def test_graph_optimization(model_and_sessions, values):
    _, unoptimized, optimized, noise = model_and_sessions
    x = np.asarray(values, dtype=np.float32)
    check("ONNX Runtime optimizations off/on", ort_predictions(unoptimized, x),
          ort_predictions(optimized, x), case={"values": values, "dtype": "float32"},
          source=OPTIMIZATIONS, noise=noise)
