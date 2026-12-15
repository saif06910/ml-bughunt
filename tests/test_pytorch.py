import os

import numpy as np
import pytest
import torch
from hypothesis import example, given, settings, strategies as st

from bughunt.oracle import check, measure

DOC = "https://docs.pytorch.org/docs/stable/"
DTYPES = (
    torch.float32, torch.float64, torch.float16, torch.bfloat16,
    torch.int64, torch.int8, torch.bool, torch.complex64,
)
COMPILE_DTYPES = (torch.float64, torch.float32, torch.bfloat16, torch.int64)
BACKEND = os.environ.get("BUGHUNT_TORCH_BACKEND", "inductor")
torch.set_num_threads(1)
torch._dynamo.config.recompile_limit = 64


def serial(tensor):
    value = tensor.detach().cpu()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.numpy()


@st.composite
def matrices(draw, dtypes=DTYPES, *, minimum=0):
    dtype = draw(st.sampled_from(dtypes))
    rows = draw(st.integers(minimum, 5))
    cols = draw(st.integers(minimum, 5))
    values = st.integers(-7, 7)
    if dtype.is_floating_point:
        values = st.one_of(st.floats(-4, 4, width=32), st.sampled_from(
            [0.0, -0.0, float("nan"), float("inf"), -float("inf")]
        ))
    if dtype.is_complex:
        values = st.tuples(st.integers(-4, 4), st.integers(-4, 4)).map(
            lambda parts: complex(*parts)
        )
    flat = draw(st.lists(values, min_size=rows * cols, max_size=rows * cols))
    x = torch.tensor(flat, dtype=dtype).reshape(rows, cols)
    return x, {"dtype": str(dtype), "shape": [rows, cols], "values": flat}


def expression(x):
    return x * x + x


compiled = torch.compile(expression, backend=BACKEND, dynamic=True, fullgraph=True)


@settings(max_examples=18, deadline=None)
@given(matrices(COMPILE_DTYPES))
@example((torch.empty((0, 3)), {'dtype': 'torch.float32', 'shape': [0, 3], 'values': []}))
@example((torch.tensor([float('nan'), float('inf'), -float('inf')]), {'dtype': 'torch.float32', 'shape': [3], 'values': [float('nan'), float('inf'), -float('inf')]}))
def test_compile(data):
    x, case = data
    noise_args = {}
    if x.is_floating_point():
        sample = torch.linspace(-2, 2, 31, dtype=x.dtype)
        reference = serial(expression(sample.double()))
        ceiling = 32 * torch.finfo(x.dtype).eps
        noise_args["noise"] = measure(reference, serial(expression(sample)), maximum=ceiling)
    check("eager/compile", serial(expression(x)), serial(compiled(x)), case={**case, "backend": BACKEND},
          source=DOC + "torch.compiler.html", **noise_args)


@settings(max_examples=25, deadline=None)
@given(matrices(minimum=1))
def test_vmap(data):
    x, case = data
    mapped = torch.vmap(expression)(x)
    loop = torch.stack([expression(row) for row in x])
    check("loop/vmap", serial(loop), serial(mapped), case=case,
          source=DOC + "generated/torch.vmap.html")


@pytest.mark.parametrize("mode", ["out", "inplace"])
@settings(max_examples=24, deadline=None)
@given(data=matrices())
def test_add_variants(mode, data):
    x, case = data
    expected = torch.add(x, x)
    if mode == "out":
        actual = torch.empty_like(x)
        torch.add(x, x, out=actual)
        source = DOC + "notes/out.html"
    else:
        actual = x.clone()
        actual.add_(x)
        source = DOC + "generated/torch.Tensor.add_.html"
    check(f"add/{mode}", serial(expected), serial(actual), case=case, source=source)

@settings(max_examples=24, deadline=None)
@given(matrices())
def test_contiguous(data):
    x, case = data
    backing = torch.empty((x.shape[0], 2 * x.shape[1]), dtype=x.dtype)
    view = backing[:, ::2]
    view.copy_(x)
    check("strided/contiguous", serial(expression(view.contiguous())), serial(expression(view)),
          case={**case, "strides": list(view.stride())},
          source=DOC + "generated/torch.Tensor.contiguous.html")


def differentiable(x):
    return (x.sin() + x.square()).sum()


@settings(max_examples=16, deadline=None)
@given(st.lists(st.floats(-3, 3, width=32), max_size=5))
def test_gradcheck(values):
    sample = torch.tensor([-1.73, -0.17, 0.011, 0.89], dtype=torch.float64)
    eps = 1e-6
    exact = sample.cos() + 2 * sample
    basis = torch.eye(len(sample), dtype=sample.dtype)
    central = torch.stack([
        (differentiable(sample + eps * step) - differentiable(sample - eps * step)) / (2 * eps)
        for step in basis
    ])
    noise = measure(serial(exact), serial(central), maximum=1e-7)
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    passed = torch.autograd.gradcheck(
        differentiable, (x,), eps=eps,
        atol=noise.tolerance, rtol=noise.tolerance, raise_exception=False,
    )
    check("autograd/gradcheck", True, passed, case={"values": values, "eps": eps},
          source=DOC + "generated/torch.autograd.gradcheck.gradcheck.html", noise=noise)
