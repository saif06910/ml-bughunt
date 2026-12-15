# ML bughunt

CPU differential tests for open-source machine-learning libraries. Each comparison uses a published API to run a small calculation two ways. Tests with no documented equivalence guarantee carry the pytest `unsure` marker.

## Project layout

| Path | Contents |
| --- | --- |
| `tests/` | One pytest and Hypothesis suite per library. Each comparison cites the upstream contract or implementation. |
| `bughunt/` | Numerical assertions, CPU dependency installer, backend workers, test runner and JSON report aggregation. |
| `.github/workflows/` | Independent Linux jobs for each library's stable and upstream builds, plus report collection. |
| `reports/` | Local run output and the paths used in the downloadable nightly artifact. |
| `POLICIES.md` | Upstream contribution and AI-policy sources checked for the project. |
| `findings.md` | First full run and triage of numerical discrepancies. |

## Coverage

| Suite | Comparisons |
| --- | --- |
| PyTorch | Eager and compiled execution, vmap and a loop, ordinary addition and its output/in-place variants, contiguity, and gradcheck. The inputs include empty tensors, NaNs, infinities, and low-precision, integer, boolean and complex dtypes. |
| Keras | Dense and LayerNormalization layers, softmax and logsumexp with fixed inputs and weights across three backends, and a shared save/load round trip. |
| Transformers | Tiny BERT padding, tiny GPT-2 caching, both models' save/load round trips, and BERT tokenizer parity when two independent implementations exist. |
| JAX | JIT and eager, vmap and a loop, and autodiff and central finite differences. |
| ONNX Runtime | PyTorch and the exported ONNX graph, and ONNX Runtime with graph optimizations disabled and enabled. |
| Chronos, TimesFM and Granite TSFM | Single and batched forecasts, shuffled input order, equivalent input representations, NaNs, and constant series. The checkpoints are Chronos T5 Tiny, TimesFM 2.5 200M and the 52-context Granite TTM R2.1. |

## Run one suite

Use Python 3.12 and a separate virtual environment for each library lane. This Linux example runs the PyTorch release suite using Inductor. The Windows CPU check can use `BUGHUNT_TORCH_BACKEND=aot_eager` if a supported native C++ compiler is unavailable.

```sh
python -m venv .venv
.venv/bin/python -m bughunt.install pytorch release --verbose
.venv/bin/python -m bughunt.run pytorch --seed 121512 --report reports/raw/pytorch-release.json
```

The second installer argument is `release` or `main`. PyTorch, JAX and ONNX Runtime use their published CPU nightly wheels in the main lane. Other main lanes install the upstream default branch from public GitHub. Model libraries use small, fixed inputs. The test package does not require any paid services.

The runner prints a short status and returns a nonzero exit on failure. For an ordinary test you are reviewing locally, rerun pytest with the reported seed and node ID.

```sh
.venv/bin/python -m pytest --hypothesis-seed=121512 tests/test_pytorch.py::test_compile
```

## Rounding and reports

For approximate comparisons, each test measures roundoff on fixed, independent data and bounds the chosen tolerance. A comparison also checks shape, NaN placement and signed infinities. Exact comparisons have zero tolerance. A separate test process temporarily corrupted one output per comparison during validation.

The scheduled workflow starts daily at 02:23 UTC. Standard Linux runners are free for public repositories. Each matrix cell has its own environment, seed and time limit. A test failure leaves the other jobs running. [GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage)

The workflow's `reports` artifact contains `latest.json` and the UTC-dated report. The reports are generated under `reports/` in the workflow workspace. Each run counts numeric discrepancies by test and comparison, reuses available history from previous artifacts and records the smallest captured case. The report includes test, input, seed, package and Python versions, expected and actual data, and traceback locations in this project. Unexpected dependency exceptions are counted for private review without publishing their text or inputs.
