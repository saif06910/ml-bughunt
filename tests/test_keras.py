import json
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from bughunt.keras_worker import reference
from bughunt.oracle import check, measure

DOC = "https://keras.io/keras_3/"
SAVE_DOC = "https://keras.io/guides/serialization_and_saving/"
CALIBRATION = np.random.default_rng(592).uniform(-4, 4, (256, 4)).astype(np.float32).tolist()
BACKENDS = ("torch", "jax", "tensorflow")
row = st.lists(st.floats(-4, 4, width=32), min_size=4, max_size=4)
batch = st.lists(row, min_size=1, max_size=5)


class Backend:
    def __init__(self, name, workspace):
        env = {
            **os.environ, "KERAS_BACKEND": name, "KERAS_HOME": str(workspace),
            "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "KERAS_X64_MODE": "explicit_x64",
            "OMP_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1",
            "TF_NUM_INTEROP_THREADS": "1",
        }
        self.process = subprocess.Popen(
            [sys.executable, "-m", "bughunt.keras_worker"], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding="utf-8", bufsize=1,
        )

    def request(self, kind, **payload):
        self.process.stdin.write(json.dumps({"kind": kind, **payload}) + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("Keras backend worker stopped")
        return json.loads(response)

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


@pytest.fixture(scope="session")
def workers(tmp_path_factory):
    work = tmp_path_factory.mktemp("keras")
    workers = {}
    try:
        for name in BACKENDS:
            workers[name] = Backend(name, work / name)
        path = str(work / "weights.keras")
        workers["torch"].request("save", path=path)
        for worker in workers.values():
            worker.request("load", path=path)
        yield workers
    finally:
        for worker in workers.values():
            worker.close()


@pytest.fixture(scope="session")
def calibration(workers):
    result = {}
    for name, worker in workers.items():
        for kind in ("layers", "ops", "logsumexp"):
            rounded = worker.request(kind, values=CALIBRATION)
            maximum = 8e-6 if kind == "layers" else 2e-6
            result[name, kind] = measure(reference(CALIBRATION, kind), rounded, maximum=maximum)
    return result


@pytest.mark.parametrize("kind", ["layers", "ops", "logsumexp"])
@pytest.mark.parametrize("name", ["jax", "tensorflow"])
@settings(max_examples=12, deadline=None)
@given(values=batch)
def test_backends(workers, calibration, kind, name, values):
    left, right = workers["torch"], workers[name]
    noise = max(calibration["torch", kind], calibration[name, kind],
                key=lambda result: result.tolerance)
    check(f"torch/{name} {kind}", left.request(kind, values=values),
          right.request(kind, values=values), case={"values": values, "dtype": "float32"},
          source=DOC, noise=noise)


@pytest.mark.parametrize("name", BACKENDS)
@settings(max_examples=12, deadline=None)
@given(values=batch)
def test_save_load(workers, name, values):
    worker = workers[name]
    check(f"{name} before/after load", worker.request("layers", values=values),
          worker.request("loaded", values=values),
          case={"values": values, "saved_by": "torch", "loaded_by": name}, source=SAVE_DOC)
