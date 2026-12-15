"""Evaluate one fixed model in an isolated Keras backend process."""

import json
import sys

import numpy as np

rng = np.random.default_rng(283)
WEIGHTS = rng.uniform(-1, 1, (4, 3)).astype(np.float32)
BIAS = rng.uniform(-0.25, 0.25, (3,)).astype(np.float32)
GAMMA = rng.uniform(0.5, 1.5, (3,)).astype(np.float32)
BETA = rng.uniform(-0.25, 0.25, (3,)).astype(np.float32)
EPSILON = 1e-3


def reference(values, kind):
    values = np.asarray(values, dtype=np.float64)
    if kind == "layers":
        dense = np.maximum(values @ WEIGHTS + BIAS, 0)
        centered = dense - dense.mean(axis=-1, keepdims=True)
        return centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + EPSILON) * GAMMA + BETA
    if kind == "logsumexp":
        top = values.max(axis=-1)
        return top + np.log(np.exp(values - top[:, None]).sum(axis=-1))
    logits = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def main():
    import keras
    from bughunt.keras_cases import inventory
    from bughunt.keras_probe import run

    model = keras.Sequential([
        keras.Input(shape=(4,), dtype="float32"),
        keras.layers.Dense(3, activation="relu"),
        keras.layers.LayerNormalization(epsilon=EPSILON),
    ])
    model.set_weights([WEIGHTS, BIAS, GAMMA, BETA])
    loaded = None
    for line in sys.stdin:
        request = json.loads(line)
        kind = request["kind"]
        if kind == "probe":
            answer = run(keras, request["request"])
        elif kind == "inventory":
            answer = inventory(keras)
        elif kind == "save":
            model.save(request["path"])
            answer = True
        elif kind == "load":
            loaded = keras.models.load_model(request["path"], safe_mode=True)
            answer = True
        else:
            x = np.array(request["values"], dtype=np.float32)
            if kind == "layers":
                y = model(x, training=False)
            elif kind == "loaded":
                y = loaded(x, training=False)
            elif kind == "ops":
                y = keras.ops.softmax(x, axis=-1)
            elif kind == "logsumexp":
                y = keras.ops.logsumexp(x, axis=-1)
            else:
                raise ValueError("Unknown operation")
            answer = keras.ops.convert_to_numpy(y).tolist()
        print(json.dumps(answer, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
