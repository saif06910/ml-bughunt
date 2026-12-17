"""Backend-local Keras probe. Only public tensor computations are executed."""
import numpy as np

from bughunt.oracle import portable


def run(keras, request):
    name = request["name"]
    layer = request["layer"]
    def tensor(data, dtype, shape):
        array = np.asarray(data, dtype=dtype).reshape(shape)
        if request["strided"] and array.ndim:
            array = np.repeat(array, 2, axis=-1)[..., ::2]
        return keras.ops.convert_to_tensor(array, dtype=dtype)

    args = [tensor(data, dtype, shape)
            for data, dtype, shape in zip(request["args"], request["dtypes"], request["shapes"], strict=True)]
    kwargs = request["kwargs"].copy()
    if "mask" in kwargs:
        kwargs["mask"] = keras.ops.convert_to_tensor(kwargs["mask"], dtype="bool")
    if layer:
        op = getattr(keras.layers, name)(
            **request["constructor"], dtype=request["dtypes"][0]
        )
    else:
        op = getattr(keras.ops, name)

    def invoke(xs, symbolic=False):
        if layer:
            data = xs if len(xs) > 1 else xs[0]
            return op.compute_output_spec(data, **kwargs) if symbolic else op(data, **kwargs)
        return op(*xs, **kwargs)

    try:
        if layer:
            # Use the same weights across all backends, including running statistics.
            invoke(args)
            for weight in op.weights:
                weight.assign(np.full(weight.shape, 0.25, dtype=np.float32))
        result = invoke(args)
    except Exception as exc:
        return {"error": type(exc).__name__}

    info = {"dtype": keras.backend.standardize_dtype(result.dtype), "shape": list(result.shape),
            "value": portable(keras.ops.convert_to_numpy(result))}
    try:
        symbolic = [keras.KerasTensor(shape=(None, *a.shape[1:]), dtype=a.dtype)
                    for a in args]
        info["spec"] = list(invoke(symbolic, symbolic=True).shape)
    except Exception:
        info["spec"] = None

    if request["grad"]:
        def loss(first):
            y = invoke([first, *args[1:]])
            return keras.ops.sum(keras.ops.cast(y, "float32"))

        try:
            if keras.backend.backend() == "tensorflow":
                import tensorflow as tf
                with tf.GradientTape() as tape:
                    tape.watch(args[0])
                    result = loss(args[0])
                derivative = tape.gradient(result, args[0])
            elif keras.backend.backend() == "torch":
                import torch
                x = args[0].detach().requires_grad_()
                derivative, = torch.autograd.grad(loss(x), x)
            else:
                import jax
                derivative = jax.grad(loss)(args[0])
            info["gradient"] = portable(keras.ops.convert_to_numpy(derivative))
        except Exception:
            info["gradient"] = None
    return info
