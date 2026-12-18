"""Input families for public Keras operations and layers."""
import inspect

import numpy as np

OPS = {}
LAYERS = {}


def register(table, kind, names):
    for name in names.split():
        table[name] = kind


register(OPS, "unary", """abs absolute arctan arcsinh cbrt ceil cos cosh exp exp2 expm1
 floor isfinite isinf isnan log1p negative reciprocal round sign sin sinh square tan tanh trunc
 relu relu6 elu celu gelu hard_sigmoid hard_silu leaky_relu log_sigmoid mish sigmoid silu softplus softsign i0""")
register(OPS, "positive", "arccosh log log2 log10 sqrt rsqrt")
register(OPS, "binary", """add subtract multiply divide divide_no_nan floor_divide true_divide
 maximum minimum fmax fmin equal not_equal less less_equal greater greater_equal arctan2
 hypot copysign logaddexp mod remainder power squared_difference""")
register(OPS, "axis", "sum mean max min prod std var amax amin argmax argmin cumsum cumprod logsumexp softmax log_softmax count_nonzero sort argsort flip")
register(OPS, "index", "take take_along_axis repeat roll")
register(OPS, "identity", "copy transpose reshape ravel expand_dims squeeze pad tile")
register(OPS, "matrix", "matmul dot inner outer vdot tensordot kron cross diagonal trace tril triu")
register(OPS, "nn", "conv average_pool max_pool one_hot multi_hot")
register(LAYERS, "activation", "Activation ELU LeakyReLU ReLU Softmax UnitNormalization LayerNormalization RMSNormalization")
register(LAYERS, "dense", "Dense")
register(LAYERS, "reshape", "Flatten Reshape Permute RepeatVector")
register(LAYERS, "spatial", """Conv1D Conv2D Conv3D Conv1DTranspose Conv2DTranspose DepthwiseConv1D DepthwiseConv2D
 SeparableConv1D SeparableConv2D AveragePooling1D AveragePooling2D AveragePooling3D
 MaxPooling1D MaxPooling2D MaxPooling3D GlobalAveragePooling1D GlobalAveragePooling2D
 GlobalAveragePooling3D GlobalMaxPooling1D GlobalMaxPooling2D GlobalMaxPooling3D""")
register(LAYERS, "merge", "Add Subtract Multiply Average Maximum Minimum Concatenate")
register(LAYERS, "mask", "Masking GlobalAveragePooling1D")
register(LAYERS, "scale", "Rescaling Normalization BatchNormalization")


def inventory(keras):
    ops = [name for name, obj in vars(keras.ops).items()
           if not name.startswith("_") and inspect.isroutine(obj)]
    layers = [name for name, obj in vars(keras.layers).items()
              if not name.startswith("_") and inspect.isclass(obj)
              and issubclass(obj, keras.layers.Layer)]
    return {"ops": sorted(ops), "layers": sorted(layers)}


def recipe(name, layer, seed):
    rng = np.random.default_rng(seed)
    kind = (LAYERS if layer else OPS)[name]
    dtype = rng.choice(["float16", "float32", "float64"])
    n = int(rng.integers(0 if kind in {"unary", "binary", "identity"} else 1, 5))
    x = rng.uniform(0.25, 2, (n, 3)).astype(dtype)
    if name in {"add", "subtract", "multiply", "equal", "less", "greater", "maximum", "minimum"} and seed % 7 == 0:
        dtype = "int32"
        x = rng.integers(-5, 6, (n, 3), dtype=np.int32)
    if name in {"isfinite", "equal", "not_equal", "copy"} and seed % 11 == 0:
        dtype = "bool"
        x = x > 1
    kwargs = {}
    constructor = {}
    args = [x]
    grad = kind in {"positive", "dense", "scale"} or name in {
        "add", "multiply", "exp", "sin", "cos", "square", "tanh", "softmax", "logsumexp", "Conv2D"
    }
    if kind in {"unary", "activation", "axis", "identity"} and kind != "positive":
        if x.dtype.kind == "f":
            x *= rng.choice([-1, 1], x.shape)
    if not grad and x.size and x.dtype.kind == "f" and kind == "unary" and seed % 5 == 0:
        x.flat[0] = [np.nan, np.inf, -np.inf][seed % 3]
    if kind == "binary":
        args.append(rng.uniform(0.5, 2, (1, 3)).astype(dtype))
    if kind == "axis":
        kwargs["axis"] = int(rng.choice([-2, -1, 0, 1]))
        if name in {"std", "var", "mean", "sum", "prod", "max", "min", "amin", "amax", "logsumexp"}:
            kwargs["keepdims"] = bool(seed % 2)
            if seed % 5 == 0:
                kwargs["axis"] = None
    if kind == "index":
        kwargs["axis"] = -1
        if name in {"take", "take_along_axis"}:
            args.append(np.zeros((n, 2), dtype="int32") if name.endswith("_axis") else np.array([0, 2], dtype="int32"))
        else:
            kwargs["repeats" if name == "repeat" else "shift"] = int(seed % 3 + 1)
    if name in {"reshape", "Reshape"}:
        (constructor if layer else kwargs)["target_shape" if layer else "newshape"] = [3] if layer else [-1]
    if name in {"expand_dims", "squeeze"}:
        kwargs["axis"] = -1
        if name == "squeeze":
            args = [x[..., None]]
    if name in {"pad", "tile"}:
        kwargs["pad_width" if name == "pad" else "repeats"] = [[1, 0], [0, 1]] if name == "pad" else [1, 2]
    if kind == "matrix":
        if name in {"matmul", "dot", "inner", "outer", "vdot", "tensordot", "kron", "cross"}:
            args.append(x.T.copy() if name in {"matmul", "dot"} else x.copy())
        if name == "tensordot":
            kwargs["axes"] = 2
        if name in {"diagonal", "trace", "triu", "tril"}:
            kwargs["k" if name in {"triu", "tril"} else "offset"] = seed % 9 - 4
    if kind in {"spatial", "nn"} and name not in {"one_hot", "multi_hot"}:
        rank = next((int(c) for c in name if c in "123"), 2)
        fmt = "channels_last" if seed % 2 else "channels_first"
        spatial = [5 + seed % 2] * rank
        shape = [n, *spatial, 2] if fmt == "channels_last" else [n, 2, *spatial]
        args = [rng.uniform(-1, 1, shape).astype(dtype)]
        options = constructor if layer else kwargs
        options["data_format"] = fmt
        conv = "conv" in name.lower()
        if conv:
            options.update(padding=["valid", "same"][seed % 2], strides=1 + seed % 2,
                           dilation_rate=1 + int(seed % 4 == 0 and "Transpose" not in name))
            if layer:
                options["kernel_size"] = 2
                if "Depthwise" not in name:
                    options["filters"] = 2
            else:
                args.append(rng.uniform(-1, 1, (2, 2, 2, 2)).astype(dtype))
        elif not name.startswith("Global"):
            # Keras documents asymmetric average pooling differences on Torch.
            average = "average" in name.lower()
            asymmetric = seed % 2 and spatial[0] % 2
            options.update(pool_size=2, strides=1 + seed % 2,
                           padding="same" if seed % 2 and not (average and asymmetric) else "valid")
    if name in {"one_hot", "multi_hot"}:
        args = [rng.integers(0, 4, (n, 3), dtype=np.int32)]
        kwargs.update(num_classes=4, axis=-1 if seed % 2 else 0)
    if kind == "merge":
        args.append(x.copy() * 2)
    if kind == "mask":
        args = [np.stack([x, x], axis=1)]
        if name == "GlobalAveragePooling1D":
            kwargs["mask"] = (rng.random((n, 2)) > 0.3).tolist()
            for row in kwargs["mask"]:
                row[0] = True
    if name == "Dense":
        constructor["units"] = 4
    if name == "Activation":
        constructor["activation"] = "tanh"
    if name == "Normalization":
        # Supply statistics through the public API so every backend builds the same state.
        constructor.update(mean=0.25, variance=0.25)
    if name == "Rescaling":
        constructor["scale"] = 0.5
    if name == "Permute":
        args = [x[..., None]]
        constructor["dims"] = [2, 1]
    if name == "RepeatVector":
        constructor["n"] = 2
    return {"name": name, "layer": layer, "constructor": constructor, "kwargs": kwargs,
            "args": [a.tolist() for a in args], "shapes": [list(a.shape) for a in args],
            "dtypes": [str(a.dtype) for a in args], "strided": seed % 3 == 0, "grad": grad and bool(n) and x.dtype.kind == "f"}
