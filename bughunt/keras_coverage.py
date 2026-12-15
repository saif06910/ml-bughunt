"""Write the public Keras inventory and show configured probe coverage."""

import argparse
from importlib.metadata import version
from pathlib import Path

from bughunt.keras_cases import LAYERS, OPS, inventory


def main():
    import keras

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("coverage.md"))
    args = parser.parse_args()
    public = inventory(keras)
    lines = [
        "# Keras coverage", "",
        f"Public namespace inventory from Keras {version('keras')}. The workflow runs",
        "200 distinct Hypothesis inputs per enabled API in each release and master lane.",
        "A mismatch is reported after the advertised cases run. All-backend input rejection provides",
        "no evidence of value parity. The table lists enabled probes and exclusions.", "",
        "The probes cover dtype and shape agreement, floating-point values, selected first",
        "derivatives, backend errors and output specs where symbolic invocation is supported.",
        "Average pooling excludes the documented asymmetric-padding difference on Torch.",
        "[Keras backend caveats](https://keras.io/keras_3/#q-do-keras-3-models-behave-the-same-when-run-with-different-backends)", "",
    ]
    for title, namespace, enabled in (("Operations", "ops", OPS), ("Layers", "layers", LAYERS)):
        names = public[namespace]
        lines += [f"## {title}", "", f"{sum(name in enabled for name in names)} of {len(names)} enabled.",
                  "", "| Public name | Probe or reason skipped |", "| --- | --- |"]
        for name in names:
            status = enabled.get(name)
            if status:
                status = f"Enabled, {status} family"
            elif name in {"Layer", "Wrapper", "TFSMLayer", "TorchModuleWrapper", "JaxLayer", "FlaxLayer"}:
                status = "Skipped. Base class or backend-specific wrapper."
            elif name.startswith("Random"):
                status = "Skipped. Requires a backend-independent randomness comparison."
            else:
                status = "Skipped. Needs an argument, state, or output recipe specific to this API."
            lines.append(f"| `{name}` | {status} |")
        lines.append("")
    args.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
