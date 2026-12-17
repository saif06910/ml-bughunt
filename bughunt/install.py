"""Install one suite from released or upstream CPU packages."""

import argparse
import os
import subprocess
import sys
from importlib.metadata import distributions, version
from pathlib import Path
from tempfile import TemporaryDirectory

from bughunt.run import SUITES

TORCH_RELEASE = "https://download.pytorch.org/whl/cpu"
TORCH_NIGHTLY = "https://download.pytorch.org/whl/nightly/cpu"
JAX_NIGHTLY = (
    "https://us-python.pkg.dev/ml-oss-artifacts-published/"
    "jax-public-nightly-artifacts-registry/simple/"
)
ORT_NIGHTLY = "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ORT-Nightly/pypi/simple/"
ORT_RETAINED_WHEEL = "https://aiinfra.pkgs.visualstudio.com/2692857e-05ef-43b4-ba9c-ccf1c22c437c/_packaging/7982ae20-ed19-4a35-a362-a96ac99897b7/pypi/download/onnxruntime/1.33.dev20261116006/onnxruntime-1.33.0.dev20261116006-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=ddf7d2e2fb6796cd5f8f6ce95fed550aba27c4d4781e445810f03062f78b39cb"
GIT = {
    "keras": "keras @ git+https://github.com/keras-team/keras.git@master",
    "transformers": "transformers @ git+https://github.com/huggingface/transformers.git@main",
    "chronos": "chronos-forecasting @ git+https://github.com/amazon-science/chronos-forecasting.git@main",
    "timesfm": "timesfm[torch] @ git+https://github.com/google-research/timesfm.git@master",
    "granite": "granite-tsfm @ git+https://github.com/ibm-granite/granite-tsfm.git@main",
}
RELEASE = {
    "keras": ["keras", "jax", "tensorflow-cpu"],
    "transformers": ["transformers"],
    "jax": ["jax"],
    "onnxruntime": ["onnxruntime", "onnx", "onnxscript"],
    "chronos": ["chronos-forecasting"],
    "timesfm": ["timesfm[torch]"],
    "granite": ["granite-tsfm"],
}


def pip(*arguments, verbose, phase, environment=None, optional=False):
    process = subprocess.run(
        [sys.executable, "-m", "pip", *arguments], check=False,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=None if verbose else subprocess.DEVNULL,
        env=environment,
    )
    if process.returncode and not optional:
        raise SystemExit(f"Dependency installation failed during {phase}")
    return process.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("lane", choices=("release", "main"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    suite = args.suite
    main_lane = args.lane == "main"
    packages = ["pytest", "hypothesis", "numpy"]
    if suite != "jax":
        if suite == "pytorch" and main_lane:
            torch_index, pre = TORCH_NIGHTLY, ["--pre"]
        else:
            torch_index, pre = TORCH_RELEASE, []
        torch_requirement = "torch>=2.10,<2.12" if suite == "granite" else "torch"
        pip("install", "--only-binary=:all:", "--index-url", torch_index,
            *pre, torch_requirement, verbose=args.verbose, phase="CPU torch wheel")
    if main_lane and suite in GIT:
        packages += [GIT[suite], *RELEASE[suite][1:]]
    elif main_lane and suite == "jax":
        packages += ["scipy", "ml-dtypes", "opt-einsum"]
    elif main_lane and suite == "onnxruntime":
        packages += ["onnx", "onnxscript", "packaging", "flatbuffers", "protobuf", "sympy", "coloredlogs"]
    else:
        packages += RELEASE.get(suite, [])
    with TemporaryDirectory(prefix="bughunt-deps-") as work:
        env = os.environ.copy()
        if suite != "jax":
            torch = version("torch")
            if "+cpu" not in torch:
                raise SystemExit("PyTorch wheel does not identify itself as CPU-only")
            path = Path(work) / "cpu.txt"
            path.write_text(f"torch=={torch}\n", encoding="utf-8")
            env["PIP_CONSTRAINT"] = str(path)
        pip("install", *packages, verbose=args.verbose, phase="suite dependencies", environment=env)
    if main_lane and suite in {"jax", "onnxruntime"}:
        index, nightly = (
            (JAX_NIGHTLY, ["jax", "jaxlib"]) if suite == "jax"
            else (ORT_NIGHTLY, ["onnxruntime"])
        )
        wheel_args = ("install", "--pre", "--only-binary=:all:", "--no-deps", "--index-url")
        installed = pip(*wheel_args, index, *nightly, verbose=args.verbose,
                        phase="upstream wheels", optional=suite == "onnxruntime")
        if not installed:
            mirror = index.replace("aiinfra.pkgs.visualstudio.com/", "pkgs.dev.azure.com/aiinfra/")
            installed = pip(*wheel_args, mirror, *nightly, verbose=args.verbose,
                            phase="upstream wheels (Azure host)", optional=True)
            if not installed and sys.platform == "linux":
                pip("install", "--no-deps", ORT_RETAINED_WHEEL, verbose=args.verbose,
                    phase="retained upstream CPU wheel")
            elif not installed:
                raise SystemExit("No available ONNX Runtime nightly for this platform")
    if any(package.metadata["Name"].lower().startswith("nvidia-") for package in distributions()):
        raise SystemExit("GPU dependencies entered the CPU environment")
    pip("check", verbose=args.verbose, phase="dependency validation")


if __name__ == "__main__":
    main()
