"""Run one suite and write a machine-readable result, including on setup failure."""

import argparse
import json
import os
import platform
import secrets
import subprocess
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path

SUITES = ("pytorch", "keras", "transformers", "jax", "onnxruntime", "chronos", "timesfm", "granite")


DEEP_SUITES = tuple(f"keras-deep-{i}" for i in range(4))
SUITES += DEEP_SUITES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--lane", default="local", choices=("local", "release", "main"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout", type=int, default=600, help="pytest timeout in seconds")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--setup-failed", action="store_true")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    data = {"status": "setup_failed", "tests": {}, "failures": {}, "withheld_errors": 0}
    if not args.setup_failed:
        with tempfile.TemporaryDirectory(prefix="bughunt-") as work:
            partial = Path(work) / "result.json"
            env = {
                **os.environ,
                "BUGHUNT_SEED": str(seed),
                "BUGHUNT_PARTIAL_REPORT": str(partial),
                "PYTHONHASHSEED": str(seed % 2**32),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "JAX_PLATFORMS": "cpu",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TF_NUM_INTRAOP_THREADS": "1",
                "TF_NUM_INTEROP_THREADS": "1",
            }
            target = args.suite
            if target in DEEP_SUITES:
                env["BUGHUNT_KERAS_SHARDS"] = str(len(DEEP_SUITES))
                env["BUGHUNT_KERAS_SHARD"] = str(DEEP_SUITES.index(target))
                target = "keras_deep"
            command = [
                sys.executable, "-m", "pytest", "-q", "-p", "hypothesis.extra.pytestplugin",
                "-p", "bughunt.report_plugin", f"--hypothesis-seed={seed}",
                f"tests/test_{target}.py",
            ]
            try:
                proc = subprocess.run(
                    command, env=env, timeout=args.timeout, check=False,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except subprocess.TimeoutExpired:
                data["status"] = "timed_out"
            else:
                data["status"] = "runner_failed"
                if partial.is_file():
                    data = json.loads(partial.read_text(encoding="utf-8"))
                    data["status"] = "passed" if proc.returncode == 0 else "failed"
    data.update(suite=args.suite, lane=args.lane, seed=seed)
    if "versions" not in data:
        data["versions"] = {"python": platform.python_version(), "platform": platform.platform(),
                            **{package.metadata["Name"]: package.version for package in distributions()}}
    args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.suite} {args.lane}: {data['status']} ({len(data['tests'])} tests)")
    return int(data["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
