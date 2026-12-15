"""Collect only disagreements emitted by the numerical oracle."""

import json
import os
import platform
import re
import traceback
from importlib.metadata import distributions
from pathlib import Path

import pytest

from bughunt.oracle import CALIBRATIONS, Difference

ROOT = Path(__file__).resolve().parents[1]
REPORT = {"tests": {}, "failures": {}, "withheld_errors": 0}


def project_frames(tb):
    frames = []
    for frame in traceback.extract_tb(tb):
        try:
            path = Path(frame.filename).resolve().relative_to(ROOT)
        except ValueError:
            continue
        if path.parts[0] in {"tests", "bughunt"}:
            frames.append(f"{path.as_posix()}:{frame.lineno} in {frame.name}")
    return frames


def leaves(error):
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from leaves(child)
    else:
        yield error


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    result = yield
    name = item.nodeid
    case = REPORT["tests"].setdefault(
        name, {"status": "passed", "unsure": bool(item.get_closest_marker("unsure"))}
    )
    if result.when == "call":
        case["calibration"] = [
            {"oracle": label, "dtype": dtype, **entry}
            for (label, dtype), entry in sorted(CALIBRATIONS.items())
        ]
        CALIBRATIONS.clear()
    if result.skipped:
        case["status"] = "skipped"
        reason = getattr(item.module, "SAFE_SKIPS", {}).get(name.split("::")[-1])
        if reason:
            case["reason"] = reason
    elif result.failed:
        case["status"] = "failed"
        error = call.excinfo.value if call.excinfo else None
        for failure in leaves(error):
            if not isinstance(failure, Difference):
                REPORT["withheld_errors"] += 1
                continue
            key = f"{name}::{failure.details['oracle']}"
            entry = {
                "test": name,
                "seed": int(os.environ["BUGHUNT_SEED"]),
                "traceback": project_frames(failure.__traceback__),
                "unsure": case["unsure"],
                **failure.details,
            }
            previous = REPORT["failures"].get(key)
            if previous is None or len(str(entry["input"])) < len(str(previous["input"])):
                REPORT["failures"][key] = entry
    return result


def pytest_collectreport(report):
    if report.failed:
        REPORT["withheld_errors"] += 1


def pytest_sessionfinish(session, exitstatus):
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in distributions():
        version = package.version
        source = json.loads(package.read_text("direct_url.json") or "{}")
        commit = source.get("vcs_info", {}).get("commit_id", "")
        if re.fullmatch(r"[0-9a-f]{40}", commit):
            version = f"{version} (git {commit})"
        versions[package.metadata["Name"]] = version
    for failure in REPORT["failures"].values():
        failure["versions"] = versions
    REPORT.update(versions=versions, pytest_exit=int(exitstatus))
    Path(os.environ["BUGHUNT_PARTIAL_REPORT"]).write_text(
        json.dumps(REPORT, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
