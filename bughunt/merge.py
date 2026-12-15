"""Assemble isolated reports and group repeats across software lanes and runs."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from bughunt.run import SUITES


def merge(raw_dir, previous=None):
    date = datetime.now(timezone.utc).date().isoformat()
    expected = {(suite, lane) for suite in SUITES for lane in ("release", "main")}
    runs = {}
    groups = {}
    if previous is not None and previous.is_file():
        data = json.loads(previous.read_text(encoding="utf-8"))
        groups = {entry["key"]: entry for entry in data["groups"]}
    for file in sorted(raw_dir.rglob("*.json")):
        run = json.loads(file.read_text(encoding="utf-8"))
        pair = run["suite"], run["lane"]
        if pair in runs:
            raise ValueError(f"Multiple reports for {pair}")
        runs[pair] = run
        for key, failure in sorted(run.pop("failures").items()):
            group = groups.setdefault(
                key, {"key": key, "occurrences": 0, "first_seen": date, "last_seen": date,
                      "latest": {}, "evidence": []}
            )
            group["last_seen"] = date
            group["latest"][run["lane"]] = failure
            evidence = {"lane": run["lane"], "seed": failure["seed"], "date": date}
            if evidence not in group["evidence"]:
                group["evidence"].append(evidence)
                group["occurrences"] += 1
    for suite, lane in expected - runs.keys():
        runs[(suite, lane)] = {
            "suite": suite, "lane": lane, "status": "missing",
            "tests": {}, "withheld_errors": 0,
        }
    return {"date": date, "runs": [runs[key] for key in sorted(runs)],
            "groups": [groups[key] for key in sorted(groups)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", default=Path("reports"), type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    data = merge(args.raw, args.previous)
    args.output.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    for name in ("latest", data["date"]):
        (args.output / f"{name}.json").write_text(content, encoding="utf-8")
    for run in data["runs"]:
        print(f"{run['suite']} {run['lane']}: {run['status']}")
    print(f"{len(data['groups'])} distinct numerical disagreement(s)")
    return int(any(run["status"] != "passed" for run in data["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
