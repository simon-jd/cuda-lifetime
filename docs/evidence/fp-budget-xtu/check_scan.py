"""Exercise the pairing and export on a repeated seed and a parse error."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import scan


def smoke(out, args):
    root = scan.ROOT
    source = root / "corpus/seed/cl1_pageable_d2h_bad.cpp"
    units = []
    for n in range(3):
        cmd = dict(directory=str(root), file=str(source),
                   arguments=["clang++", "-std=c++17", "-Icorpus/include",
                              *(["-include", "missing-file-for-scan-test.h"] if n == 2 else []),
                              "-c", str(source)])
        units.append(dict(number=n, project="cuda-samples", file=source.relative_to(root).as_posix(),
                          dbIndex=n, command=cmd, sourceSha256=scan.sha(source)))
    binaries = dict(base=args.base, candidate=args.candidate)
    scan.run(out, units, binaries, args.base_models, 2)
    with patch("scan.subprocess.run", side_effect=AssertionError("repeated a completed unit")):
        scan.run(out, units, binaries, args.base_models, 2)

    dest = out / "export"
    scan.export(out, root, dest, None)
    with (dest / "units.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["build"] for r in rows] == ["base", "candidate", "candidate", "base", "base", "candidate"]
    assert [r["status"] for r in rows] == ["parsed"] * 4 + ["failed"] * 2
    assert rows[-1]["firstPass"] == "summary-failed"
    with (dest / "alerts.csv").open() as stream:
        alerts = list(csv.DictReader(stream))
    assert len(alerts) == 4 and len(scan.read(dest / "flows.json")) == 4
    for a in alerts:
        a.update(category="portability", reason="pageable seed")
    path = out / "reviewed.csv"
    fields = " ".join(alerts[0])
    scan.table(path, alerts, fields)
    scan.export(out, root, dest, path)
    total = scan.read(dest / "summary.json")["all"]
    for build in scan.BUILDS:
        assert total[build]["matched"]["categories"] == {"portability": 2}
        assert total[build]["full"]["status"] == {"failed": 1, "parsed": 2}
    scan.table(path, alerts[:-1] + alerts[:1], fields)
    try:
        scan.export(out, root, dest, path)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate ID masked an omitted alert")

    for name, outcome, status in [("timeout", subprocess.TimeoutExpired("native", 180), "timeout"),
                                  ("empty", subprocess.CompletedProcess([], 0), "invalid-output")]:
        with patch("scan.subprocess.run", side_effect=[outcome]):
            assert scan.analyze_one(out / name, source, args.base, args.base_models)["status"] == status
    (out / "cuda-samples/1/base/result.json").unlink()
    scan.export(out, root, dest, None)
    total = scan.read(dest / "summary.json")["all"]
    assert total["base"]["full"]["status"]["missing"] == 1
    assert total["candidate"]["matched"]["alerts"] == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--base-models", type=Path, required=True)
    with tempfile.TemporaryDirectory() as td:
        smoke(Path(td), parser.parse_args())
