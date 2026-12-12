"""Check, run and export the paired static scan. See PROTOCOL.md."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.run_real_bugs import sarif_results
from scripts.summarize_scan import relative
from tool.runner import enrich_sarif, project_models, validate_native_coverage, write_json

SCOPE = {"cuda-samples": 233, "faiss": 190, "rmm": 54}
BUILDS = ("base", "candidate")
NODES, TIMEOUT = 225000, 180
CATEGORIES = {"false-positive", "informational", "portability", "hazard", "unresolved"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hashes(folder):
    hashes = {p.name: sha(p) for p in sorted(folder.glob("*.json"))}
    if not hashes:
        raise ValueError(f"missing models in {folder}")
    return hashes


def workload(inputs, targets_root):
    with (ROOT / "results/real-projects/timings.csv").open() as stream:
        expected = [(r["project"], r["file"]) for r in csv.DictReader(stream)]
    units = []
    for project, count in SCOPE.items():
        folder = inputs / project
        db = folder / "compile_commands.json"
        report = read(folder / "translation-report.json")
        meta = report["compatibility"]
        lock = folder / meta["resolvedLock"]
        profile = "host-headers" if project == "rmm" else "cccl-510cc9d-host-headers"
        config = read(lock)
        if (meta["profile"] != profile or not meta["profileApplied"]
                or meta["resolvedLockSha256"] != sha(lock) or config["profile"] != profile
                or config["outputDatabases"][db.name] != sha(db)
                or report["summary"]["translationUnknown"]
                or (project != "rmm" and config["cccl"]["sourceCommit"] !=
                    "510cc9de1ea656a453d6072ea3e1f6097410db9a")):
            raise ValueError(f"{project}: wrong profile, stale database or untranslated commands")
        start = len(units)
        for index, cmd in enumerate(read(db)):
            source = (Path(cmd["directory"]) / cmd["file"]).resolve()
            file = source.relative_to(targets_root).as_posix()
            if project == "faiss" and "/faiss/gpu/" not in file:
                continue
            if not source.is_file() or any("cuda_lifetime_relaxed_device.h" in a for a in cmd["arguments"]):
                raise ValueError(f"missing or relaxed source: {file}")
            command = dict(cmd, file=str(source), directory=str(Path(cmd["directory"]).resolve()))
            number = len(units)
            units.append(dict(number=number, project=project, file=file, dbIndex=index,
                              command=command, sourceSha256=sha(source)))
        if len(units) - start != count:
            raise ValueError(f"{project}: wrong TU count")
    if [(u["project"], u["file"]) for u in units] != expected:
        raise ValueError("command occurrences differ from the frozen workload")
    return units


def freeze(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"changed inputs for {path}")
    else:
        write_json(path, record)


def first_pass(folder, group, native):
    path = folder / "summaries.json"
    if not path.exists():
        commands = [(u["number"], str(u["number"]), u["command"]) for u in group]
        cov = {"coverageUnknown": [], "assumptions": ["single translation unit"]}
        folder.mkdir(parents=True, exist_ok=True)
        models = project_models(commands, native, ROOT / "models", folder, TIMEOUT, cov)
        write_json(path, dict(cov["projectSummaries"], hashes=model_hashes(models)))
    report = read(path)
    if ([(u["index"], u["file"]) for u in report["units"]] !=
            [(u["number"], u["command"]["file"]) for u in group]
            or model_hashes(Path(report["directory"])) != report["hashes"]):
        raise ValueError(f"inconsistent summary checkpoint in {folder}")
    return Path(report["directory"])


def parsed_result(folder, source):
    cov = read(folder / "coverage.json")
    validate_native_coverage(cov, source)
    if cov["tus"]["failed"] or cov["maxNodes"] != NODES or cov.get("relaxedDevice"):
        raise ValueError("unexpected native coverage or settings")
    roots = cov["entryPoints"]
    exhausted = Counter(r["function"] for r in roots if r["exhausted"])
    if (len(roots) != cov["functionsAnalyzed"]
            or exhausted != Counter(r["function"] for r in cov["budgetExhausted"])):
        raise ValueError("inconsistent root counts")
    sarif = folder / "out.sarif"
    enrich_sarif(read(sarif), cov["defaultStreamMode"], include_contract=True)
    return dict(status="parsed", roots=len(roots), exhausted=sum(exhausted.values()),
                fallback=sum(bool(r.get("fallbackRoot")) for r in roots),
                skipped=cov["astScan"]["skippedNoCudaCalls"], gaps=len(cov["coverageUnknown"]),
                unmodeled=sum(cov["unmodeledCudaCalls"].values()), alerts=sarif_results(sarif))


def analyze_one(folder, source, native, models):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    if path.exists():
        return read(path)
    args = [native, "-p", folder.parent, source, "--coverage", folder / "coverage.json",
            "--sarif", folder / "out.sarif", "--max-nodes", str(NODES), "--include-contract",
            "--model", models]
    try:
        with (folder / "run.log").open("w") as log:
            rc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT).returncode
        result = dict(status="failed", returncode=rc) if rc else parsed_result(folder, source)
    except subprocess.TimeoutExpired:
        result = dict(status="timeout")
    except (OSError, ValueError, TypeError, AttributeError, IndexError, KeyError) as exc:
        result = dict(status="invalid-output", detail=str(exc))
    write_json(path, result)
    return result


def order(number):
    return BUILDS if number % 2 == 0 else BUILDS[::-1]


def run(out, units, binaries, base_models, jobs):
    freeze(out / "manifest.json", dict(units=units, nodes=NODES, timeout=TIMEOUT, jobs=jobs,
           binaries={k: sha(v) for k, v in binaries.items()}, kernel=platform.release(),
           cpus=sorted(os.sched_getaffinity(0)), baseModels=model_hashes(base_models),
           candidateModels=model_hashes(ROOT / "models")))
    for project in SCOPE:
        group = [u for u in units if u["project"] == project]
        if not group:
            continue
        generated = first_pass(out / project, group, binaries["candidate"])
        models = {"base": base_models, "candidate": generated}

        def pair(u):
            folder = out / project / str(u["number"])
            freeze(folder / "compile_commands.json", [u["command"]])
            for build in order(u["number"]):
                analyze_one(folder / build, u["command"]["file"], binaries[build], models[build])

        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(pair, group))
        print(project, len(group), "pairs complete", flush=True)


def table(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields.split(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def judgments(path, alerts):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    todo = {a["id"]: a for a in alerts}
    for row in rows:
        expected = todo.pop(row["id"], None)
        if (not expected or any(row[key] != str(value) for key, value in expected.items())
                or row["category"] not in CATEGORIES or not row["reason"].strip()):
            raise ValueError("unknown, changed, duplicate or unclassified alert " + row["id"])
    if todo:
        raise ValueError(f"{len(todo)} alerts not triaged")
    return {r["id"]: r["category"] for r in rows}


def totals(records, labels):
    counted = [r for r in records if r["status"] == "parsed"]
    result = dict(status=dict(Counter(r["status"] for r in records)),
                  **{k: sum(r[k] for r in counted)
                     for k in ("roots", "exhausted", "fallback", "skipped", "gaps", "unmodeled", "alerts")})
    if labels is not None:
        result["categories"] = dict(Counter(labels[f'{r["build"]}-{r["number"]}-{i}']
                                            for r in counted for i in range(r["alerts"])))
    return result


def export(out, root, dest, triage):
    manifest = read(out / "manifest.json")
    dest.mkdir(parents=True, exist_ok=True)
    projects = {}
    units, alerts, flows = [], [], {}
    for u in manifest["units"]:
        project, n = u["project"], u["number"]
        if project not in projects:
            report = read(out / project / "summaries.json")
            projects[project] = {k: report[k] for k in ("loaded", "conflicts", "hashes")}
            projects[project]["status"] = dict(Counter(r["status"] for r in report["units"]))
            projects[project]["byIndex"] = {r["index"]: r for r in report["units"]}
        first = projects[project]["byIndex"].get(n)
        if not first or first["file"] != u["command"]["file"]:
            raise ValueError("missing first pass record")
        for build in order(n):
            path = out / project / str(n) / build / "result.json"
            record = read(path) if path.is_file() else {"status": "missing"}
            row = dict(project=project, number=n, dbIndex=u["dbIndex"], file=u["file"], build=build,
                       firstPass=first["status"] if build == "candidate" else "",
                       generated=first.get("count", "") if build == "candidate" else "",
                       status=record["status"], returncode=record.get("returncode", ""))
            units.append(row)
            if row["status"] != "parsed":
                continue
            row.update({k: record[k] for k in ("roots", "exhausted", "fallback", "skipped", "gaps", "unmodeled")})
            row["alerts"] = len(record["alerts"])
            for i, alert in enumerate(record["alerts"]):
                key = f"{build}-{n}-{i}"
                alerts.append(dict(id=key, project=project, file=relative(alert["uri"], root),
                                   line=alert["line"], rule=alert["ruleId"], level=alert["level"],
                                   message=alert["message"]))
                flows[key] = [[relative(loc["uri"], root), loc["line"]] for loc in alert["flow"]]
    for p in projects.values():
        del p["byIndex"]
    table(dest / "units.csv", units, "project number dbIndex file build firstPass generated status "
          "returncode roots exhausted fallback skipped gaps unmodeled alerts")
    write_json(dest / "flows.json", flows)
    template = dest / "alerts.csv"
    if triage and triage.resolve() == template.resolve():
        raise ValueError("keep the completed triage separate from alerts.csv")
    table(template, alerts, "id project file line rule level message category reason")
    labels = judgments(triage, alerts) if triage else None
    both = {r["number"] for r in units} - {r["number"] for r in units if r["status"] != "parsed"}
    summary = {k: v for k, v in manifest.items() if k != "units"}
    summary.update(firstPass=projects, triaged=labels is not None)
    for group in [*projects, "all"]:
        rows = [r for r in units if group == "all" or r["project"] == group]
        summary[group] = {}
        for build in BUILDS:
            side = [r for r in rows if r["build"] == build]
            summary[group][build] = dict(full=totals(side, labels),
                                         matched=totals([r for r in side if r["number"] in both], labels))
    write_json(dest / "summary.json", summary)
    print(len(units), "records,", len(both), "parsed pairs,", len(alerts), "alerts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "export"])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--root", type=Path, required=True, help="parent of targets and .deps")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--base-models", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--triage", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        if not args.dest:
            parser.error("export requires --dest")
        export(args.out, args.root.resolve(), args.dest, args.triage)
        return
    if not all([args.inputs, args.base, args.candidate, args.base_models]) or args.jobs < 1:
        parser.error("provide --inputs, --base, --candidate, --base-models and positive --jobs")
    binaries = {k: str(getattr(args, k).resolve(strict=True)) for k in BUILDS}
    model_hashes(args.base_models)
    units = workload(args.inputs, args.root.resolve())
    print(len(units), "matched command occurrences", flush=True)
    if args.action == "run":
        run(args.out.resolve(), units, binaries, args.base_models.resolve(), args.jobs)


if __name__ == "__main__":
    main()
