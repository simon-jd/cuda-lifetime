"""Check fixed-bug inputs or run the frozen development and one-shot sets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

from scan import ROOT, freeze, read, sha, write_json
from scripts import run_real_bugs as bugs

HERE = Path(__file__).resolve().parent
SETS = {"real-bugs": 13, "real-bugs-heldout": 10, "real-bugs-heldout-0.6.0": 6, "heldout": 6}
RELAXED = "ngp-exposure-gradient-read"


def inputs(args):
    for name, count in SETS.items():
        folder = HERE / name if name == "heldout" else ROOT / "corpus" / name
        cases = read(folder / "cases.json")["cases"]
        commands = read(folder / "commands.json")
        previous = {}
        if name != "heldout":
            archive = "results.json" if name.endswith("0.6.0") else "results-0.6.0.json"
            previous = {r["id"]: r for r in read(ROOT / "results" / name / archive)["cases"]}
        ids = {c["id"] for c in cases}
        if len(ids) != count or len(cases) != count or ids != commands["cases"].keys() or (
                name != "heldout" and ids != previous.keys()):
            raise ValueError("case or archive mismatch in " + name)
        for case in cases:
            key = case["id"]
            command = commands["cases"][key]
            repo = case["repository"]
            old = previous.get(key)
            clone = args.clones / repo.split("/")[-1]
            # Check that the diff objects, both TUs and all pinned headers are
            # present before starting any one-shot analysis.
            bugs.diff_hunks(args.clones, repo, case["parentCommit"], case["fixCommit"], case["file"])
            for side, revision in [("buggy", case["parentCommit"]), ("fixed", case["fixCommit"])]:
                tree = bugs.worktree(args.clones, repo, revision)
                source = tree / command.get("translationUnit", case["file"])
                if not source.is_file() or not (tree / case["file"]).is_file():
                    raise ValueError(f"missing source for {key} {side}")
                names = {"tree": tree, "root": args.header_root}
                for dep, spec in command.get("dependencies", {}).items():
                    names[dep], commit = bugs.dependency(args.clones, spec, clone, revision, tree)
                    if old and commit != old[side]["dependencies"][dep]:
                        raise ValueError(f"dependency changed for {key} {dep} {side}")
                with tempfile.TemporaryDirectory() as temp:
                    bugs.overlay(temp, tree, [commands["headerPatches"][p]
                                              for p in command.get("headerPatches", [])], names)
                for flags in command["flags"]:
                    if "{root}" in flags and flags.startswith("-I") and not Path(flags[2:].format(**names)).is_dir():
                        raise ValueError(f"missing headers for {key}: {flags}")
            yield folder, key, old


def status(row):
    return row.get("status", "parsed" if row["parsed"] else "failed")


def compact(row):
    outcome = {"result": row["result"], "fixSilent": row.get("fixSilencesOnSiteLines")}
    for side in ("buggy", "fixed"):
        data = row[side]
        outcome[side] = {"status": status(data), "relaxed": data.get("relaxedDevice", False),
                         "helpers": [s["status"] for s in data.get("summaries", [])]}
    return outcome


def measure(args, item):
    folder, key, old = item
    target = args.out / folder.name / key
    target.mkdir(parents=True, exist_ok=True)
    result = target / "case.json"
    started = target / "started"
    if not started.exists() and not result.exists():
        cmd = [sys.executable, ROOT / "scripts/run_real_bugs.py", "--clones", args.clones,
               "--header-root", args.header_root, "--native", args.native, "--only", key,
               "--cases", folder / "cases.json", "--commands", folder / "commands.json",
               "--max-nodes", "225000", "--timeout", "900", "--out", result]
        if key == RELAXED:
            cmd.append("--relaxed-device")
        started.touch(exist_ok=False)
        with (target / "run.log").open("w") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        write_json(target / "exit.json", proc.returncode)
    try:
        if (target / "exit.json").exists() and read(target / "exit.json") != 0:
            raise ValueError("driver failure")
        doc = read(result)
        row, = doc["cases"]
        if doc["tool"] != "cuda-lifetime" or row["id"] != key:
            raise ValueError("wrong tool or case")
        current = compact(row)
        scope = row["inRuleScope"]
    except (OSError, TypeError, KeyError, ValueError):
        # Preserve failed or interrupted attempts. Never retry a held-out pair.
        scope = next(c["inRuleScope"] for c in read(folder / "cases.json")["cases"] if c["id"] == key)
        current = dict(result="not-analyzable", fixSilent=None,
                       buggy=dict(status="driver-failed-or-incomplete"),
                       fixed=dict(status="driver-failed-or-incomplete"))
    print(key, current["result"], current["buggy"]["status"], current["fixed"]["status"], flush=True)
    return dict(dataset=folder.name, id=key, inRuleScope=scope, previous=compact(old) if old else None,
                current=current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "dev", "heldout"])
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--clones", required=True, type=Path)
    parser.add_argument("--header-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    jobs = list(inputs(args))
    print(len(jobs), "pairs prepared", flush=True)
    if args.action == "check":
        return
    selected = [job for job in jobs if (job[0].name == "heldout") == (args.action == "heldout")]
    freeze(args.out / (args.action + "-inputs.json"),
           {"native": sha(args.native), "driver": sha(ROOT / "scripts/run_real_bugs.py"),
            "files": {d.name + "/" + f: sha(d / f) for d, _, _ in selected for f in ["commands.json", "cases.json"]}})
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(lambda item: measure(args, item), selected))
    write_json(args.out / (args.action + ".json"), rows)


if __name__ == "__main__":
    main()
