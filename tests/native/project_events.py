"""Exercise the public project pass, including a forwarder in a third TU."""
import json
from pathlib import Path
import subprocess
import sys

native, caller, out = map(Path, sys.argv[1:])
root = caller.parents[2]
out.mkdir(exist_ok=True)
units = [caller.name, "event_bridge.cc", "event_module.cc"]
commands = [{"directory": str(caller.parent), "file": name,
             "arguments": ["clang++", "-std=c++17", "-c", name]} for name in units]
(out / "compile_commands.json").write_text(json.dumps(commands))
run = subprocess.run([sys.executable, "-m", "tool.cli", "analyze", "--compdb", str(out), "--native", str(native),
                      "--sarif", str(out / "out.sarif"), "--project-summaries"], cwd=root)
assert run.returncode == 2  # independent analysis of each helper starts without the caller's event history
coverage = json.loads((out / "coverage.json").read_text())
assert coverage["tus"]["parsed"] == 3 and not coverage["tus"]["failed"]
assert not coverage["budgetExhausted"] and not coverage["unmodeledCudaCalls"]
assert sorted((Path(g["file"]).name, g["reason"]) for g in coverage["coverageUnknown"]) == [
    (name, "event with no creation or record on this path: the dependency it carries is unknown") for name in units[1:]]

project = coverage["projectSummaries"]
assert [u["status"] for u in project["units"]] == ["summarized"] * 3
models = json.loads((Path(project["directory"]) / "generated.json").read_text())["models"]
effects = {m["function"]: m for m in models}
assert effects["Bridge::finish"]["members"] == {"event": ["module", "ready", "raw"]}
assert effects["Bridge::mark"]["members"]["stream"] == ["module", "local"]
assert effects["Bridge::join"]["args"] == {"stream": 0}
assert effects["Bridge::join"]["receiver"] == ["event"]
log = next((out / "out.logs").glob("0000-*.coverage.json"))
subprocess.run([sys.executable, str(caller.parent / "verify.py"), str(caller), str(out / "out.sarif"),
                str(log), "--functions", "2", "--no-coverage-gaps"], check=True)
