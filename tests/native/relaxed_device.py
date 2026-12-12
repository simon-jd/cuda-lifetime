"""Only the explicitly relaxed translation should parse and expose the host read."""
import json
from pathlib import Path
import subprocess
import sys

native, source, out = map(Path, sys.argv[1:])
root = source.parents[2]
out.mkdir(exist_ok=True)
entry = {"directory": str(source.parent), "file": source.name,
         "arguments": ["nvcc", "-x", "cu", "-nocudainc", "-nocudalib", "--expt-relaxed-constexpr",
                       "-std=c++17", "-c", source.name]}
(out / "compile_commands.json").write_text(json.dumps([entry]))
cli = [sys.executable, "-m", "tool.cli"]
for name, options in [("strict", []), ("relaxed", ["--relaxed-device"])]:
    dest = out / name
    subprocess.run([*cli, "translate", "--compdb", out, "--out", dest, *options], cwd=root, check=True)
    run = subprocess.run([*cli, "analyze", "--compdb", dest, "--native", native,
                          "--sarif", dest / "out.sarif"], cwd=root)
    cov = json.loads((dest / "coverage.json").read_text())
    if name == "strict":
        assert run.returncode == 2 and cov["tus"]["parsed"] == 0
        assert "relaxedDevice" not in cov["profiles"][0]
        assert "no matching function for call to 'bytes'" in Path(cov["tus"]["failed"][0]["log"]).read_text()
    else:
        assert run.returncode == 0 and cov["profiles"][0]["relaxedDevice"] is True
        raw = next((dest / "out.logs").glob("*.coverage.json"))
        assert json.loads(raw.read_text())["relaxedDevice"] is True
        result = json.loads((dest / "out.sarif").read_text())["runs"][0]["results"][0]
        assert any("relaxed CUDA" in a for a in result["properties"]["assumptions"])
        subprocess.run([sys.executable, source.parent / "verify.py", source, dest / "out.sarif",
                        raw, "--no-coverage-gaps"], check=True)
