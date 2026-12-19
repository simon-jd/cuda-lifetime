#!/usr/bin/env python3
"""Measure decode through enrichment for the checked-in CUDA analysis reports."""
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import tempfile
import time
import tracemalloc
from unittest.mock import patch

BASE = "049ff72e11f314a423bcee883dae5fe92ff80304"
REPORTS = ("real-projects/cuda-samples.sarif", "real-projects/faiss.sarif",
           "real-projects/rmm.sarif", "holdout-first/out.sarif")
MODES = [(stream, contract) for stream in ("legacy", "per-thread") for contract in (False, True)]


def git(*args):
    return subprocess.check_output(["git", *args])


def load_runner(sha, root):
    path = root / f"runner_{sha}.py"
    path.write_bytes(git("show", f"{sha}:tool/runner.py"))
    spec = importlib.util.spec_from_file_location(f"runner_{sha}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "decode_sarif"):
        return module.decode_sarif
    # Original native-report boundary in analyze().
    return lambda text, stream, contract: module.enrich_sarif(json.loads(text), stream, contract)


def corpus():
    docs = []
    for file in REPORTS:
        doc = json.loads(git("show", f"{BASE}:results/{file}"))
        for run in doc["runs"]:
            docs.append(json.dumps({**doc, "runs": [run]}, ensure_ascii=False))
    return docs


def profile(decode, inputs):
    # Charge only top-level calls, even if deepcopy recurses.
    counters = {"json_ns": 0, "copy_ns": 0}

    def wrap(fn, label):
        depth = 0

        def measured(*args, **kwargs):
            nonlocal depth
            if depth:
                return fn(*args, **kwargs)
            depth = 1
            start = time.perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                counters[label] += time.perf_counter_ns() - start
                depth = 0
        return measured

    with patch.object(copy, "deepcopy", wrap(copy.deepcopy, "copy_ns")), \
            patch.object(json, "loads", wrap(json.loads, "json_ns")):
        start = time.perf_counter_ns()
        results = [decode(*args) for args in inputs]
        counters["wall_ns"] = time.perf_counter_ns() - start
    del results
    gc.collect()
    tracemalloc.start()
    results = [decode(*args) for args in inputs]
    counters["peak_bytes"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return counters


def run(decode, docs):
    rng = random.Random(831)
    samples, digest = [], hashlib.sha256()
    total = cpu = suppressions = 0
    for i in range(-1, 17):
        inputs = [(text, *MODES[i % 4]) for text in docs]
        rng.shuffle(inputs)
        t0, start = time.process_time_ns(), time.perf_counter_ns()
        results = []
        for args in inputs:
            t = time.perf_counter_ns()
            result = decode(*args)
            samples.append(time.perf_counter_ns() - t)
            results.append(result)
        elapsed, used = time.perf_counter_ns() - start, time.process_time_ns() - t0
        if 0 <= i < 16:
            total += elapsed
            cpu += used
            suppressions += sum(n for _, n in results)
        # Validate all nested flows, indices, metadata and counts outside the timer.
        digest.update(json.dumps(results, ensure_ascii=False).encode())
        del result, results
    samples = sorted(samples[len(docs):-len(docs)])
    return dict(operations=len(samples), wall_ns=total, cpu_ns=cpu, suppressed=suppressions,
                latency_ns=[samples[(len(samples) * q + 999) // 1000 - 1]
                            for q in (500, 950, 990, 999, 1000)], sha256=digest.hexdigest(),
                hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", default="HEAD")
    cli.add_argument("--baseline-only", action="store_true")
    cli.add_argument("--cpu", type=int, required=True)
    args = cli.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    docs = corpus()
    cpu = next(l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    print(json.dumps(dict(python=platform.python_version(), os=platform.freedesktop_os_release()["PRETTY_NAME"],
                          kernel=platform.release(), cpu=cpu.split(": ", 1)[1], core=args.cpu,
                          documents=len(docs), bytes=sum(len(t.encode()) for t in docs))), flush=True)
    revisions = [BASE]
    if not args.baseline_only:
        revisions.append(git("rev-parse", args.candidate).decode().strip())
        if revisions[0] == revisions[1]:
            raise ValueError("need distinct revisions")
    with tempfile.TemporaryDirectory() as tmp:
        arms = [(sha, load_runner(sha, Path(tmp))) for sha in revisions]
        oracle = None
        for pair in range(-1, 1 if args.baseline_only else 8):
            for sha, decode in (arms if pair <= 0 or pair % 2 == 0 else arms[::-1]):
                if pair < 0:
                    row = profile(decode, [(text, *MODES[3]) for text in docs])
                else:
                    row = run(decode, docs)
                    oracle = oracle or row["sha256"]
                    if row["sha256"] != oracle:
                        raise ValueError("enriched SARIF or suppression count differs")
                print(json.dumps(dict(pair=pair, commit=sha, **row)), flush=True)


if __name__ == "__main__":
    main()
