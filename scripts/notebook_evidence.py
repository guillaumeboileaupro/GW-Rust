# SPDX-License-Identifier: GPL-3.0-only
"""Accuracy, determinism, timing and memory evidence for the native CSD reducer.

    cargo build --locked --release --example csd_evidence
    python scripts/notebook_evidence.py OUTPUT_DIRECTORY [--seed SEED]
        [--program target/release/examples/csd_evidence] [--python-binding]

Inputs are generated here and reduced by the Rust program for several worker
counts and batch sizes. The reference uses correctly rounded sums in Python.
--python-binding also runs the installed gw_rust_native extension and fails
if it is missing.
"""
import argparse
from array import array
import hashlib
import json
from math import cos, fsum, sin, sqrt
from pathlib import Path
import platform
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT/"target/release/examples/csd_evidence"
SCHEMA = "gw-rust/csd-evidence/1"
ACCURACY = {"segments": 64, "bins": 16, "channels": 3}
WORKERS, BATCHES = (1, 2, 4), (1, 5, 64)
BENCHMARK = {"segments": 256, "bins": 256, "channels": 6}
BENCHMARK_RUNS = ((1, 8), (2, 8), (4, 8), (1, 256))
REPEAT = 5


def _bytes(values):
    values = array("d", values)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


def _values(raw):
    values = array("d")
    values.frombytes(raw)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def fixture(seed, segments, bins, channels):
    """Correlated complex Gaussian coefficients as alternating real, imaginary.

    Channel c is common*exp(0.4i c) + noise, so cross spectra have known phases.
    """
    rng = random.Random(seed)
    phase = [(cos(.4*c), sin(.4*c)) for c in range(channels)]
    out = []
    for _ in range(segments*bins):
        a, b = rng.gauss(0, 1), rng.gauss(0, 1)
        for u, v in phase:
            out += [a*u-b*v+rng.gauss(0, .5), a*v+b*u+rng.gauss(0, .5)]
    return out


def reference(values, segments, bins, channels):
    """S_ij = mean of X_i conj(X_j), each sum correctly rounded."""
    out = []
    width = 2*channels
    for f in range(bins):
        rows = [values[(s*bins+f)*width:(s*bins+f+1)*width] for s in range(segments)]
        for i in range(0, width, 2):
            for j in range(0, width, 2):
                out.append(fsum(t for r in rows for t in (r[i]*r[j], r[i+1]*r[j+1]))/segments)
                out.append(fsum(t for r in rows for t in (r[i+1]*r[j], -r[i]*r[j+1]))/segments)
    return out


def _reduce(program, source, target, shape, workers, batch):
    done = subprocess.run(
        [str(program), str(source), str(target),
         *(str(shape[k]) for k in ("segments", "bins", "channels")), str(workers), str(batch)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if done.returncode:
        raise RuntimeError("csd_evidence failed: "+done.stderr.strip())
    return json.loads(done.stdout)


def _binding(raw, shape, workers, batch):
    from gw_rust_native import CsdReducer
    size = shape["bins"]*shape["channels"]*16
    reducer = CsdReducer(shape["segments"], shape["bins"], shape["channels"], workers, 2**26)
    for start in range(0, shape["segments"], batch):
        chunk = raw[start*size:(start+batch)*size]
        reducer.add_batch(chunk, len(chunk)//size, len(chunk))
    return reducer.finish()


def write(directory, seed=20270101, program=PROGRAM, python_binding=False):
    """Write into a new directory; an existing one is never modified."""
    if python_binding:
        import gw_rust_native  # noqa: F401  (fail before writing anything)
    if not Path(program).is_file():
        raise FileNotFoundError("build the csd_evidence example first: "+str(program))
    directory = Path(directory)
    directory.mkdir(parents=True)
    values = fixture(seed, **ACCURACY)
    raw = _bytes(values)
    source, target = directory/"coefficients.c128", directory/"csd.c128"
    source.write_bytes(raw)
    outputs = []
    for workers in WORKERS:
        for batch in BATCHES:
            _reduce(program, source, target, ACCURACY, workers, batch)
            outputs.append(target.read_bytes())
    first = outputs[0]
    target.write_bytes(first)
    native = _values(first)
    exact = reference(values, **ACCURACY)
    n, bins = ACCURACY["channels"], ACCURACY["bins"]

    def entry(f, i, j):
        k = 2*((f*n+i)*n+j)
        return native[k], native[k+1]

    # Scale every entry by sqrt(S_ii S_jj).
    error = 0.
    for f in range(bins):
        for i in range(n):
            for j in range(n):
                k = 2*((f*n+i)*n+j)
                scale = sqrt(exact[2*((f*n+i)*n+i)]*exact[2*((f*n+j)*n+j)])
                error = max(error, abs(native[k]-exact[k])/scale, abs(native[k+1]-exact[k+1])/scale)
    checks = {
        "reference_relative_error": (error, 1e-15),
        "partition_mismatches": (sum(o != first for o in outputs), 0),
        "hermitian_mismatches": (sum(
            entry(f, i, j) != (entry(f, j, i)[0], -entry(f, j, i)[1])
            for f in range(bins) for i in range(n) for j in range(n)), 0),
    }
    if python_binding:
        checks["python_binding_mismatches"] = (sum(
            _binding(raw, ACCURACY, w, b) != first for w in WORKERS for b in BATCHES), 0)

    # Larger input for timing and memory; removed after use.
    large, result = directory/"benchmark.c128", directory/"benchmark-csd.c128"
    large.write_bytes(_bytes(fixture(seed, **BENCHMARK)))
    runs, digests = [], set()
    for workers, batch in BENCHMARK_RUNS:
        samples = [_reduce(program, large, result, BENCHMARK, workers, batch) for _ in range(REPEAT)]
        digests.add(hashlib.sha256(result.read_bytes()).hexdigest())
        seconds = sorted(s["reduction_seconds"] for s in samples)
        runs.append({"workers": workers, "batch_segments": batch, "repeat": REPEAT,
                     "minimum_seconds": seconds[0], "median_seconds": seconds[REPEAT//2],
                     "peak_resident_bytes": max(s["peak_resident_bytes"] for s in samples),
                     "input_batch_bytes": samples[0]["input_batch_bytes"],
                     "working_bytes": samples[0]["working_bytes"]})
    input_bytes = large.stat().st_size
    large.unlink()
    result.unlink()
    checks["benchmark_partition_mismatches"] = (len(digests)-1, 0)
    # Streaming: a small batch must save most of the input size in peak memory.
    saved = runs[-1]["peak_resident_bytes"]-runs[0]["peak_resident_bytes"]
    checks["unstreamed_input_fraction"] = (round(1-saved/input_bytes, 2), .25)
    (directory/"benchmark.json").write_text(json.dumps(
        {"shape": BENCHMARK, "input_bytes": input_bytes, "runs": runs},
        indent=2, sort_keys=True)+"\n", encoding="ascii")

    configuration = {"seed": seed, "accuracy": ACCURACY, "workers": WORKERS, "batches": BATCHES,
                     "benchmark": BENCHMARK, "python_binding": python_binding}
    evidence = {
        "schema": SCHEMA, "qualification": "numerical fixture", "configuration": configuration,
        "configuration_sha256": hashlib.sha256(
            json.dumps(configuration, sort_keys=True).encode()).hexdigest(),
        "environment": {
            "machine": platform.machine(), "python": platform.python_version(),
            "rustc": subprocess.run(["rustc", "--version"], stdout=subprocess.PIPE, check=True,
                                    universal_newlines=True).stdout.strip()},
        "checks": {name: {"value": value, "limit": limit, "passed": bool(value <= limit)}
                   for name, (value, limit) in checks.items()},
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, target)},
    }
    evidence["passed"] = all(c["passed"] for c in evidence["checks"].values())
    (directory/"evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True)+"\n", encoding="ascii")
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--program", type=Path, default=PROGRAM)
    parser.add_argument("--python-binding", action="store_true")
    args = parser.parse_args(argv)
    evidence = write(args.directory, args.seed, args.program, args.python_binding)
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
