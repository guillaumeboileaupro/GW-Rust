# SPDX-License-Identifier: GPL-3.0-only
"""Build the csd_evidence example in release mode before running these tests."""
import cmath
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = Path(os.environ.get("CARGO_TARGET_DIR", ROOT/"target"))/"release/examples/csd_evidence"


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.module = runpy.run_path(str(ROOT/"scripts/notebook_evidence.py"))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name, **options):
        return self.module["write"](self.root/name, program=PROGRAM, **options)

    def test_command_files_and_determinism(self):
        out = self.root/"a"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(self.module["main"]([str(out), "--program", str(PROGRAM)]), 0)
        evidence = json.loads((out/"evidence.json").read_text())
        self.assertEqual(json.loads(stdout.getvalue()), evidence)
        self.assertEqual({p.name for p in out.iterdir()},
                         {"evidence.json", "benchmark.json", "coefficients.c128", "csd.c128"})
        for name, digest in evidence["files_sha256"].items():
            self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
        self.assertEqual(self.write("b")["files_sha256"], evidence["files_sha256"])
        self.assertTrue(self.write("c", seed=7)["passed"])
        with self.assertRaises(FileExistsError):
            self.write("a")

    def test_reference_convention(self):
        # S_01 = X_0 conj(X_1) for one segment.
        x, y = 1+2j, 3-1j
        out = self.module["reference"]([x.real, x.imag, y.real, y.imag], 1, 1, 2)
        self.assertTrue(cmath.isclose(complex(out[2], out[3]), x*y.conjugate()))

    def test_wrong_conjugation_and_partition_dependence_are_reported(self):
        scope = self.module["write"].__globals__
        real = scope["_reduce"]

        def conjugated(program, source, target, shape, workers, batch):
            output = real(program, source, target, shape, workers, batch)
            values = scope["_values"](target.read_bytes())
            values[1::2] = scope["array"]("d", [-v for v in values[1::2]])
            target.write_bytes(values.tobytes())
            return output

        scope["_reduce"] = conjugated
        checks = self.write("conjugated")["checks"]
        self.assertFalse(checks["reference_relative_error"]["passed"])

        def dependent(program, source, target, shape, workers, batch):
            output = real(program, source, target, shape, workers, batch)
            if workers == 4:
                raw = bytearray(target.read_bytes())
                raw[0] ^= 1
                target.write_bytes(raw)
            return output

        scope["_reduce"] = dependent
        checks = self.write("dependent")["checks"]
        self.assertFalse(checks["partition_mismatches"]["passed"])
        self.assertFalse(checks["benchmark_partition_mismatches"]["passed"])

    def test_missing_program(self):
        with self.assertRaises(FileNotFoundError):
            self.module["write"](self.root/"none", program=self.root/"absent")
        self.assertFalse((self.root/"none").exists())


if __name__ == "__main__":
    unittest.main()
