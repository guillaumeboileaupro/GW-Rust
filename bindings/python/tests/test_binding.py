# SPDX-License-Identifier: GPL-3.0-only
import math
import struct
import sys
import threading
import unittest

from gw_rust_native import CsdReducer, CancelToken


def packed(values):
    return b"".join(struct.pack("<dd", value.real, value.imag) for value in values)


def unpacked(data):
    return [complex(r, i) for r, i in struct.iter_unpack("<dd", data)]


class NativeBindingTests(unittest.TestCase):
    def test_reference_and_batch_determinism(self):
        segments, bins, channels = 7, 5, 3
        data = [complex(math.sin(k*0.31), math.cos(k*0.17))
                for k in range(segments*bins*channels)]
        raw = packed(data)
        serial = CsdReducer(segments, bins, channels, 1, 65536)
        parallel = CsdReducer(segments, bins, channels, 4, 65536)
        serial.add_batch(raw, segments, len(raw))
        stride = bins*channels*16
        for start, count in ((0, 2), (2, 1), (3, 4)):
            chunk = raw[start*stride:(start+count)*stride]
            parallel.add_batch(chunk, count, len(chunk))
        result = serial.finish()
        self.assertEqual(result, parallel.finish())
        observed = unpacked(result)
        expected = [(sum(data[(s*bins+f)*channels+i] *
                         data[(s*bins+f)*channels+j].conjugate()
                         for s in range(segments))/segments)
                    for f in range(bins)
                    for i in range(channels)
                    for j in range(channels)]
        for actual, ref in zip(observed, expected, strict=True):
            self.assertLess(abs(actual-ref), 2e-15)

    def test_types_ownership_and_incomplete_finalize(self):
        raw = packed([1+2j,3+4j])
        reducer = CsdReducer(2, 1, 1, 1, 1024)
        with self.assertRaises(ValueError):
            reducer.finish()
        for bad in (bytearray(raw), memoryview(raw)):
            with self.assertRaises(TypeError):
                reducer.add_batch(bad, 2, len(raw))
        before = sys.getrefcount(raw)
        reducer.add_batch(raw, 2, len(raw))
        self.assertEqual(sys.getrefcount(raw), before)
        del raw
        self.assertEqual(reducer.segments_seen, 2)
        self.assertAlmostEqual(unpacked(reducer.finish())[0].real, 15.)
        with self.assertRaises(RuntimeError):
            reducer.finish()

    def test_budget_overflow_size_and_nonfinite_error_mapping(self):
        r = CsdReducer(1, 1, 1, 1, 1024)
        with self.assertRaises(MemoryError):
            CsdReducer(1, 1, 1, 1, r.working_bytes-1)
        with self.assertRaises(OverflowError):
            CsdReducer(1, sys.maxsize, 2, 1, sys.maxsize)
        with self.assertRaises(ValueError):
            r.add_batch(b"", 1, 64)
        raw = packed([1+1j])
        with self.assertRaises(MemoryError):
            r.add_batch(raw, 1, len(raw)-1)
        invalid = packed([complex(float("nan"), 0)])
        with self.assertRaises(ValueError):
            r.add_batch(invalid, 1, len(invalid))
        with self.assertRaises(RuntimeError):
            r.finish()

    def test_cancellation_and_gil_release(self):
        # The long switch interval removes Python bytecode scheduling as a
        # plausible explanation for the waiting thread executing during
        # add_batch. The worker changes only the independent atomic token.
        segments, bins, channels = 256, 256, 16
        raw = struct.pack("<dd",1.,2.)*(segments*bins*channels)
        reducer = CsdReducer(segments,bins,channels,2,16*1024*1024)
        token = CancelToken()
        ready, go, ran = threading.Event(), threading.Event(), threading.Event()

        def cancel():
            ready.set()
            go.wait()
            token.cancel()
            ran.set()

        thread = threading.Thread(target=cancel)
        previous = sys.getswitchinterval()
        thread.start()
        self.assertTrue(ready.wait(5))
        try:
            sys.setswitchinterval(60.)
            go.set()
            with self.assertRaises(RuntimeError):
                reducer.add_batch(raw,segments,len(raw),token)
            self.assertTrue(ran.is_set())
            self.assertTrue(token.cancelled)
        finally:
            sys.setswitchinterval(previous)
            go.set()
            thread.join(5)


if __name__ == "__main__":
    unittest.main()
