# Validation

The initial native library implements checked, lazy chunk traversal. Python bindings and parallel I/O are development milestones.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- RUST-01: Build iterator-based chunk traversal, explicit buffer ownership and overflow-safe size operations.
- RUST-02: Provide validated array metadata, buffer lifetimes and error conversions. Measure copies rather than assuming zero-copy.
- RUST-03: Implement deterministic chunk execution, configurable memory budgets and backpressure.
- RUST-04: Build Linux wheels with isolated binding tests and compare Rust and Python results.
- RUST-05: Measure throughput, peak RSS, allocation count and scaling over representative datasets.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Checked native array views

The `buffer` module validates byte-strided metadata with checked integer
operations. Supported rank is 0 through 8, including scalar and empty
arrays. Types are f32, f64 and complex128 (two f64 values, real then
imaginary), with explicit little or big endian encoding. Positive
element-width-aligned strides support contiguous, transposed, padded and
read-only overlapping views. Negative strides, non-element-aligned
strides and nonempty multi-element broadcast dimensions are rejected.
Indices are checked against the shape; no pointer casts or unsafe Rust
are used. Byte decoding preserves nonfinite bit patterns; scientific
finite-value validation belongs to the consuming contract.

The caller supplies a byte budget covering logical bytes, addressed
span and the length of the supplied backing slice. Metadata is bounded
by the rank limit. The view borrows the original slice, and a compile-fail
documentation fixture checks that the view cannot outlive its owner.
This is a Rust-only contract, not yet a Python or distributed memory
adapter. Pointer identity in a test checks that contiguous and transposed
views access the original bytes; scalar decoding copies only the
element bytes. No performance or peak-RSS improvement is claimed.

The regression suite exercises contiguous/transposed/padded/empty/scalar
arrays, f32/f64/complex128 endian decoding, bounds, overflow, invalid
layout, truncated and oversized buffers. Run `cargo test --locked` in
Linux CI to execute the Rust tests and compile-fail fixture.

GitHub Actions run 52318731651 verified the nine Rust unit tests and
one compile-fail documentation test (10 passed, zero failed). The
runner compiled the crate with `cargo test --locked`. The two buffer
and native-view checkpoints are complete; Python bindings, parallel
execution and measured memory/performance benchmarks are not complete.
