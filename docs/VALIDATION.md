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

## Deterministic streaming CSD reduction (RUST-03.1)

The reducer accepts a declared total segment count, frequency count,
channel count, worker count and explicit working-byte budget. Ordered
complex128 input batches may use supported read-only strides and either
byte order. It scales each coefficient by 1/sqrt(total segments) and
accumulates upper-triangular complex products using compensated sums.
The diagonal is real and the lower triangle is the exact conjugate.
No implicit FFT, frequency multiplier, spectrum normalization or
calibration is applied. Floating-point overflow and nonfinite input
are rejected rather than clipped.

The budget conservatively reserves all persistent sums, final output
and per-worker channel scratch arrays. Input batches are separately
budget-checked byte views; OS thread stacks, allocator overhead and
bounded metadata are excluded from this explicit heap budget. Each
frequency belongs to one worker per batch, and every worker traverses
segments in order. There is no pending task queue; the caller provides
the next chunk only after the current chunk has completed. Cancellation
is checked at segment boundaries. Failed partial mutations poison the
accumulator, and incomplete or poisoned results cannot be published.

Tests compare against an independent direct complex reference
(absolute tolerance 2e-15 for normalized fixtures), exact Hermitian
sign and phase, bitwise serial/parallel results across unequal batches,
strided input, invalid shapes, budget limits, overflow, cancellation
and nonfinite poisoning. CI runs a release-mode 128-segment, 512-bin,
6-channel example in 8-segment batches, comparing checksums and
recording wall time and peak RSS with GNU time. The synthetic timing
does not establish an end-to-end FFT or GPU speedup.
