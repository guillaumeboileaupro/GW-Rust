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

## Python extension boundary (RUST-04.1)

The independent maturin extension accepts only immutable CPython bytes
containing dense little-endian complex128 coefficients in segment,
frequency, channel order. The original Python object is borrowed during
the synchronous call; the Rust reducer retains only accumulated state.
Mutable bytearray and memoryview objects are rejected. Numerical errors
map to ValueError, checked size overflow to OverflowError, exhausted
byte budget or fallible allocation to MemoryError and cancellation or
invalid lifecycle to RuntimeError. The Python output buffer is reserved
in addition to the native working-byte requirement; Python object
headers, allocator overhead and OS thread stacks are excluded.
The GIL is released while Rust reduces the input and finalizes results.
The independent cancellation token owns an atomic Rust flag. Tests build
and import a Linux wheel, compare against direct Python complex products,
exercise deterministic chunking, ownership, error mapping and cancellation
by a Python thread. A generic writable NumPy buffer adapter is not provided.

Native validation run 52344806395 passed 14 unit tests and one
compile-fail documentation test. Release-mode reference measurement:

| Workers | Wall time (s, includes batch generation) | Peak RSS (KiB) | Planned core working bytes |
| --- | ---: | ---: | ---: |
| 1 | 0.017874 | 3464 | 884832 |
| 4 | 0.020083 | 3688 | 885120 |

Input batch size is 393216 bytes in both cases. Both runs produced
checksum abf513d09673b8fe. The four-worker path is slower for this
small fixture; repeated thread setup and workload size are plausible
contributors, not isolated causal measurements. Larger workloads,
persistent worker reuse, FFT throughput and end-to-end memory must
be benchmarked independently.

Binding qualification run 52345646363 built and installed
`gw_rust_native-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl` using
the committed Cargo.lock. All four Python boundary tests passed.
The native job also passed its 14 unit tests and one compile-fail
documentation test. RUST-03.1 and RUST-04.1 are complete for the
declared contracts. CPython 3.14 was rejected by the pinned PyO3
version; CI explicitly uses 3.12, with no forward-compatibility
override. Other interpreters, a direct writable or read-only NumPy
array adapter, and public wheel distribution are not qualified here.

## Gradient and Fisher matrix of the complex likelihood (RUST-03.3b)

`score_fisher` and its binding `complex_score_fisher` return, for independent bins with their own counts, the likelihood of `averaged_nll`, its gradient and the Fisher matrix for any number of real parameters. The caller supplies the model and its Hermitian derivatives; the kernel knows no detector, source or unit.

- **Values.** The likelihood agrees with `averaged_nll` within 1e-13, the gradient with its finite differences, and the Fisher matrix with its curvature when the data equal the model. The binding test recomputes gradient and Fisher matrix in pure Python through explicit inverses.
- **Determinism.** Sums use at most 64 fixed blocks, so results are bit-identical for any worker count.
- **Small units.** Each bin is scaled by a power of two, without rounding. Spectra near 1e-45 give the same gradient and Fisher matrix.
- **Refusals.** Non-Hermitian, nonfinite or non-positive input, zero counts, wrong sizes and an exceeded byte budget are errors. The first bad bin decides the error. Singular observed spectra are accepted, as in `averaged_nll`. A variance without a representable inverse, below about 1e-308, is refused.
- **Memory.** The binding reads the input bytes in place. Its budget covers partial sums, whitened matrices and the returned buffers, not the caller's input, the Python objects or thread stacks.

Time of one call from Python, checks and conversion included, best of 400 on an Intel i7-10850H in use by other programs, 2 January 2027. Data: 780 bins from LISA-Classical, which are not stored here.

| Parameters | NumPy, whitened matrices | 1 worker | 2 workers | 4 workers |
| --- | --- | --- | --- | --- |
| 4 | 2.6 ms | 0.65 ms | 0.39 ms | 0.26 ms |
| 13 | 5.3 ms | 1.81 ms | 1.03 ms | 0.61 ms |

`cargo run --release --example score_fisher_bench -- 780 4 1` times the kernel alone on synthetic bins.

Not covered: real endpoint bins, other channel numbers, peak memory and larger inputs.
