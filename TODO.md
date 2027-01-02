# GW-Rust - Backlog

- [ ] **RUST-01 - Implement bounded-memory primitives**: Build iterator-based chunk traversal, explicit buffer ownership and overflow-safe size operations.
- [ ] **RUST-02 - Define interoperability contracts**: Provide validated array metadata, buffer lifetimes and error conversions. Measure copies rather than assuming zero-copy.
- [ ] **RUST-03 - Add parallel processing and streaming**: Implement deterministic chunk execution, configurable memory budgets and backpressure.
- [ ] **RUST-04 - Qualify PyO3 bindings**: Build Linux wheels with isolated binding tests and compare Rust and Python results.
- [ ] **RUST-05 - Benchmark runtime and memory**: Measure throughput, peak RSS, allocation count and scaling over representative datasets.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [x] **RUST-01.1 - Implement chunk and buffer contracts**: Validate shape/stride arithmetic with checked integer operations; enforce byte budgets and test empty, truncated and oversized buffers.
- [x] **RUST-02.1 - Define native data views**: Specify dtype, byte order, strides and ownership; test contiguous and strided arrays and invalidate unsupported layouts explicitly.
- [x] **RUST-03.1 - Develop deterministic parallel reductions**: Specify ordering, cancellation, backpressure and per-worker memory limits; compare CPU serial and parallel paths for accuracy and peak RSS.
- [x] **RUST-04.1 - Qualify PyO3 lifetime and error behavior**: Test ownership and borrowing, writable versus read-only input, GIL boundaries, error mapping and wheel import on Linux.

## Native array view implementation

- RUST-01.1 / RUST-02.1: Added checked read-only byte-strided array
  metadata and borrowed views with explicit dtype/byte order and byte
  budgets. Tests cover contiguous, transposed, padded and invalid
  layouts, arithmetic overflow and backing-buffer limits. Ownership
  uses Rust lifetimes; Python binding behavior remains separate.

- CI verification: nine unit tests and one compile-fail documentation test passed using `cargo test --locked`. The PyO3 and performance checkpoints remain open.

- RUST-03.1: Added a streaming compensated complex outer-product
  reduction with ordered batches, fixed per-frequency summation,
  per-worker scratch, explicit budget and cooperative cancellation.
  CI compares independent numerical fixtures and serial/parallel
  release-mode checksums, timings and peak RSS.

- RUST-04.1: Added an isolated PyO3 extension for immutable dense
  complex128 bytes, GIL-free reduction, explicit cancellation and
  mapped Python errors. The Linux wheel CI exercises the boundary.
  Direct NumPy buffer borrowing and portable distribution remain
  separate qualification work.

- CI verification: RUST-03.1 and RUST-04.1 are complete for the declared CSD and immutable-bytes contracts. Linux CPython 3.12 wheel tests and native reference checks passed. Direct NumPy borrowing, other Python versions, GPU, and measured scaling remain open.

## Observation and spectral qualification checkpoints

- [ ] Compare native periodogram/CSD kernels against the independent direct DFT fixtures for odd/even lengths, tiny strain and fractional-frequency amplitudes, endpoint weighting, complex phase and window normalization. Preserve observable metadata in the Python layer.
- [ ] Measure peak RSS and allocation counts for a few short multi-channel records before increasing chunk sizes; verify determinism and budget rejection rather than assuming zero copy.

## Next integrated scientific milestones (2026-12-29)

- [ ] **RUST-03.2**: Profile the new retarded moving-arm plane-wave response and future sky quadrature workload; only move measured bottlenecks to Rust. Preserve complex phase, noncommutative prefix order, near-collinear sinc behavior and finite support, with deterministic reductions across chunk boundaries.
- [ ] **RUST-05.1**: Benchmark NumPy vs native reduction with explicit peak RSS, copy bytes and allocation accounting on the actual bounded LISA/ET spectral record sizes; compare a high-precision reference and reject plans exceeding the declared budget before allocation.

## Native-first architecture correction

- [ ] **Native production gate**: Own independent reusable Rust CPU kernels, deterministic parallelism, bounded allocation and PyO3 adapters; avoid detector equations in generic kernels. Use GW-Constants only for genuine physical values. Record owned native API, shared data schema, independent scientific parity, Linux build, parallel CPU and bounded-memory measurements. Qualify CUDA/ROCm and distributed execution by workload; do not close this gate on documentation or Python-only tests.
- [ ] **Constants and configuration gate**: Audit all physical literals and consume versioned GW-Constants where applicable; retain explicit configuration, reference fixtures and historical parameter sets; test unit and binary64 parity.

- [ ] **RUST-03.3 - Generic three-channel complex Gaussian likelihood**: Standalone normalized Cholesky sufficient-statistic likelihood and parallel two-amplitude affine covariance scan; no detector assumptions or private model code. Validate singular empirical PSD, strict model PD, complex phase, physical-scale invariance, independent coefficient oracle, bitwise worker determinism, exact output and binding copy budgets. Compare measured resources and expose explicit little-endian immutable complex128 PyO3 inputs. Connect LISA/ET inference adapters with independent-count provenance before claiming production qualification.

- [x] **RUST-03.3a - Complex likelihood kernel and binding parity**: [PR #5](https://github.com/guillaumeboileaupro/GW-Rust/pull/5), [CI 52472758631](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52472758631). 16 Rust tests, one doctest, seven binding tests passed; analytic complex block, tiny physical scale, singular observations, invalid models, deterministic affine grid and byte budget. [GW-Core #5](https://github.com/guillaumeboileaupro/GW-Core/pull/5) pins the kernel and qualifies the shared admission/adapter on a controlled fixture. RUST-03.3 remains open for measured resources on representative data and end-to-end inference qualification.

- [x] **RUST-03.3b - Gradient and Fisher matrix**: Likelihood, gradient and Fisher matrix for any number of real parameters and one count per bin, with PyO3 binding. See [validation](docs/VALIDATION.md#gradient-and-fisher-matrix-of-the-complex-likelihood-rust-033b). RUST-03.3 remains open.

- [x] **RUST-03.4 - White Gaussian Welch power covariance**: Exact finite segment-count and real-signal covariance/pseudo-covariance, rectangular/periodic Hann and arbitrary overlap, selected FFT bins including endpoints. Bounded numeric storage and DFT term budget, independent full coefficient-matrix reference. No effective independent-observation substitution; colored/nonstationary covariance, representative-scale performance and approximate likelihood qualification remain open.

Evidence: [CI 52483556420](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52483556420) passed native tests and nine Python binding tests including independent direct full coefficient-vector oracle for odd/even FFTs, Hann/boxcar, zero/half/high overlap, real endpoints and checked budgets. This is exact only under real iid Gaussian white samples without detrending. Colored/noise dependent effective likelihood and representative-scale throughput remain open.

- [x] **RUST-03.5 - Finite colored stationary real Fourier covariance and joint likelihood**: Validate complete finite real Toeplitz lag model via Levinson innovations; exact real/imag coefficient operator including endpoints, window and mean detrending; compute block-Toeplitz segment covariance and averaged power moments, full real Gaussian Cholesky NLL without inverse or jitter. Bound memory and work, test independent dense projection, physical scales, overlap-induced singularity and invalid lag sequences. Single real channel and bounded selected records only; multichannel complex cross-lag structure, nonstationarity and representative-scale solver work remain open.

Evidence: [PR #9](https://github.com/guillaumeboileaupro/GW-Rust/pull/9), [CI 52486268246](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52486268246), 21 native tests, one doctest and 12 PyO3 binding tests passed. The finite covariance and likelihood are qualified for bounded single real-channel selections by independent dense projection and normalized Gaussian-density checks. Representative-scale solver performance, multichannel and nonstationary models remain open.

- [x] **RUST-03.6 - Oriented multichannel stationary Fourier covariance**: Extend the finite real coefficient operator to interleaved channels, preserve asymmetric positive cross lags and exact cross-channel/segment phase, validate the full normalized finite sample block-Toeplitz model, and equilibrate the joint real Gaussian density by coordinate scale. Verify native and binding dense oracles, independent phase/sign fixtures, invalid lags, numerical budgets and disparate variances. First implementation is bounded dense sample-factor validation and bounded selected-coordinate Cholesky; structured solvers, nonstationarity and representative-size performance remain open.

Evidence: [PR #11](https://github.com/guillaumeboileaupro/GW-Rust/pull/11), [CI 52541360145](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52541360145), 23 native tests, one doctest and 15 PyO3 tests passed. Directed lag sign, interleaved projection, scale-equilibrated absolute density, full finite block-Toeplitz model admission and fail-closed budgets are covered. Dense finite sample Cholesky remains quadratic storage and cubic work; no large-scale performance or mission-specific physical qualification is claimed.

- [x] **RUST-03.7 - Structured finite block-Toeplitz Gaussian innovations**: Replace dense sample-covariance admission with directed block innovations, retain compact segment-lag covariance output and expose exact finite Gaussian log determinant/NLL without dense matrices. Qualify against independent dense Cholesky and scalar AR(1) analytic normalization, asymmetric delayed cross lags, physical scales, redundant/invalid models and memory/work gates. Record representative bounded CPU timings and peak RSS before claiming production scaling. No circulant embedding or implicit approximation; nonstationary and faster-than-quadratic solvers remain open.

Evidence: [GW-Rust CI 52571519383](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52571519383) passed 26 Rust tests, one doctest and 18 PyO3 tests. [GW-Core CI 52572117214](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52572117214) passed all 59 tests and the independent dense projection/solve benchmarks. At 128 segments and 1,536 real coordinates, compact covariance storage was 147,456 vs 18,874,368 bytes (128x), native likelihood path 0.046019 vs 0.965528 s (21.0x), full-process peak RSS 46,500 vs 101,184 KiB, and absolute NLL discrepancy 2.474e-10. The full model-build plus NLL comparison was 0.156112 vs 1.101468 s. These are bounded synthetic stationary benchmarks, not qualified instrument-scale performance. Subquadratic solvers, numerical stability on near-singular long records, nonstationarity and GPU/parallel scaling remain open.

- [x] **RUST-03.8 - Finite nonstationary linear-response Fourier covariance**: Own explicit time-varying causal tap application and exact selected real Fourier covariance from directed finite stationary latent cross-lags. Validate full latent PD via structured innovations, use segment-local projected latent supports, retain full cross-segment covariance without stationary or periodic approximation. Preserve exact prehistory and output ordering, enforce shape/work/memory gates, compare independent dense projections, stationary identity limit and singularity rejection. Dense selected-coordinate output/NLL and integer-grid FIR response only; mission-specific response generation, subquadratic/nonstationary long-record solvers and GPU remain open.

Evidence: [PR #15](https://github.com/guillaumeboileaupro/GW-Rust/pull/15), [CI 52595747550](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52595747550) passed 28 Rust tests, one doctest and 20 PyO3 tests. The analytical varying-gain/delay covariance, independent finite dense response and projection oracle, stationary identity limit, invalid latent covariance and resource gates passed. No dense latent temporal matrix is allocated. The selected output covariance and likelihood remain dense and bounded, and the sampled real causal tap contract does not generate mission-specific response coefficients.
