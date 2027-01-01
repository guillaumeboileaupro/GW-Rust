# Notebook interface

This page lists the GW-Rust interfaces that scientific notebooks can use, the evidence available for them and what remains unqualified. Notebooks call these functions; they do not reimplement them.

## Installation

GW-Rust has no published release. Pin a full commit SHA and record it with the notebook output:

```bash
git clone https://github.com/guillaumeboileaupro/GW-Rust.git && cd GW-Rust
git checkout <commit>
cargo build --locked --release --example csd_evidence
python -m pip install ./bindings/python
```

The last line is optional: it builds the PyO3 extension `gw_rust_native` 0.1.0 with maturin 1.8.7 and PyO3 0.23.5 for Python 3.10 to 3.13 on Linux. A Rust toolchain is required in both cases. The evidence script itself needs no Python package. Record the commit, `rustc --version` and, for the extension, `importlib.metadata.version("gw-rust-native")`.

## Reproducible evidence

```bash
python scripts/notebook_evidence.py results/gw-rust --seed 20270101
```

The command creates a new directory, prints the evidence and exits with status 1 if a check fails. It needs Linux, no network, about one second and less than 10 MB. Add `--python-binding` to run the installed extension as well; the command fails if the extension is missing.

| File | Content |
| --- | --- |
| `evidence.json` | Configuration, seed, compiler version, check values with limits, file digests; schema `gw-rust/csd-evidence/1` |
| `coefficients.c128` | Input: 64 segments, 16 frequencies, 3 channels, little-endian complex128 |
| `csd.c128` | Native result: 16 x 3 x 3 little-endian complex128 |
| `benchmark.json` | Shape and input size of a larger case (256 x 256 x 6), then time, peak resident memory, batch size and planned working memory for each worker count and batch size |

| Check | Limit | Meaning |
| --- | --- | --- |
| Reference relative error | 1e-15 | The native CSD equals correctly rounded sums, each entry scaled by sqrt(S_ii S_jj) |
| Partition mismatches | 0 | Results are bit-identical for 1, 2 and 4 workers and batches of 1, 5 and 64 segments |
| Hermitian mismatches | 0 | S_ij is the exact conjugate of S_ji |
| Benchmark partition mismatches | 0 | The same for the larger input |
| Unstreamed input fraction | 0.25 | Peak memory with batches of 8 segments is lower than with a single batch by at least 75% of the input size |
| Python binding mismatches | 0 | With `--python-binding`: the extension returns the same bytes |

The coefficients and the CSD are identical between runs in the same environment. Times and memory in `benchmark.json` are measurements and change between runs. They have no digest. Times cover the reduction only, not reading or writing files. 

## Supported interfaces

| Interface | Input | Output |
| --- | --- | --- |
| `gw_rust::csd::CsdReducer` (`new`, `add_batch`, `finish`) | Shape, workers and memory budget, then ordered complex128 batches (segment, frequency, channel) | Mean outer product, frequency first |
| `gw_rust_native.CsdReducer` | The same, with immutable `bytes` of exact length | `bytes`, little-endian complex128 (frequency, channel, channel) |
| `gw_rust_native.CancelToken` | None | Cancels a running `add_batch` from another thread |
| `csd_evidence INPUT OUTPUT SEGMENTS BINS CHANNELS WORKERS BATCH` | complex128 file | CSD file, and JSON with time and memory |

Conventions: S_ij = mean of X_i conj(X_j). The reducer applies no window, FFT, one-sided factor or calibration, so the result has the squared unit of the coefficients; the caller applies the spectral normalization. Nonfinite input, a wrong size, an exceeded memory budget and an incomplete reduction are errors.

In NumPy, `numpy.frombuffer(output, "<c16").reshape(bins, channels, channels)` reads the result. Converting an array with `tobytes()` copies it.

The extension also exposes likelihood, Welch-statistics and stationary-Fourier functions. They are described in [validation](VALIDATION.md) and are not covered by this command.

## Qualification status and blockers

The evidence level is **numerical fixture**. Times and memory describe small inputs on the machine that ran the command. They are not scaling results or performance targets. The coefficients are generated random numbers without detector meaning, under GPL-3.0-only; no external data are used.

| Open item | Consequence for notebooks |
| --- | --- |
| RUST-05, representative benchmarks | No throughput, scaling or allocation claim for long data or many cores |
| RUST-02, interoperability | Python input is copied to `bytes`; no zero-copy NumPy path |
| RUST-04, binding qualification | Linux only; build from source, no published wheel |
