# GW-Rust

Reusable native Rust primitives for bounded-memory data processing, parallel execution and scientific I/O.

## Scope

Rust crates and Python bindings for chunk traversal, memory-aware buffers, data streaming and validated computational primitives.

## Development status

The initial native library implements checked, lazy chunk traversal. Python bindings and parallel I/O are development milestones.

## Technology

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Own independent reusable Rust CPU kernels, deterministic parallelism, bounded allocation and PyO3 adapters; avoid detector equations in generic kernels. Use GW-Constants only for genuine physical values.

## Dependencies

No required GW package dependencies are planned.

## Development

```bash
cargo test --locked
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)
- [Notebook interface](docs/NOTEBOOK_INTERFACE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).

### Checked native buffers

The `buffer` module provides read-only, lifetime-bound views over byte
slices with explicit dtype, byte order, shape and byte strides. Both
logical size and physical span are checked against the caller's byte
budget before access, with no copy of array data.

```rust
use gw_rust::buffer::{ArrayLayout, ByteOrder, ByteView, DType, Scalar};

let bytes = 2.5_f64.to_le_bytes();
let layout = ArrayLayout::new(&[1], &[8], DType::F64,
    ByteOrder::LittleEndian, 8).unwrap();
let view = ByteView::new(&bytes, layout, 8).unwrap();
assert_eq!(view.read(&[0]).unwrap(), Scalar::F64(2.5));
```

Supported types are f32, f64 and complex128 (real then imaginary f64).
See [validation](docs/VALIDATION.md) for supported layouts and constraints.

### Streaming complex spectral reduction

`csd::CsdReducer` consumes ordered batches of complex128 Fourier
coefficients (segment, frequency, channel). It produces the Hermitian
mean outer product with S_ij=E[X_i conj(X_j)], frequency-major. Input
normalization, FFT, windowing and one-sided weights remain the caller's
responsibility. The reducer retains compensated sums, not the complete
input cube. Fixed per-frequency summation order gives bitwise agreement
across worker counts and batch partitions on the same build/platform.

See [validation](docs/VALIDATION.md) for the numerical, memory and
cancellation contracts. Run the release-mode fixture with
`cargo run --locked --release --example csd_bench -- 4`.

### Optional Python extension

Build the isolated PyO3 Linux wheel from `bindings/python` with maturin.
The native `CsdReducer` accepts immutable, exactly sized little-endian
complex128 bytes. It releases the GIL during native reduction; a
separate `CancelToken` permits cooperative cancellation from another
Python thread. The numeric working budget includes the final Python
output buffer. NumPy conversion may require a copy and is not claimed
to be zero-copy.
