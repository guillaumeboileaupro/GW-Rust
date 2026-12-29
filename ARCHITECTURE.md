# GW-Rust - Architecture

## Responsibilities

Reusable native Rust primitives for bounded-memory data processing, parallel execution and scientific I/O.

Rust crates and Python bindings for chunk traversal, memory-aware buffers, data streaming and validated computational primitives.

## Component boundary

Own native bounded-memory processing and data interchange. Keep scientific model definitions outside this crate and expose optional Python bindings.

The scientific or technical implementation owns its domain contracts and exposes tested interfaces. Data formats may vary by workload but shared schema versions, units, axes and provenance remain explicit. Native implementations use stable data interfaces and are independently validated. Release dependencies are versioned only when compatible artifacts exist; the initial integration contracts do not imply that dependencies have already been released.

## Dependencies

No required GW package dependencies are planned.

```mermaid
flowchart TD
  USER[User workflow] --> API[Public or local interface]
  API --> IMPL[GW-Rust implementation]
  IMPL --> OUT[GW-Rust results and diagnostics]


```

## Execution

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Own independent reusable Rust CPU kernels, deterministic parallelism, bounded allocation and PyO3 adapters; avoid detector equations in generic kernels. Use GW-Constants only for genuine physical values.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.


## Shared physical constants

Consume [GW-Constants](https://github.com/guillaumeboileaupro/GW-Constants) at a pinned compatible catalog version when physical or detector reference values are needed. Do not introduce local duplicates. Keep explicit model parameters, actual orbits, and historical reproduction fixtures distinct from the universal catalog.
