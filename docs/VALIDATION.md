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
