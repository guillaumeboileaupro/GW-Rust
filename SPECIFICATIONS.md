# GW-Rust - Requirements

## Purpose

Reusable native Rust primitives for bounded-memory data processing, parallel execution and scientific I/O.

## Deliverables

Rust crates and Python bindings for chunk traversal, memory-aware buffers, data streaming and validated computational primitives.

## Functional requirements

### RUST-01 - Implement bounded-memory primitives

Build iterator-based chunk traversal, explicit buffer ownership and overflow-safe size operations.

### RUST-02 - Define interoperability contracts

Provide validated array metadata, buffer lifetimes and error conversions. Measure copies rather than assuming zero-copy.

### RUST-03 - Add parallel processing and streaming

Implement deterministic chunk execution, configurable memory budgets and backpressure.

### RUST-04 - Qualify PyO3 bindings

Build Linux wheels with isolated binding tests and compare Rust and Python results.

### RUST-05 - Benchmark runtime and memory

Measure throughput, peak RSS, allocation count and scaling over representative datasets.

## Quality requirements

- Inputs, units, conventions and supported parameter domains are documented.
- Invalid inputs fail explicitly rather than producing ambiguous results.
- Public interfaces, configuration schemas and release compatibility are tested.
- Numerical claims require reproducible reference calculations and documented tolerances.
- Performance evidence includes elapsed time, memory use, data size and numerical agreement.
- Linux releases include installation and direct-use examples.

## Operational acceptance

The [implementation sequence](DEV_PLAN.md#implementation-sequence-and-acceptance) defines concrete, independently testable checkpoints for the functional requirements. The [backlog](TODO.md#implementation-checkpoints) tracks the corresponding implementation status.
