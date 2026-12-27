# GW-Rust - Development plan

## 1. RUST-01 - Implement bounded-memory primitives

Build iterator-based chunk traversal, explicit buffer ownership and overflow-safe size operations.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 2. RUST-02 - Define interoperability contracts

Provide validated array metadata, buffer lifetimes and error conversions. Measure copies rather than assuming zero-copy.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 3. RUST-03 - Add parallel processing and streaming

Implement deterministic chunk execution, configurable memory budgets and backpressure.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 4. RUST-04 - Qualify PyO3 bindings

Build Linux wheels with isolated binding tests and compare Rust and Python results.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 5. RUST-05 - Benchmark runtime and memory

Measure throughput, peak RSS, allocation count and scaling over representative datasets.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## Release sequence

1. Qualify the initial interface and independent synthetic fixtures.
2. Implement the domain-specific functionality and compare against documented references.
3. Integrate compatible dependency releases with contract tests.
4. Qualify Linux distribution artifacts and document limitations.

## Implementation sequence and acceptance

Own native bounded-memory processing and data interchange. Keep scientific model definitions outside this crate and expose optional Python bindings.

Start with contracts and independently runnable synthetic fixtures. Implement model families in isolation; integrate only compatible interfaces. Run scientific reference comparisons separately from software checks.

| Checkpoint | Parent | Work | Acceptance evidence |
| --- | --- | --- | --- |
| RUST-01.1 | RUST-01 | Implement chunk and buffer contracts | Validate shape/stride arithmetic with checked integer operations; enforce byte budgets and test empty, truncated and oversized buffers. |
| RUST-02.1 | RUST-02 | Define native data views | Specify dtype, byte order, strides and ownership; test contiguous and strided arrays and invalidate unsupported layouts explicitly. |
| RUST-03.1 | RUST-03 | Develop deterministic parallel reductions | Specify ordering, cancellation, backpressure and per-worker memory limits; compare CPU serial and parallel paths for accuracy and peak RSS. |
| RUST-04.1 | RUST-04 | Qualify PyO3 lifetime and error behavior | Test ownership and borrowing, writable versus read-only input, GIL boundaries, error mapping and wheel import on Linux. |

Record the exact test command, input/model versions, expected quantities and tolerance rationale in the validation documentation. Mark a checkpoint complete only when its required evidence exists.
