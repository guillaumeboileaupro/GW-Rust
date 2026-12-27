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

Rust and PyO3. CPU execution is the reference path when applicable. Accelerator and distributed execution are tested independently when implemented. Lightweight fixtures support independent development and avoid unnecessary runtime coupling.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.
