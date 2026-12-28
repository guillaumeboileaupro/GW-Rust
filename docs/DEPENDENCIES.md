# Dependency contracts

No planned required GW package dependencies.

Each integration records the compatible release and shared schema version in its manifest. Package dependency constraints are added only after the referenced artifacts and their interfaces are available. Optional GPU, scheduler, model and framework adapters do not prevent basic independent installation.

The core Rust crate remains dependency-free. The separately installable
`bindings/python` extension uses PyO3 0.23.5 and maturin 1.8.7; its own
Cargo manifest and dependency lock do not add dependencies to the core.

The binding declares CPython 3.10-3.13 compatibility for PyO3 0.23.5;
Linux CI explicitly qualifies CPython 3.12. Its Cargo.lock is committed
and wheel builds use --locked. Python 3.14 is not a supported target
for this pinned version.
