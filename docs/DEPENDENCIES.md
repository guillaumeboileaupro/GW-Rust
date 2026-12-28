# Dependency contracts

No planned required GW package dependencies.

Each integration records the compatible release and shared schema version in its manifest. Package dependency constraints are added only after the referenced artifacts and their interfaces are available. Optional GPU, scheduler, model and framework adapters do not prevent basic independent installation.

The core Rust crate remains dependency-free. The separately installable
`bindings/python` extension uses PyO3 0.23.5 and maturin 1.8.7; its own
Cargo manifest and dependency lock do not add dependencies to the core.
