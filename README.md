# GW-Rust

Reusable native Rust primitives for bounded-memory data processing, parallel execution and scientific I/O.

## Scope

Rust crates and Python bindings for chunk traversal, memory-aware buffers, data streaming and validated computational primitives.

## Development status

The initial native library implements checked, lazy chunk traversal. Python bindings and parallel I/O are development milestones.

## Technology

Rust and PyO3. Linux is the target platform. Software releases are distributed through GitHub Releases and applicable Python and Conda package channels.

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

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).
