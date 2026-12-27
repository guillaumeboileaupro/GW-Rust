---
name: gw-rust-domain-development
description: Develop and qualify GW-Rust interfaces and domain functionality.
---

# Domain development

Reusable native Rust primitives for bounded-memory data processing, parallel execution and scientific I/O.

Read SPECIFICATIONS.md and ARCHITECTURE.md. Identify the interface and fixture affected by the task, implement the smallest complete change, test valid inputs and invalid boundaries, then document numerical or resource evidence when relevant. Run the repository checks in AGENTS.md.

## Domain workflow

Own native bounded-memory processing and data interchange. Keep scientific model definitions outside this crate and expose optional Python bindings.

Use the implementation checkpoint in TODO.md and its acceptance evidence in DEV_PLAN.md. Establish a minimal independent fixture, then implement the selected capability. For computational changes, measure precision, memory and runtime on representative inputs. Keep documentation and test status synchronized.
