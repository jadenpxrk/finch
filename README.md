# Finch

Finch is a Rust vector database with dense and sparse vector search, SQL-ish scalar filtering, and crash-safe durability.

## Quick start (Rust)

```bash
cargo test -p finch-db --tests
```

## Quick start (Python bindings)

```bash
cd finch-py
python -m maturin develop --release
python -c "import finch; print(finch.CollectionSchema)"
```

For local benchmarking on a specific machine, an x86_64 build can also benefit
from `RUSTFLAGS="-C target-cpu=native"` so Rust emits code tuned for that CPU.
Keep that flag for local-only builds, not portable wheels.

## Benchmark (VectorDBBench)

See `docs/vectordbbench.md`.

## Architecture notes

Start with `docs/architecture.md`, then see `docs/architecture-case-study.md` for deeper rationale.
