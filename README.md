# Finch

Finch is a Rust reimplementation of reference-style vector search + filtering + durability semantics.

## Quick start (Rust)

```bash
cargo test -p finch-db --tests
```

## Quick start (Python bindings)

```bash
cd finch-py
python -m maturin develop
python -c "import finch; print(finch.CollectionSchema)"
```

## Benchmark (VectorDBBench)

See `docs/vectordbbench.md`.

## Architecture notes

See `docs/architecture-case-study.md`.
