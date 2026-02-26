# Finch

Finch is a Rust reimplementation of zvec-style vector search + filtering + durability semantics.

Finch also ships an optional Python compatibility shim so existing code can do `import zvec`
and transparently use Finch (without depending on upstream zvec).

For compatibility with some upstream-internal imports, Finch also provides a small `_zvec` shim
module (e.g. `from _zvec.param import _VectorQuery`).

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
