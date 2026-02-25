# Finch ↔ VectorDBBench

Finch is intended to be “zvec in Rust”, but **it does not depend on zvec**. The recommended way to benchmark Finch is via the Finch backend in the local `VectorDBBench/` checkout.

## Prereqs

- Rust toolchain (stable)
- Python 3.11+
- `maturin` available in the Python environment you’ll use for benchmarks
- `numpy` + `polars` (used by VectorDBBench and Finch smoke dataset generator)

## Build/install Finch Python bindings

From the Finch repo:

```bash
cd finch/finch-py
python -m maturin develop
```

## Run a Finch-only smoke benchmark (offline)

From the VectorDBBench repo:

```bash
python run_finch_bench.py --smoke --index hnsw
```

This generates a tiny local dataset and runs load + index build + search without downloading any public datasets.

Note: Finch’s VectorDBBench client declares the requested index params in the collection schema up front (zvec-style),
so `optimize()` is the primary “build/compact” step. If you change index type/params between runs, use `--path` to
separate runs or delete the old collection directory.

### HNSW build speed tuning (optional)

Finch’s pure-Rust HNSW builder can be slow for very high-dimensional embeddings (e.g. 1536).
You can trade index quality for build speed by reducing the dimension-prefix used during
HNSW neighbor selection heuristics:

```bash
export FINCH_HNSW_HEURISTIC_DIM=64
```

Default behavior uses `min(dim, 128)` (highest quality).

## Validate VectorDBBench integration (optional)

From `VectorDBBench/`:

```bash
python -m unittest tests.test_finch_zvec_conformance -q
```

This does not require upstream zvec; it’s a deterministic “zvec-semantics conformance” check for the Finch VectorDBBench client + SQL filter handling across FLAT/HNSW/IVF.

## Run Finch-vs-upstream zvec parity checks (optional)

Finch ships an optional `import zvec` compatibility shim. That shim can shadow an installed upstream `zvec` package, so the parity test supports a subprocess mode that compares Finch and zvec using **two separate Python interpreters**.

From `VectorDBBench/`:

```bash
export FINCH_PYTHON="/abs/path/to/finch-venv/bin/python"
export ZVEC_PYTHON="/abs/path/to/zvec-venv/bin/python"
python -m unittest tests.test_finch_zvec_parity -q
```

## Run a larger case (requires dataset download)

```bash
python run_finch_bench.py --index hnsw --case 50k_1536
```

## Run via the VectorDBBench CLI

```bash
vectordbbench finch --path /tmp/finch_bench --db-label local
```
