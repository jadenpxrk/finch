# Finch ↔ VectorDBBench

Finch benchmarks cleanly via the VectorDBBench framework. The recommended setup is the local `VectorDBBench/` checkout with the Finch backend.

## Prereqs

- Rust toolchain (stable)
- Python 3.11+
- `maturin` available in the Python environment you'll use for benchmarks
- `numpy` + `polars` (used by VectorDBBench and Finch smoke dataset generator)

## Build/install Finch Python bindings

From the Finch repo (`finch/` in this workspace):

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip maturin
cd finch-py
python -m maturin develop --release
```

After Rust source changes, rebuild the extension before benchmarking. The local
VectorDBBench runner imports the already-installed `finch` package; it does not
detect Rust source edits automatically.

In this workspace, the default benchmark helper uses Finch's repo venv:

```bash
cd finch-py
VIRTUAL_ENV="$(pwd)/../.venv" \
  ../.venv/bin/python -m maturin develop -q --release
```

For local machine-vs-machine comparisons on x86_64, you can also build with
`RUSTFLAGS="-C target-cpu=native"` so Rust emits code tuned for the host CPU.
That is appropriate for local benchmarks, but not for portable artifacts.

## Run a Finch-only smoke benchmark (offline)

From the VectorDBBench repo:

```bash
python run_finch_bench.py --smoke --index hnsw
```

This generates a tiny local dataset and runs load + index build + search without downloading any public datasets.

Note: Finch's VectorDBBench client declares the requested index params in the collection schema up front,
so `optimize()` is the primary "build/compact" step. If you change index type/params between runs, use `--path` to
separate runs or delete the old collection directory.

### HNSW build speed tuning (optional)

Finch's pure-Rust HNSW builder can be slow for very high-dimensional embeddings (e.g. 1536).
You can trade index quality for build speed by reducing the dimension-prefix used during
HNSW neighbor selection heuristics:

```bash
export FINCH_HNSW_HEURISTIC_DIM=64
```

Default behavior uses `min(dim, 128)` (highest quality).

## Validate VectorDBBench integration (optional)

From `VectorDBBench/`:

```bash
python -m unittest tests.test_finch_conformance -q
```

This is a deterministic conformance check for the Finch VectorDBBench client and SQL filter handling across FLAT/HNSW/IVF. It does not require any external database.

Note: Finch's GitHub CI runs this conformance suite against a **pinned** upstream VectorDBBench revision to keep CI deterministic. If you run against a newer VectorDBBench checkout locally, update the pin intentionally once conformance is confirmed.

## Run cross-database parity checks (optional)

The parity test compares two separate Finch-compatible database instances using **two separate Python interpreters** when you have both installed.

From `VectorDBBench/`:

```bash
export FINCH_PYTHON="/abs/path/to/finch-venv/bin/python"
export REFERENCE_PYTHON="/abs/path/to/other-venv/bin/python"
python -m unittest tests.test_finch_parity -q
```

## Run a larger case (requires dataset download)

```bash
python run_finch_bench.py --index hnsw --case 50k_1536
```

From the Finch repo, the checked-in helper runs the same default case against
the sibling `VectorDBBench/` checkout:

```bash
./autoresearch.sh
```

Useful overrides:

```bash
FINCH_VDB_CASE=1m_768 FINCH_VDB_PATH=.finch_bench/1m_768_hnsw ./autoresearch.sh
FINCH_VDB_INDEX=flat ./autoresearch.sh
```

## Run via the VectorDBBench CLI

The `vectordbbench` command is available when VectorDBBench is installed into the
active Python environment. For a local checkout, run `python -m pip install -e .`
from `VectorDBBench/` first.

```bash
vectordbbench finch --path /tmp/finch_bench --db-label local
```
