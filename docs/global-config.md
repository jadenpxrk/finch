# Finch Global Config

Finch exposes a process-wide global configuration (`GlobalConfigData`) that is best initialized once early in the process. It controls default query/optimize parallelism, planner heuristics, and logging/durability behavior.

## Threading model

- `query_thread_count` and `optimize_thread_count` configure Finch-owned Rayon thread pools (query + optimize).
- Finch does not depend on Rayon's global thread pool, so these thread counts are honored even if other crates initialize Rayon first.
- Initialize Finch global config once early (before issuing queries/optimize/DDL) so the configured thread counts are applied.

## Python

```py
import finch

finch.init(
    query_threads=8,
    optimize_threads=8,
    invert_to_forward_scan_ratio=0.9,
    brute_force_by_keys_ratio=0.1,
    log_type=finch.LogType.FILE,
    log_dir="./logs",
    log_basename="finch.log",
    wal_flush_every_docs=1,
    wal_fsync_every_docs=0,
)
```

## Node

```ts
import { initGlobalConfig } from "@finch/finch";

initGlobalConfig({
  queryThreadCount: 8,
  optimizeThreadCount: 8,
  invertToForwardScanRatio: 0.9,
  bruteForceByKeysRatio: 0.1,
  logToFile: true,
  logDir: "./logs",
  logBasename: "finch.log",
  walFlushEveryDocs: 1,
  walFsyncEveryDocs: 0,
});
```

## WAL knobs

- `wal_flush_every_docs`: Flushes buffered WAL records to the OS every N docs (`0` disables).
- `wal_fsync_every_docs`: Calls `sync_data` every N docs (`0` disables). Enabling this improves crash-durability but can reduce throughput.

## Memory limit

- `memory_limit_bytes` is an advisory soft budget and must be at least 100 MiB; `0` is invalid.
