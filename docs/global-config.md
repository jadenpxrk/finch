# Finch Global Config (zvec-parity)

Finch exposes a process-wide global configuration (`GlobalConfigData`) that is best initialized once early in the process. It controls default query/optimize parallelism, planner heuristics, and logging/durability behavior.

## Python

```py
import finch

finch.init_global_config(
    query_thread_count=8,
    optimize_thread_count=8,
    invert_to_forward_scan_ratio=0.9,
    brute_force_by_keys_ratio=0.1,
    log_to_file=True,
    log_dir="./logs",
    log_basename="finch.log",
    wal_flush_every_docs=1,
    wal_fsync_every_docs=0,
)
```

## Node

```ts
import { initGlobalConfig } from "finch";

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

