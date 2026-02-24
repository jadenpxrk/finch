use serde::{Deserialize, Serialize};

const DEFAULT_MEMORY_LIMIT_RATIO: f64 = 0.8;
const MIN_MEMORY_LIMIT_BYTES: u64 = 100 * 1024 * 1024;

pub const MIN_LOG_FILE_SIZE_MB: u32 = 128;
pub const DEFAULT_LOG_FILE_SIZE_MB: u32 = 2048;
pub const DEFAULT_LOG_OVERDUE_DAYS: u32 = 7;
pub const DEFAULT_LOG_DIR: &str = "./logs";
pub const DEFAULT_LOG_BASENAME: &str = "finch.log";

pub const DEFAULT_WAL_FLUSH_EVERY_DOCS: u32 = 1;
pub const DEFAULT_WAL_FSYNC_EVERY_DOCS: u32 = 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
    Fatal = 4,
}

impl Default for LogLevel {
    fn default() -> Self {
        LogLevel::Warn
    }
}

fn read_to_string(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn detect_memory_limit_bytes() -> Option<u64> {
    // cgroup v2
    if let Some(s) = read_to_string("/sys/fs/cgroup/memory.max") {
        if s != "max" {
            if let Ok(v) = s.parse::<u64>() {
                return Some(v);
            }
        }
    }
    // cgroup v1
    if let Some(s) = read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes") {
        if let Ok(v) = s.parse::<u64>() {
            return Some(v);
        }
    }
    // /proc fallback
    if let Some(meminfo) = read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 2 && parts[1] == "kB" {
                    if let Ok(kb) = parts[0].parse::<u64>() {
                        return Some(kb.saturating_mul(1024));
                    }
                }
            }
        }
    }
    None
}

fn detect_cpu_limit() -> Option<u32> {
    // cgroup v2: "quota period" (e.g. "200000 100000"); "max" means unlimited.
    if let Some(s) = read_to_string("/sys/fs/cgroup/cpu.max") {
        let parts: Vec<&str> = s.split_whitespace().collect();
        if parts.len() >= 2 && parts[0] != "max" {
            if let (Ok(quota), Ok(period)) = (parts[0].parse::<u64>(), parts[1].parse::<u64>()) {
                if quota > 0 && period > 0 {
                    let v = (quota + period - 1) / period;
                    return Some((v as u32).max(1));
                }
            }
        }
    }
    // cgroup v1
    let quota = read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")?.parse::<i64>().ok()?;
    let period = read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us")?.parse::<i64>().ok()?;
    if quota > 0 && period > 0 {
        let v = ((quota as u64) + (period as u64) - 1) / (period as u64);
        return Some((v as u32).max(1));
    }
    None
}

/// zvec-parity global configuration data.
///
/// Finch uses these values as process-wide defaults. Most knobs can also be
/// overridden per-operation via options structs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalConfigData {
    /// Soft memory budget in bytes (currently advisory; 0 means "unlimited").
    pub memory_limit_bytes: u64,

    /// Log level (used only when `RUST_LOG` is not set).
    pub log_level: LogLevel,
    /// Whether to log to a rotating file under `log_dir`.
    pub log_to_file: bool,
    /// Log directory (used when `log_to_file=true`).
    pub log_dir: String,
    /// Base log filename (used when `log_to_file=true`).
    pub log_basename: String,
    /// Rotate log when the active file exceeds this size (MB).
    pub log_file_size_mb: u32,
    /// Remove rotated logs older than this many days.
    pub log_overdue_days: u32,

    /// Default query parallelism (Rayon global thread-pool size).
    pub query_thread_count: u32,

    /// Planner heuristic: convert invert range lookups to forward scan when
    /// the estimated match ratio is high.
    ///
    /// Used as a threshold in [0,1]. Larger => keep invert more often.
    pub invert_to_forward_scan_ratio: f32,

    /// Planner heuristic: when an inverted allowlist is very small, run
    /// brute-force only over those doc IDs.
    ///
    /// Used as a threshold in [0,1]. Larger => use bf-by-keys more often.
    pub brute_force_by_keys_ratio: f32,

    /// Default optimize (compaction) parallelism.
    pub optimize_thread_count: u32,

    /// WAL: flush buffered records to the OS every N docs (0 disables flushing).
    ///
    /// Note: this controls userspace buffering. It does not guarantee durability
    /// unless paired with `wal_fsync_every_docs`.
    pub wal_flush_every_docs: u32,

    /// WAL: fsync (`sync_data`) every N docs (0 disables fsync).
    ///
    /// Larger values improve throughput but can lose recent writes on crash.
    pub wal_fsync_every_docs: u32,
}

impl Default for GlobalConfigData {
    fn default() -> Self {
        let n = detect_cpu_limit().unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(4)
                .max(1)
        });

        let memory_limit_bytes = detect_memory_limit_bytes()
            .map(|v| ((v as f64) * DEFAULT_MEMORY_LIMIT_RATIO) as u64)
            .filter(|v| *v >= MIN_MEMORY_LIMIT_BYTES)
            .unwrap_or(0);
        GlobalConfigData {
            memory_limit_bytes,
            log_level: LogLevel::Warn,
            log_to_file: false,
            log_dir: DEFAULT_LOG_DIR.to_string(),
            log_basename: DEFAULT_LOG_BASENAME.to_string(),
            log_file_size_mb: DEFAULT_LOG_FILE_SIZE_MB,
            log_overdue_days: DEFAULT_LOG_OVERDUE_DAYS,
            query_thread_count: n,
            invert_to_forward_scan_ratio: 0.9,
            brute_force_by_keys_ratio: 0.1,
            optimize_thread_count: n,
            wal_flush_every_docs: DEFAULT_WAL_FLUSH_EVERY_DOCS,
            wal_fsync_every_docs: DEFAULT_WAL_FSYNC_EVERY_DOCS,
        }
    }
}
