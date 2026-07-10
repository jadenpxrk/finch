use super::*;
use crate::runner::{
    apply_extractor, canonical_slot_part, extractor_request, ingest_case, local_task_type,
    normalize_extractor_local_rule_slots, rerank_request, retain_verified_rule_bindings,
    run_bench_case_output, select_state_slots, validate_reader_support, validate_write_policy,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static BENCH_TEST_MUTEX: Mutex<()> = Mutex::new(());

fn temp_dir(name: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "finch_memory_bench_{name}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

mod adapters;
mod artifacts;
mod bindings;
mod extractor;
mod leakage;
mod official;
mod rules;
mod runner;
