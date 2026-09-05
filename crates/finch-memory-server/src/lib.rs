//! Finch memory service: raw items in, maintained state out.

pub mod api;
pub mod guards;
pub mod tenant;
pub mod time;
pub mod worker;

use std::sync::atomic::{AtomicUsize, Ordering};

static WORKERS_ALIVE: AtomicUsize = AtomicUsize::new(0);

pub fn set_workers_alive(workers: usize) {
    WORKERS_ALIVE.store(workers, Ordering::Relaxed);
}

pub fn workers_alive() -> usize {
    WORKERS_ALIVE.load(Ordering::Relaxed)
}

pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as i64)
        .unwrap_or_default()
}
