//! Background ingest: triage, then the L1/L2/L3 pipeline, one item in flight per tenant.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use finch_memory_bench::pipeline;

use crate::tenant::{ItemRecord, Tenants, MAX_ATTEMPTS};

const IDLE_POLL: Duration = Duration::from_millis(25);
const RETRY_BACKOFF_MS: i64 = 250;

pub fn spawn(tenants: Arc<Tenants>, workers: usize) {
    for _ in 0..workers.max(1) {
        let tenants = tenants.clone();
        tokio::spawn(async move {
            loop {
                let tenants = tenants.clone();
                let worked = tokio::task::spawn_blocking(move || drain_once(&tenants))
                    .await
                    .unwrap_or(false);
                if !worked {
                    tokio::time::sleep(IDLE_POLL).await;
                }
            }
        });
    }
}

/// A panic inside `process` must not strand the tenant's one in-flight slot; on an unwind this
/// puts the record back on the queue (or fails it) so the tenant keeps draining.
struct InFlight<'a> {
    tenant: &'a crate::tenant::Tenant,
    record: Option<ItemRecord>,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        let Some(mut record) = self.record.take() else {
            return;
        };
        let item_id = record.item.item_id.clone();
        record.error = Some("ingest panicked".to_string());
        record.status = if record.attempts >= MAX_ATTEMPTS {
            "failed".to_string()
        } else {
            record.retry_after_ms = crate::now_ms() + RETRY_BACKOFF_MS * i64::from(record.attempts);
            "queued".to_string()
        };
        tracing::error!(tenant = %self.tenant.name, item = %item_id, "ingest panicked");
        if let Err(error) = self.tenant.finish(record) {
            tracing::error!(tenant = %self.tenant.name, item = %item_id, %error, "queue journal write failed");
        }
    }
}

/// Round-robin start, so a tenant that is always busy cannot starve the ones after it.
static NEXT_TENANT: AtomicUsize = AtomicUsize::new(0);

/// Processes at most one item across all tenants. Returns whether anything was processed.
pub fn drain_once(tenants: &Tenants) -> bool {
    let now = crate::now_ms();
    let opened = tenants.opened();
    if opened.is_empty() {
        return false;
    }
    let start = NEXT_TENANT.fetch_add(1, Ordering::Relaxed) % opened.len();
    for offset in 0..opened.len() {
        let tenant = &opened[(start + offset) % opened.len()];
        let Some(record) = tenant.claim_next(now) else {
            continue;
        };
        let item_id = record.item.item_id.clone();
        let mut guard = InFlight {
            tenant,
            record: Some(record.clone()),
        };
        let outcome = process(tenants, tenant, &record);
        let mut record = guard.record.take().unwrap_or(record);
        match outcome {
            Ok(report) => {
                record.status = "done".to_string();
                record.kept_claims = report.kept_claims;
                record.dropped_claims = report.dropped_claims;
                record.rules = report.rules;
                record.escalated = report.escalated;
                record.cost_usd = report.cost_usd;
                record.error = None;
            }
            Err(error) => {
                let message = error.to_string();
                if record.attempts >= MAX_ATTEMPTS {
                    tracing::error!(tenant = %tenant.name, item = %item_id, error = %message, "ingest failed");
                    record.status = "failed".to_string();
                } else {
                    tracing::warn!(tenant = %tenant.name, item = %item_id, attempt = record.attempts, error = %message, "ingest retry");
                    record.status = "queued".to_string();
                    record.retry_after_ms =
                        crate::now_ms() + RETRY_BACKOFF_MS * i64::from(record.attempts);
                }
                record.error = Some(message);
            }
        }
        if let Err(error) = tenant.finish(record) {
            tracing::error!(tenant = %tenant.name, item = %item_id, %error, "queue journal write failed");
        }
        return true;
    }
    false
}

fn process(
    tenants: &Tenants,
    tenant: &crate::tenant::Tenant,
    record: &ItemRecord,
) -> anyhow::Result<pipeline::IngestReport> {
    let commands = tenants.commands();
    if !pipeline::triage(commands, &record.item).map_err(|err| anyhow::anyhow!("{err}"))? {
        return Ok(pipeline::IngestReport {
            dropped_claims: 1,
            ..pipeline::IngestReport::default()
        });
    }
    pipeline::ingest_item(
        &tenant.store,
        &pipeline::scope(),
        &record.item,
        commands,
        &tenant.options,
        &tenant.embeddings,
    )
    .map_err(|err| anyhow::anyhow!("{err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use finch_memory_bench::pipeline::{PipelineCommands, PipelineOptions, RawItem};
    use std::panic::AssertUnwindSafe;

    /// A panicking ingest must not leave the tenant's single in-flight slot claimed forever.
    #[test]
    fn a_panic_mid_ingest_frees_the_tenants_in_flight_slot() {
        let dir = std::env::temp_dir().join(format!(
            "finch-memory-server-panic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tenants = crate::tenant::Tenants::new(crate::tenant::ServerConfig {
            root: dir.clone(),
            token: "t".to_string(),
            commands: PipelineCommands::default(),
            options: PipelineOptions {
                work_dir: dir.clone(),
                embedding_dim: 8,
                ..PipelineOptions::default()
            },
            core_ontology: false,
            cors_origin: String::new(),
        })
        .unwrap();
        let tenant = tenants.get("default").unwrap();
        tenant
            .enqueue(
                RawItem {
                    item_id: crate::tenant::item_id_for("note", "p1"),
                    source: "note".to_string(),
                    external_id: "p1".to_string(),
                    occurred_at_ms: 10,
                    content: "algo".to_string(),
                    metadata: Default::default(),
                    high_trust: true,
                },
                10,
            )
            .unwrap();

        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let record = tenant.claim_next(20).expect("the item is claimable");
            let _in_flight = InFlight {
                tenant: &tenant,
                record: Some(record),
            };
            panic!("ingest panicked");
        }));
        assert!(panicked.is_err());

        let requeued = tenant
            .claim_next(crate::now_ms() + 10_000)
            .expect("the slot was freed");
        assert_eq!(requeued.attempts, 2);
        assert_eq!(requeued.error.as_deref(), Some("ingest panicked"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
