//! One Finch store per tenant, plus the durable ingest queue that feeds the worker.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use finch_memory::{MemoryStore, Ontology};
use finch_memory_bench::pipeline::{self, PipelineCommands, PipelineOptions, RawItem};
use finch_memory_bench::EmbeddingLookup;
use finch_types::CollectionOptions;
use serde::{Deserialize, Serialize};

pub const MAX_ATTEMPTS: u32 = 3;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub root: PathBuf,
    pub token: String,
    pub commands: PipelineCommands,
    pub options: PipelineOptions,
    pub core_ontology: bool,
    pub cors_origin: String,
}

/// The durable record for one queued item. The whole record is re-appended on every state change;
/// the last line for an `item.item_id` wins on replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemRecord {
    pub item: RawItem,
    pub status: String,
    pub ingested_at_ms: i64,
    #[serde(default)]
    pub kept_claims: usize,
    #[serde(default)]
    pub dropped_claims: usize,
    #[serde(default)]
    pub rules: usize,
    #[serde(default)]
    pub escalated: bool,
    #[serde(default)]
    pub cost_usd: Option<f64>,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub retry_after_ms: i64,
    #[serde(default)]
    pub error: Option<String>,
}

struct Queue {
    items: BTreeMap<String, ItemRecord>,
    by_external: BTreeMap<(String, String), String>,
    journal: File,
    in_flight: bool,
}

pub struct Tenant {
    pub name: String,
    pub store: Arc<MemoryStore>,
    pub options: PipelineOptions,
    /// Built once: it parses the tenant's embedding cache, which every ingest and question would
    /// otherwise re-read.
    pub embeddings: EmbeddingLookup,
    queue: Mutex<Queue>,
}

pub fn item_id_for(source: &str, external_id: &str) -> String {
    format!(
        "item_{}",
        finch_memory::stable_hash_hex(&[source, external_id])
    )
}

impl Tenant {
    fn open(name: &str, config: &ServerConfig) -> Result<Self> {
        let dir = config.root.join(name);
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("creating tenant dir {}", dir.display()))?;
        let store_dir = dir.join("store");
        let existed = store_dir.exists();
        let store = if existed {
            MemoryStore::open(&store_dir, CollectionOptions::default())
        } else {
            MemoryStore::create(
                &store_dir,
                config.options.embedding_dim,
                CollectionOptions::default(),
            )
        }
        .map_err(|err| anyhow::anyhow!("opening tenant store {}: {err}", store_dir.display()))?;
        if !existed && config.core_ontology {
            store
                .install_ontology(&pipeline::scope(), &Ontology::core())
                .map_err(|err| anyhow::anyhow!("installing core ontology: {err}"))?;
        }

        let journal_path = dir.join("queue.jsonl");
        let mut items = BTreeMap::new();
        if journal_path.exists() {
            let file = File::open(&journal_path)?;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let record: ItemRecord = serde_json::from_str(&line)
                    .with_context(|| format!("parsing {}", journal_path.display()))?;
                items.insert(record.item.item_id.clone(), record);
            }
        }
        // A forgotten item is gone: its claims, spans and episodes were deleted, so replaying it
        // into the queue would resurrect it and reject a re-store of the same external id.
        items.retain(|_, record| record.status != "forgotten");
        // An item left mid-flight by a crash goes back on the queue; the pipeline is idempotent
        // on record ids, so a partial run is re-applied rather than lost.
        for record in items.values_mut() {
            if record.status == "processing" {
                record.status = "queued".to_string();
            }
        }
        let by_external = items
            .values()
            .map(|record| {
                (
                    (record.item.source.clone(), record.item.external_id.clone()),
                    record.item.item_id.clone(),
                )
            })
            .collect();
        let journal = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&journal_path)?;

        let mut options = config.options.clone();
        options.work_dir = dir;
        let embeddings = pipeline::embeddings(&options, &config.commands)
            .map_err(|err| anyhow::anyhow!("opening tenant embedding cache: {err}"))?;
        Ok(Self {
            name: name.to_string(),
            store: Arc::new(store),
            options,
            embeddings,
            queue: Mutex::new(Queue {
                items,
                by_external,
                journal,
                in_flight: false,
            }),
        })
    }

    fn write(queue: &mut Queue, record: &ItemRecord) -> Result<()> {
        writeln!(queue.journal, "{}", serde_json::to_string(record)?)?;
        queue.journal.flush()?;
        queue.journal.sync_data()?;
        queue
            .items
            .insert(record.item.item_id.clone(), record.clone());
        Ok(())
    }

    /// Returns `(item_id, "queued" | "duplicate")`.
    pub fn enqueue(&self, item: RawItem, now_ms: i64) -> Result<(String, &'static str)> {
        let mut queue = self.queue.lock().unwrap();
        let key = (item.source.clone(), item.external_id.clone());
        if let Some(existing) = queue.by_external.get(&key) {
            return Ok((existing.clone(), "duplicate"));
        }
        let record = ItemRecord {
            status: "queued".to_string(),
            ingested_at_ms: now_ms,
            kept_claims: 0,
            dropped_claims: 0,
            rules: 0,
            escalated: false,
            cost_usd: None,
            attempts: 0,
            retry_after_ms: 0,
            error: None,
            item,
        };
        let item_id = record.item.item_id.clone();
        queue.by_external.insert(key, item_id.clone());
        Self::write(&mut queue, &record)?;
        Ok((item_id, "queued"))
    }

    /// Takes the oldest ready item, in `occurred_at` order, if this tenant has none in flight.
    pub fn claim_next(&self, now_ms: i64) -> Option<ItemRecord> {
        let mut queue = self.queue.lock().unwrap();
        if queue.in_flight {
            return None;
        }
        let mut candidates = queue
            .items
            .values()
            .filter(|record| record.status == "queued" && record.retry_after_ms <= now_ms)
            .cloned()
            .collect::<Vec<_>>();
        candidates.sort_by(|a, b| {
            a.item
                .occurred_at_ms
                .cmp(&b.item.occurred_at_ms)
                .then_with(|| a.item.item_id.cmp(&b.item.item_id))
        });
        let mut record = candidates.into_iter().next()?;
        record.status = "processing".to_string();
        record.attempts += 1;
        queue.in_flight = true;
        if Self::write(&mut queue, &record).is_err() {
            queue.in_flight = false;
            return None;
        }
        Some(record)
    }

    pub fn finish(&self, record: ItemRecord) -> Result<()> {
        let mut queue = self.queue.lock().unwrap();
        queue.in_flight = false;
        Self::write(&mut queue, &record)
    }

    pub fn record(&self, item_id: &str) -> Option<ItemRecord> {
        self.queue.lock().unwrap().items.get(item_id).cloned()
    }

    pub fn forget_item(&self, item_id: &str) -> Result<Option<ItemRecord>> {
        let mut queue = self.queue.lock().unwrap();
        let Some(mut record) = queue.items.remove(item_id) else {
            return Ok(None);
        };
        queue
            .by_external
            .remove(&(record.item.source.clone(), record.item.external_id.clone()));
        record.status = "forgotten".to_string();
        writeln!(queue.journal, "{}", serde_json::to_string(&record)?)?;
        queue.journal.flush()?;
        queue.journal.sync_data()?;
        // Re-remove: `write` is not used here because the record must stay out of the map.
        queue.items.remove(item_id);
        Ok(Some(record))
    }

    /// Activity rows, newest ingest first.
    pub fn activity(&self) -> Vec<ItemRecord> {
        let mut rows = self
            .queue
            .lock()
            .unwrap()
            .items
            .values()
            .filter(|record| record.status != "forgotten")
            .cloned()
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| {
            b.ingested_at_ms
                .cmp(&a.ingested_at_ms)
                .then_with(|| a.item.item_id.cmp(&b.item.item_id))
        });
        rows
    }

    pub fn queue_depth(&self) -> usize {
        self.queue
            .lock()
            .unwrap()
            .items
            .values()
            .filter(|record| record.status == "queued" || record.status == "processing")
            .count()
    }
}

pub struct Tenants {
    pub config: ServerConfig,
    open: Mutex<BTreeMap<String, Arc<Tenant>>>,
}

impl Tenants {
    pub fn new(config: ServerConfig) -> Result<Arc<Self>> {
        let tenants = Arc::new(Self {
            config,
            open: Mutex::new(BTreeMap::new()),
        });
        // Queued work from a previous run must resume without waiting for a request.
        for name in existing_tenant_names(&tenants.config.root)? {
            tenants.get(&name)?;
        }
        Ok(tenants)
    }

    pub fn get(&self, name: &str) -> Result<Arc<Tenant>> {
        if name.is_empty()
            || !name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
        {
            anyhow::bail!("invalid tenant name {name:?}");
        }
        let mut open = self.open.lock().unwrap();
        if let Some(tenant) = open.get(name) {
            return Ok(tenant.clone());
        }
        let tenant = Arc::new(Tenant::open(name, &self.config)?);
        open.insert(name.to_string(), tenant.clone());
        Ok(tenant)
    }

    pub fn opened(&self) -> Vec<Arc<Tenant>> {
        self.open.lock().unwrap().values().cloned().collect()
    }

    pub fn commands(&self) -> &PipelineCommands {
        &self.config.commands
    }
}

fn existing_tenant_names(root: &Path) -> Result<Vec<String>> {
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        if entry.path().join("queue.jsonl").exists() || entry.path().join("store").exists() {
            if let Some(name) = entry.file_name().to_str() {
                names.push(name.to_string());
            }
        }
    }
    names.sort();
    Ok(names)
}
