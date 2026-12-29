use crate::artifacts::embedding_vector;
use finch_memory::{
    build_answer_ready_state_context, build_context, evaluate_retrieval_baseline,
    evaluate_span_hits_with_admission, ingest_episode, ActorKind, AnswerReadyStateProjectionTrace,
    AnswerReadyStateRequest, AnswerSupportContract, BaselineDelta, BiTemporalQuery,
    CanonicalSlotBindingContext, CanonicalSlotRecord, ChunkOptions, ClaimKind, ClaimPolarity,
    CompiledMemoryContext, ContextOptions, CorrectionAuthority, CorrectionInput,
    CorrectionOperation, CorrectionTargetMatch, EntityInput, EpisodeInput, ExpansionQuery,
    HybridSourceDiverseOptions, HybridSourceDiverseQuery, HybridSpanSearch, ManualClaimInput,
    MemoryId, MemoryScope, MemoryStatus, MemoryStore, RetrievalBaselineHits, RetrievalMetrics,
    RuleAction, SourceKind, SourceLexicalIndex, SourceLexicalIndexBuilder, SourceSpanSelection,
    SpanSearchHit, StateMutationBatch, StateReadRole, StateReadSelection, StateReadView,
    StateRecordScan, Visibility,
};
use finch_types::{HnswIndexParams, MetricType, Status, ZResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const READER_PROMPT_VERSION: &str = "reader-v7-uniform-official-prompt";
const JUDGE_PROMPT_VERSION: &str = "judge-v1";
const RERANK_PROMPT_VERSION: &str = "rerank-v1";
const EXTRACTOR_PROMPT_VERSION: &str = "extractor-v33-distinct-items";
const LIFECYCLE_REPAIR_PROMPT_VERSION: &str = "lifecycle-repair-v3-source-surface-candidates";
const LIFECYCLE_REPAIR_BINDER_PROMPT_VERSION: &str =
    "lifecycle-repair-slot-binder-v1-repairable-trigger-slots";
const LIFECYCLE_REPAIR_VERIFIER_PROMPT_VERSION: &str =
    "lifecycle-repair-verifier-v3-bound-slot-grounding";
const LIFECYCLE_REPAIR_GROUNDED_RECOVERY_PROMPT_VERSION: &str =
    "lifecycle-repair-grounded-recovery-v4-typed-relation";
const LIFECYCLE_REPAIR_SLOT_CONFIRMER_PROMPT_VERSION: &str =
    "lifecycle-repair-slot-confirmer-v3-state-text-authority";
const DEPENDENCY_RULE_REPAIR_PROMPT_VERSION: &str =
    "dependency-rule-repair-v1-rule-uncovered-evidence";
const DEPENDENCY_RULE_REPAIR_VERIFIER_PROMPT_VERSION: &str =
    "dependency-rule-repair-verifier-v1-explicit-grounding";
const QUERY_EXPANDER_PROMPT_VERSION: &str = "query-expander-v2-luna";
const RETRIEVAL_GAP_PROMPT_VERSION: &str = "retrieval-gap-v2-luna";
const SOURCE_RERANK_PROMPT_VERSION: &str = "source-rerank-v8-ranked-budget-repair-luna";
const IDENTITY_EXTRACTOR_PROMPT_VERSION: &str = "identity-extractor-v1-evidence-aliases";
const SLOT_BINDER_PROMPT_VERSION: &str = "slot-binder-v2-identity-context";
const CORRECTION_TARGET_RESOLVER_PROMPT_VERSION: &str =
    "correction-target-resolver-v1-unbound-destructive-corrections";
const FORGET_TARGET_RESOLVER_PROMPT_VERSION: &str = "forget-target-resolver-v1-same-value-slots";
const STATE_SELECTOR_PROMPT_VERSION: &str = "state-selector-v8-all-states-broad-16";
const STATE_SELECTOR_CANDIDATE_MULTIPLIER: usize = 8;
const STATE_SELECTOR_FULL_CATALOG_LIMIT: usize = 128;
const STATE_SELECTOR_MAX_SELECTIONS: usize = 16;
const MAX_RULE_MATERIALIZATION_HOPS: usize = 3;
const MAX_EXTRACTOR_EVENTS_PER_BATCH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkKind {
    EnterpriseRag,
    LongMemEval,
    Memora,
    Meme,
    MemoryStress,
}

impl BenchmarkKind {
    pub fn parse(value: &str) -> ZResult<Self> {
        match value {
            "enterpriserag" | "enterprise_rag" => Ok(Self::EnterpriseRag),
            "longmemeval" | "long_mem_eval" => Ok(Self::LongMemEval),
            "memora" => Ok(Self::Memora),
            "meme" => Ok(Self::Meme),
            "memorystress" | "memory_stress" => Ok(Self::MemoryStress),
            other => Err(Status::invalid_argument(format!(
                "unknown benchmark: {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EnterpriseRag => "enterpriserag",
            Self::LongMemEval => "longmemeval",
            Self::Memora => "memora",
            Self::Meme => "meme",
            Self::MemoryStress => "memorystress",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchmarkRunConfig {
    pub benchmark: BenchmarkKind,
    pub input_path: PathBuf,
    pub work_dir: PathBuf,
    pub output_path: PathBuf,
    pub budgets: Vec<usize>,
    pub k: usize,
    pub scan_limit: usize,
    pub embedding_dim: usize,
    pub embedding_cache_path: Option<PathBuf>,
    pub embedding_overlay_cache_path: Option<PathBuf>,
    pub write_policy: String,
    pub rerank_command: Option<String>,
    pub rerank_cache_dir: Option<PathBuf>,
    pub query_expander_command: Option<String>,
    pub query_expander_cache_dir: Option<PathBuf>,
    pub retrieval_gap_command: Option<String>,
    pub retrieval_gap_cache_dir: Option<PathBuf>,
    pub hypothetical_answer_command: Option<String>,
    pub hypothetical_answer_cache_dir: Option<PathBuf>,
    pub source_rerank_command: Option<String>,
    pub source_rerank_cache_dir: Option<PathBuf>,
    pub state_selector_command: Option<String>,
    pub extractor_command: Option<String>,
    pub extractor_cache_dir: Option<PathBuf>,
    pub lifecycle_repair: bool,
    pub lifecycle_repair_command: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
struct IngestCaseOutput {
    span_ids_by_event_id: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ExtractorResponse {
    #[serde(default)]
    entities: Vec<ExtractorEntity>,
    #[serde(default)]
    claims: Vec<ExtractorClaim>,
    #[serde(default)]
    rules: Vec<ExtractorRule>,
    #[serde(default)]
    slot_aliases: Vec<ExtractorSlotAlias>,
    #[serde(default)]
    corrections: Vec<ExtractorCorrection>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorSlotAlias {
    id: Option<String>,
    alias_subject: String,
    alias_predicate: String,
    source_claim_id: Option<String>,
    target_claim_id: Option<String>,
    target_slot_id: Option<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    valid_from_ms: Option<i64>,
    valid_to_ms: Option<i64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct StateSelectorResponse {
    #[serde(default)]
    selections: Vec<StateReadSelection>,
    #[serde(default)]
    selected_slot_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorEntity {
    id: Option<String>,
    entity_type: String,
    canonical_name: String,
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    confidence: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorClaim {
    id: Option<String>,
    text: String,
    activation: Option<String>,
    subject: Option<String>,
    predicate: Option<String>,
    slot_id: Option<String>,
    object_value: Option<String>,
    claim_kind: Option<String>,
    #[serde(default)]
    cardinality: Option<String>,
    polarity: Option<String>,
    derived: Option<bool>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    #[serde(default)]
    source_rule_ids: Vec<String>,
    valid_from_ms: Option<i64>,
    valid_to_ms: Option<i64>,
    confidence: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorCorrection {
    id: Option<String>,
    operation: String,
    #[serde(default = "default_correction_target_type")]
    target_type: String,
    #[serde(default)]
    target_ids: Vec<String>,
    target_selector: Option<String>,
    target_subject: Option<String>,
    target_predicate: Option<String>,
    target_slot_id: Option<String>,
    new_value: Option<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    effective_at_ms: Option<i64>,
    reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExtractorRule {
    id: Option<String>,
    trigger_claim_id: Option<String>,
    trigger_subject: String,
    trigger_predicate: String,
    trigger_slot_id: Option<String>,
    target_subject: String,
    target_predicate: String,
    target_slot_id: Option<String>,
    target_claim_id: Option<String>,
    target_match: Option<String>,
    activation: Option<String>,
    action: Option<String>,
    value_template: Option<String>,
    value: Option<String>,
    #[serde(default)]
    source_event_ids: Vec<String>,
    valid_from_ms: Option<i64>,
    confidence: Option<f32>,
}

struct EmbeddingLookup {
    dim: usize,
    vectors: Option<EmbeddingVectors>,
    overlay: Option<DiskEmbeddingCache>,
}

enum EmbeddingVectors {
    Memory(BTreeMap<String, Vec<f32>>),
    Disk(DiskEmbeddingCache),
}

struct DiskEmbeddingCache {
    offsets: HashMap<u64, u64>,
    reader: Mutex<BufReader<File>>,
    format: DiskEmbeddingFormat,
}

#[derive(Clone, Copy)]
enum DiskEmbeddingFormat {
    JsonLines,
    BinaryF32 { dim: usize },
}

#[derive(Deserialize)]
struct DiskEmbeddingRow {
    text_hash: String,
    vector: Vec<f32>,
}

#[derive(Deserialize)]
struct BinaryEmbeddingMetadata {
    format: String,
    #[serde(rename = "model")]
    _model: String,
    dimensions: usize,
}

impl EmbeddingLookup {
    fn load(config: &BenchmarkRunConfig) -> ZResult<Self> {
        let (dim, vectors) = if let Some(path) = &config.embedding_cache_path {
            if config.benchmark == BenchmarkKind::EnterpriseRag {
                let (dim, cache) = DiskEmbeddingCache::open(path)?;
                (dim, Some(EmbeddingVectors::Disk(cache)))
            } else {
                let (dim, vectors) = read_embedding_cache(path)?;
                (dim, Some(EmbeddingVectors::Memory(vectors)))
            }
        } else {
            (config.embedding_dim, None)
        };
        let overlay = if let Some(path) = &config.embedding_overlay_cache_path {
            let (overlay_dim, overlay) = DiskEmbeddingCache::open(path)?;
            if overlay_dim != dim {
                return Err(Status::invalid_argument(format!(
                    "embedding overlay cache dimension {overlay_dim} does not match primary dimension {dim}"
                )));
            }
            Some(overlay)
        } else {
            None
        };
        Ok(Self {
            dim,
            vectors,
            overlay,
        })
    }

    fn cached_embedding_by_hash(&self, key: &str) -> ZResult<Option<Vec<f32>>> {
        let primary = match &self.vectors {
            Some(EmbeddingVectors::Memory(vectors)) => vectors.get(key).cloned(),
            Some(EmbeddingVectors::Disk(cache)) => cache.cached_embedding(key)?,
            None => None,
        };
        if primary.is_some() {
            return Ok(primary);
        }
        self.overlay
            .as_ref()
            .map(|cache| cache.cached_embedding(key))
            .transpose()
            .map(Option::flatten)
    }

    fn embed(&self, text: &str) -> ZResult<Vec<f32>> {
        if self.vectors.is_none() && self.overlay.is_none() {
            return Ok(hash_embedding(text, self.dim));
        }
        let key = text_hash(text);
        if let Some(vector) = self.cached_embedding_by_hash(&key)? {
            return Ok(vector);
        }
        if let Some(vector) = self.fallback_embedding(&key, text)? {
            return Ok(vector);
        }
        Err(Status::invalid_argument(format!(
            "missing embedding for text hash {key}"
        )))
    }

    fn fallback_embedding(&self, key: &str, text: &str) -> ZResult<Option<Vec<f32>>> {
        let Ok(command) = std::env::var("FINCH_MEMORY_EMBED_FALLBACK_CMD") else {
            return Ok(None);
        };
        static MEMO: Mutex<BTreeMap<String, Vec<f32>>> = Mutex::new(BTreeMap::new());
        let mut memo = MEMO
            .lock()
            .map_err(|_| Status::internal("embedding fallback memo poisoned"))?;
        if let Some(vector) = memo.get(key) {
            return Ok(Some(vector.clone()));
        }
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(&command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| Status::io_error(format!("embedding fallback spawn: {error}")))?;
        child
            .stdin
            .take()
            .ok_or_else(|| Status::internal("embedding fallback stdin"))?
            .write_all(text.as_bytes())
            .map_err(|error| Status::io_error(format!("embedding fallback stdin: {error}")))?;
        let output = child
            .wait_with_output()
            .map_err(|error| Status::io_error(format!("embedding fallback wait: {error}")))?;
        if !output.status.success() {
            return Err(Status::internal(format!(
                "embedding fallback exited with {}",
                output.status
            )));
        }
        let parsed: Value = serde_json::from_slice(&output.stdout).map_err(|error| {
            Status::invalid_argument(format!("embedding fallback output: {error}"))
        })?;
        let vector = embedding_vector(&parsed, 0)?;
        if vector.len() != self.dim {
            return Err(Status::invalid_argument(format!(
                "embedding fallback returned {} dimensions, cache has {}",
                vector.len(),
                self.dim
            )));
        }
        if let Ok(append_path) = std::env::var("FINCH_MEMORY_EMBED_FALLBACK_APPEND") {
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&append_path)
                .map_err(Status::from)?;
            let line = json!({"text_hash": key, "text": text, "vector": vector});
            writeln!(file, "{line}").map_err(Status::from)?;
        }
        memo.insert(key.to_string(), vector.clone());
        Ok(Some(vector))
    }

    fn cached_embedding(&self, text: &str) -> Option<Vec<f32>> {
        self.cached_embedding_by_hash(&text_hash(text))
            .ok()
            .flatten()
    }
}

impl DiskEmbeddingCache {
    fn open(path: &Path) -> ZResult<(usize, Self)> {
        let metadata_path = embedding_cache_sidecar_path(path, ".meta.json");
        if metadata_path.exists() {
            return Self::open_binary(path, &metadata_path);
        }

        let file = File::open(path).map_err(Status::from)?;
        let mut reader = BufReader::new(file);
        let mut offsets = HashMap::new();
        let mut dim = None;
        let mut line = String::new();
        let mut line_no = 0usize;
        loop {
            let offset = reader.stream_position().map_err(Status::from)?;
            line.clear();
            if reader.read_line(&mut line).map_err(Status::from)? == 0 {
                break;
            }
            line_no += 1;
            if line.trim().is_empty() {
                continue;
            }
            if let Some((key, vector_len)) = compact_embedding_cache_header(&line) {
                let key_u64 = embedding_cache_key_u64(key, line_no)?;
                check_embedding_cache_dim(&mut dim, vector_len, line_no)?;
                offsets.insert(key_u64, offset);
                continue;
            }
            let value: Value = serde_json::from_str(&line).map_err(|error| {
                Status::invalid_argument(format!(
                    "invalid embedding cache JSON at line {line_no}: {error}"
                ))
            })?;
            let key = embedding_cache_key(&value, line_no)?;
            let key_u64 = embedding_cache_key_u64(&key, line_no)?;
            let vector = embedding_vector(&value, line_no)?;
            check_embedding_cache_dim(&mut dim, vector.len(), line_no)?;
            offsets.insert(key_u64, offset);
        }
        let dim = dim.ok_or_else(|| Status::invalid_argument("embedding cache is empty"))?;
        Ok((
            dim,
            Self {
                offsets,
                reader: Mutex::new(reader),
                format: DiskEmbeddingFormat::JsonLines,
            },
        ))
    }

    fn open_binary(path: &Path, metadata_path: &Path) -> ZResult<(usize, Self)> {
        let metadata: BinaryEmbeddingMetadata = serde_json::from_slice(
            &fs::read(metadata_path).map_err(Status::from)?,
        )
        .map_err(|error| {
            Status::invalid_argument(format!("invalid binary embedding cache metadata: {error}"))
        })?;
        if metadata.format != "finch-embedding-f32le-v1" {
            return Err(Status::invalid_argument(format!(
                "unsupported binary embedding cache format {}",
                metadata.format
            )));
        }
        if metadata.dimensions == 0 {
            return Err(Status::invalid_argument(
                "binary embedding cache dimensions must be positive",
            ));
        }

        let hash_path = embedding_cache_sidecar_path(path, ".hashes");
        let hash_file = File::open(&hash_path).map_err(Status::from)?;
        let hash_bytes = hash_file.metadata().map_err(Status::from)?.len();
        if hash_bytes == 0 || hash_bytes % 8 != 0 {
            return Err(Status::invalid_argument(
                "binary embedding hash sidecar is empty or truncated",
            ));
        }
        let vector_bytes = u64::try_from(metadata.dimensions)
            .ok()
            .and_then(|dim| dim.checked_mul(4))
            .ok_or_else(|| Status::invalid_argument("binary embedding dimension is too large"))?;
        let record_count = hash_bytes / 8;
        let expected_vector_bytes = record_count.checked_mul(vector_bytes).ok_or_else(|| {
            Status::invalid_argument("binary embedding cache size exceeds supported limits")
        })?;
        let file = File::open(path).map_err(Status::from)?;
        let actual_vector_bytes = file.metadata().map_err(Status::from)?.len();
        if actual_vector_bytes != expected_vector_bytes {
            return Err(Status::invalid_argument(format!(
                "binary embedding cache has {actual_vector_bytes} vector bytes, expected {expected_vector_bytes}"
            )));
        }

        let capacity = usize::try_from(record_count)
            .map_err(|_| Status::invalid_argument("binary embedding cache has too many records"))?;
        let mut offsets = HashMap::with_capacity(capacity);
        let mut hashes = BufReader::new(hash_file);
        for index in 0..record_count {
            let mut bytes = [0u8; 8];
            hashes.read_exact(&mut bytes).map_err(Status::from)?;
            offsets.insert(u64::from_le_bytes(bytes), index * vector_bytes);
        }
        Ok((
            metadata.dimensions,
            Self {
                offsets,
                reader: Mutex::new(BufReader::new(file)),
                format: DiskEmbeddingFormat::BinaryF32 {
                    dim: metadata.dimensions,
                },
            },
        ))
    }

    fn cached_embedding(&self, key: &str) -> ZResult<Option<Vec<f32>>> {
        let key_u64 = embedding_cache_key_u64(key, 0)?;
        let Some(offset) = self.offsets.get(&key_u64).copied() else {
            return Ok(None);
        };
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| Status::internal("embedding cache reader lock is poisoned"))?;
        reader.seek(SeekFrom::Start(offset)).map_err(Status::from)?;
        match self.format {
            DiskEmbeddingFormat::JsonLines => read_json_lines_embedding(&mut reader, key),
            DiskEmbeddingFormat::BinaryF32 { dim } => read_binary_embedding(&mut reader, dim),
        }
    }
}

fn check_embedding_cache_dim(
    dim: &mut Option<usize>,
    vector_len: usize,
    line_no: usize,
) -> ZResult<()> {
    let Some(expected) = *dim else {
        *dim = Some(vector_len);
        return Ok(());
    };
    if vector_len != expected {
        return Err(Status::invalid_argument(format!(
            "embedding cache line {line_no} has dimension {vector_len}, expected {expected}"
        )));
    }
    Ok(())
}

fn read_json_lines_embedding(reader: &mut BufReader<File>, key: &str) -> ZResult<Option<Vec<f32>>> {
    let mut line = String::new();
    reader.read_line(&mut line).map_err(Status::from)?;
    let row: DiskEmbeddingRow = serde_json::from_str(&line).map_err(|error| {
        Status::invalid_argument(format!("invalid indexed embedding cache row: {error}"))
    })?;
    if row.text_hash != key {
        return Err(Status::internal(format!(
            "embedding cache index mismatch for text hash {key}"
        )));
    }
    Ok(Some(row.vector))
}

fn read_binary_embedding(reader: &mut BufReader<File>, dim: usize) -> ZResult<Option<Vec<f32>>> {
    let mut bytes = vec![0u8; dim * 4];
    reader.read_exact(&mut bytes).map_err(Status::from)?;
    Ok(Some(
        bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
            .collect(),
    ))
}

fn embedding_cache_sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(suffix);
    PathBuf::from(value)
}

fn compact_embedding_cache_header(line: &str) -> Option<(&str, usize)> {
    let remainder = line.strip_prefix("{\"text_hash\":\"")?;
    let key_end = remainder.find('"')?;
    let key = &remainder[..key_end];
    let remainder = &remainder[key_end + 1..];
    if !remainder.starts_with(",\"model\":") {
        return None;
    }
    let vector_marker = ",\"vector\":[";
    let vector_start = remainder.find(vector_marker)? + vector_marker.len();
    let vector_end = remainder.rfind(']')?;
    if vector_end < vector_start || remainder[vector_end + 1..].trim() != "}" {
        return None;
    }
    let vector = &remainder.as_bytes()[vector_start..vector_end];
    if vector.is_empty()
        || vector
            .iter()
            .any(|byte| !matches!(byte, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' | b','))
    {
        return None;
    }
    Some((key, vector.iter().filter(|byte| **byte == b',').count() + 1))
}

fn embedding_cache_key_u64(key: &str, line_no: usize) -> ZResult<u64> {
    u64::from_str_radix(key, 16).map_err(|_| {
        let location = if line_no == 0 {
            String::new()
        } else {
            format!(" line {line_no}")
        };
        Status::invalid_argument(format!(
            "EnterpriseRAG embedding cache{location} has non-hex text hash {key}"
        ))
    })
}

fn default_correction_target_type() -> String {
    "claim".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchCase {
    pub benchmark: String,
    pub case_id: String,
    pub memory_stream_id: String,
    pub checkpoint_sequence: usize,
    pub task_type: String,
    pub question: String,
    pub answer: Option<String>,
    pub question_time_ms: Option<i64>,
    pub events: Vec<BenchEvent>,
    pub gold_event_ids: Vec<String>,
    pub required_exact_tokens: Vec<String>,
    pub positive_evidence_terms: Vec<String>,
    pub negative_evidence_terms: Vec<String>,
    pub eval_questions: Vec<BenchEvalQuestion>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchEvalQuestion {
    pub id: String,
    pub question: String,
    pub expected_answer: String,
    pub evaluation_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchEvent {
    pub event_id: String,
    pub session_id: String,
    pub actor: String,
    pub text: String,
    pub event_time_ms: Option<i64>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchJsonlRow {
    pub benchmark: String,
    pub case_id: String,
    pub task_type: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub span_count: usize,
    pub gold_span_count: usize,
    pub retrieval: RetrievalMetrics,
    pub hybrid_vs_vector: Option<BaselineDelta>,
    pub hybrid_vs_keyword: Option<BaselineDelta>,
    pub context: ContextBenchMetrics,
    pub latency: LatencyMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchPackedContextRow {
    pub benchmark: String,
    pub case_id: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub question: String,
    pub question_time_ms: Option<i64>,
    pub context: CompiledMemoryContext,
    #[serde(default)]
    pub support: AnswerSupportContract,
    /// Per-modality slot rankings at query time (diagnostics for the selector fast-path gate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_rankings: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchProjectionTraceRow {
    pub benchmark: String,
    pub case_id: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub question_time_ms: Option<i64>,
    pub projection: AnswerReadyStateProjectionTrace,
    pub packed_item_ids: Vec<String>,
    pub packed_slot_ids: Vec<String>,
    pub omitted_projected_item_ids: Vec<String>,
}

#[derive(Debug, Clone)]
struct BenchCaseOutput {
    rows: Vec<BenchJsonlRow>,
    contexts: Vec<BenchPackedContextRow>,
    projection_traces: Vec<BenchProjectionTraceRow>,
    extraction_rows: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReaderOutputRow {
    pub benchmark: String,
    pub case_id: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub reader_profile: String,
    pub prompt_version: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub latency_ms: u128,
    pub answer: String,
    pub citations: Vec<String>,
    pub invalid_citations: Vec<String>,
    pub citation_id_valid_rate: f32,
    pub confidence: Option<String>,
    #[serde(default)]
    pub support: AnswerSupportContract,
    pub raw_response: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchJudgeOutputRow {
    pub benchmark: String,
    pub case_id: String,
    pub task_type: String,
    pub mode: String,
    pub budget_tokens: usize,
    pub eval_question_id: Option<String>,
    pub evaluation_type: Option<String>,
    pub expected_answer: Option<String>,
    pub judge_profile: String,
    pub prompt_version: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub latency_ms: u128,
    pub judge_answer: Option<String>,
    pub correct: bool,
    pub raw_response: Value,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ContextBenchMetrics {
    pub packed_tokens: usize,
    pub included_items: usize,
    pub truncated: bool,
    pub positive_context_recall: f32,
    pub negative_context_pass_rate: f32,
    pub stale_context_hit_count: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LatencyMetrics {
    pub ingest_ms: u128,
    pub query_ms: u128,
    pub pack_ms: u128,
}

mod adapters;
mod artifacts;
mod runner;
mod util;

pub use runner::{
    answer_benchmark_artifact_dir, diff_benchmark_artifact_dirs, judge_benchmark_artifact_dir,
    load_benchmark_cases, prepare_benchmark_artifact_dir, retrieve_benchmark_artifact_dir,
    run_bench_case, run_benchmark_artifact_dir, run_benchmark_jsonl, run_enterpriserag_grep,
    run_enterpriserag_list_directory, run_enterpriserag_open_document,
    run_enterpriserag_search_batch, run_enterpriserag_search_one, score_benchmark_artifact_dir,
};

pub(crate) use adapters::*;
pub(crate) use artifacts::*;
pub(crate) use util::*;

#[cfg(test)]
mod tests;
