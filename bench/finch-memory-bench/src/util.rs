use super::*;

pub(crate) fn scope_for_case(_case: &BenchCase) -> MemoryScope {
    MemoryScope::new("memory")
}

pub(crate) fn actor_kind(actor: &str) -> ActorKind {
    match actor {
        "assistant" | "ai_agent" => ActorKind::Assistant,
        "tool" => ActorKind::Tool,
        "system" => ActorKind::System,
        "external" => ActorKind::External,
        _ => ActorKind::User,
    }
}

pub(crate) fn hash_embedding(text: &str, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dim.max(1)];
    for term in lexical_terms(text) {
        let hash = fnv1a(term.as_bytes());
        let idx = (hash as usize) % out.len();
        out[idx] += 1.0;
    }
    let norm = out.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut out {
            *value /= norm;
        }
    }
    out
}

pub(crate) fn text_hash(text: &str) -> String {
    format!("{:016x}", fnv1a(text.as_bytes()))
}

pub(crate) fn lexical_terms(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|term| !term.is_empty())
        .map(str::to_lowercase)
        .collect()
}

pub(crate) fn exact_tokens(value: &Value) -> Vec<String> {
    let mut out = BTreeSet::new();
    for field in ["question", "answer"] {
        let Some(text) = string_field(value, field) else {
            continue;
        };
        for token in text.split_whitespace() {
            let trimmed = token.trim_matches(|ch: char| {
                !(ch.is_alphanumeric() || matches!(ch, '-' | '_' | '/' | '.'))
            });
            if trimmed.len() >= 4
                && (trimmed.chars().any(|ch| ch.is_ascii_digit())
                    || trimmed.contains('-')
                    || trimmed.contains('_')
                    || trimmed.contains('/'))
            {
                out.insert(trimmed.to_string());
            }
        }
    }
    out.into_iter().collect()
}

pub(crate) fn evidence_terms(value: Option<&Value>) -> Vec<String> {
    let mut terms = BTreeSet::new();
    if let Some(value) = value {
        collect_leaf_strings(value, &mut terms);
    }
    terms
        .into_iter()
        .filter(|term| term.len() >= 8)
        .take(64)
        .collect()
}

pub(crate) fn memora_eval_questions(question: &Value) -> Vec<BenchEvalQuestion> {
    question
        .get("evaluation")
        .and_then(|value| value.get("evaluation_questions"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|item| BenchEvalQuestion {
                    id: string_field(item, "evaluation_question_id").unwrap_or_default(),
                    question: string_field(item, "evaluation_question").unwrap_or_default(),
                    expected_answer: string_field(item, "expected_answer").unwrap_or_default(),
                    evaluation_type: string_field(item, "evaluation_type").unwrap_or_default(),
                })
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn collect_leaf_strings(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::String(text) => {
            let text = text.trim();
            if !text.is_empty() {
                out.insert(text.to_string());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_leaf_strings(item, out);
            }
        }
        Value::Object(map) => {
            for value in map.values() {
                collect_leaf_strings(value, out);
            }
        }
        _ => {}
    }
}

pub(crate) fn contains_folded(text: &str, needle: &str) -> bool {
    text.to_lowercase().contains(&needle.to_lowercase())
}

pub(crate) fn parse_time_ms(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => parse_date_ms(s),
        _ => None,
    }
}

pub(crate) fn parse_date_ms(s: &str) -> Option<i64> {
    let nums = s
        .split(|ch: char| !ch.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .filter_map(|part| part.parse::<i64>().ok())
        .collect::<Vec<_>>();
    let (&year, &month, &day) = (nums.first()?, nums.get(1)?, nums.get(2)?);
    Some(days_from_civil(year, month, day) * 86_400_000)
}

pub(crate) fn days_from_civil(mut year: i64, month: i64, day: i64) -> i64 {
    year -= (month <= 2) as i64;
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let month_prime = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * month_prime + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub(crate) fn string_field(value: &Value, field: &str) -> Option<String> {
    value.get(field).and_then(|value| match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(_) | Value::Bool(_) => Some(value.to_string()),
        _ => None,
    })
}

pub(crate) fn string_array_field(value: &Value, field: &str) -> Vec<String> {
    value
        .get(field)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| match item {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(_) | Value::Bool(_) => Some(item.to_string()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn sorted_dirs(path: &Path) -> ZResult<Vec<PathBuf>> {
    let mut dirs = fs::read_dir(path)
        .map_err(Status::from)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    dirs.sort();
    Ok(dirs)
}

pub(crate) fn sorted_files(path: &Path) -> ZResult<Vec<PathBuf>> {
    let mut files = fs::read_dir(path)
        .map_err(Status::from)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect::<Vec<_>>();
    files.sort();
    Ok(files)
}

pub(crate) fn ratio(numerator: usize, denominator: usize) -> f32 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f32 / denominator as f32
    }
}

pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub(crate) fn safe_id(value: &str) -> String {
    const MAX_ID_LEN: usize = 64;
    const HASH_LEN: usize = 16;
    const PREFIX_LEN: usize = MAX_ID_LEN - HASH_LEN - 1;
    let mut out = value
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect::<String>();
    if out.is_empty() {
        out.push('_');
    }
    if out.len() > MAX_ID_LEN {
        out.truncate(PREFIX_LEN);
        out.push('_');
        out.push_str(&format!("{:x}", fnv1a(value.as_bytes())));
    }
    out
}

/// A new, empty memory store named after `dir`, in the Postgres server that
/// FINCH_MEMORY_POSTGRES_URL names.
pub(crate) fn create_memory_store(
    dir: &std::path::Path,
    embedding_dim: usize,
) -> finch_types::ZResult<finch_memory::MemoryStore> {
    let (url, name) = memory_store_location(dir);

    if let Ok(shared) = std::env::var("FINCH_MEMORY_SHARED_STORE") {
        let store = finch_memory::MemoryStore::open(&postgres_store(url, shared))?;
        store.erase_scope(&MemoryScope::new("memory"))?;
        return Ok(store);
    }
    let store = postgres_store(url, name);
    finch_memory::drop_store(&store)?;
    finch_memory::MemoryStore::create(&store, embedding_dim, false)
}

/// The store at `url`, trusting the PEM bundle that FINCH_MEMORY_TLS_ROOTS names.
fn postgres_store(url: String, name: String) -> finch_memory::PostgresStore {
    finch_memory::PostgresStore {
        tls_root_certificates: std::env::var_os("FINCH_MEMORY_TLS_ROOTS").map(Into::into),
        ..finch_memory::PostgresStore::new(url, name)
    }
}

/// The memory store `create_memory_store` made for `dir`.
pub(crate) fn open_memory_store(
    dir: &std::path::Path,
) -> finch_types::ZResult<finch_memory::MemoryStore> {
    let (url, name) = memory_store_location(dir);
    finch_memory::MemoryStore::open(&postgres_store(url, name))
}

fn memory_store_location(dir: &std::path::Path) -> (String, String) {
    let url = std::env::var("FINCH_MEMORY_POSTGRES_URL")
        .unwrap_or_else(|_| "postgres://finch:finch@localhost:55432/finch".to_string());
    let hash = dir
        .to_string_lossy()
        .bytes()
        .fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
    (url, format!("b_{hash:016x}"))
}
