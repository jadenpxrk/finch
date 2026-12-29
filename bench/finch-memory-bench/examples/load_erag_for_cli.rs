use finch_memory::{
    ingest_episode, ActorKind, ChunkOptions, EpisodeInput, IndexedSource, MemoryScope, MemoryStore,
    PostgresStore, SourceKind, SourceLexicalIndexBuilder, Visibility,
};
use finch_types::{HnswIndexParams, MetricType};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

const BATCH_DOCS: usize = 2_048;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn days_from_civil(mut year: i64, month: i64, day: i64) -> i64 {
    year -= i64::from(month <= 2);
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_date_ms(s: &str) -> Option<i64> {
    let bytes = s.as_bytes();
    if bytes.len() >= 10 {
        for i in 0..=bytes.len() - 10 {
            if bytes[i + 4] == b'-' && bytes[i + 7] == b'-' {
                let y = std::str::from_utf8(&bytes[i..i + 4])
                    .ok()?
                    .parse::<i64>()
                    .ok();
                let m = std::str::from_utf8(&bytes[i + 5..i + 7])
                    .ok()?
                    .parse::<i64>()
                    .ok();
                let d = std::str::from_utf8(&bytes[i + 8..i + 10])
                    .ok()?
                    .parse::<i64>()
                    .ok();
                if let (Some(y), Some(m), Some(d)) = (y, m, d) {
                    if (1970..=2100).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d)
                    {
                        return Some(days_from_civil(y, m, d) * 86_400_000);
                    }
                }
            }
        }
    }

    if let Ok(secs) = s.trim().split('.').next()?.parse::<i64>() {
        if (1_500_000_000..=2_100_000_000).contains(&secs) {
            return Some(secs * 1_000);
        }
    }
    None
}

fn extract_date_ms(value: &Value, rel_path: &str) -> Option<i64> {
    const DATE_KEYS: &[&str] = &[
        "last_updated",
        "updated_at",
        "last_modified",
        "merged_at",
        "last_message_ts",
        "last_email_at",
        "recorded_at",
        "created_at",
        "first_email_at",
        "first_message_ts",
        "date",
        "timestamp",
    ];
    for &key in DATE_KEYS {
        if let Some(v) = value.get(key) {
            let s = match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                _ => continue,
            };
            if let Some(ms) = parse_date_ms(&s) {
                return Some(ms);
            }
        }
    }
    parse_date_ms(rel_path)
}

fn clip_str(s: &str, max_chars: usize) -> &str {
    s.char_indices()
        .nth(max_chars)
        .map_or(s, |(end, _)| &s[..end])
}

fn extract_metadata(value: &Value, content_fields: &[&str], title_field: &str) -> String {
    const SKIP: &[&str] = &[
        "dataset_doc_uuid",
        "title_field_name",
        "content_field_names",
        "file_path",
        "thread_ts",
        "first_message_ts",
        "last_message_ts",
        "thread_text_summary",
    ];
    let Some(obj) = value.as_object() else {
        return String::new();
    };
    let mut fields = BTreeMap::new();
    for (k, v) in obj {
        let key = k.as_str();
        if SKIP.contains(&key) || key == title_field || content_fields.contains(&key) {
            continue;
        }
        let formatted = match v {
            Value::Null => continue,
            Value::String(s) => s.trim().to_string(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Array(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .filter_map(|item| match item {
                        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                        Value::Number(n) => Some(n.to_string()),
                        _ => None,
                    })
                    .take(12)
                    .collect();
                if parts.is_empty() {
                    continue;
                }
                parts.join(", ")
            }
            Value::Object(_) => continue,
        };
        if formatted.is_empty() {
            continue;
        }
        let single_line = formatted.split_whitespace().collect::<Vec<_>>().join(" ");
        fields.insert(key, clip_str(&single_line, 240).to_string());
    }
    fields
        .into_iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn enterpriserag_value_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items
            .iter()
            .map(enterpriserag_value_text)
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    }
}

fn id_from_file_name(file_name: &str) -> Option<String> {
    let suffix = file_name.strip_prefix("dsid_")?;
    let hex: String = suffix
        .chars()
        .take_while(|c| c.is_ascii_hexdigit())
        .collect();
    if hex.is_empty() {
        None
    } else {
        Some(format!("dsid_{hex}"))
    }
}

struct LoadedDoc {
    id: String,
    title: String,
    metadata: String,
    directory: String,
    date_ms: Option<i64>,
    text: String,
    rel_path: String,
}

fn format_display_title(raw_title: &str, directory: &str, path: &Path) -> String {
    let clean = raw_title.split_whitespace().collect::<Vec<_>>().join(" ");
    let folder = Path::new(directory)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");

    let combined = if (clean.split_whitespace().count() <= 3 || clean == folder) && !stem.is_empty()
    {
        let slug = stem.replace(['-', '_'], " ");
        if clean.is_empty() {
            slug
        } else {
            format!("{clean} - {slug}")
        }
    } else {
        clean
    };
    combined.chars().take(120).collect()
}

fn load_doc(sources_dir: &Path, path: &Path) -> Option<LoadedDoc> {
    let rel = path.strip_prefix(sources_dir).ok()?;
    let rel_path = rel.display().to_string();
    let directory = rel
        .parent()
        .and_then(Path::to_str)
        .unwrap_or("")
        .to_string();
    if path.extension().and_then(|v| v.to_str()) == Some("txt") {
        let file_name = path.file_name()?.to_str()?;
        let id = id_from_file_name(file_name)?;
        let text = fs::read_to_string(path).ok()?;
        let first = text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let title = format_display_title(first, &directory, path);
        let date_ms =
            parse_date_ms(&rel_path).or_else(|| text.lines().take(20).find_map(parse_date_ms));
        return Some(LoadedDoc {
            id,
            title,
            metadata: String::new(),
            directory,
            date_ms,
            text,
            rel_path,
        });
    }
    let raw = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    let id = value.get("dataset_doc_uuid")?.as_str()?.to_string();
    let title_field = value.get("title_field_name")?.as_str()?;
    let title_full = enterpriserag_value_text(value.get(title_field)?);
    let content_fields = value.get("content_field_names")?.as_array()?;
    if content_fields.is_empty() {
        return None;
    }
    let mut content_field_names = Vec::new();
    let mut content = Vec::new();
    for field in content_fields {
        let field = field.as_str()?;
        content_field_names.push(field);
        let field_value = value.get(field)?;
        if content_fields.len() == 1 {
            content.push(enterpriserag_value_text(field_value));
        } else {
            content.push(format!(
                "{field}:\n{}",
                enterpriserag_value_text(field_value)
            ));
        }
    }
    let text = format!("{title_full}\n\n{}", content.join("\n\n"));
    let title = format_display_title(&title_full, &directory, path);
    let metadata = extract_metadata(&value, &content_field_names, title_field);
    let date_ms = extract_date_ms(&value, &rel_path);
    Some(LoadedDoc {
        id,
        title,
        metadata,
        directory,
        date_ms,
        text,
        rel_path,
    })
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.expect("entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_files(&p, out);
        } else if matches!(p.extension().and_then(|v| v.to_str()), Some("json" | "txt")) {
            out.push(p);
        }
    }
}

struct BinaryEmbedCache {
    dim: usize,
    index: HashMap<u64, u64>,
    file: File,
    fallback: HashMap<u64, Vec<f32>>,
}

impl BinaryEmbedCache {
    fn open(bin_path: &Path, fallback_path: &Path) -> Self {
        let meta_path = PathBuf::from(format!("{}.meta.json", bin_path.display()));
        let meta: Value = serde_json::from_str(&fs::read_to_string(&meta_path).expect("read meta"))
            .expect("meta");
        let dim = meta["dimensions"].as_u64().expect("dimensions") as usize;
        let hash_path = PathBuf::from(format!("{}.hashes", bin_path.display()));
        let hash_bytes = fs::read(&hash_path).expect("read hashes");
        assert!(hash_bytes.len() % 8 == 0);
        let count = hash_bytes.len() / 8;
        let mut index = HashMap::with_capacity(count);
        for i in 0..count {
            let h = u64::from_le_bytes(hash_bytes[i * 8..(i + 1) * 8].try_into().unwrap());
            index.insert(h, i as u64);
        }
        let mut fallback = HashMap::new();
        if fallback_path.is_file() {
            for line in BufReader::new(File::open(fallback_path).expect("open fallback")).lines() {
                let line = line.expect("read fallback line");
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line).expect("parse fallback");
                let h = u64::from_str_radix(v["text_hash"].as_str().expect("text_hash"), 16)
                    .expect("hex hash");
                let vec: Vec<f32> = v["vector"]
                    .as_array()
                    .expect("vector")
                    .iter()
                    .map(|x| x.as_f64().expect("f64") as f32)
                    .collect();
                assert_eq!(vec.len(), dim);
                fallback.insert(h, vec);
            }
        }
        println!(
            "Loaded binary cache: {count} vectors (dim={dim}) + {} fallback vectors",
            fallback.len()
        );
        Self {
            dim,
            index,
            file: File::open(bin_path).expect("open bin"),
            fallback,
        }
    }

    fn get(&mut self, text: &str) -> Vec<f32> {
        let h = fnv1a(text.as_bytes());
        if let Some(&slot) = self.index.get(&h) {
            let byte_off = slot * (self.dim as u64) * 4;
            self.file.seek(SeekFrom::Start(byte_off)).expect("seek bin");
            let mut buf = vec![0u8; self.dim * 4];
            self.file.read_exact(&mut buf).expect("read vec");
            return buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
        }
        if let Some(v) = self.fallback.get(&h) {
            return v.clone();
        }
        panic!(
            "missing embedding for text hash {h:016x} (len={})",
            text.len()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let index_only = args.iter().any(|a| a == "--index-only");
    let pos: Vec<&str> = args
        .iter()
        .skip(1)
        .filter(|a| *a != "--index-only")
        .map(String::as_str)
        .collect();
    if pos.len() < 6 {
        eprintln!(
            "usage: load_erag_for_cli <bench_dir> <embed_f32> <fallback_jsonl> <pg_url> <store_name> <index_dir> [--index-only]"
        );
        std::process::exit(2);
    }
    let bench_dir = PathBuf::from(pos[0]);
    let embed_f32 = PathBuf::from(pos[1]);
    let fallback_jsonl = PathBuf::from(pos[2]);
    let pg_url = pos[3];
    let store_name = pos[4];
    let index_dir = PathBuf::from(pos[5]);

    let started = Instant::now();
    let mut cache = if index_only {
        None
    } else {
        Some(BinaryEmbedCache::open(&embed_f32, &fallback_jsonl))
    };
    let sources_dir = bench_dir.join("generated_data").join("sources");
    let mut paths = Vec::new();
    collect_files(&sources_dir, &mut paths);
    println!(
        "Found {} source files in {:.1}s (index_only={index_only})",
        paths.len(),
        started.elapsed().as_secs_f64()
    );

    let store = if let Some(ref c) = cache {
        let pg = PostgresStore::new(pg_url.to_string(), store_name.to_string());
        Some(MemoryStore::create(&pg, c.dim, false).expect("create postgres store"))
    } else {
        None
    };
    let scope = MemoryScope::new("memory");
    let chunk_options = ChunkOptions::default();

    let mut builder = SourceLexicalIndexBuilder::new();
    let mut pending = Vec::new();
    let mut docs_ingested = 0usize;
    let mut spans_ingested = 0usize;

    let ingest_start = Instant::now();
    for path in &paths {
        let Some(doc) = load_doc(&sources_dir, path) else {
            continue;
        };
        let seq = docs_ingested as i64;
        let meta = serde_json::json!({"path": doc.rel_path, "title": doc.title});
        let spans = ingest_episode(
            EpisodeInput {
                id: Some(doc.id.clone()),
                scope: scope.clone(),
                visibility: Visibility::Shared,
                policy_tags: Vec::new(),
                source_kind: SourceKind::Import,
                actor: ActorKind::External,
                sequence_no: seq,
                event_time_ms: doc.date_ms,
                valid_from_ms: None,
                valid_to_ms: None,
                raw_text: doc.text.clone(),
                blob_ref: Some(doc.rel_path.clone()),
                mime_type: Some("text/plain".to_string()),
                causal_parent_ids: Vec::new(),
                metadata_json: Some(meta.to_string()),
            },
            seq,
            &chunk_options,
        )
        .spans;
        let span_ids: Vec<String> = spans.iter().map(|s| s.id.clone()).collect();
        builder
            .add_source(IndexedSource {
                source_id: &doc.id,
                title: &doc.title,
                metadata: &doc.metadata,
                directory: &doc.directory,
                body: &doc.text,
                date_ms: doc.date_ms,
                summary: "",
                span_ids,
            })
            .expect("add lexical source");
        if let Some(ref mut c) = cache {
            for span in spans {
                let vec = c.get(&span.text);
                pending.push((span, vec));
                spans_ingested += 1;
            }
        } else {
            spans_ingested += spans.len();
        }
        docs_ingested += 1;
        if let Some(ref st) = store {
            if docs_ingested.is_multiple_of(BATCH_DOCS) {
                st.append_vector_spans(&pending)
                    .expect("append vector spans");
                pending.clear();
            }
        }
        if docs_ingested.is_multiple_of(50_000) {
            println!(
                "Processed {docs_ingested}/{} docs ({spans_ingested} spans) in {:.1}s",
                paths.len(),
                ingest_start.elapsed().as_secs_f64()
            );
        }
    }
    if let Some(ref st) = store {
        if !pending.is_empty() {
            st.append_vector_spans(&pending)
                .expect("append remaining spans");
            pending.clear();
        }
    }
    println!(
        "Processing complete: {docs_ingested} docs, {spans_ingested} spans in {:.1}s",
        ingest_start.elapsed().as_secs_f64()
    );

    let lex_start = Instant::now();
    println!("Writing SourceLexicalIndex to {}...", index_dir.display());
    builder.write(&index_dir).expect("write lexical index");
    println!(
        "SourceLexicalIndex written in {:.1}s (total {:.1}s)",
        lex_start.elapsed().as_secs_f64(),
        started.elapsed().as_secs_f64()
    );

    if let Some(ref st) = store {
        let hnsw_start = Instant::now();
        println!("Building HNSW index in Postgres...");
        st.ensure_span_hnsw_index(
            HnswIndexParams::new(MetricType::Cosine)
                .with_m(16)
                .with_ef_construction(100)
                .with_build_concurrency(1),
            Some(3),
        )
        .expect("build HNSW index");
        println!(
            "HNSW index ready in {:.1}s (total {:.1}s)",
            hnsw_start.elapsed().as_secs_f64(),
            started.elapsed().as_secs_f64()
        );
    }
}
