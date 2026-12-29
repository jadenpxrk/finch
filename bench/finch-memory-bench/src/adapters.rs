use std::collections::BTreeSet;
use std::ops::ControlFlow;

use super::*;

pub(crate) fn load_benchmark_cases_limited(
    kind: BenchmarkKind,
    input: &Path,
    limit: Option<usize>,
) -> ZResult<Vec<BenchCase>> {
    match kind {
        BenchmarkKind::EnterpriseRag => load_enterpriserag_cases_limited(input, limit),
        BenchmarkKind::LongMemEval => load_longmemeval_cases_limited(input, limit),
        BenchmarkKind::Memora => {
            let mut cases = load_memora_cases(input)?;
            if let Some(limit) = limit {
                cases.truncate(limit);
            }
            Ok(cases)
        }
        BenchmarkKind::Meme => load_meme_cases_limited(input, limit),
        BenchmarkKind::MemoryStress => load_memorystress_cases_limited(input, limit),
    }
}

#[derive(Debug, Clone)]
pub(crate) struct EnterpriseRagDocument {
    pub(crate) document_id: String,
    pub(crate) source_type: String,
    pub(crate) text: String,
    pub(crate) relative_path: String,
}

pub(crate) fn load_enterpriserag_cases_limited(
    input: &Path,
    limit: Option<usize>,
) -> ZResult<Vec<BenchCase>> {
    let questions_path = enterpriserag_questions_path(input)?;
    let reader = BufReader::new(File::open(&questions_path).map_err(Status::from)?);
    let mut cases = Vec::new();
    for (index, line) in std::io::BufRead::lines(reader).enumerate() {
        if limit.is_some_and(|limit| cases.len() >= limit) {
            break;
        }
        let line = line.map_err(Status::from)?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line).map_err(|error| {
            Status::invalid_argument(format!(
                "{}:{}: {error}",
                questions_path.display(),
                index + 1
            ))
        })?;
        let question_id = string_field(&row, "question_id")
            .ok_or_else(|| Status::invalid_argument("EnterpriseRAG question_id is missing"))?;
        let question = string_field(&row, "question")
            .ok_or_else(|| Status::invalid_argument("EnterpriseRAG question is missing"))?;
        let question_type =
            string_field(&row, "question_type").unwrap_or_else(|| "unknown".to_string());
        cases.push(BenchCase {
            benchmark: BenchmarkKind::EnterpriseRag.as_str().to_string(),
            case_id: question_id,
            memory_stream_id: "enterpriserag:corpus".to_string(),
            checkpoint_sequence: 0,
            task_type: question_type.clone(),
            question,
            answer: None,
            question_time_ms: None,
            events: Vec::new(),
            gold_event_ids: string_array_field(&row, "expected_doc_ids"),
            required_exact_tokens: Vec::new(),
            positive_evidence_terms: Vec::new(),
            negative_evidence_terms: Vec::new(),
            eval_questions: Vec::new(),
            metadata: json!({"question_type": question_type}),
        });
    }
    if cases.is_empty() {
        return Err(Status::invalid_argument(
            "EnterpriseRAG questions file contains no questions",
        ));
    }
    Ok(cases)
}

pub(crate) fn enterpriserag_questions_path(input: &Path) -> ZResult<PathBuf> {
    let path = if input.is_dir() {
        input.join("questions.jsonl")
    } else {
        input.to_path_buf()
    };
    if !path.is_file() {
        return Err(Status::invalid_argument(format!(
            "EnterpriseRAG questions file not found: {}",
            path.display()
        )));
    }
    Ok(path)
}

pub(crate) fn enterpriserag_sources_dir(input: &Path) -> ZResult<PathBuf> {
    let root = if input.is_dir() {
        input.to_path_buf()
    } else {
        input
            .parent()
            .ok_or_else(|| Status::invalid_argument("EnterpriseRAG input has no parent"))?
            .to_path_buf()
    };
    let path = root.join("generated_data").join("sources");
    if !path.is_dir() {
        return Err(Status::invalid_argument(format!(
            "EnterpriseRAG source directory not found: {}",
            path.display()
        )));
    }
    Ok(path)
}

pub(crate) fn collect_enterpriserag_document_paths(input: &Path) -> ZResult<Vec<PathBuf>> {
    let sources = enterpriserag_sources_dir(input)?;
    let mut paths = Vec::new();
    collect_enterpriserag_files(&sources, &mut paths)?;
    paths.sort();
    Ok(paths)
}

fn collect_enterpriserag_files(path: &Path, output: &mut Vec<PathBuf>) -> ZResult<()> {
    let mut entries = fs::read_dir(path)
        .map_err(Status::from)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(Status::from)?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_enterpriserag_files(&path, output)?;
        } else if matches!(
            path.extension().and_then(|value| value.to_str()),
            Some("json" | "txt")
        ) {
            output.push(path);
        }
    }
    Ok(())
}

pub(crate) fn load_enterpriserag_document(
    sources_dir: &Path,
    path: &Path,
) -> ZResult<Option<EnterpriseRagDocument>> {
    let relative_path = path
        .strip_prefix(sources_dir)
        .unwrap_or(path)
        .display()
        .to_string();
    let source_type = path
        .strip_prefix(sources_dir)
        .ok()
        .and_then(|relative| relative.components().next())
        .map(|component| component.as_os_str().to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    if path.extension().and_then(|value| value.to_str()) == Some("txt") {
        let file_name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        let Some(document_id) = enterpriserag_id_from_file_name(file_name) else {
            return Ok(None);
        };
        return Ok(Some(EnterpriseRagDocument {
            document_id,
            source_type,
            text: fs::read_to_string(path).map_err(Status::from)?,
            relative_path,
        }));
    }

    let value = read_json(path)?;
    let Some(document_id) = string_field(&value, "dataset_doc_uuid") else {
        return Ok(None);
    };
    let Some(title_field) = string_field(&value, "title_field_name") else {
        return Ok(None);
    };
    let Some(title_value) = value.get(&title_field) else {
        return Ok(None);
    };
    let Some(content_fields) = value.get("content_field_names").and_then(Value::as_array) else {
        return Ok(None);
    };
    if content_fields.is_empty() {
        return Ok(None);
    }
    let title = enterpriserag_value_text(title_value);
    let mut content = Vec::new();
    for field in content_fields {
        let Some(field) = field.as_str() else {
            return Ok(None);
        };
        let Some(field_value) = value.get(field) else {
            return Ok(None);
        };
        if content_fields.len() == 1 {
            content.push(enterpriserag_value_text(field_value));
        } else {
            content.push(format!(
                "{field}:\n{}",
                enterpriserag_value_text(field_value)
            ));
        }
    }
    Ok(Some(EnterpriseRagDocument {
        document_id,
        source_type,
        text: format!("{title}\n\n{}", content.join("\n\n")),
        relative_path,
    }))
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

fn enterpriserag_id_from_file_name(file_name: &str) -> Option<String> {
    let suffix = file_name.strip_prefix("dsid_")?;
    let hex = suffix
        .chars()
        .take_while(|character| character.is_ascii_hexdigit())
        .collect::<String>();
    (!hex.is_empty()).then(|| format!("dsid_{hex}"))
}

pub(crate) fn load_longmemeval_cases_limited(
    input: &Path,
    limit: Option<usize>,
) -> ZResult<Vec<BenchCase>> {
    let mut cases = Vec::new();
    read_limited_json_object_array(input, limit, |item| {
        let case = longmemeval_case_from_item(&item, cases.len())?;
        cases.push(case);
        Ok(())
    })?;
    Ok(cases)
}

pub(crate) fn read_limited_json_object_array<F>(
    input: &Path,
    limit: Option<usize>,
    mut on_item: F,
) -> ZResult<()>
where
    F: FnMut(Value) -> ZResult<()>,
{
    if limit == Some(0) {
        return Ok(());
    }

    let mut reader = BufReader::new(File::open(input).map_err(Status::from)?);
    let mut chunk = [0u8; 64 * 1024];
    let mut scanner = JsonObjectArrayScanner::default();

    loop {
        let n = reader.read(&mut chunk).map_err(Status::from)?;
        if n == 0 {
            if !scanner.started {
                return Err(Status::invalid_argument("LongMemEval input is empty"));
            }
            if scanner.reading {
                return Err(Status::invalid_argument(
                    "LongMemEval input ended inside an object",
                ));
            }
            return Ok(());
        }

        for &byte in &chunk[..n] {
            if scanner.push_byte(byte, limit, &mut on_item)?.is_break() {
                return Ok(());
            }
        }
    }
}

#[derive(Default)]
struct JsonObjectArrayScanner {
    started: bool,
    reading: bool,
    value: Vec<u8>,
    depth: i32,
    in_string: bool,
    escaped: bool,
    count: usize,
}

impl JsonObjectArrayScanner {
    fn push_byte<F>(
        &mut self,
        byte: u8,
        limit: Option<usize>,
        on_item: &mut F,
    ) -> ZResult<ControlFlow<()>>
    where
        F: FnMut(Value) -> ZResult<()>,
    {
        if !self.started {
            self.start(byte)?;
            return Ok(ControlFlow::Continue(()));
        }

        if !self.reading {
            if byte.is_ascii_whitespace() || byte == b',' {
                return Ok(ControlFlow::Continue(()));
            }
            if byte == b']' {
                return Ok(ControlFlow::Break(()));
            }
            if byte != b'{' {
                return Err(Status::invalid_argument(
                    "LongMemEval array items must be objects",
                ));
            }
            self.reading = true;
            self.value.clear();
            self.depth = 0;
            self.in_string = false;
            self.escaped = false;
        }

        self.value.push(byte);
        if self.in_string {
            if self.escaped {
                self.escaped = false;
            } else if byte == b'\\' {
                self.escaped = true;
            } else if byte == b'"' {
                self.in_string = false;
            }
            return Ok(ControlFlow::Continue(()));
        }

        match byte {
            b'"' => self.in_string = true,
            b'{' | b'[' => self.depth += 1,
            b'}' | b']' => return self.close_delimiter(limit, on_item),
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }

    fn start(&mut self, byte: u8) -> ZResult<()> {
        if byte.is_ascii_whitespace() {
            return Ok(());
        }
        if byte != b'[' {
            return Err(Status::invalid_argument(
                "LongMemEval input must be a JSON array",
            ));
        }
        self.started = true;
        Ok(())
    }

    fn close_delimiter<F>(
        &mut self,
        limit: Option<usize>,
        on_item: &mut F,
    ) -> ZResult<ControlFlow<()>>
    where
        F: FnMut(Value) -> ZResult<()>,
    {
        self.depth -= 1;
        if self.depth < 0 {
            return Err(Status::invalid_argument(
                "LongMemEval input has mismatched JSON delimiters",
            ));
        }
        if self.depth != 0 {
            return Ok(ControlFlow::Continue(()));
        }
        let item = serde_json::from_slice::<Value>(&self.value)
            .map_err(|err| Status::internal(err.to_string()))?;
        on_item(item)?;
        self.count += 1;
        self.reading = false;
        self.value.clear();
        if limit.is_some_and(|limit| self.count >= limit) {
            return Ok(ControlFlow::Break(()));
        }
        Ok(ControlFlow::Continue(()))
    }
}

pub(crate) fn longmemeval_case_from_item(item: &Value, index: usize) -> ZResult<BenchCase> {
    let id = string_field(item, "question_id").unwrap_or_else(|| format!("case_{index}"));
    let question = string_field(item, "question").unwrap_or_default();
    let answer = string_field(item, "answer");
    let required_exact_tokens = exact_tokens(&json!({
        "question": &question,
        "answer": &answer,
    }));
    let session_ids = string_array_field(item, "haystack_session_ids");
    let empty = Vec::new();
    let dates = item
        .get("haystack_dates")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let sessions = item
        .get("haystack_sessions")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let mut events = Vec::new();
    let mut gold_event_ids = Vec::new();
    for (session_idx, session) in sessions.iter().enumerate() {
        let session_id = session_ids
            .get(session_idx)
            .cloned()
            .unwrap_or_else(|| format!("session_{session_idx}"));
        let event_time_ms = dates.get(session_idx).and_then(parse_time_ms);
        let turns = session.as_array().unwrap_or(&empty);
        for (turn_idx, turn) in turns.iter().enumerate() {
            let text = string_field(turn, "content").unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            let has_answer = turn
                .get("has_answer")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let event_id = format!("{session_id}:{session_idx}:{turn_idx}");
            if has_answer {
                gold_event_ids.push(event_id.clone());
            }
            events.push(BenchEvent {
                event_id,
                session_id: session_id.clone(),
                actor: string_field(turn, "role").unwrap_or_else(|| "user".to_string()),
                text,
                event_time_ms,
                metadata: serde_json::json!({
                    "session_id": session_id,
                    "turn_index": turn_idx
                }),
            });
        }
    }
    Ok(BenchCase {
        benchmark: BenchmarkKind::LongMemEval.as_str().to_string(),
        case_id: id.clone(),
        memory_stream_id: id,
        checkpoint_sequence: 0,
        task_type: string_field(item, "question_type").unwrap_or_default(),
        question,
        answer,
        question_time_ms: item.get("question_date").and_then(parse_time_ms),
        events,
        gold_event_ids,
        required_exact_tokens,
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    })
}

pub(crate) fn load_memora_cases(input: &Path) -> ZResult<Vec<BenchCase>> {
    let mut cases = Vec::new();
    for persona_dir in sorted_dirs(input)? {
        let persona = persona_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("persona")
            .to_string();
        let conversations = load_memora_events(&persona_dir, &persona)?;
        let eval_file = persona_dir.join(format!("evaluation_questions_{persona}.json"));
        if !eval_file.exists() {
            continue;
        }
        let eval = read_json(&eval_file)?;
        let questions = eval
            .get("questions")
            .and_then(Value::as_object)
            .ok_or_else(|| Status::invalid_argument("Memora evaluation file missing questions"))?;
        for (task_type, list) in questions {
            for question in list.as_array().cloned().unwrap_or_default() {
                let case = memora_case(&persona, task_type, &question, &conversations, cases.len());
                cases.push(case);
            }
        }
    }
    Ok(cases)
}

fn memora_case(
    persona: &str,
    task_type: &str,
    question: &Value,
    conversations: &[BenchEvent],
    case_index: usize,
) -> BenchCase {
    let question_id =
        string_field(question, "question_id").unwrap_or_else(|| format!("{persona}_{case_index}"));
    let question_time_ms = question.get("question_date").and_then(parse_time_ms);
    let positive_terms = evidence_terms(question.get("memory_evidence"));
    let negative_terms = evidence_terms(question.get("forgetting_evidence"));
    let eval_questions = memora_eval_questions(question);
    let case_events = conversations
        .iter()
        .filter(|event| {
            question_time_ms
                .zip(event.event_time_ms)
                .is_none_or(|(q, e)| e <= q)
        })
        .cloned()
        .collect::<Vec<_>>();
    let gold_event_ids = case_events
        .iter()
        .filter(|event| {
            positive_terms
                .iter()
                .any(|term| contains_folded(&event.text, term))
        })
        .map(|event| event.event_id.clone())
        .collect();
    BenchCase {
        benchmark: BenchmarkKind::Memora.as_str().to_string(),
        case_id: format!("{persona}:{question_id}"),
        memory_stream_id: format!("{persona}:{question_id}"),
        checkpoint_sequence: 0,
        task_type: task_type.to_string(),
        question: string_field(question, "question").unwrap_or_default(),
        answer: None,
        question_time_ms,
        events: case_events,
        gold_event_ids,
        required_exact_tokens: exact_tokens(question),
        positive_evidence_terms: positive_terms,
        negative_evidence_terms: negative_terms,
        eval_questions,
        metadata: Value::Null,
    }
}

pub(crate) fn load_memora_events(persona_dir: &Path, _persona: &str) -> ZResult<Vec<BenchEvent>> {
    let conv_dir = persona_dir.join("conversations");
    let mut events = Vec::new();
    for file in sorted_files(&conv_dir)? {
        if file.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let session = read_json(&file)?;
        let session_id = string_field(&session, "session_id")
            .or_else(|| session.get("session_id").map(|value| value.to_string()))
            .unwrap_or_else(|| {
                file.file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("session")
                    .to_string()
            });
        let event_time_ms = session.get("date").and_then(parse_time_ms);
        let conversation = session
            .get("conversation")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (turn_idx, turn) in conversation.iter().enumerate() {
            let text = string_field(turn, "message")
                .or_else(|| string_field(turn, "content"))
                .unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            events.push(BenchEvent {
                event_id: format!("{session_id}:{turn_idx}"),
                session_id: session_id.clone(),
                actor: string_field(turn, "speaker").unwrap_or_else(|| "user".to_string()),
                text,
                event_time_ms,
                metadata: serde_json::json!({
                    "session_id": session_id,
                    "turn_index": turn_idx
                }),
            });
        }
    }
    Ok(events)
}

pub(crate) fn load_meme_cases_limited(
    input: &Path,
    limit: Option<usize>,
) -> ZResult<Vec<BenchCase>> {
    let files = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        sorted_files(input)?
            .into_iter()
            .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
            .collect()
    };
    let split = input
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("meme")
        .to_string();
    let mut cases = Vec::new();
    let mut stream_index = 0usize;
    for file in files {
        let value = read_json(&file)?;
        if let Some(episodes) = value.as_array() {
            for episode in episodes {
                append_meme_episode_cases(episode, &split, stream_index, &mut cases, limit)?;
                stream_index += 1;
                if limit.is_some_and(|limit| cases.len() >= limit) {
                    break;
                }
            }
        } else {
            append_meme_episode_cases(&value, &split, stream_index, &mut cases, limit)?;
        }
        if limit.is_some_and(|limit| cases.len() >= limit) {
            break;
        }
    }
    Ok(cases)
}

fn append_meme_episode_cases(
    episode: &Value,
    split: &str,
    stream_index: usize,
    cases: &mut Vec<BenchCase>,
    limit: Option<usize>,
) -> ZResult<()> {
    let episode_id = string_field(episode, "episode_id").unwrap_or_else(|| cases.len().to_string());
    let evidence_indices = episode
        .get("evidence_session_indices")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_u64)
                .map(|value| value as usize)
                .collect::<BTreeSet<_>>()
        })
        .unwrap_or_default();
    let empty = Vec::new();
    let session_values = episode
        .get("sessions")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let mut sessions = Vec::new();
    for (session_idx, session) in session_values.iter().enumerate() {
        let event_time_ms = session.get("timestamp").and_then(parse_time_ms);
        let turns = session
            .get("conversation")
            .and_then(Value::as_array)
            .unwrap_or(&empty);
        sessions.push(conversation_turn_events(session_idx, turns, event_time_ms));
    }
    let meme_episode = MemeEpisode {
        split,
        episode_id,
        stream_index,
        evidence_indices,
        sessions,
    };

    for block_name in ["before_questions", "after_questions"] {
        let Some(block) = episode.get(block_name) else {
            continue;
        };
        if append_meme_block_cases(&meme_episode, block_name, block, cases, limit).is_break() {
            return Ok(());
        }
    }
    Ok(())
}

struct MemeEpisode<'a> {
    split: &'a str,
    episode_id: String,
    stream_index: usize,
    evidence_indices: BTreeSet<usize>,
    sessions: Vec<Vec<BenchEvent>>,
}

fn append_meme_block_cases(
    episode: &MemeEpisode,
    block_name: &str,
    block: &Value,
    cases: &mut Vec<BenchCase>,
    limit: Option<usize>,
) -> ControlFlow<()> {
    let sessions = &episode.sessions;
    let position = block
        .get("position_after_session")
        .and_then(Value::as_u64)
        .map(|value| value as usize);
    let visible_sessions = position
        .map(|idx| idx.saturating_add(1).min(sessions.len()))
        .unwrap_or(sessions.len());
    let question_time_ms = block.get("timestamp").and_then(parse_time_ms);
    let empty = Vec::new();
    let questions = block
        .get("questions")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    for (question_idx, question) in questions.iter().enumerate() {
        if limit.is_some_and(|limit| cases.len() >= limit) {
            return ControlFlow::Break(());
        }
        let question_text = string_field(question, "question")
            .or_else(|| string_field(question, "question_template"))
            .unwrap_or_default();
        let answer = meme_answer(question);
        let task_type = string_field(question, "task_type")
            .or_else(|| string_field(question, "type"))
            .unwrap_or_default();
        let events = sessions
            .iter()
            .take(visible_sessions)
            .flat_map(|session| session.iter().cloned())
            .collect::<Vec<_>>();
        let gold_event_ids = sessions
            .iter()
            .enumerate()
            .take(visible_sessions)
            .filter(|(session_idx, _)| episode.evidence_indices.contains(session_idx))
            .flat_map(|(_, events)| events.iter().map(|event| event.event_id.clone()))
            .collect();
        let (split, episode_id) = (episode.split, &episode.episode_id);
        let stream_index = episode.stream_index;
        cases.push(BenchCase {
            benchmark: BenchmarkKind::Meme.as_str().to_string(),
            case_id: format!("{split}:episode_{episode_id}:{block_name}:{question_idx}"),
            memory_stream_id: format!("stream_{stream_index:04}"),
            checkpoint_sequence: match block_name {
                "before_questions" => 0,
                _ => 1,
            },
            task_type: task_type.clone(),
            question: question_text.clone(),
            answer: answer.clone(),
            question_time_ms,
            events,
            gold_event_ids,
            required_exact_tokens: Vec::new(),
            positive_evidence_terms: Vec::new(),
            negative_evidence_terms: Vec::new(),
            eval_questions: Vec::new(),
            metadata: Value::Null,
        });
    }
    ControlFlow::Continue(())
}

fn conversation_turn_events(
    session_idx: usize,
    turns: &[Value],
    event_time_ms: Option<i64>,
) -> Vec<BenchEvent> {
    let session_id = format!("session_{session_idx:04}");
    let mut events = Vec::new();
    for (turn_idx, turn) in turns.iter().enumerate() {
        let text = string_field(turn, "content")
            .or_else(|| string_field(turn, "message"))
            .unwrap_or_default();
        if text.trim().is_empty() {
            continue;
        }
        events.push(BenchEvent {
            event_id: format!("event_{session_idx:04}_{turn_idx:04}"),
            session_id: session_id.clone(),
            actor: string_field(turn, "role")
                .or_else(|| string_field(turn, "speaker"))
                .unwrap_or_else(|| "user".to_string()),
            text,
            event_time_ms,
            metadata: Value::Null,
        });
    }
    events
}

fn meme_answer(question: &Value) -> Option<String> {
    string_field(question, "gold_answer").or_else(|| string_field(question, "expected_answer"))
}

pub(crate) fn load_memorystress_cases_limited(
    input: &Path,
    limit: Option<usize>,
) -> ZResult<Vec<BenchCase>> {
    let value = read_json(input)?;
    if !value.is_object() {
        return Err(Status::invalid_argument(
            "MemoryStress input must be a JSON object with sessions and questions",
        ));
    }
    let session_values = value
        .get("sessions")
        .and_then(Value::as_array)
        .ok_or_else(|| Status::invalid_argument("MemoryStress input missing sessions"))?;
    let sessions = session_values
        .iter()
        .enumerate()
        .map(|(session_idx, session)| memorystress_session(session_idx, session))
        .collect::<Vec<_>>();

    let mut cases = Vec::new();
    let questions = value
        .get("questions")
        .and_then(Value::as_array)
        .ok_or_else(|| Status::invalid_argument("MemoryStress input missing questions"))?;
    for question in questions {
        if limit.is_some_and(|limit| cases.len() >= limit) {
            break;
        }
        let case = memorystress_case(question, &sessions, cases.len());
        cases.push(case);
    }
    Ok(cases)
}

fn memorystress_session(session_idx: usize, session: &Value) -> MemoryStressSession {
    let empty = Vec::new();
    let event_time_ms = session
        .get("simulated_date")
        .or_else(|| session.get("date"))
        .and_then(parse_time_ms);
    let planted_fact_ids = string_array_field(session, "planted_fact_ids")
        .into_iter()
        .collect::<BTreeSet<_>>();
    let phase = session
        .get("phase")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let turns = session
        .get("turns")
        .or_else(|| session.get("conversation"))
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    MemoryStressSession {
        phase,
        planted_fact_ids,
        events: conversation_turn_events(session_idx, turns, event_time_ms),
    }
}

fn memorystress_case(
    question: &Value,
    sessions: &[MemoryStressSession],
    case_index: usize,
) -> BenchCase {
    let phase_asked = question
        .get("phase_asked")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .clamp(1, 4) as usize;
    let visible_phase = phase_asked.min(3);
    let events = sessions
        .iter()
        .filter(|session| session.phase <= visible_phase)
        .flat_map(|session| session.events.iter().cloned())
        .collect::<Vec<_>>();
    let target_fact_ids = string_array_field(question, "target_fact_ids")
        .into_iter()
        .collect::<BTreeSet<_>>();
    let gold_event_ids = sessions
        .iter()
        .filter(|session| {
            session.phase <= visible_phase
                && session
                    .planted_fact_ids
                    .iter()
                    .any(|fact_id| target_fact_ids.contains(fact_id))
        })
        .flat_map(|session| session.events.iter().map(|event| event.event_id.clone()))
        .collect();
    let question_text = string_field(question, "question").unwrap_or_default();
    let answer = string_field(question, "answer")
        .or_else(|| string_field(question, "gold_answer"))
        .or_else(|| string_field(question, "expected_answer"));
    let question_id =
        string_field(question, "question_id").unwrap_or_else(|| format!("Q{:03}", case_index + 1));
    let question_time_ms = question
        .get("question_date")
        .and_then(parse_time_ms)
        .or_else(|| events.iter().rev().find_map(|event| event.event_time_ms));
    BenchCase {
        benchmark: BenchmarkKind::MemoryStress.as_str().to_string(),
        case_id: question_id,
        memory_stream_id: "stream_0000".to_string(),
        checkpoint_sequence: phase_asked.saturating_sub(1),
        task_type: string_field(question, "question_type").unwrap_or_default(),
        question: question_text,
        answer,
        question_time_ms,
        events,
        gold_event_ids,
        required_exact_tokens: Vec::new(),
        positive_evidence_terms: Vec::new(),
        negative_evidence_terms: Vec::new(),
        eval_questions: Vec::new(),
        metadata: Value::Null,
    }
}

struct MemoryStressSession {
    phase: usize,
    planted_fact_ids: BTreeSet<String>,
    events: Vec<BenchEvent>,
}
