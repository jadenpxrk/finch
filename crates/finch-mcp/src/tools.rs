use serde_json::{json, Map, Value};

#[derive(Clone, Copy)]
enum ParamKind {
    String,
    Integer,
    Bool,
    Sort,
}

struct ParamSpec {
    name: &'static str,
    kind: ParamKind,
    positional: bool,
    required: bool,
    description: &'static str,
}

struct ToolSpec {
    mcp_name: &'static str,
    subcommand: &'static str,
    description: &'static str,
    params: &'static [ParamSpec],
}

const fn param(
    name: &'static str,
    kind: ParamKind,
    positional: bool,
    required: bool,
    description: &'static str,
) -> ParamSpec {
    ParamSpec {
        name,
        kind,
        positional,
        required,
        description,
    }
}

const SPECS: &[ToolSpec] = &[
    ToolSpec {
        mcp_name: "finch_context",
        subcommand: "context",
        description: "Returns the best passages of documents matching a question, with document metadata headers. Call this first.",
        params: &[
            param("question", ParamKind::String, true, true, "The question or rewritten search query."),
            param("source", ParamKind::String, false, false, "Only documents in this folder prefix."),
            param("after", ParamKind::String, false, false, "Only documents dated on or after YYYY-MM-DD."),
            param("before", ParamKind::String, false, false, "Only documents dated on or before YYYY-MM-DD."),
            param("sort", ParamKind::Sort, false, false, "Sort results by date: 'date' for newest first, 'oldest' for chronological oldest first."),
            param("sources", ParamKind::Integer, false, false, "Number of documents to return (default 20)."),
            param("pool", ParamKind::Integer, false, false, "Candidate pool size before reranking (default 120)."),
            param("chars", ParamKind::Integer, false, false, "Maximum output characters (default 95000)."),
            param("exact", ParamKind::Bool, false, false, "Rank by keywords only."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_find",
        subcommand: "find",
        description: "Lists matching documents with id, date, folder, title, and best matching line.",
        params: &[
            param("query", ParamKind::String, true, true, "Words to search for."),
            param("source", ParamKind::String, false, false, "Only documents in this folder prefix."),
            param("after", ParamKind::String, false, false, "Only documents dated on or after YYYY-MM-DD."),
            param("before", ParamKind::String, false, false, "Only documents dated on or before YYYY-MM-DD."),
            param("sort", ParamKind::Sort, false, false, "Sort results by date: 'date' for newest first, 'oldest' for chronological oldest first."),
            param("limit", ParamKind::Integer, false, false, "Number of documents to return (default 20)."),
            param("offset", ParamKind::Integer, false, false, "Number of documents to skip."),
            param("exact", ParamKind::Bool, false, false, "Rank by keywords only."),
            param("semantic", ParamKind::Bool, false, false, "Rank by meaning only."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_list",
        subcommand: "list",
        description: "Lists folders with document counts, or documents inside a folder.",
        params: &[
            param("source", ParamKind::String, true, false, "Folder prefix to browse. Omit to list top-level folders."),
            param("after", ParamKind::String, false, false, "Only documents dated on or after YYYY-MM-DD."),
            param("before", ParamKind::String, false, false, "Only documents dated on or before YYYY-MM-DD."),
            param("sort", ParamKind::Sort, false, false, "Sort results by date: 'date' for newest first, 'oldest' for chronological oldest first."),
            param("snippets", ParamKind::Bool, false, false, "Include a short first-line preview under each document."),
            param("timeline", ParamKind::Bool, false, false, "Scan documents chronologically (oldest first by default, default limit 100) with stored summaries directly from the index."),
            param("limit", ParamKind::Integer, false, false, "Number of documents to return (default 30, or 100 with timeline: true)."),
            param("offset", ParamKind::Integer, false, false, "Number of documents to skip."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_show",
        subcommand: "show",
        description: "Prints one document with its date, title, metadata, and referenced links.",
        params: &[
            param("id", ParamKind::String, true, true, "Document ID."),
            param("grep", ParamKind::String, false, false, "Print only paragraphs containing this term or regex."),
            param("lines", ParamKind::String, false, false, "Print only line range A-B, such as 40-120."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_links",
        subcommand: "links",
        description: "Lists outbound references, incoming backlinks, shared metadata links, and small-folder siblings for a document.",
        params: &[
            param("id", ParamKind::String, true, true, "Document ID."),
            param("limit", ParamKind::Integer, false, false, "Maximum linked documents per section (default 25)."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_similar",
        subcommand: "similar",
        description: "Lists documents similar by rare words and meaning to a given document.",
        params: &[
            param("id", ParamKind::String, true, true, "Document ID."),
            param("limit", ParamKind::Integer, false, false, "Number of similar documents (default 15)."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_grep",
        subcommand: "grep",
        description: "Finds exact regular expression matches across matching documents or every document in a small folder.",
        params: &[
            param("regex", ParamKind::String, true, true, "Regular expression pattern."),
            param("source", ParamKind::String, false, false, "Only documents in this folder prefix."),
            param("after", ParamKind::String, false, false, "Only documents dated on or after YYYY-MM-DD."),
            param("before", ParamKind::String, false, false, "Only documents dated on or before YYYY-MM-DD."),
            param("limit", ParamKind::Integer, false, false, "Number of matching documents to print (default 30)."),
            param("offset", ParamKind::Integer, false, false, "Number of matching documents to skip."),
            param("count", ParamKind::Bool, false, false, "Print only matching document count, total matching lines, and full folder breakdown."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_check",
        subcommand: "check",
        description: "Prints the lines of a document that contain exact text, or the closest matching lines.",
        params: &[
            param("id", ParamKind::String, true, true, "Document ID."),
            param("text", ParamKind::String, true, true, "Exact text to verify."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_facts",
        subcommand: "facts",
        description: "Lists, searches, or aggregates resolved structured facts, corrections, and version history from finch-memory across subjects, predicates, values, and dates.",
        params: &[
            param("query", ParamKind::String, true, false, "Optional search query over stored facts."),
            param("subject", ParamKind::String, false, false, "Filter facts by subject or entity name."),
            param("predicate", ParamKind::String, false, false, "Filter facts by predicate or attribute across all subjects."),
            param("value", ParamKind::String, false, false, "Filter facts whose resolved value or set members contain this text."),
            param("after", ParamKind::String, false, false, "Only facts effective on or after YYYY-MM-DD."),
            param("before", ParamKind::String, false, false, "Only facts effective on or before YYYY-MM-DD."),
            param("at", ParamKind::String, false, false, "Evaluate fact state as of YYYY-MM-DD."),
            param("sort", ParamKind::Sort, false, false, "Sort facts by effective date: 'date' for newest first, 'oldest' for chronological oldest first."),
            param("active", ParamKind::Bool, false, false, "Only return active supported facts, omitting deleted or stale slots."),
            param("history", ParamKind::Bool, false, false, "Include ordered version history for each matched fact slot."),
            param("limit", ParamKind::Integer, false, false, "Maximum number of facts to return (default 20, or 100 for predicate/value/date aggregations)."),
        ],
    },
];

const WRITE_SPECS: &[ToolSpec] = &[
    ToolSpec {
        mcp_name: "finch_remember",
        subcommand: "remember",
        description: "Stores a durable structured fact in finch-memory (superseding prior scalar values, or adding a set member with multi: true).",
        params: &[
            param("subject", ParamKind::String, false, true, "Fact subject or entity name."),
            param("predicate", ParamKind::String, false, true, "Fact attribute or relation name."),
            param("value", ParamKind::String, true, true, "Fact value to store."),
            param("source", ParamKind::String, false, false, "Optional provenance source document ID."),
            param("date", ParamKind::String, false, false, "Optional effective date (YYYY-MM-DD or ISO-8601)."),
            param("multi", ParamKind::Bool, false, false, "Store as a multi-valued set member instead of replacing scalar state."),
        ],
    },
    ToolSpec {
        mcp_name: "finch_resolve",
        subcommand: "resolve",
        description: "Records a correction (replace, retract, stale, or forget) against a stored fact slot and updates projected state.",
        params: &[
            param("subject", ParamKind::String, false, true, "Fact subject or entity name."),
            param("predicate", ParamKind::String, false, true, "Fact attribute or relation name."),
            param("replace", ParamKind::String, false, false, "Replacement value for the slot."),
            param("retract", ParamKind::Bool, false, false, "Retract the slot value."),
            param("stale", ParamKind::Bool, false, false, "Mark the slot value as stale."),
            param("forget", ParamKind::Bool, false, false, "Forget and hide the slot value."),
            param("reason", ParamKind::String, false, false, "Optional explanation for the correction."),
            param("date", ParamKind::String, false, false, "Optional effective date (YYYY-MM-DD or ISO-8601)."),
        ],
    },
];

pub(crate) fn build_cli_args(
    name: &str,
    arguments: &Value,
    allow_writes: bool,
) -> Result<Vec<String>, String> {
    let spec = SPECS
        .iter()
        .chain(if allow_writes {
            WRITE_SPECS.iter()
        } else {
            [].iter()
        })
        .find(|spec| spec.mcp_name == name)
        .ok_or_else(|| format!("unknown tool: {name}"))?;
    let obj = match arguments {
        Value::Null => Map::new(),
        Value::Object(map) => map.clone(),
        _ => return Err("arguments must be a JSON object".to_string()),
    };
    let mut args = vec![spec.subcommand.to_string()];
    for (key, value) in &obj {
        if value.is_null() {
            continue;
        }
        let Some(p) = spec.params.iter().find(|p| p.name == key) else {
            return Err(format!("unknown argument '{key}' for {name}"));
        };
        if p.positional {
            if !value.is_string() {
                return Err(format!("argument '{key}' must be a string"));
            }
            continue;
        }
        push_flag(&mut args, key, value, p.kind)?;
    }
    for p in spec.params.iter().filter(|p| !p.positional && p.required) {
        let present = match obj.get(p.name) {
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(v) => !v.is_null(),
            None => false,
        };
        if !present {
            return Err(format!("missing required argument '{}'", p.name));
        }
    }
    let mut positionals = Vec::new();
    for p in spec.params.iter().filter(|p| p.positional) {
        match obj.get(p.name) {
            Some(Value::String(s)) if !s.trim().is_empty() => positionals.push(s.clone()),
            Some(Value::String(_)) | Some(Value::Null) | None if !p.required => {}
            _ => return Err(format!("missing required string argument '{}'", p.name)),
        }
    }
    if !positionals.is_empty() {
        args.push("--".to_string());
        args.extend(positionals);
    }
    Ok(args)
}

fn push_flag(
    args: &mut Vec<String>,
    key: &str,
    value: &Value,
    kind: ParamKind,
) -> Result<(), String> {
    match kind {
        ParamKind::Bool => {
            let Some(enabled) = value.as_bool() else {
                return Err(format!("argument '{key}' must be a boolean"));
            };
            if enabled {
                args.push(format!("--{key}"));
            }
        }
        ParamKind::Integer => {
            let Some(num) = value.as_u64() else {
                return Err(format!("argument '{key}' must be a non-negative integer"));
            };
            args.push(format!("--{key}"));
            args.push(num.to_string());
        }
        ParamKind::String | ParamKind::Sort => {
            let Some(text) = value.as_str() else {
                return Err(format!("argument '{key}' must be a string"));
            };
            if matches!(kind, ParamKind::Sort) && !matches!(text, "date" | "oldest") {
                return Err(format!("argument '{key}' must be 'date' or 'oldest'"));
            }
            if !text.is_empty() {
                args.push(format!("--{key}"));
                args.push(text.to_string());
            }
        }
    }
    Ok(())
}

pub(crate) fn tool_definitions(allow_writes: bool) -> Value {
    let read_only = SPECS.iter().map(|spec| (spec, true, false));
    let writable = WRITE_SPECS
        .iter()
        .take(if allow_writes { WRITE_SPECS.len() } else { 0 })
        .map(|spec| (spec, false, spec.mcp_name == "finch_resolve"));
    let tools = read_only
        .chain(writable)
        .map(|(spec, is_read_only, is_destructive)| {
            let mut properties = Map::new();
            let mut required = Vec::new();
            for p in spec.params {
                let schema = match p.kind {
                    ParamKind::String => json!({"type": "string", "description": p.description}),
                    ParamKind::Integer => {
                        json!({"type": "integer", "minimum": 0, "description": p.description})
                    }
                    ParamKind::Bool => json!({"type": "boolean", "description": p.description}),
                    ParamKind::Sort => json!({
                        "type": "string",
                        "enum": ["date", "oldest"],
                        "description": p.description
                    }),
                };
                properties.insert(p.name.to_string(), schema);
                if p.required {
                    required.push(Value::String(p.name.to_string()));
                }
            }
            json!({
                "name": spec.mcp_name,
                "description": spec.description,
                "inputSchema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": false
                },
                "annotations": {
                    "readOnlyHint": is_read_only,
                    "destructiveHint": is_destructive,
                    "idempotentHint": is_read_only,
                    "openWorldHint": false
                }
            })
        })
        .collect::<Vec<_>>();
    Value::Array(tools)
}
