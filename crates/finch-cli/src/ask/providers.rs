use super::{
    ToolResultItem, ANTHROPIC_URL, BETAS, DEFAULT_MODEL, GEMINI_URL_BASE, GOOGLE_TOKEN_URL,
    MAX_TOKENS, RETRIES, VERTEX_URL_BASE,
};
use crate::Options;
use finch_types::{Status, ZResult};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const FIREWORKS_URL_BASE: &str = "https://api.fireworks.ai/inference/v1";
const OPENAI_URL_BASE: &str = "https://api.openai.com/v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Provider {
    Anthropic,
    Gemini,
    OpenAiCompat,
}

pub(super) fn provider_for(model: &str) -> Provider {
    if model.starts_with("gemini-") {
        Provider::Gemini
    } else if model.starts_with("claude-") {
        Provider::Anthropic
    } else {
        Provider::OpenAiCompat
    }
}

#[derive(Clone)]
pub(super) enum ProviderAuth {
    AnthropicKey(String),
    GeminiApiKey {
        key: String,
        vertex: bool,
    },
    VertexAdc {
        project: String,
        location: String,
        client_id: String,
        client_secret: String,
        refresh_token: String,
    },
    OpenAiCompat {
        key: String,
        base_url: String,
    },
}

pub(super) fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

pub(super) fn auth_for(provider: Provider, model: &str) -> ZResult<ProviderAuth> {
    match provider {
        Provider::Anthropic => env_nonempty("ANTHROPIC_API_KEY")
            .map(ProviderAuth::AnthropicKey)
            .ok_or_else(|| Status::invalid_argument("set ANTHROPIC_API_KEY")),
        Provider::Gemini => gemini_auth(),
        Provider::OpenAiCompat => openai_compat_auth(model),
    }
}

fn openai_compat_auth(model: &str) -> ZResult<ProviderAuth> {
    if model.starts_with("accounts/fireworks/") {
        let key = env_nonempty("FIREWORKS_API_KEY")
            .or_else(|| env_nonempty("OPENAI_API_KEY"))
            .ok_or_else(|| Status::invalid_argument("set FIREWORKS_API_KEY"))?;
        let base_url = env_nonempty("FINCH_OPENAI_BASE_URL")
            .or_else(|| env_nonempty("FIREWORKS_BASE_URL"))
            .unwrap_or_else(|| FIREWORKS_URL_BASE.to_string());
        Ok(ProviderAuth::OpenAiCompat { key, base_url })
    } else {
        let key = env_nonempty("OPENAI_API_KEY")
            .ok_or_else(|| Status::invalid_argument("set OPENAI_API_KEY"))?;
        let base_url = env_nonempty("FINCH_OPENAI_BASE_URL")
            .or_else(|| env_nonempty("OPENAI_BASE_URL"))
            .unwrap_or_else(|| OPENAI_URL_BASE.to_string());
        Ok(ProviderAuth::OpenAiCompat { key, base_url })
    }
}

pub(super) fn wants_vertex(
    vertex_flag: Option<&str>,
    project: Option<&str>,
    location: Option<&str>,
) -> bool {
    vertex_flag.is_some_and(|v| matches!(v, "1" | "true" | "TRUE" | "yes"))
        || project.is_some_and(|v| !v.is_empty())
        || location.is_some_and(|v| !v.is_empty())
}

pub(super) fn resolve_gemini_auth(
    vertex_flag: Option<&str>,
    project: Option<&str>,
    location: Option<&str>,
    api_key: Option<String>,
    load_adc: impl FnOnce() -> ZResult<Option<ProviderAuth>>,
) -> ZResult<ProviderAuth> {
    let vertex = wants_vertex(vertex_flag, project, location);
    let pinned_routing = project.is_some_and(|v| !v.is_empty())
        || location.is_some_and(|v| !v.is_empty() && v != "global");
    if vertex {
        if let Some(adc) = load_adc()? {
            return Ok(adc);
        }
        if pinned_routing {
            return Err(Status::invalid_argument(
                "Vertex ADC credentials are required when FINCH_VERTEX_PROJECT or a non-global FINCH_VERTEX_LOCATION is set",
            ));
        }
        if let Some(key) = api_key {
            return Ok(ProviderAuth::GeminiApiKey { key, vertex: true });
        }
    } else {
        if let Some(key) = api_key {
            return Ok(ProviderAuth::GeminiApiKey { key, vertex: false });
        }
        if let Some(adc) = load_adc()? {
            return Ok(adc);
        }
    }
    Err(Status::invalid_argument(
        "set GEMINI_API_KEY or configure Vertex ADC (gcloud auth application-default login)",
    ))
}

fn gemini_auth() -> ZResult<ProviderAuth> {
    let vertex_flag = env_nonempty("FINCH_GEMINI_VERTEX");
    let project = env_nonempty("FINCH_VERTEX_PROJECT");
    let location = env_nonempty("FINCH_VERTEX_LOCATION");
    let api_key = env_nonempty("GEMINI_API_KEY").or_else(|| env_nonempty("GOOGLE_API_KEY"));
    resolve_gemini_auth(
        vertex_flag.as_deref(),
        project.as_deref(),
        location.as_deref(),
        api_key,
        load_vertex_adc,
    )
}

fn default_adc_path() -> Option<PathBuf> {
    if let Some(path) = env_nonempty("GOOGLE_APPLICATION_CREDENTIALS") {
        return Some(PathBuf::from(path));
    }
    let home = env_nonempty("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("gcloud")
            .join("application_default_credentials.json"),
    )
}

fn load_vertex_adc() -> ZResult<Option<ProviderAuth>> {
    let Some(path) = default_adc_path() else {
        return Ok(None);
    };
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path).map_err(Status::from)?;
    parse_vertex_adc(
        &text,
        env_nonempty("FINCH_VERTEX_PROJECT")
            .or_else(|| env_nonempty("GOOGLE_CLOUD_PROJECT"))
            .as_deref(),
        env_nonempty("FINCH_VERTEX_LOCATION").as_deref(),
    )
    .map(Some)
}

pub(super) fn parse_vertex_adc(
    json_text: &str,
    project_override: Option<&str>,
    location_override: Option<&str>,
) -> ZResult<ProviderAuth> {
    let val: Value = serde_json::from_str(json_text)
        .map_err(|e| Status::invalid_argument(format!("bad ADC credentials JSON: {e}")))?;
    if let Some(cred_type) = val["type"].as_str() {
        if cred_type != "authorized_user" {
            return Err(Status::invalid_argument(format!(
                "unsupported ADC credential type '{cred_type}'; expected authorized_user"
            )));
        }
    }
    let field = |name: &str| {
        val[name]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .ok_or_else(|| Status::invalid_argument(format!("ADC JSON missing {name}")))
    };
    let project = project_override
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| field("quota_project_id").ok())
        .ok_or_else(|| {
            Status::invalid_argument("set FINCH_VERTEX_PROJECT or ADC quota_project_id")
        })?;
    let location = location_override
        .filter(|s| !s.is_empty())
        .unwrap_or("global")
        .to_string();
    validate_vertex_segment("project", &project)?;
    validate_vertex_location(&location)?;
    Ok(ProviderAuth::VertexAdc {
        project,
        location,
        client_id: field("client_id")?,
        client_secret: field("client_secret")?,
        refresh_token: field("refresh_token")?,
    })
}

fn validate_vertex_location(location: &str) -> ZResult<()> {
    let valid = !location.is_empty()
        && location.len() <= 63
        && !location.starts_with('-')
        && !location.ends_with('-')
        && location
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if valid {
        Ok(())
    } else {
        Err(Status::invalid_argument(format!(
            "invalid Vertex location '{location}'; expected 'global' or a region like 'us-central1'"
        )))
    }
}

fn validate_vertex_segment(label: &str, value: &str) -> ZResult<()> {
    let valid = !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'));
    if valid {
        Ok(())
    } else {
        Err(Status::invalid_argument(format!(
            "invalid Vertex {label} '{value}'"
        )))
    }
}

pub(super) struct ApiTarget<'a> {
    pub(super) model: &'a str,
    pub(super) auth: &'a ProviderAuth,
    pub(super) effort: &'a str,
}

pub(super) fn validated_auth(
    model: &str,
    effort: &str,
    explicit_effort: bool,
) -> ZResult<ProviderAuth> {
    let provider = provider_for(model);
    validate_effort(provider, model, effort, explicit_effort)?;
    auth_for(provider, model)
}

pub(super) fn ask_model(options: &Options) -> String {
    options
        .flag("model")
        .map(str::to_string)
        .or_else(|| std::env::var("FINCH_ASK_MODEL").ok())
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

pub(super) fn resolve_synth_model(
    flag: Option<&str>,
    env_synth: Option<&str>,
    fallback: &str,
) -> String {
    flag.filter(|v| !v.is_empty())
        .or_else(|| env_synth.filter(|v| !v.is_empty()))
        .unwrap_or(fallback)
        .to_string()
}

pub(super) fn should_run_synthesis(verify: bool, has_pass2: bool, distinct_synth: bool) -> bool {
    distinct_synth || (verify && has_pass2)
}

pub(super) fn synth_model(options: &Options) -> String {
    let env_synth = env_nonempty("FINCH_SYNTH_MODEL");
    let fallback = ask_model(options);
    resolve_synth_model(options.flag("synth-model"), env_synth.as_deref(), &fallback)
}

pub(super) struct TurnResponse {
    pub(super) usage: Value,
    pub(super) refusal: bool,
    pub(super) assistant_payload: Value,
    pub(super) uses: Vec<Value>,
}

pub(super) fn build_request(
    provider: Provider,
    model: &str,
    user_text: &str,
    effort: &str,
    system: &str,
    tool_defs: &Value,
    with_context_mgmt: bool,
) -> Value {
    match provider {
        Provider::Anthropic => {
            let mut req = json!({
                "model": model,
                "max_tokens": MAX_TOKENS,
                "system": system,
                "tools": tool_defs,
                "fallbacks": "default",
                "messages": [{"role": "user", "content": user_text}],
            });
            if anthropic_supports_effort(model) {
                req["output_config"] = json!({"effort": effort});
            }
            if with_context_mgmt {
                req["cache_control"] = json!({"type": "ephemeral"});
                req["context_management"] = json!({"edits": [{
                    "type": "clear_tool_uses_20250919",
                    "trigger": {"type": "input_tokens", "value": 82_000},
                    "keep": {"type": "tool_uses", "value": 14},
                    "clear_at_least": {"type": "input_tokens", "value": 20_000},
                    "exclude_tools": ["answer"],
                }]});
            }
            req
        }
        Provider::Gemini => {
            let mut gen_cfg = json!({"maxOutputTokens": MAX_TOKENS});
            if gemini_supports_thinking_level(model) {
                gen_cfg["thinkingConfig"] =
                    json!({"thinkingLevel": gemini_thinking_level(model, effort)});
            }
            json!({
                "systemInstruction": {"parts": [{"text": system}]},
                "generationConfig": gen_cfg,
                "tools": [{"functionDeclarations": anthropic_tools_to_gemini(tool_defs)}],
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            })
        }
        Provider::OpenAiCompat => json!({
            "model": model,
            "max_tokens": MAX_TOKENS,
            "tools": anthropic_tools_to_openai(tool_defs),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
        }),
    }
}

fn gemini_supports_thinking_level(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    !lower.starts_with("gemini-1") && !lower.starts_with("gemini-2")
}

pub(super) fn normalize_effort(effort: &str) -> String {
    effort.trim().to_ascii_lowercase()
}

fn supports_xhigh(provider: Provider, model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    match provider {
        Provider::Anthropic => {
            lower.contains("opus-4-7")
                || lower.contains("opus-4.7")
                || lower.contains("opus-4-8")
                || lower.contains("opus-4.8")
                || lower.contains("opus-5")
                || lower.contains("sonnet-5")
                || lower.contains("haiku-5")
                || lower.contains("fable-5")
                || lower.contains("mythos-5")
                || lower.contains("opus-6")
                || lower.contains("sonnet-6")
                || lower.contains("haiku-6")
                || lower.contains("fable-6")
                || lower.contains("mythos-6")
        }
        Provider::Gemini => lower.contains("hydrogen") || lower.contains("neon"),
        Provider::OpenAiCompat => false,
    }
}

fn anthropic_supports_effort(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("opus-4-5")
        || lower.contains("opus-4.5")
        || lower.contains("opus-4-6")
        || lower.contains("opus-4.6")
        || lower.contains("sonnet-4-6")
        || lower.contains("sonnet-4.6")
        || lower.contains("sonnet-4-7")
        || lower.contains("sonnet-4.7")
        || lower.contains("sonnet-4-8")
        || lower.contains("sonnet-4.8")
        || supports_xhigh(Provider::Anthropic, model)
}

fn supports_max_effort(provider: Provider, model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    match provider {
        Provider::Anthropic => !lower.contains("opus-4-5") && !lower.contains("opus-4.5"),
        Provider::Gemini => true,
        Provider::OpenAiCompat => false,
    }
}

pub(super) fn validate_effort(
    provider: Provider,
    model: &str,
    effort: &str,
    explicit_effort: bool,
) -> ZResult<()> {
    if provider == Provider::Anthropic && !anthropic_supports_effort(model) {
        return if explicit_effort {
            Err(Status::invalid_argument(format!(
                "unsupported --effort '{effort}' for model '{model}'"
            )))
        } else {
            Ok(())
        };
    }
    let valid = match effort {
        "low" | "medium" | "high" => true,
        "max" => supports_max_effort(provider, model),
        "xhigh" => supports_xhigh(provider, model),
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        Err(Status::invalid_argument(format!(
            "unsupported --effort '{effort}' for model '{model}'"
        )))
    }
}

pub(super) fn gemini_thinking_level(model: &str, effort: &str) -> &'static str {
    match effort {
        "low" => "LOW",
        "high" => "HIGH",
        "xhigh" | "max" if supports_xhigh(Provider::Gemini, model) => "XHIGH",
        "xhigh" | "max" => "HIGH",
        _ => "MEDIUM",
    }
}

pub(super) fn anthropic_tools_to_openai(tool_defs: &Value) -> Value {
    let tools = tool_defs
        .as_array()
        .into_iter()
        .flatten()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                }
            })
        })
        .collect::<Vec<_>>();
    Value::Array(tools)
}

pub(super) fn anthropic_tools_to_gemini(tool_defs: &Value) -> Value {
    let decls = tool_defs
        .as_array()
        .into_iter()
        .flatten()
        .map(|tool| {
            json!({
                "name": tool["name"],
                "description": tool["description"],
                "parameters": to_gemini_schema(&tool["input_schema"]),
            })
        })
        .collect::<Vec<_>>();
    Value::Array(decls)
}

fn to_gemini_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };
    let mut out = serde_json::Map::new();
    for (k, v) in obj {
        if k == "additionalProperties" {
            continue;
        }
        let mapped = match k.as_str() {
            "type" => v
                .as_str()
                .map_or_else(|| v.clone(), |t| json!(t.to_ascii_uppercase())),
            "properties" => v
                .as_object()
                .map(|props| {
                    let mut m = serde_json::Map::new();
                    for (pk, pv) in props {
                        m.insert(pk.clone(), to_gemini_schema(pv));
                    }
                    Value::Object(m)
                })
                .unwrap_or_else(|| v.clone()),
            "items" => to_gemini_schema(v),
            _ => v.clone(),
        };
        out.insert(k.clone(), mapped);
    }
    Value::Object(out)
}

pub(super) fn push_assistant_turn(
    provider: Provider,
    request: &mut Value,
    payload: Value,
) -> ZResult<()> {
    match provider {
        Provider::Anthropic => push_message(request, "assistant", payload),
        Provider::Gemini => {
            request["contents"]
                .as_array_mut()
                .ok_or_else(|| Status::internal("gemini request has no contents"))?
                .push(payload);
            Ok(())
        }
        Provider::OpenAiCompat => {
            request["messages"]
                .as_array_mut()
                .ok_or_else(|| Status::internal("request has no messages"))?
                .push(payload);
            Ok(())
        }
    }
}

pub(super) fn push_tool_turn(
    provider: Provider,
    request: &mut Value,
    items: &[ToolResultItem],
    trailing_text: Option<&str>,
) -> ZResult<()> {
    match provider {
        Provider::Anthropic => {
            let mut results = items
                .iter()
                .map(|item| {
                    json!({
                        "type": "tool_result",
                        "tool_use_id": item.id,
                        "content": item.content,
                        "is_error": item.is_error,
                    })
                })
                .collect::<Vec<_>>();
            if let Some(text) = trailing_text {
                results.push(json!({"type": "text", "text": text}));
            }
            push_message(request, "user", json!(results))
        }
        Provider::Gemini => {
            let mut parts = items
                .iter()
                .enumerate()
                .map(|(idx, item)| {
                    let content = match trailing_text {
                        Some(text) if idx + 1 == items.len() => {
                            format!("{}\n\n{text}", item.content)
                        }
                        _ => item.content.clone(),
                    };
                    let mut function_response = json!({
                        "name": item.name,
                        "response": {
                            "content": content,
                            "is_error": item.is_error,
                        }
                    });
                    if let Some(id) = item.id.as_str().filter(|s| !s.is_empty()) {
                        function_response["id"] = json!(id);
                    }
                    json!({ "functionResponse": function_response })
                })
                .collect::<Vec<_>>();
            if parts.is_empty() {
                if let Some(text) = trailing_text {
                    parts.push(json!({"text": text}));
                }
            }
            request["contents"]
                .as_array_mut()
                .ok_or_else(|| Status::internal("gemini request has no contents"))?
                .push(json!({"role": "user", "parts": parts}));
            Ok(())
        }
        Provider::OpenAiCompat => {
            let messages = request["messages"]
                .as_array_mut()
                .ok_or_else(|| Status::internal("request has no messages"))?;
            for item in items {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": item.id,
                    "content": item.content,
                }));
            }
            if let Some(text) = trailing_text {
                messages.push(json!({"role": "user", "content": text}));
            }
            Ok(())
        }
    }
}

pub(super) fn push_message(request: &mut Value, role: &str, content: Value) -> ZResult<()> {
    request["messages"]
        .as_array_mut()
        .ok_or_else(|| Status::internal("request has no messages"))?
        .push(json!({"role": role, "content": content}));
    Ok(())
}

pub(super) fn tool_uses(content: &Value) -> Vec<Value> {
    content
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .filter(|block| block["type"] == "tool_use")
                .cloned()
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

pub(super) fn gemini_tool_uses(content: &Value) -> Vec<Value> {
    content["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|part| {
            let call = part.get("functionCall")?;
            let name = call.get("name")?.as_str()?;
            let input = call.get("args").cloned().unwrap_or_else(|| json!({}));
            let id = call.get("id").cloned().unwrap_or(Value::Null);
            Some(json!({
                "id": id,
                "name": name,
                "input": input,
            }))
        })
        .collect()
}

pub(super) fn gemini_usage(meta: &Value) -> Value {
    let prompt = meta["promptTokenCount"].as_u64().unwrap_or(0);
    let cached = meta["cachedContentTokenCount"].as_u64().unwrap_or(0);
    let candidates = meta["candidatesTokenCount"].as_u64().unwrap_or(0);
    let thoughts = meta["thoughtsTokenCount"].as_u64().unwrap_or(0);
    json!({
        "input_tokens": prompt.saturating_sub(cached),
        "cache_read_input_tokens": cached,
        "output_tokens": candidates.saturating_add(thoughts),
    })
}

pub(super) fn call_turn(
    provider: Provider,
    model: &str,
    auth: &ProviderAuth,
    request: &Value,
) -> ZResult<TurnResponse> {
    let response = call_http(model, auth, request)?;
    match provider {
        Provider::Anthropic => {
            let content = response["content"].clone();
            let uses = tool_uses(&content);
            Ok(TurnResponse {
                usage: response["usage"].clone(),
                refusal: response["stop_reason"] == "refusal",
                assistant_payload: content,
                uses,
            })
        }
        Provider::Gemini => parse_gemini_turn(&response),
        Provider::OpenAiCompat => parse_openai_turn(&response),
    }
}

pub(super) fn openai_usage(usage: &Value) -> Value {
    let prompt = usage["prompt_tokens"].as_u64().unwrap_or(0);
    let cached = usage["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let completion = usage["completion_tokens"].as_u64().unwrap_or(0);
    json!({
        "input_tokens": prompt.saturating_sub(cached),
        "cache_read_input_tokens": cached,
        "output_tokens": completion,
    })
}

pub(super) fn parse_openai_turn(response: &Value) -> ZResult<TurnResponse> {
    let choice = response["choices"]
        .as_array()
        .and_then(|arr| arr.first())
        .ok_or_else(|| Status::internal("openai-compatible API returned no choices"))?;
    let finish = choice["finish_reason"].as_str().unwrap_or("");
    let refusal = finish == "content_filter";
    let message = choice
        .get("message")
        .cloned()
        .ok_or_else(|| Status::internal("openai-compatible API choice missing message"))?;
    let uses = message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|call| {
            let func = call.get("function")?;
            let name = func.get("name")?.as_str()?;
            let id = call.get("id").cloned().unwrap_or(Value::Null);
            let input = match func.get("arguments") {
                Some(Value::String(raw)) if !raw.trim().is_empty() => {
                    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!({}))
                }
                Some(Value::Object(map)) => Value::Object(map.clone()),
                _ => json!({}),
            };
            Some(json!({
                "id": id,
                "name": name,
                "input": input,
            }))
        })
        .collect::<Vec<_>>();
    Ok(TurnResponse {
        usage: openai_usage(&response["usage"]),
        refusal,
        assistant_payload: message,
        uses,
    })
}

pub(super) fn parse_gemini_turn(response: &Value) -> ZResult<TurnResponse> {
    let cand = response["candidates"]
        .as_array()
        .and_then(|arr| arr.first())
        .ok_or_else(|| Status::internal("gemini returned no candidates"))?;
    let reason = cand["finishReason"].as_str().unwrap_or("");
    let refusal = matches!(reason, "SAFETY" | "RECITATION" | "PROHIBITED_CONTENT");
    let content = cand
        .get("content")
        .cloned()
        .unwrap_or_else(|| json!({"role": "model", "parts": []}));
    let has_parts = content["parts"]
        .as_array()
        .is_some_and(|parts| !parts.is_empty());
    if !refusal && !has_parts {
        return Err(Status::internal(format!(
            "gemini returned empty candidate content (finishReason={reason})"
        )));
    }
    let uses = gemini_tool_uses(&content);
    Ok(TurnResponse {
        usage: gemini_usage(&response["usageMetadata"]),
        refusal,
        assistant_payload: content,
        uses,
    })
}

fn vertex_adc_cache() -> &'static Mutex<Option<(String, String, Instant)>> {
    static CACHE: OnceLock<Mutex<Option<(String, String, Instant)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

pub(super) fn clear_vertex_adc_cache() {
    if let Ok(mut guard) = vertex_adc_cache().lock() {
        *guard = None;
    }
}

pub(super) fn vertex_generate_url(project: &str, location: &str, model: &str) -> ZResult<String> {
    validate_vertex_segment("project", project)?;
    validate_vertex_location(location)?;
    validate_vertex_segment("model", model)?;
    let host = if location == "global" {
        "aiplatform.googleapis.com".to_string()
    } else {
        format!("{location}-aiplatform.googleapis.com")
    };
    Ok(format!(
        "https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent"
    ))
}

fn vertex_adc_token(client_id: &str, client_secret: &str, refresh_token: &str) -> ZResult<String> {
    let cache_key = format!("{client_id}:{refresh_token}");
    if let Ok(guard) = vertex_adc_cache().lock() {
        if let Some((key, token, expires_at)) = guard.as_ref() {
            if key == &cache_key && Instant::now() + Duration::from_secs(300) < *expires_at {
                return Ok(token.clone());
            }
        }
    }
    let response = ureq::post(GOOGLE_TOKEN_URL)
        .timeout(Duration::from_secs(30))
        .send_form(&[
            ("grant_type", "refresh_token"),
            ("client_id", client_id),
            ("client_secret", client_secret),
            ("refresh_token", refresh_token),
        ])
        .map_err(|e| Status::internal(format!("ADC token refresh failed: {e}")))?;
    let text = response.into_string().map_err(Status::from)?;
    let parsed: Value = serde_json::from_str(&text)
        .map_err(|e| Status::internal(format!("bad ADC token response: {e}")))?;
    let token = parsed["access_token"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Status::internal("ADC token response missing access_token"))?
        .to_string();
    let ttl = parsed["expires_in"].as_u64().unwrap_or(3600);
    if let Ok(mut guard) = vertex_adc_cache().lock() {
        *guard = Some((
            cache_key,
            token.clone(),
            Instant::now() + Duration::from_secs(ttl),
        ));
    }
    Ok(token)
}

fn call_http(model: &str, auth: &ProviderAuth, request: &Value) -> ZResult<Value> {
    let body = request.to_string();
    let mut wait = Duration::from_secs(5);
    let mut refreshed_on_401 = false;
    for _ in 0..RETRIES {
        let req = match auth {
            ProviderAuth::AnthropicKey(key) => ureq::post(ANTHROPIC_URL)
                .set("x-api-key", key)
                .set("anthropic-version", "2023-06-01")
                .set("anthropic-beta", BETAS),
            ProviderAuth::GeminiApiKey { key, vertex } => {
                let base = if *vertex {
                    VERTEX_URL_BASE
                } else {
                    GEMINI_URL_BASE
                };
                ureq::post(&format!("{base}/{model}:generateContent")).set("x-goog-api-key", key)
            }
            ProviderAuth::VertexAdc {
                project,
                location,
                client_id,
                client_secret,
                refresh_token,
            } => {
                let url = vertex_generate_url(project, location, model)?;
                let token = vertex_adc_token(client_id, client_secret, refresh_token)?;
                ureq::post(&url)
                    .set("Authorization", &format!("Bearer {token}"))
                    .set("x-goog-user-project", project)
            }
            ProviderAuth::OpenAiCompat { key, base_url } => {
                let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
                ureq::post(&url)
                    .set("Authorization", &format!("Bearer {key}"))
                    .set("User-Agent", "finch/0.1")
            }
        };
        let response = req
            .set("content-type", "application/json")
            .timeout(Duration::from_secs(600))
            .send_string(&body);
        match response {
            Ok(response) => {
                let text = response.into_string().map_err(Status::from)?;
                return serde_json::from_str(&text)
                    .map_err(|error| Status::internal(format!("bad API response: {error}")));
            }
            Err(ureq::Error::Status(401, _))
                if matches!(auth, ProviderAuth::VertexAdc { .. }) && !refreshed_on_401 =>
            {
                clear_vertex_adc_cache();
                refreshed_on_401 = true;
            }
            Err(ureq::Error::Status(code, response)) if code == 429 || code >= 500 => {
                let retry_after = response
                    .header("retry-after")
                    .and_then(|value| value.parse().ok())
                    .map(Duration::from_secs);
                std::thread::sleep(retry_after.unwrap_or(wait));
                wait = (wait * 2).min(Duration::from_secs(120));
            }
            Err(ureq::Error::Status(code, response)) => {
                let text = response.into_string().unwrap_or_default();
                return Err(Status::invalid_argument(format!(
                    "API error {code}: {text}"
                )));
            }
            Err(ureq::Error::Transport(_)) => {
                std::thread::sleep(wait);
                wait = (wait * 2).min(Duration::from_secs(120));
            }
        }
    }
    Err(Status::internal("the API did not answer after retries"))
}
