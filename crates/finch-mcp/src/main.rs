#[cfg(test)]
mod tests;
mod tools;

use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::process::Command;

const SUPPORTED_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";
const SERVER_INSTRUCTIONS: &str = "\
Search and read documents from Finch. Start with finch_context for a question, \
inspect candidate documents with finch_show, check related documents with finch_links \
and finch_similar, use finch_facts for resolved structured facts and history, and use \
finch_grep (with count: true for exact totals) or finch_list for exact lookups and folder browsing.";
const WRITE_INSTRUCTIONS_SUFFIX: &str =
    " Use finch_remember and finch_resolve to record durable facts or corrections.";

const HELP: &str = "\
finch-mcp: stdio MCP server exposing Finch search tools (and optional memory write tools).

  finch-mcp [--bin PATH] [--allow-writes]

Settings:
  FINCH_MCP_BIN           Finch executable or wrapper script to invoke (default: finch).
                          All FINCH_* environment variables are inherited by the child process.
  FINCH_MCP_ALLOW_WRITES  Set to 1/true/yes (or pass --allow-writes) to also expose
                          finch_remember and finch_resolve.
";

struct Config {
    bin: String,
    allow_writes: bool,
}

fn parse_config(args: &[String]) -> Result<Option<Config>, String> {
    let mut bin = std::env::var("FINCH_MCP_BIN")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "finch".to_string());
    let mut allow_writes = std::env::var("FINCH_MCP_ALLOW_WRITES")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("finch-mcp {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "--bin" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--bin requires a path".to_string())?;
                bin = value.clone();
            }
            "--allow-writes" => allow_writes = true,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(Config { bin, allow_writes }))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let config = match parse_config(&args) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return,
        Err(err) => {
            eprintln!("finch-mcp: {err}");
            std::process::exit(2);
        }
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(err) = serve(
        stdin.lock(),
        stdout.lock(),
        &config.bin,
        config.allow_writes,
    ) {
        eprintln!("finch-mcp: {err}");
        std::process::exit(1);
    }
}

fn serve<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    bin: &str,
    allow_writes: bool,
) -> io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(message) => {
                handle_message(&message, allow_writes, |cli_args| run_finch(bin, cli_args))
            }
            Err(err) => Some(json_error(
                Value::Null,
                -32700,
                &format!("parse error: {err}"),
            )),
        };
        if let Some(payload) = response {
            serde_json::to_writer(&mut writer, &payload)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

fn handle_message<F>(message: &Value, allow_writes: bool, run_cmd: F) -> Option<Value>
where
    F: FnOnce(&[String]) -> Result<String, String>,
{
    let Some(obj) = message.as_object() else {
        return Some(json_error(
            Value::Null,
            -32600,
            "invalid request: expected JSON object",
        ));
    };
    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return id.map(|req_id| json_error(req_id, -32600, "invalid request: missing method"));
    };
    let req_id = id?;
    let params = obj.get("params").cloned().unwrap_or(Value::Null);
    match method {
        "initialize" => Some(handle_initialize(req_id, &params, allow_writes)),
        "ping" => Some(json_result(req_id, json!({}))),
        "tools/list" => Some(json_result(
            req_id,
            json!({ "tools": tools::tool_definitions(allow_writes) }),
        )),
        "tools/call" => Some(handle_tool_call(req_id, &params, allow_writes, run_cmd)),
        _ => Some(json_error(
            req_id,
            -32601,
            &format!("method not found: {method}"),
        )),
    }
}

fn handle_initialize(id: Value, params: &Value, allow_writes: bool) -> Value {
    let requested = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);
    let version = if SUPPORTED_VERSIONS.contains(&requested) {
        requested
    } else {
        DEFAULT_PROTOCOL_VERSION
    };
    let instructions = if allow_writes {
        format!("{SERVER_INSTRUCTIONS}{WRITE_INSTRUCTIONS_SUFFIX}")
    } else {
        SERVER_INSTRUCTIONS.to_string()
    };
    json_result(
        id,
        json!({
            "protocolVersion": version,
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "finch-mcp",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": instructions
        }),
    )
}

fn handle_tool_call<F>(id: Value, params: &Value, allow_writes: bool, run_cmd: F) -> Value
where
    F: FnOnce(&[String]) -> Result<String, String>,
{
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return json_error(id, -32602, "invalid params: missing tool name");
    };
    let arguments = params.get("arguments").unwrap_or(&Value::Null);
    let cli_args = match tools::build_cli_args(name, arguments, allow_writes) {
        Ok(args) => args,
        Err(err) => return json_error(id, -32602, &err),
    };
    match run_cmd(&cli_args) {
        Ok(output) => json_result(
            id,
            json!({
                "content": [{ "type": "text", "text": output }],
                "isError": false
            }),
        ),
        Err(err) => json_result(
            id,
            json!({
                "content": [{ "type": "text", "text": err }],
                "isError": true
            }),
        ),
    }
}

fn run_finch(bin: &str, cli_args: &[String]) -> Result<String, String> {
    let output = Command::new(bin)
        .args(cli_args)
        .output()
        .map_err(|err| format!("failed to run '{bin}': {err}"))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("exited with {}", output.status)
        };
        Err(detail)
    }
}

fn json_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn json_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}
