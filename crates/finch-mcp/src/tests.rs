use super::*;
use serde_json::json;
use std::io::Cursor;

#[test]
fn initialize_negotiates_version_and_notifications_produce_no_response() {
    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2024-11-05" }
    });
    let resp = handle_message(&init, false, |_| Ok(String::new())).expect("initialize response");
    assert_eq!(resp["id"], 1);
    assert_eq!(resp["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(resp["result"]["serverInfo"]["name"], "finch-mcp");
    assert!(!resp["result"]["instructions"]
        .as_str()
        .expect("instructions")
        .contains("finch_remember"));

    let write_init =
        handle_message(&init, true, |_| Ok(String::new())).expect("initialize with writes");
    assert!(write_init["result"]["instructions"]
        .as_str()
        .expect("write instructions")
        .contains("finch_remember"));

    let unknown_ver = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "initialize",
        "params": { "protocolVersion": "2099-01-01" }
    });
    let resp2 =
        handle_message(&unknown_ver, false, |_| Ok(String::new())).expect("fallback response");
    assert_eq!(resp2["result"]["protocolVersion"], DEFAULT_PROTOCOL_VERSION);

    let notif = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    assert!(handle_message(&notif, false, |_| Ok(String::new())).is_none());
}

#[test]
fn tools_list_gates_write_tools_behind_allow_writes() {
    let req = json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" });
    let resp = handle_message(&req, false, |_| Ok(String::new())).expect("tools/list response");
    let list = resp["result"]["tools"]
        .as_array()
        .expect("tools array in response");
    let names: Vec<&str> = list
        .iter()
        .map(|item| item["name"].as_str().expect("tool name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "finch_context",
            "finch_find",
            "finch_list",
            "finch_show",
            "finch_links",
            "finch_similar",
            "finch_grep",
            "finch_check",
            "finch_facts",
        ]
    );
    for item in list {
        assert_eq!(item["annotations"]["readOnlyHint"], true);
        assert_eq!(item["inputSchema"]["additionalProperties"], false);
    }

    let write_resp =
        handle_message(&req, true, |_| Ok(String::new())).expect("tools/list with writes");
    let write_list = write_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(write_list.len(), 11);
    assert_eq!(write_list[9]["name"], "finch_remember");
    assert_eq!(write_list[9]["annotations"]["readOnlyHint"], false);
    assert_eq!(write_list[9]["annotations"]["destructiveHint"], false);
    assert_eq!(write_list[10]["name"], "finch_resolve");
    assert_eq!(write_list[10]["annotations"]["readOnlyHint"], false);
    assert_eq!(write_list[10]["annotations"]["destructiveHint"], true);
}

#[test]
fn build_cli_args_validates_strictly_and_isolates_positionals() {
    let args = tools::build_cli_args(
        "finch_grep",
        &json!({ "regex": "--force", "source": "docs/adr", "count": true, "limit": 10 }),
        false,
    )
    .expect("valid grep args");
    assert_eq!(
        args,
        vec!["grep", "--count", "--limit", "10", "--source", "docs/adr", "--", "--force"]
    );

    let list_root =
        tools::build_cli_args("finch_list", &json!({}), false).expect("empty list args");
    assert_eq!(list_root, vec!["list"]);

    let check = tools::build_cli_args(
        "finch_check",
        &json!({ "id": "doc_1", "text": "v2" }),
        false,
    )
    .expect("valid check args");
    assert_eq!(check, vec!["check", "--", "doc_1", "v2"]);

    let facts = tools::build_cli_args(
        "finch_facts",
        &json!({ "query": "expiry", "subject": "contractor", "history": true, "limit": 5 }),
        false,
    )
    .expect("valid facts args");
    assert_eq!(
        facts,
        vec![
            "facts",
            "--history",
            "--limit",
            "5",
            "--subject",
            "contractor",
            "--",
            "expiry"
        ]
    );
    let empty_q_facts = tools::build_cli_args(
        "finch_facts",
        &json!({ "query": "  ", "subject": "alice" }),
        false,
    )
    .expect("empty optional query allowed");
    assert_eq!(empty_q_facts, vec!["facts", "--subject", "alice"]);

    assert!(tools::build_cli_args("finch_add", &json!({}), true).is_err());
    assert!(tools::build_cli_args("finch_show", &json!({}), false).is_err());
    assert!(
        tools::build_cli_args("finch_show", &json!({ "id": "a", "bogus": true }), false).is_err()
    );
    assert!(tools::build_cli_args(
        "finch_find",
        &json!({ "query": "x", "limit": "ten" }),
        false
    )
    .is_err());
    assert!(tools::build_cli_args(
        "finch_grep",
        &json!({ "regex": "x", "count": "yes" }),
        false
    )
    .is_err());
}

#[test]
fn build_cli_args_handles_timeline_and_facts_aggregation() {
    let list_timeline = tools::build_cli_args(
        "finch_list",
        &json!({ "source": "sessions", "timeline": true, "limit": 50 }),
        false,
    )
    .expect("timeline list args");
    assert_eq!(
        list_timeline,
        vec!["list", "--limit", "50", "--timeline", "--", "sessions"]
    );
    let agg_facts = tools::build_cli_args(
        "finch_facts",
        &json!({
            "subject": "alice",
            "predicate": "database",
            "value": "pg",
            "after": "2026-01-01",
            "before": "2026-12-31",
            "at": "2026-06-01",
            "active": true,
            "sort": "oldest"
        }),
        false,
    )
    .expect("facts aggregation args");
    assert_eq!(
        agg_facts,
        vec![
            "facts",
            "--active",
            "--after",
            "2026-01-01",
            "--at",
            "2026-06-01",
            "--before",
            "2026-12-31",
            "--predicate",
            "database",
            "--sort",
            "oldest",
            "--subject",
            "alice",
            "--value",
            "pg"
        ]
    );
}

#[test]
fn build_cli_args_gates_and_validates_write_tools() {
    let rem_args = json!({
        "subject": "billing",
        "predicate": "owner",
        "value": "Alice",
        "source": "doc_1",
        "date": "2026-04-01",
        "multi": false
    });
    assert!(tools::build_cli_args("finch_remember", &rem_args, false).is_err());
    assert_eq!(
        tools::build_cli_args("finch_remember", &rem_args, true).expect("remember args"),
        vec![
            "remember",
            "--date",
            "2026-04-01",
            "--predicate",
            "owner",
            "--source",
            "doc_1",
            "--subject",
            "billing",
            "--",
            "Alice",
        ]
    );
    assert!(tools::build_cli_args(
        "finch_remember",
        &json!({ "subject": "  ", "predicate": "owner", "value": "Alice" }),
        true,
    )
    .is_err());
    assert!(tools::build_cli_args(
        "finch_resolve",
        &json!({ "subject": "billing", "predicate": "owner", "replace": "Bob" }),
        false,
    )
    .is_err());
    assert_eq!(
        tools::build_cli_args(
            "finch_resolve",
            &json!({ "subject": "billing", "predicate": "owner", "replace": "Bob" }),
            true,
        )
        .expect("resolve args"),
        vec![
            "resolve",
            "--predicate",
            "owner",
            "--replace",
            "Bob",
            "--subject",
            "billing",
        ]
    );
}

#[test]
fn serve_round_trips_stdio_requests_and_surfaces_tool_errors() {
    let dir = std::env::temp_dir().join(format!("finch_mcp_stdio_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let fake_bin = dir.join("fake-finch.sh");
    std::fs::write(
        &fake_bin,
        "#!/bin/sh\nif [ \"$1\" = \"show\" ]; then echo 'not found' >&2; exit 1; fi\nprintf '%s|' \"$@\"\n",
    )
    .expect("write fake bin");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&fake_bin)
            .expect("stat fake bin")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bin, perms).expect("chmod fake bin");
    }

    let input = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}).to_string(),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "finch_grep", "arguments": {"regex": "fallback", "count": true}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "finch_show", "arguments": {"id": "missing"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "finch_nope", "arguments": {}}}).to_string(),
        "not json".to_string(),
    ]
    .join("\n")
        + "\n";

    let mut out = Vec::new();
    serve(
        Cursor::new(input.as_bytes()),
        &mut out,
        fake_bin.to_str().expect("utf8 path"),
        false,
    )
    .expect("serve succeeds");
    let stdout = String::from_utf8(out).expect("utf8 stdout");
    let lines: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("valid single-line json"))
        .collect();
    assert_eq!(lines.len(), 6);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[1]["result"], json!({}));
    assert_eq!(lines[2]["id"], 3);
    assert_eq!(lines[2]["result"]["isError"], false);
    assert_eq!(
        lines[2]["result"]["content"][0]["text"],
        "grep|--count|--|fallback|"
    );
    assert_eq!(lines[3]["id"], 4);
    assert_eq!(lines[3]["result"]["isError"], true);
    assert_eq!(lines[3]["result"]["content"][0]["text"], "not found");
    assert_eq!(lines[4]["id"], 5);
    assert_eq!(lines[4]["error"]["code"], -32602);
    assert_eq!(lines[5]["error"]["code"], -32700);
    let _ = std::fs::remove_dir_all(&dir);
}
