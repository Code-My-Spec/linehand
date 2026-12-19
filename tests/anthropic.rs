//! Ported from Alloy's `test/alloy/provider/anthropic_test.exs`, against a local stand-in for the Messages API.

use linehand::{Anthropic, Kind, Message, Options, Provider, Tool};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
struct Reply {
    status: u16,
    content_type: &'static str,
    headers: Vec<(&'static str, &'static str)>,
    body: String,
}

fn json_reply(body: Value) -> Reply {
    Reply { status: 200, content_type: "application/json", headers: vec![], body: body.to_string() }
}

fn status_reply(status: u16, body: &str) -> Reply {
    Reply { status, content_type: "text/plain", headers: vec![], body: body.into() }
}

fn sse_reply(status: u16, events: &[String]) -> Reply {
    Reply { status, content_type: "text/event-stream", headers: vec![], body: events.concat() }
}

// Each request's head (lowercased) and JSON body.
type Seen = Arc<Mutex<Vec<(String, Value)>>>;

// Answers each request with the next reply, and the last one again once the script is spent.
fn server(script: Vec<Reply>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen: Seen = Arc::new(Mutex::new(vec![]));
    let asked = seen.clone();
    let mut script: VecDeque<Reply> = script.into();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(&stream);
            let (mut head, mut length) = (String::new(), 0);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap_or(0);
                }
                head += &line.to_ascii_lowercase();
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            asked.lock().unwrap().push((head, serde_json::from_slice(&body).unwrap()));
            let reply = if script.len() > 1 { script.pop_front().unwrap() } else { script[0].clone() };
            let extra: String = reply.headers.iter().map(|(name, value)| format!("{name}: {value}\r\n")).collect();
            let _ = write!(
                stream,
                "HTTP/1.1 {} X\r\nContent-Type: {}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply.status,
                reply.content_type,
                reply.body.len(),
                reply.body
            );
        }
    });
    (url, seen)
}

fn api(url: &str) -> Anthropic {
    let mut api = Anthropic::new("sk-ant-test-key", "claude-sonnet-4-6");
    api.base_url = url.into();
    api.max_tokens = 4096;
    api
}

fn tool(name: &str, description: &str, schema: Value) -> Tool {
    Tool::new(name, description, schema, |_, _| Ok(String::new()))
}

fn message_json(stop_reason: &str, overrides: Value) -> Value {
    let mut message = json!({
        "id": "msg_stop", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    for (key, value) in overrides.as_object().unwrap() {
        message[key] = value.clone();
    }
    message
}

fn caller() -> Value {
    json!({"type": "code_execution_20260120", "tool_id": "srvtoolu_abc123"})
}

fn programmatic_call_message() -> Value {
    json!({
        "id": "msg_ptc", "type": "message", "role": "assistant",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_abc123", "name": "code_execution", "input": {"code": "rows = await query_database({'sql': '<sql>'})"}},
            {"type": "tool_use", "id": "toolu_def456", "name": "query_database", "input": {"sql": "<sql>"}, "caller": caller()}
        ],
        "container": {"id": "container_xyz789", "expires_at": "2099-01-01T00:00:00Z"},
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 20}
    })
}

fn ant_event(kind: &str, data: Value) -> String {
    format!("event: {kind}\ndata: {data}\n\n")
}

fn text_stream(text: &str, delta: Value) -> Vec<String> {
    vec![
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 1, "output_tokens": 1}}})),
        ant_event("content_block_start", json!({"index": 0, "content_block": {"type": "text", "text": ""}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "text_delta", "text": text}})),
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event("message_delta", json!({"delta": delta, "usage": {"output_tokens": 2}})),
        ant_event("message_stop", json!({})),
    ]
}

// The request a complete call made with `configure` applied, as (body, head).
fn capture(configure: impl FnOnce(&mut Anthropic), messages: &[Message], tools: &[Tool], system: Option<&str>) -> (Value, String) {
    let (url, seen) = server(vec![json_reply(message_json("end_turn", json!({"id": "msg_capture"})))]);
    let mut api = api(&url);
    configure(&mut api);
    api.complete(messages, tools, system).unwrap();
    let (head, body) = seen.lock().unwrap().pop().unwrap();
    (body, head)
}

fn body_of(configure: impl FnOnce(&mut Anthropic), messages: &[Message], tools: &[Tool], system: Option<&str>) -> Value {
    capture(configure, messages, tools, system).0
}

fn complete_with(reply: Reply) -> Result<linehand::Response, linehand::Error> {
    let (url, _) = server(vec![reply]);
    api(&url).complete(&[Message::user("Hi")], &[], None)
}

fn stream_with(reply: Reply, chunks: &mut Vec<String>) -> Result<linehand::Response, linehand::Error> {
    let (url, _) = server(vec![reply]);
    api(&url).stream(&[Message::user("Hi")], &[], None, &mut |chunk| chunks.push(chunk.into()))
}

fn count_cache_controls(value: &Value) -> usize {
    match value {
        Value::Object(map) => map.contains_key("cache_control") as usize + map.values().map(count_cache_controls).sum::<usize>(),
        Value::Array(list) => list.iter().map(count_cache_controls).sum(),
        _ => 0,
    }
}

fn beta_headers(head: &str) -> Vec<&str> {
    head.lines().filter_map(|line| line.strip_prefix("anthropic-beta:")).collect()
}

fn beta_values(head: &str) -> Vec<String> {
    let mut values: Vec<String> = beta_headers(head).iter().flat_map(|v| v.split(',')).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect();
    values.sort();
    values
}

fn names(tools: &Value) -> Vec<&str> {
    tools.as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect()
}

// --- complete/3 ---

#[test]
fn returns_normalized_end_turn_response() {
    let said = json!({"id": "msg_01", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "Hello!"}], "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5}});
    let result = complete_with(json_reply(said)).unwrap();
    assert_eq!(result.stop_reason, "end_turn");
    assert_eq!(result.messages.len(), 1);
    assert_eq!(result.messages[0].role, "assistant");
    assert_eq!(result.messages[0].text(), "Hello!");
    assert_eq!((result.input_tokens, result.output_tokens), (10, 5));
}

#[test]
fn returns_normalized_tool_use_response_with_tool_calls() {
    let said = json!({
        "id": "msg_02", "type": "message", "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me read that file."},
            {"type": "tool_use", "id": "toolu_01", "name": "read", "input": {"file_path": "mix.exs"}}
        ],
        "stop_reason": "tool_use", "usage": {"input_tokens": 20, "output_tokens": 15}
    });
    let (url, _) = server(vec![json_reply(said)]);
    let result = api(&url).complete(&[Message::user("Read mix.exs")], &[tool("read", "Read a file", json!({}))], None).unwrap();
    assert_eq!(result.stop_reason, "tool_use");
    assert_eq!(result.messages[0].content.as_array().unwrap().len(), 2);
    let calls = result.messages[0].tool_calls();
    assert_eq!(calls[0]["name"], "read");
    assert_eq!(calls[0]["id"], "toolu_01");
    assert_eq!(calls[0]["input"], json!({"file_path": "mix.exs"}));
}

const STOP_REASONS: [(&str, &str); 7] = [
    ("end_turn", "end_turn"),
    ("stop_sequence", "end_turn"),
    ("tool_use", "tool_use"),
    ("max_tokens", "max_tokens"),
    ("model_context_window_exceeded", "max_tokens"),
    ("pause_turn", "pause_turn"),
    ("refusal", "refusal"),
];

#[test]
fn complete_maps_each_stop_reason() {
    for (wire, expected) in STOP_REASONS {
        let result = complete_with(json_reply(message_json(wire, json!({})))).unwrap();
        assert_eq!(result.stop_reason, expected, "{wire}");
    }
}

#[test]
fn stream_maps_each_stop_reason() {
    for (wire, expected) in STOP_REASONS {
        let result = stream_with(sse_reply(200, &text_stream("ok", json!({"stop_reason": wire}))), &mut vec![]).unwrap();
        assert_eq!(result.stop_reason, expected, "{wire}");
    }
}

#[test]
fn complete_puts_refusal_stop_details_in_response_metadata() {
    let details = json!({"type": "refusal", "category": "cyber", "explanation": "Declined."});
    let result = complete_with(json_reply(message_json("refusal", json!({"content": [], "stop_details": details})))).unwrap();
    assert_eq!(result.stop_reason, "refusal");
    assert_eq!(result.stop_details, Some(details));
}

#[test]
fn stream_puts_refusal_stop_details_from_message_delta_in_response_metadata() {
    let details = json!({"type": "refusal", "category": null, "explanation": null});
    let events = text_stream("partial", json!({"stop_reason": "refusal", "stop_details": details}));
    let result = stream_with(sse_reply(200, &events), &mut vec![]).unwrap();
    assert_eq!(result.stop_reason, "refusal");
    assert_eq!(result.stop_details, Some(details));
}

#[test]
fn omits_response_metadata_when_stop_details_is_null() {
    let result = complete_with(json_reply(message_json("end_turn", json!({"stop_details": null})))).unwrap();
    assert_eq!(result.stop_details, None);
}

// --- message formatting ---

#[test]
fn formats_user_messages_correctly() {
    let body = body_of(|_| {}, &[Message::user("Hello"), Message::assistant("Hi there"), Message::user("How are you?")], &[], None);
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[0]["content"], "Hello");
}

#[test]
fn defaults_max_tokens_to_16_000_so_thinking_leaves_room_for_the_answer() {
    assert_eq!(Anthropic::new("k", "m").max_tokens, 16_000);
    let body = body_of(|api| api.max_tokens = Anthropic::new("k", "m").max_tokens, &[Message::user("Hi")], &[], None);
    assert_eq!(body["max_tokens"], 16_000);
}

#[test]
fn sends_an_explicit_max_tokens_unchanged() {
    let body = body_of(|api| api.max_tokens = 1024, &[Message::user("Hi")], &[], None);
    assert_eq!(body["max_tokens"], 1024);
}

#[test]
fn includes_system_prompt_in_request() {
    let body = body_of(|_| {}, &[Message::user("Hi")], &[], Some("You are helpful."));
    assert_eq!(body["system"], "You are helpful.");
}

#[test]
fn includes_tool_definitions_in_request() {
    let schema = json!({"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]});
    let body = body_of(|_| {}, &[Message::user("Hi")], &[tool("read", "Read a file", schema)], None);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "read");
    assert_eq!(tools[0]["description"], "Read a file");
    assert_eq!(tools[0]["input_schema"]["type"], "object");
}

#[test]
fn omits_allowed_callers_from_tool_definition_when_not_present() {
    let body = body_of(|_| {}, &[Message::user("Hi")], &[tool("basic", "A basic tool", json!({"type": "object", "properties": {}}))], None);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "basic");
    assert!(tools[0].get("allowed_callers").is_none());
}

#[test]
fn formats_tool_result_messages_correctly() {
    let messages = [
        Message::user("Read mix.exs"),
        Message::assistant_blocks(vec![
            json!({"type": "text", "text": "Reading..."}),
            json!({"type": "tool_use", "id": "toolu_01", "name": "read", "input": {"file_path": "mix.exs"}}),
        ]),
        Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "toolu_01", "content": "file contents here"})]),
    ];
    let body = body_of(|_| {}, &messages, &[], None);
    let last = body["messages"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["role"], "user");
    assert_eq!(last["content"][0]["type"], "tool_result");
}

#[test]
fn extra_body_params_merge_into_the_request_body() {
    let servers = json!([{"type": "url", "url": "https://mcp.example.test"}]);
    let body = body_of(|api| _ = api.extra_body.insert("mcp_servers".into(), servers.clone()), &[Message::user("Hi")], &[], None);
    assert_eq!(body["mcp_servers"], servers);
}

// --- server_tools ---

#[test]
fn appends_server_tools_after_the_generated_tools() {
    let search = json!({"type": "web_search_20260209", "name": "web_search", "max_uses": 3});
    let fetch = json!({"type": "web_fetch_20260209", "name": "web_fetch"});
    let configure = |api: &mut Anthropic| {
        api.code_execution = true;
        api.server_tools = vec![search.clone(), fetch.clone()];
    };
    let body = body_of(configure, &[Message::user("Hi")], &[tool("read", "Read", json!({}))], None);
    assert_eq!(names(&body["tools"]), ["read", "code_execution", "web_search", "web_fetch"]);
    assert_eq!(body["tools"][2], search);
    assert_eq!(body["tools"][3], fetch);
}

#[test]
fn sends_server_tools_when_there_are_no_local_tools() {
    let body = body_of(|api| api.server_tools = vec![json!({"type": "web_search_20260209", "name": "web_search"})], &[Message::user("Hi")], &[], None);
    assert_eq!(names(&body["tools"]), ["web_search"]);
}

#[test]
fn extra_body_tools_still_replace_every_tool() {
    let configure = |api: &mut Anthropic| {
        api.server_tools = vec![json!({"type": "web_search_20260209", "name": "web_search"})];
        api.extra_body.insert("tools".into(), json!([{"type": "bash_20250124", "name": "bash"}]));
    };
    let body = body_of(configure, &[Message::user("Hi")], &[tool("read", "Read", json!({}))], None);
    assert_eq!(names(&body["tools"]), ["bash"]);
}

// --- code execution ---

#[test]
fn includes_code_execution_tool_in_request_when_code_execution_is_configured() {
    let body = body_of(|api| api.code_execution = true, &[Message::user("Hi")], &[tool("read", "Read a file", json!({"type": "object", "properties": {}}))], None);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    let code = tools.iter().find(|t| t["type"] == "code_execution_20260521").unwrap();
    assert_eq!(code["name"], "code_execution");
}

// Partial: a Tool has no input_examples, defer_loading or Anthropic-native type (the memory tool) to send.
#[test]
fn ga_features_send_their_fields_without_a_beta_header() {
    let schema = json!({"type": "object", "properties": {"query": {"type": "string"}}});
    let (body, head) = capture(|api| api.code_execution = true, &[Message::user("Hi")], &[tool("search", "Search", schema)], None);
    assert_eq!(names(&body["tools"]), ["search", "code_execution"]);
    assert!(beta_headers(&head).is_empty());
}

#[test]
fn user_supplied_betas_pass_through_merged_into_one_anthropic_beta_header() {
    let configure = |api: &mut Anthropic| {
        api.extra_headers = vec![
            ("anthropic-beta".into(), "context-1m-2025-08-07".into()),
            ("x-request-tag".into(), "linehand".into()),
            ("Anthropic-Beta".into(), "files-api-2025-04-14, context-1m-2025-08-07".into()),
        ];
    };
    let (_, head) = capture(configure, &[Message::user("Hi")], &[], None);
    assert_eq!(beta_headers(&head).len(), 1);
    assert_eq!(beta_values(&head), ["context-1m-2025-08-07", "files-api-2025-04-14"]);
    assert!(head.lines().any(|line| line.trim() == "x-request-tag: linehand"));
}

#[test]
fn context_editing_in_extra_body_adds_its_beta_merged_with_the_users() {
    let configure = |api: &mut Anthropic| {
        api.extra_headers = vec![("anthropic-beta".into(), "context-1m-2025-08-07".into())];
        api.extra_body.insert("context_management".into(), json!({"edits": [{"type": "clear_tool_uses_20250919"}]}));
    };
    let (_, head) = capture(configure, &[Message::user("Hi")], &[], None);
    assert_eq!(beta_values(&head), ["context-1m-2025-08-07", "context-management-2025-06-27"]);
}

#[test]
fn does_not_include_code_execution_tool_when_code_execution_is_false() {
    let body = body_of(|_| {}, &[Message::user("Hi")], &[tool("read", "Read a file", json!({"type": "object", "properties": {}}))], None);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert!(!tools.iter().any(|t| t["type"].as_str().unwrap_or("").starts_with("code_execution")));
}

#[test]
fn parses_server_tool_use_response_blocks() {
    let said = json!({
        "id": "msg_ce_01", "type": "message", "role": "assistant",
        "content": [{"type": "server_tool_use", "id": "srvtoolu_01", "name": "read", "input": {"file_path": "mix.exs"}}],
        "stop_reason": "tool_use", "usage": {"input_tokens": 20, "output_tokens": 15}
    });
    let result = complete_with(json_reply(said)).unwrap();
    assert_eq!(result.stop_reason, "tool_use");
    let block = &result.messages[0].content[0];
    assert_eq!(*block, json!({"type": "server_tool_use", "id": "srvtoolu_01", "name": "read", "input": {"file_path": "mix.exs"}}));
}

#[test]
fn drops_openai_only_reasoning_and_output_item_blocks_from_history() {
    let messages = [
        Message::user("Hi"),
        Message::assistant_blocks(vec![
            json!({"type": "reasoning", "raw": {"type": "reasoning", "id": "rs_1"}}),
            json!({"type": "output_item", "raw": {"type": "web_search_call", "id": "ws_1"}}),
            json!({"type": "text", "text": "Hello"}),
        ]),
        Message::user("Again"),
    ];
    let body = body_of(|_| {}, &messages, &[], None);
    assert_eq!(body["messages"][1]["content"], json!([{"type": "text", "text": "Hello"}]));
}

#[test]
fn keeps_server_tool_use_in_history_and_drops_legacy_server_tool_result_blocks() {
    let messages = [
        Message::user("Run it"),
        Message::assistant_blocks(vec![
            json!({"type": "server_tool_use", "id": "srvtoolu_01", "name": "code_execution", "input": {}}),
            json!({"type": "tool_use", "id": "toolu_01", "name": "read", "input": {"file_path": "a"}}),
        ]),
        Message::tool_results(vec![
            json!({"type": "server_tool_result", "tool_use_id": "srvtoolu_01", "content": "stale"}),
            json!({"type": "tool_result", "tool_use_id": "toolu_01", "content": "file contents"}),
        ]),
    ];
    let body = body_of(|_| {}, &messages, &[], None);
    let kinds: Vec<&Value> = body["messages"][1]["content"].as_array().unwrap().iter().map(|b| &b["type"]).collect();
    assert_eq!(kinds, ["server_tool_use", "tool_use"]);
    let results = body["messages"][2]["content"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!((&results[0]["type"], &results[0]["tool_use_id"]), (&json!("tool_result"), &json!("toolu_01")));
}

// --- programmatic tool calling ---

#[test]
fn complete_keeps_the_tool_use_caller_and_stores_the_container_in_provider_state() {
    let (url, _) = server(vec![json_reply(programmatic_call_message())]);
    let mut api = api(&url);
    let result = api.complete(&[Message::user("Top customers?")], &[], None).unwrap();
    assert_eq!(result.stop_reason, "tool_use");
    assert_eq!(api.kept(), json!({"container_id": "container_xyz789", "container_expires_at": "2099-01-01T00:00:00Z"}));
    let calls = result.messages[0].tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!((&calls[0]["id"], &calls[0]["caller"]), (&json!("toolu_def456"), &caller()));
}

#[test]
fn stream_keeps_the_tool_use_caller_and_stores_the_container_in_provider_state() {
    let events = [
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 1, "output_tokens": 1}}})),
        ant_event(
            "content_block_start",
            json!({"index": 0, "content_block": {"type": "tool_use", "id": "toolu_def456", "name": "query_database", "input": {}, "caller": caller()}}),
        ),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"sql\": \"<sql>\"}"}})),
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event(
            "message_delta",
            json!({"delta": {"stop_reason": "tool_use", "container": {"id": "container_xyz789", "expires_at": "2099-01-01T00:00:00Z"}}, "usage": {"output_tokens": 9}}),
        ),
        ant_event("message_stop", json!({})),
    ];
    let (url, _) = server(vec![sse_reply(200, &events)]);
    let mut api = api(&url);
    let result = api.stream(&[Message::user("Top customers?")], &[], None, &mut |_| {}).unwrap();
    assert_eq!(api.kept(), json!({"container_id": "container_xyz789", "container_expires_at": "2099-01-01T00:00:00Z"}));
    let calls = result.messages[0].tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "toolu_def456");
    assert_eq!(calls[0]["input"], json!({"sql": "<sql>"}));
    assert_eq!(calls[0]["caller"], caller());
}

#[test]
fn omits_provider_state_when_the_response_has_no_container() {
    let (url, _) = server(vec![json_reply(message_json("end_turn", json!({})))]);
    let mut api = api(&url);
    api.complete(&[Message::user("Hi")], &[], None).unwrap();
    assert_eq!(api.kept(), Value::Null);
}

#[test]
fn does_not_send_a_stored_container_whose_expires_at_has_passed() {
    for expired in ["2000-01-01T00:00:00Z", "2000-01-01T00:00:00.123456+02:00"] {
        let body = body_of(|api| api.restore(&json!({"container_id": "container_old", "container_expires_at": expired})), &[Message::user("Hi")], &[], None);
        assert!(body.get("container").is_none(), "{expired}");
    }
}

#[test]
fn sends_a_stored_container_that_has_not_expired() {
    for live in ["2099-01-01T00:00:00Z", "2099-01-01T00:00:00.123456-05:00", "not a time"] {
        let body = body_of(|api| api.restore(&json!({"container_id": "container_live", "container_expires_at": live})), &[Message::user("Hi")], &[], None);
        assert_eq!(body["container"], "container_live", "{live}");
    }
}

#[test]
fn sends_the_stored_container_and_the_tool_use_caller_on_the_next_request() {
    let messages = [
        Message::user("Top customers?"),
        Message::assistant_blocks(vec![json!({"type": "tool_use", "id": "toolu_def456", "name": "q", "input": {}, "caller": caller()})]),
        Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "toolu_def456", "content": "[]"})]),
    ];
    let body = body_of(|api| api.restore(&json!({"container_id": "container_xyz789"})), &messages, &[], None);
    assert_eq!(body["container"], "container_xyz789");
    let assistant = body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(assistant.len(), 1);
    assert_eq!(assistant[0]["caller"], caller());
}

#[test]
fn sends_no_container_before_one_exists() {
    let body = body_of(|_| {}, &[Message::user("Hi")], &[], None);
    assert!(body.get("container").is_none());
}

#[test]
fn run_continues_a_paused_programmatic_call_in_the_same_container() {
    let (url, seen) = server(vec![json_reply(programmatic_call_message()), json_reply(message_json("end_turn", json!({})))]);
    let mut api = api(&url);
    api.code_execution = true;
    let query = Tool::new("query_database", "Run SQL", json!({"type": "object", "properties": {"sql": {"type": "string"}}}), |_, _| Ok("[]".into()));
    let run = linehand::run(Some("Top customers?"), &mut api, Options { tools: vec![query], ..Default::default() });
    assert_eq!(run.status, linehand::Status::Completed);

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let (first, second) = (&seen[0].1, &seen[1].1);
    assert!(first.get("container").is_none());
    assert_eq!(second["container"], "container_xyz789");
    let messages = second["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    let call = messages[1]["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap();
    assert_eq!(call["caller"], caller());
    let results = messages[2]["content"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!((&results[0]["type"], &results[0]["tool_use_id"]), (&json!("tool_result"), &json!("toolu_def456")));
}

// --- error handling ---

#[test]
fn returns_error_on_http_failure() {
    assert!(complete_with(status_reply(500, "Internal Server Error")).is_err());
}

#[test]
fn returns_error_on_api_error_response() {
    let body = json!({"type": "error", "error": {"type": "invalid_request_error", "message": "messages: at least one message is required"}});
    let error = complete_with(Reply { status: 400, ..json_reply(body) }).unwrap_err();
    assert_eq!(error.kind, Some(Kind::InvalidRequest));
    assert!(error.to_string().contains("invalid_request_error"));
}

#[test]
fn an_error_body_on_a_200_response_becomes_a_classified_error() {
    let error = complete_with(json_reply(json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}))).unwrap_err();
    assert_eq!(error.kind, Some(Kind::Overloaded));
    assert_eq!(error.to_string(), "overloaded_error: Overloaded");
}

#[test]
fn returns_error_on_overloaded_response() {
    let body = json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
    let error = complete_with(Reply { status: 529, ..json_reply(body) }).unwrap_err();
    assert_eq!(error.kind, Some(Kind::Overloaded));
    assert!(error.to_string().contains("overloaded"));
}

// --- cache: true ---

#[test]
fn system_prompt_is_sent_as_content_block_with_cache_control_when_cache_true() {
    let body = body_of(|api| api.cache = true, &[Message::user("Hi")], &[], Some("You are helpful."));
    assert_eq!(body["system"], json!([{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}]));
}

#[test]
fn system_prompt_is_bare_string_when_cache_is_not_set() {
    let body = body_of(|_| {}, &[Message::user("Hi")], &[], Some("You are helpful."));
    assert_eq!(body["system"], "You are helpful.");
}

#[test]
fn last_tool_definition_gets_cache_control_when_cache_true() {
    let schema = json!({"type": "object", "properties": {}});
    let body = body_of(|api| api.cache = true, &[Message::user("Hi")], &[tool("read", "Read a file", schema.clone()), tool("write", "Write a file", schema)], None);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(tools[1]["cache_control"], json!({"type": "ephemeral"}));
}

#[test]
fn last_message_string_content_gets_cache_control_when_cache_true() {
    let body = body_of(|api| api.cache = true, &[Message::user("Hi")], &[], None);
    assert_eq!(body["messages"][0]["content"], json!([{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}]));
}

#[test]
fn last_message_block_content_gets_cache_control_on_its_last_block() {
    let message = Message { role: "user", content: json!([{"type": "text", "text": "First"}, {"type": "text", "text": "Second"}]) };
    let body = body_of(|api| api.cache = true, &[message], &[], None);
    let content = body["messages"][0]["content"].as_array().unwrap();
    assert!(content[0].get("cache_control").is_none());
    assert_eq!(content[1]["cache_control"], json!({"type": "ephemeral"}));
}

#[test]
fn last_message_cache_control_skips_trailing_thinking_blocks() {
    let message = Message::assistant_blocks(vec![json!({"type": "text", "text": "Prefill"}), json!({"type": "thinking", "thinking": "Reasoning", "signature": "sig_123"})]);
    let body = body_of(|api| api.cache = true, &[message], &[], None);
    let content = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(content[0]["cache_control"], json!({"type": "ephemeral"}));
    assert!(content[1].get("cache_control").is_none());
}

#[test]
fn last_message_cache_control_is_omitted_when_only_thinking_blocks_qualify() {
    let message = Message::assistant_blocks(vec![json!({"type": "thinking", "thinking": "Reasoning", "signature": "sig_123"}), json!({"type": "redacted_thinking", "data": "opaque"})]);
    let body = body_of(|api| api.cache = true, &[message], &[], None);
    assert_eq!(count_cache_controls(&body["messages"][0]), 0);
}

#[test]
fn cache_true_keeps_total_cache_control_breakpoints_at_three() {
    let body = body_of(|api| api.cache = true, &[Message::user("Hi")], &[tool("read", "Read", json!({"type": "object", "properties": {}}))], Some("You are helpful."));
    assert_eq!(count_cache_controls(&body), 3);
}

#[test]
fn tools_have_no_cache_control_when_cache_is_not_set() {
    let body = body_of(|_| {}, &[Message::user("Hi")], &[tool("read", "Read a file", json!({"type": "object", "properties": {}}))], None);
    assert!(body["tools"][0].get("cache_control").is_none());
    assert!(!body["messages"][0]["content"].is_array());
}

#[test]
fn includes_cache_usage_in_response() {
    let said = json!({
        "id": "msg_03", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "Cached!"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50}
    });
    let result = complete_with(json_reply(said)).unwrap();
    assert_eq!((result.cache_creation_input_tokens, result.cache_read_input_tokens), (100, 50));
}

// --- multimodal ---

#[test]
fn image_block_formats_to_anthropic_base64_source_format() {
    let message = Message { role: "user", content: json!([{"type": "text", "text": "What is in this image?"}, Message::image("image/jpeg", "base64data==")]) };
    let body = body_of(|_| {}, &[message], &[], None);
    let user = &body["messages"][0];
    assert_eq!(user["role"], "user");
    let image = user["content"].as_array().unwrap().iter().find(|b| b["type"] == "image").unwrap();
    assert_eq!(image["source"], json!({"type": "base64", "media_type": "image/jpeg", "data": "base64data=="}));
}

#[test]
fn audio_block_formats_gracefully_text_fallback_since_anthropic_does_not_support_it() {
    let message = Message { role: "user", content: json!([{"type": "audio", "mime_type": "audio/mp3", "data": "audiodata"}]) };
    let body = body_of(|_| {}, &[message], &[], None);
    assert_eq!(body["messages"][0]["content"], json!([{"type": "text", "text": "[Unsupported media type for Anthropic provider: audio]"}]));
}

// Not in the Elixir test file: the document fallback beside the audio one.
#[test]
fn document_block_formats_to_a_files_api_notice() {
    let message = Message { role: "user", content: json!([{"type": "document", "mime_type": "application/pdf", "data": "pdfdata"}]) };
    let body = body_of(|_| {}, &[message], &[], None);
    let notice = "[Unsupported inline document (application/pdf) for Anthropic provider: use the Files API]";
    assert_eq!(body["messages"][0]["content"], json!([{"type": "text", "text": notice}]));
}

// --- stream/4 ---

#[test]
fn emits_text_chunks_and_returns_correct_response() {
    let events = [
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 10, "output_tokens": 0}}})),
        ant_event("content_block_start", json!({"index": 0, "content_block": {"type": "text", "text": ""}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "text_delta", "text": "Hello"}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "text_delta", "text": " world"}})),
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event("message_delta", json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}})),
        ant_event("message_stop", json!({})),
    ];
    let mut chunks = vec![];
    let result = stream_with(sse_reply(200, &events), &mut chunks).unwrap();
    assert_eq!(result.stop_reason, "end_turn");
    assert_eq!(result.messages.len(), 1);
    assert_eq!(result.messages[0].text(), "Hello world");
    assert_eq!((result.input_tokens, result.output_tokens), (10, 5));
    assert_eq!(chunks, ["Hello", " world"]);
}

#[test]
fn takes_cumulative_message_delta_usage_instead_of_adding_it_to_message_start() {
    let events = [
        ant_event(
            "message_start",
            json!({"message": {"usage": {"input_tokens": 2679, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 3}}}),
        ),
        ant_event("content_block_start", json!({"index": 0, "content_block": {"type": "text", "text": ""}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "text_delta", "text": "Answer."}})),
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event(
            "message_delta",
            json!({
                "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                "usage": {"input_tokens": 10_682, "cache_creation_input_tokens": 0, "cache_read_input_tokens": null, "output_tokens": 510, "server_tool_use": {"web_search_requests": 1}}
            }),
        ),
        ant_event("message_stop", json!({})),
    ];
    let result = stream_with(sse_reply(200, &events), &mut vec![]).unwrap();
    let usage = (result.input_tokens, result.output_tokens, result.cache_creation_input_tokens, result.cache_read_input_tokens);
    assert_eq!(usage, (10_682, 510, 0, 0));
}

#[test]
fn accumulates_tool_call_input_json_delta_without_emitting_chunks() {
    let events = [
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 20, "output_tokens": 0}}})),
        ant_event("content_block_start", json!({"index": 0, "content_block": {"type": "tool_use", "id": "toolu_01", "name": "read", "input": {}}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"file_path\""}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "input_json_delta", "partial_json": ": \"mix.exs\"}"}})),
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event("message_delta", json!({"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 15}})),
        ant_event("message_stop", json!({})),
    ];
    let mut chunks = vec![];
    let result = stream_with(sse_reply(200, &events), &mut chunks).unwrap();
    assert_eq!(result.stop_reason, "tool_use");
    let calls = result.messages[0].tool_calls();
    assert_eq!(calls[0]["name"], "read");
    assert_eq!(calls[0]["id"], "toolu_01");
    assert_eq!(calls[0]["input"], json!({"file_path": "mix.exs"}));
    assert!(chunks.is_empty());
}

#[test]
fn request_body_includes_stream_true() {
    let (url, seen) = server(vec![sse_reply(200, &text_stream("ok", json!({"stop_reason": "end_turn"})))]);
    api(&url).stream(&[Message::user("Hi")], &[], None, &mut |_| {}).unwrap();
    assert_eq!(seen.lock().unwrap()[0].1["stream"], true);
}

#[test]
fn handles_mixed_text_and_tool_use_in_same_stream() {
    let events = [
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 15, "output_tokens": 0}}})),
        ant_event("content_block_start", json!({"index": 0, "content_block": {"type": "text", "text": ""}})),
        ant_event("content_block_delta", json!({"index": 0, "delta": {"type": "text_delta", "text": "Let me read that."}})),
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event("content_block_start", json!({"index": 1, "content_block": {"type": "tool_use", "id": "toolu_02", "name": "read", "input": {}}})),
        ant_event("content_block_delta", json!({"index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"file_path\": \"mix.exs\"}"}})),
        ant_event("content_block_stop", json!({"index": 1})),
        ant_event("message_delta", json!({"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}})),
        ant_event("message_stop", json!({})),
    ];
    let mut chunks = vec![];
    let result = stream_with(sse_reply(200, &events), &mut chunks).unwrap();
    assert_eq!(result.stop_reason, "tool_use");
    let kinds: Vec<&Value> = result.messages[0].content.as_array().unwrap().iter().map(|b| &b["type"]).collect();
    assert_eq!(kinds, ["text", "tool_use"]);
    assert_eq!(chunks, ["Let me read that."]);
}

#[test]
fn returns_parsed_error_when_stream_response_is_non_200() {
    let body = json!({"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: must be less than 8192"}});
    let error = stream_with(Reply { status: 400, ..json_reply(body) }, &mut vec![]).unwrap_err();
    assert!(error.to_string().contains("invalid_request_error"));
    assert!(error.to_string().contains("max_tokens"));
}

#[test]
fn returns_a_classified_error_for_an_in_band_error_event() {
    let events = [
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 1, "output_tokens": 1}}})),
        ant_event("error", json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})),
    ];
    let error = stream_with(sse_reply(200, &events), &mut vec![]).unwrap_err();
    assert_eq!(error.kind, Some(Kind::Overloaded));
    assert_eq!(error.r#type.as_deref(), Some("overloaded_error"));
    assert!(error.retryable());
    assert_eq!(error.to_string(), "overloaded_error: Overloaded");
}

#[test]
fn an_error_event_after_partial_output_still_fails_the_stream() {
    let mut events = text_stream("partial", json!({"stop_reason": "end_turn"}));
    events.truncate(4);
    events.push(ant_event("error", json!({"type": "error", "error": {"type": "api_error", "message": "Internal server error"}})));
    let mut chunks = vec![];
    let error = stream_with(sse_reply(200, &events), &mut chunks).unwrap_err();
    assert_eq!(error.kind, Some(Kind::ServerError));
    assert_eq!(chunks, ["partial"]);
}

#[test]
fn returns_an_error_when_the_stream_ends_without_a_stop_reason() {
    let mut events = text_stream("cut off", json!({"stop_reason": "end_turn"}));
    events.truncate(3);
    let error = stream_with(sse_reply(200, &events), &mut vec![]).unwrap_err();
    assert_eq!(error.kind, Some(Kind::Network));
    assert!(error.retryable());
    assert!(error.to_string().contains("stop_reason"));
}

// As Elixir's SSE framing: an event the stream ends in the middle of was never whole, and is not read.
#[test]
fn an_unterminated_last_event_is_not_read() {
    let mut events = text_stream("cut off", json!({"stop_reason": "end_turn"}));
    events.truncate(5);
    let last = events.pop().unwrap();
    events.push(last.trim_end().to_string());
    let error = stream_with(sse_reply(200, &events), &mut vec![]).unwrap_err();
    assert_eq!(error.kind, Some(Kind::Network));
}

#[test]
fn run_stream_retries_an_in_band_overloaded_error_that_arrived_before_any_output() {
    let overloaded = ant_event("error", json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}));
    let (url, seen) = server(vec![sse_reply(200, &[overloaded]), sse_reply(200, &text_stream("Recovered", json!({"stop_reason": "end_turn"})))]);
    let mut api = api(&url);
    let options = Options { on_chunk: Some(Box::new(|_| {})), max_retries: 1, retry_backoff: std::time::Duration::from_millis(1), ..Default::default() };
    let run = linehand::run(Some("Hi"), &mut api, options);
    assert_eq!(run.status, linehand::Status::Completed, "{:?}", run.error);
    assert_eq!(run.text.as_deref(), Some("Recovered"));
    assert_eq!(seen.lock().unwrap().len(), 2);
}

#[test]
fn returns_raw_body_when_stream_error_is_not_json() {
    let error = stream_with(status_reply(502, "Bad Gateway"), &mut vec![]).unwrap_err();
    assert_eq!(error.kind, Some(Kind::ServerError));
    assert_eq!(error.to_string(), "HTTP 502: Bad Gateway");
}

// --- thinking ---

#[test]
fn returns_thinking_block_in_message_content_for_round_trip() {
    let said = json!({
        "id": "msg_think_01", "type": "message", "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Let me reason through this...", "signature": "sig_abc123"},
            {"type": "text", "text": "The answer is 42."}
        ],
        "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 30}
    });
    let result = complete_with(json_reply(said)).unwrap();
    assert_eq!(result.messages[0].text(), "The answer is 42.");
    assert_eq!(result.messages[0].content[0], json!({"type": "thinking", "thinking": "Let me reason through this...", "signature": "sig_abc123"}));
}

#[test]
fn thinking_is_configured_through_extra_body() {
    let configure = |api: &mut Anthropic| {
        api.extra_body.insert("thinking".into(), json!({"type": "adaptive", "display": "summarized"}));
        api.extra_body.insert("output_config".into(), json!({"effort": "high"}));
    };
    let body = body_of(configure, &[Message::user("Think hard")], &[], None);
    assert_eq!(body["thinking"], json!({"type": "adaptive", "display": "summarized"}));
    assert_eq!(body["output_config"], json!({"effort": "high"}));
}

#[test]
fn no_thinking_key_in_request_body_unless_configured() {
    let body = body_of(|_| {}, &[Message::user("Simple question")], &[], None);
    assert!(body.get("thinking").is_none());
}

#[test]
fn thinking_block_round_trips_correctly_through_format_content_block() {
    let messages = [
        Message::user("Question"),
        Message::assistant_blocks(vec![json!({"type": "thinking", "thinking": "My reasoning...", "signature": "sig_xyz"}), json!({"type": "text", "text": "My answer."})]),
    ];
    let body = body_of(|_| {}, &messages, &[], None);
    let thinking = body["messages"][1]["content"].as_array().unwrap().iter().find(|b| b["type"] == "thinking").unwrap().clone();
    assert_eq!(thinking["thinking"], "My reasoning...");
    assert_eq!(thinking["signature"], "sig_xyz");
}

#[test]
fn unsigned_thinking_is_sent_as_text_and_empty_unsigned_thinking_is_dropped() {
    let messages = [
        Message::user("Question"),
        Message::assistant_blocks(vec![
            json!({"type": "thinking", "thinking": "Plain reasoning"}),
            json!({"type": "thinking", "thinking": " ", "signature": null}),
            json!({"type": "thinking", "thinking": "", "signature": "sig_omitted_display"}),
            json!({"type": "text", "text": "Answer"}),
        ]),
        Message::user("Follow-up"),
    ];
    let body = body_of(|_| {}, &messages, &[], None);
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            {"type": "text", "text": "Plain reasoning"},
            {"type": "thinking", "thinking": "", "signature": "sig_omitted_display"},
            {"type": "text", "text": "Answer"}
        ])
    );
}

fn thinking_stream(thinking: &[Value], text: &str) -> Vec<String> {
    let mut events = vec![
        ant_event("message_start", json!({"message": {"usage": {"input_tokens": 10, "output_tokens": 0}}})),
        ant_event("content_block_start", json!({"index": 0, "content_block": {"type": "thinking", "thinking": ""}})),
    ];
    events.extend(thinking.iter().map(|delta| ant_event("content_block_delta", json!({"index": 0, "delta": delta}))));
    events.extend([
        ant_event("content_block_stop", json!({"index": 0})),
        ant_event("content_block_start", json!({"index": 1, "content_block": {"type": "text", "text": ""}})),
        ant_event("content_block_delta", json!({"index": 1, "delta": {"type": "text_delta", "text": text}})),
        ant_event("content_block_stop", json!({"index": 1})),
        ant_event("message_delta", json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}})),
        ant_event("message_stop", json!({})),
    ]);
    events
}

type Thought = Arc<Mutex<Vec<String>>>;

fn thinking_api(url: &str) -> (Anthropic, Thought) {
    let thought: Thought = Arc::default();
    let mut api = api(url);
    let into = thought.clone();
    api.on_thinking = Some(Box::new(move |text| into.lock().unwrap().push(text.into())));
    (api, thought)
}

#[test]
fn emits_thinking_deltas_via_on_thinking_not_on_chunk() {
    let deltas = [json!({"type": "thinking_delta", "thinking": "Let me think..."}), json!({"type": "thinking_delta", "thinking": " Step 2."})];
    let (url, _) = server(vec![sse_reply(200, &thinking_stream(&deltas, "Answer."))]);
    let (mut api, thought) = thinking_api(&url);
    let mut chunks: Vec<String> = vec![];
    let result = api.stream(&[Message::user("Think")], &[], None, &mut |chunk| chunks.push(chunk.into())).unwrap();
    assert_eq!(chunks, ["Answer."]);
    assert_eq!(*thought.lock().unwrap(), ["Let me think...", " Step 2."]);
    assert_eq!(result.messages[0].text(), "Answer.");
    let block = &result.messages[0].content[0];
    assert_eq!((&block["type"], &block["thinking"]), (&json!("thinking"), &json!("Let me think... Step 2.")));
}

#[test]
fn provider_does_not_send_text_deltas_to_on_thinking() {
    let (url, _) = server(vec![sse_reply(200, &text_stream("Hello", json!({"stop_reason": "end_turn"})))]);
    let (mut api, thought) = thinking_api(&url);
    api.stream(&[Message::user("Hi")], &[], None, &mut |_| {}).unwrap();
    assert!(thought.lock().unwrap().is_empty());
}

#[test]
fn signature_delta_is_captured_in_streamed_thinking_block() {
    let deltas = [json!({"type": "thinking_delta", "thinking": "My reasoning."}), json!({"type": "signature_delta", "signature": "sig_streamed123"})];
    let result = stream_with(sse_reply(200, &thinking_stream(&deltas, "Done.")), &mut vec![]).unwrap();
    assert_eq!(result.messages[0].content[0], json!({"type": "thinking", "thinking": "My reasoning.", "signature": "sig_streamed123"}));
}

#[test]
fn works_normally_when_on_thinking_is_not_set() {
    let deltas = [json!({"type": "thinking_delta", "thinking": "thinking..."})];
    let mut chunks = vec![];
    let result = stream_with(sse_reply(200, &thinking_stream(&deltas, "Done.")), &mut chunks).unwrap();
    assert_eq!(result.messages[0].text(), "Done.");
    assert_eq!(chunks, ["Done."]);
}

// --- retry ---

#[test]
fn returns_error_on_429_retry_is_handled_by_the_loop_not_the_provider() {
    let (url, seen) = server(vec![Reply { headers: vec![("retry-after", "2")], ..status_reply(429, "Too Many Requests") }]);
    let error = api(&url).complete(&[Message::user("Hi")], &[], None).unwrap_err();
    assert_eq!(error.kind, Some(Kind::RateLimited));
    assert_eq!(error.to_string(), "HTTP 429: Too Many Requests");
    assert_eq!(error.retry_after_ms, Some(2000));
    assert_eq!(seen.lock().unwrap().len(), 1);
}
