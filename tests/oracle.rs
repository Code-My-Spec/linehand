//! Holds the port to the real Alloy: every scenario in oracle/scenarios.json
//! must end exactly as oracle/expected.json says the Elixir library ended it.

use linehand::*;
use serde_json::{json, Value};
use std::path::Path;
use std::{env, fs};

fn tool(name: &str) -> Tool {
    let test = |name: &str, required: Value, execute: fn(&Value, &Context) -> Result<String, String>| {
        Tool::new(name, "A test tool.", json!({"type": "object", "properties": {}, "required": required}), execute)
    };
    match name {
        "read" => tools::read(),
        "edit" => tools::edit(),
        "write" => tools::write(),
        "bash" => tools::bash(),
        "echo" => test("echo", json!(["text"]), |input, _| Ok(format!("Echo: {}", input["text"].as_str().unwrap_or("")))),
        "fail" => test("fail", json!([]), |_, _| Err("nope".into())),
        "done" => test("done", json!(["verdict"]), |input, _| Ok(format!("verdict: {}", input["verdict"].as_str().unwrap_or("")))),
        "big" => {
            let mut big = test("big", json!([]), |_, _| Ok("0123456789".repeat(10)));
            big.max_result_chars = Some(20);
            big
        }
        other => panic!("no test tool named {other}"),
    }
}

// A structured error, as Alloy's `%Alloy.Provider.Error{}`; a string is a provider's plain error.
fn error(why: &Value) -> Error {
    let Some(e) = why.as_object() else { return Error::from(why.as_str().unwrap()) };
    let kind = match e.get("kind").and_then(Value::as_str).unwrap_or("unknown") {
        "rate_limited" => Kind::RateLimited,
        "overloaded" => Kind::Overloaded,
        "server_error" => Kind::ServerError,
        "timeout" => Kind::Timeout,
        "network" => Kind::Network,
        "malformed_reply" => Kind::MalformedReply,
        "session_uncertain" => Kind::SessionUncertain,
        "context_overflow" => Kind::ContextOverflow,
        "quota" => Kind::Quota,
        "auth" => Kind::Auth,
        "invalid_request" => Kind::InvalidRequest,
        _ => Kind::Unknown,
    };
    let mut error = Error::new(kind, why["message"].as_str().unwrap());
    error.status = why["status"].as_u64().map(|s| s as u16);
    error.r#type = why["type"].as_str().map(str::to_string);
    error.retry_after_ms = why["retry_after_ms"].as_u64();
    error
}

fn message(role: &'static str, content: &Value) -> Message {
    Message { role, content: content.clone() }
}

fn response(scripted: &Value) -> Result<Response, Error> {
    if !scripted["error"].is_null() {
        return Err(error(&scripted["error"]));
    }
    let usage = |key: &str, default: u64| scripted["usage"][key].as_u64().unwrap_or(default);
    Ok(Response {
        stop_reason: scripted["stop"].as_str().unwrap().into(),
        messages: vec![message("assistant", &scripted["content"])],
        input_tokens: usage("input_tokens", 10),
        output_tokens: usage("output_tokens", 5),
        cache_creation_input_tokens: usage("cache_creation_input_tokens", 0),
        cache_read_input_tokens: usage("cache_read_input_tokens", 0),
        stop_details: scripted.get("stop_details").cloned(),
    })
}

fn files(dir: &Path, root: &Path, found: &mut serde_json::Map<String, Value>) {
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, root, found);
        } else {
            let name = path.strip_prefix(root).unwrap().to_string_lossy().into_owned();
            found.insert(name, json!(String::from_utf8_lossy(&fs::read(&path).unwrap())));
        }
    }
}

fn ran(scenario: &Value, number: usize) -> Value {
    let dir = env::temp_dir().join(format!("linehand-oracle-{}-{number}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for (path, content) in scenario["files"].as_object().into_iter().flatten() {
        fs::write(dir.join(path), content.as_str().unwrap()).unwrap();
    }

    let options = &scenario["options"];
    let mut context = Context { working_directory: Some(dir.clone()), ..Default::default() };
    for (name, value) in options["bash_env"].as_object().into_iter().flatten() {
        context.bash_env.insert(name.clone(), value.as_str().map(str::to_string));
    }
    let script = |responses: &Value| Scripted(responses.as_array().unwrap().iter().map(response).collect());
    let chunks = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let mut opts = Options {
        tools: scenario["tools"].as_array().into_iter().flatten().map(|name| tool(name.as_str().unwrap())).collect(),
        max_turns: options["max_turns"].as_u64().unwrap_or(25) as usize,
        until_tool: options["until_tool"].as_str().map(str::to_string),
        stop_after_tool: options["stop_after_tool"].as_str().map(str::to_string),
        system_prompt: options["system_prompt"].as_str().map(str::to_string),
        messages: scenario["messages"].as_array().into_iter().flatten().map(|m| message(if m["role"] == "user" { "user" } else { "assistant" }, &m["content"])).collect(),
        fallbacks: scenario["fallback_responses"].as_array().into_iter().flatten().map(|r| Box::new(script(r)) as Box<dyn Provider>).collect(),
        max_tokens: options["max_tokens"].as_u64(),
        context,
        ..Default::default()
    };
    if let Some(n) = options["max_retries"].as_u64() {
        opts.max_retries = n as u32;
    }
    if let Some(ms) = options["retry_backoff_ms"].as_u64() {
        opts.retry_backoff = std::time::Duration::from_millis(ms);
    }
    if let Some(ms) = options["timeout_ms"].as_u64() {
        opts.timeout = std::time::Duration::from_millis(ms);
    }
    match &options["compaction"] {
        Value::Bool(false) => opts.compaction = None,
        Value::Object(c) => {
            let compaction = opts.compaction.as_mut().unwrap();
            compaction.reserve_tokens = c.get("reserve_tokens").and_then(Value::as_u64);
            compaction.keep_recent_tokens = c.get("keep_recent_tokens").and_then(Value::as_u64);
            compaction.clear_tool_results = c.get("clear_tool_results").and_then(Value::as_bool).unwrap_or(true);
            compaction.keep_recent_tool_results = c.get("keep_recent_tool_results").and_then(Value::as_u64).unwrap_or(3) as usize;
        }
        _ => {}
    }
    if options["stream"] == true {
        let chunks = chunks.clone();
        opts.on_chunk = Some(Box::new(move |chunk: &str| chunks.borrow_mut().push(chunk.to_string())));
    }
    let mut provider = script(&scenario["responses"]);
    let run = run(scenario["prompt"].as_str(), &mut provider, opts);

    let mut left = serde_json::Map::new();
    files(&dir, &dir, &mut left);
    let _ = fs::remove_dir_all(&dir);
    let status = match run.status {
        Status::Completed => "completed",
        Status::MaxTurns => "max_turns",
        Status::Error => "error",
    };
    let ran = json!({
        "status": status,
        "text": run.text,
        "turns": run.turns,
        "stop_reason": run.stop_reason,
        "error": run.error,
        "usage": {
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
            "cache_creation_input_tokens": run.cache_creation_input_tokens,
            "cache_read_input_tokens": run.cache_read_input_tokens,
        },
        "chunks": *chunks.borrow(),
        "messages": run.messages.iter().map(Message::to_json).collect::<Vec<_>>(),
        "tool_calls": run.tool_calls.iter().map(|c| json!({"id": c.id, "name": c.name, "input": c.input, "error": c.error})).collect::<Vec<_>>(),
        "files": left,
    });
    // The folder differs every run: name it, as the oracle does.
    serde_json::from_str(&ran.to_string().replace(&*dir.to_string_lossy(), "$WD")).unwrap()
}

// Every place the two differ, by its path.
fn diff(path: &str, alloy: &Value, rust: &Value, found: &mut Vec<String>) {
    match (alloy, rust) {
        (Value::Object(a), Value::Object(r)) => {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(r.keys()).collect();
            for key in keys {
                diff(&format!("{path}.{key}"), a.get(key).unwrap_or(&Value::Null), r.get(key).unwrap_or(&Value::Null), found);
            }
        }
        (Value::Array(a), Value::Array(r)) => {
            for i in 0..a.len().max(r.len()) {
                diff(&format!("{path}[{i}]"), a.get(i).unwrap_or(&Value::Null), r.get(i).unwrap_or(&Value::Null), found);
            }
        }
        _ if alloy != rust => found.push(format!("{path}\n  alloy: {alloy}\n  rust:  {rust}")),
        _ => {}
    }
}

#[test]
fn every_scenario_ends_as_alloy_ends_it() {
    // What the bash tool must keep from the model.
    env::set_var("ORACLE_API_KEY", "hidden");
    let read = |file: &str| -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("oracle").join(file);
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
    };
    let (scenarios, expected) = (read("scenarios.json"), read("expected.json"));
    let (scenarios, expected) = (scenarios.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(scenarios.len(), expected.len(), "expected.json is stale: run the oracle again");

    let mut differ = vec![];
    for (number, (scenario, expected)) in scenarios.iter().zip(expected).enumerate() {
        assert_eq!(scenario["name"], expected["name"], "expected.json is stale: run the oracle again");
        let ran = ran(scenario, number);
        let mut found = vec![];
        diff("", &expected["ran"], &ran, &mut found);
        if !found.is_empty() {
            differ.push(format!("--- {}\n{}", scenario["name"], found.join("\n")));
        }
    }
    assert!(differ.is_empty(), "{} of {} scenarios differ\n{}", differ.len(), scenarios.len(), differ.join("\n"));
}
