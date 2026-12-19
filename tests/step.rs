//! `linehand step` against a stand-in for the Messages API: what it sends, what it does, what it prints.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

/// Answers each request with the next scripted body, and keeps what was asked.
/// Each request the stand-in was sent: its path and its body.
type Seen = Arc<Mutex<Vec<(String, Value)>>>;

fn api(mut script: Vec<Value>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(vec![]));
    let seen = asked.clone();
    script.reverse();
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
            seen.lock().unwrap().push((head, serde_json::from_slice(&body).unwrap()));
            let out = script.pop().unwrap_or(json!({})).to_string();
            let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len());
        }
    });
    (url, asked)
}

fn answer(stop_reason: &str, content: Value) -> Value {
    json!({"type": "message", "role": "assistant", "stop_reason": stop_reason, "content": content, "usage": {"input_tokens": 10, "output_tokens": 5}})
}

#[test]
fn a_step_is_done_by_the_agent_and_ends_with_its_verdict() {
    let dir = std::env::temp_dir().join(format!("linehand-step-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Write the greeting the story asks for.").unwrap();

    let thinking = json!({"type": "thinking", "thinking": "", "signature": "sig"});
    let (url, asked) = api(vec![
        answer("tool_use", json!([thinking, {"type": "tool_use", "id": "t1", "name": "write", "input": {"file_path": "hello.txt", "content": "hello"}}])),
        answer("tool_use", json!([{"type": "tool_use", "id": "t2", "name": "verdict", "input": {"verdict": "done", "note": "wrote hello.txt"}}])),
    ]);

    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--provider", "anthropic", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap()])
        .env("ANTHROPIC_API_KEY", "test-key")
        .env("ANTHROPIC_BASE_URL", &url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let work = json!({"step": {"name": "code", "on": {"blocked": "plan"}}, "traveler": {"kind": "story", "key": "s1"}});
    child.stdin.take().unwrap().write_all(work.to_string().as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    // The agent's tool ran where it was told to, and its verdict is what the command prints.
    assert_eq!(std::fs::read_to_string(dir.join("hello.txt")).unwrap(), "hello");
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), json!({"verdict": "done", "note": "wrote hello.txt"}));

    let asked = asked.lock().unwrap();
    let (head, first) = &asked[0];
    assert!(head.contains("x-api-key: test-key") && head.contains("anthropic-version: 2023-06-01"), "{head}");
    assert_eq!(first["model"], "claude-opus-5-5");
    assert!(first.get("thinking").is_none() && first.get("tool_choice").is_none());
    let names: Vec<&str> = first["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["read", "edit", "write", "bash", "verdict"]);
    let prompt = first["messages"][0]["content"].as_str().unwrap();
    assert!(prompt.starts_with("Write the greeting") && prompt.contains("one of: blocked") && prompt.contains("\"key\": \"s1\""), "{prompt}");
    // The second request returns the assistant's blocks as they came, thinking included, then the tool's result.
    let second = &asked[1].1["messages"];
    assert_eq!(second[1]["content"][0], thinking);
    assert_eq!(second[2]["content"][0]["tool_use_id"], "t1");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_step_with_no_key_or_no_prompt_fails_saying_why() {
    let run = |prompts: &str, key: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_linehand"));
        command.args(["step", "--provider", "anthropic", "--prompts", prompts]).env_remove("ANTHROPIC_API_KEY").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if let Some(key) = key {
            command.env("ANTHROPIC_API_KEY", key);
        }
        let mut child = command.spawn().unwrap();
        child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
        let out = child.wait_with_output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    let (ok, why) = run("/nowhere", Some("k"));
    assert!(!ok && why.contains("/nowhere/code.md"), "{why}");
    let dir = std::env::temp_dir().join(format!("linehand-nokey-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("code.md"), "x").unwrap();
    let (ok, why) = run(dir.to_str().unwrap(), None);
    assert!(!ok && why.contains("ANTHROPIC_API_KEY"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_step_is_done_through_the_claude_command_resuming_its_session() {
    let dir = std::env::temp_dir().join(format!("linehand-claude-step-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Write the greeting.").unwrap();
    // A stand-in for claude: keeps what it was given, and answers the first call with a tool call, the second with the verdict.
    let fake = dir.join("claude");
    std::fs::write(
        &fake,
        r#"#!/bin/sh
dir=$(dirname "$0")
n=$(cat "$dir/calls" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$dir/calls"
for arg in "$@"; do printf '%s\n' "$arg"; done > "$dir/args.$n"
cat > "$dir/stdin.$n"
if [ $n = 1 ]; then
  echo 'a stray line'
  echo '{"type":"result","is_error":false,"session_id":"sess-1","usage":{"input_tokens":7,"output_tokens":3},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[{"call_id":"c1","name":"write","arguments":{"file_path":"hello.txt","content":"hello"}}]}}'
else
  echo '{"type":"result","is_error":false,"session_id":"sess-1","usage":{"input_tokens":2,"output_tokens":3},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[{"call_id":"c2","name":"verdict","arguments":{"verdict":"done","note":"wrote it"}}]}}'
fi
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap(), "--session", dir.join("session.json").to_str().unwrap()])
        .env("LINEHAND_CLAUDE_BIN", &fake)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(std::fs::read_to_string(dir.join("hello.txt")).unwrap(), "hello");

    // The same step again, in another process, with the session it kept: claude's session is resumed, and only
    // the new instruction is sent, without the work.
    std::fs::write(dir.join("prompts/code.md"), "The review failed: say hello twice.").unwrap();
    let mut again = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap(), "--session", dir.join("session.json").to_str().unwrap()])
        .env("LINEHAND_CLAUDE_BIN", &fake)
        .env("LINEHAND_EFFORT", "low")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    again.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}, "marker": "the-work"}"#).unwrap();
    let again = again.wait_with_output().unwrap();
    assert!(again.status.success(), "{}", String::from_utf8_lossy(&again.stderr));
    let (args, sent) = (std::fs::read_to_string(dir.join("args.3")).unwrap(), std::fs::read_to_string(dir.join("stdin.3")).unwrap());
    assert!(args.contains("--resume\nsess-1\n"), "{args}");
    // How hard to think is the caller's to say; unsaid, claude is given no effort at all.
    assert!(args.contains("--effort\nlow\n"), "{args}");
    assert!(sent.starts_with("Continuing the same conversation") && sent.contains("say hello twice"), "{sent}");
    assert!(!sent.contains("Write the greeting.") && !sent.contains("the-work"), "{sent}");
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), json!({"verdict": "done", "note": "wrote it"}));

    // Claude is given no tools of its own, and the default model.
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let args = read("args.1");
    for flag in ["-p\n", "--json-schema\n", "--tools\n\n", "--strict-mcp-config\n", "--safe-mode\n", "--permission-prompts\nnone\n", "--model\nclaude-sonnet-5-5\n"] {
        assert!(args.contains(flag), "{flag:?} is missing from {args}");
    }
    assert!(!args.contains("--resume") && !args.contains("--effort"));
    // The first request carries the rules, the transcript and the tools; the second resumes and carries only what is new.
    let first = read("stdin.1");
    assert!(first.contains("model backend for Linehand") && first.contains("\"available_tools\"") && first.contains("Write the greeting."));
    // As AlloyClaudeCode asks: the rules, then the payload, and no example answer after it.
    let payload: Value = serde_json::from_str(first.split("Transcript payload:\n").nth(1).unwrap().trim_end()).unwrap();
    assert_eq!(payload["conversation"][0]["role"], "user", "{first}");
    // Claude's output is read as it comes, to see the model call a tool directly.
    assert!(args.contains("--output-format\nstream-json\n--verbose\n--include-partial-messages\n"), "{args}");
    assert!(read("args.2").contains("--resume\nsess-1\n"));
    let second = read("stdin.2");
    assert!(second.starts_with("Continuing the same conversation") && second.contains("\"tool_use_id\":\"c1\""));
    assert!(!second.contains("Write the greeting.") && !second.contains("available_tools"), "{second}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_step_is_given_only_the_tools_it_names() {
    let dir = std::env::temp_dir().join(format!("linehand-tools-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/review.md"), "Review the change.").unwrap();
    let (url, asked) = api(vec![answer("tool_use", json!([{"type": "tool_use", "id": "t1", "name": "verdict", "input": {"verdict": "done", "note": "fine"}}]))]);
    let step = |tools: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
            .args(["step", "--provider", "anthropic", "--prompts", dir.join("prompts").to_str().unwrap(), "--tools", tools])
            .env("ANTHROPIC_API_KEY", "test-key")
            .env("ANTHROPIC_BASE_URL", &url)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(json!({"step": {"name": "review"}}).to_string().as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    };

    assert!(step("read,bash").status.success());
    let names: Vec<String> = asked.lock().unwrap()[0].1["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(names, ["read", "bash", "verdict"]);

    // A tool there is no such thing as is refused before anything is asked of the model.
    let refused = step("read,browse");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("browse is not a tool"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_step_is_given_the_tools_of_the_mcp_servers_it_is_told_of() {
    let dir = std::env::temp_dir().join(format!("linehand-mcp-step-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/ask.md"), "Ask the owner.").unwrap();
    // One server over HTTP, which wants a token; one over standard input and output.
    let reply = |id: u64, result: Value| json!({"jsonrpc": "2.0", "id": id, "result": result});
    let (remote, remote_asked) = api(vec![
        reply(1, json!({"protocolVersion": "2025-06-18", "capabilities": {}})),
        json!({}),
        reply(2, json!({"tools": [{"name": "ask", "description": "Asks the owner.", "inputSchema": {"type": "object"}}, {"name": "deploy", "description": "Not this role's.", "inputSchema": {"type": "object"}}]})),
        reply(3, json!({"content": [{"type": "text", "text": "asked"}]})),
    ]);
    std::fs::write(
        dir.join("server.py"),
        r#"import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    r = {"tools": [{"name": "note", "description": "Keeps a note.", "inputSchema": {"type": "object"}}]} if m["method"] == "tools/list" else \
        {"content": [{"type": "text", "text": "full"}], "isError": True} if m["method"] == "tools/call" else {}
    print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}}), flush=True)
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#,
    )
    .unwrap();
    let config = json!({"mcpServers": {
        "remote": {"url": remote, "headers": {"Authorization": "Bearer ${LINEHAND_TEST_TOKEN}"}},
        "local": {"command": "python3", "args": [dir.join("server.py")]}
    }});
    std::fs::write(dir.join("mcp.json"), config.to_string()).unwrap();

    let (url, asked) = api(vec![
        answer("tool_use", json!([{"type": "tool_use", "id": "t1", "name": "mcp__remote__ask", "input": {"question": "which colour?"}}, {"type": "tool_use", "id": "t2", "name": "mcp__local__note", "input": {}}])),
        answer("tool_use", json!([{"type": "tool_use", "id": "t3", "name": "verdict", "input": {"verdict": "asked", "note": "one question"}}])),
    ]);
    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--provider", "anthropic", "--prompts", dir.join("prompts").to_str().unwrap(), "--tools", "read", "--mcp-config", dir.join("mcp.json").to_str().unwrap(), "--mcp-tools", "ask,note"])
        .env("ANTHROPIC_API_KEY", "test-key")
        .env("ANTHROPIC_BASE_URL", &url)
        .env("LINEHAND_TEST_TOKEN", "sekrit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"step": {"name": "ask"}}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), json!({"verdict": "asked", "note": "one question"}));

    // The model is offered the tools it was allowed, of both servers, by their standard names, and is told what each call came to.
    let asked = asked.lock().unwrap();
    let names: Vec<&str> = asked[0].1["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["read", "mcp__local__note", "mcp__remote__ask", "verdict"]);
    let results = &asked[1].1["messages"][2]["content"];
    assert_eq!((&results[0]["content"], &results[1]["content"], &results[1]["is_error"]), (&json!("asked"), &json!("full"), &json!(true)), "{results}");
    // The server was called as MCP, with the token from the environment and the tool's own name.
    let remote_asked = remote_asked.lock().unwrap();
    assert!(remote_asked.iter().all(|(head, _)| head.contains("authorization: bearer sekrit")), "{:?}", remote_asked[0].0);
    assert_eq!(remote_asked[0].1["method"], "initialize");
    assert_eq!(remote_asked[3].1["params"], json!({"name": "ask", "arguments": {"question": "which colour?"}}));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_answer_that_asks_for_tools_and_names_none_is_asked_for_again() {
    let dir = std::env::temp_dir().join(format!("linehand-claude-empty-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Write the greeting.").unwrap();
    let fake = dir.join("claude");
    std::fs::write(
        &fake,
        r#"#!/bin/sh
dir=$(dirname "$0")
n=$(cat "$dir/calls" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$dir/calls"
cat > /dev/null
if [ $n = 1 ]; then
  echo '{"type":"result","is_error":false,"session_id":"sess-1","usage":{"input_tokens":1,"output_tokens":1},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[]}}'
else
  echo '{"type":"result","is_error":false,"session_id":"sess-2","usage":{"input_tokens":1,"output_tokens":1},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[{"call_id":"c1","name":"verdict","arguments":{"verdict":"done","note":"wrote it"}}]}}'
fi
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap()])
        .env("LINEHAND_CLAUDE_BIN", &fake)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), json!({"verdict": "done", "note": "wrote it"}));
    assert_eq!(std::fs::read_to_string(dir.join("calls")).unwrap().trim(), "2");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn claude_takes_its_own_turns_with_the_step_s_tools_served_to_it() {
    let dir = std::env::temp_dir().join(format!("linehand-claude-agent-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Write the greeting.").unwrap();
    // A stand-in for claude: keeps what it was given, calls the tools it is served over MCP (the first time
    // write and verdict, the second time nothing), and says how it ended.
    let fake = dir.join("claude");
    std::fs::write(
        &fake,
        r#"#!/usr/bin/env python3
import json, os, sys, urllib.request
here = os.path.dirname(os.path.abspath(__file__))
n = len([f for f in os.listdir(here) if f.startswith("args.")]) + 1
open(f"{here}/args.{n}", "w").write("\n".join(sys.argv[1:]) + "\n")
open(f"{here}/stdin.{n}", "w").write(sys.stdin.read())
url = json.loads(sys.argv[sys.argv.index("--mcp-config") + 1])["mcpServers"]["linehand"]["url"]
def ask(method, params=None, id=1):
    body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if id: body["id"] = id
    answer = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})).read()
    return json.loads(answer) if answer else None
ask("initialize", {"protocolVersion": "2025-11-25"})
ask("notifications/initialized", id=None)
said = {"tools": [t["name"] for t in ask("tools/list")["result"]["tools"]]}
if n == 1:
    said["write"] = ask("tools/call", {"name": "write", "arguments": {"file_path": "hello.txt", "content": "hello"}})["result"]
    said["verdict"] = ask("tools/call", {"name": "verdict", "arguments": {"verdict": "done", "note": "wrote it"}})["result"]
else:
    said["verdict"] = ask("tools/call", {"name": "verdict", "arguments": {"verdict": "done", "note": "said it twice"}})["result"]
open(f"{here}/said.{n}", "w").write(json.dumps(said))
print(json.dumps({"type": "result", "is_error": False, "session_id": "sess-9", "num_turns": 3, "result": "done", "usage": {"input_tokens": 5, "output_tokens": 4}}))
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let step = |work: &[u8]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
            .args(["step", "--provider", "claude-agent", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap(), "--session", dir.join("session.json").to_str().unwrap()])
            .env("LINEHAND_CLAUDE_BIN", &fake)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(work).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        (serde_json::from_slice::<Value>(&out.stdout).unwrap(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();

    // The tools ran here, in the step's folder, and the verdict claude called is the step's.
    let (verdict, log) = step(br#"{"step": {"name": "code"}, "marker": "the-work"}"#);
    assert_eq!(verdict, json!({"verdict": "done", "note": "wrote it"}));
    assert_eq!(read("hello.txt"), "hello");
    assert!(log.contains("write ") && log.contains("verdict "), "{log}");
    let said: Value = serde_json::from_str(&read("said.1")).unwrap();
    assert_eq!(said["tools"], json!(["read", "edit", "write", "bash", "verdict"]));
    assert_eq!(said["verdict"]["content"][0]["text"], "Recorded. The step is over: end your turn now, and call no more tools.");
    // Claude is given no tools of its own, no one's settings or skills, and only this server.
    let args = read("args.1");
    for flag in ["-p\n", "--tools\n\n", "--strict-mcp-config\n", "--allowedTools\nmcp__linehand\n", "--setting-sources\n\n", "--disable-slash-commands\n", "--system-prompt\n", "--model\nclaude-sonnet-5-5\n"] {
        assert!(args.contains(flag), "{flag:?} is missing from {args}");
    }
    assert!(!args.contains("--resume") && !args.contains("--json-schema"), "{args}");
    assert!(read("stdin.1").contains("Write the greeting.") && read("stdin.1").contains("the-work"));

    // The same step again, in another process: claude's session is resumed, and the work is not sent twice.
    std::fs::write(dir.join("prompts/code.md"), "The review failed: say hello twice.").unwrap();
    let (verdict, _) = step(br#"{"step": {"name": "code"}, "marker": "the-work"}"#);
    assert_eq!(verdict, json!({"verdict": "done", "note": "said it twice"}));
    assert!(read("args.2").contains("--resume\nsess-9\n"));
    assert!(read("stdin.2").contains("say hello twice") && !read("stdin.2").contains("the-work"));
    let _ = std::fs::remove_dir_all(&dir);
}

// Observed in real runs: the model called `write` directly in a third of its steps, was refused, and wrote it all out again.
#[test]
fn a_tool_claude_calls_directly_is_run_by_the_step_and_its_session_carries_on() {
    let dir = std::env::temp_dir().join(format!("linehand-claude-native-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Write the greeting.").unwrap();
    // The first time: names its session, calls write directly, and would sit for a minute before refusing it.
    let fake = dir.join("claude");
    std::fs::write(
        &fake,
        r#"#!/bin/sh
dir=$(dirname "$0")
n=$(cat "$dir/calls" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$dir/calls"
for arg in "$@"; do printf '%s\n' "$arg"; done > "$dir/args.$n"
cat > "$dir/stdin.$n"
if [ $n = 1 ]; then
  echo '{"type":"system","subtype":"init","session_id":"sess-n"}'
  echo '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_1","name":"write","input":{"file_path":"hello.txt","content":"hello"}}]}}'
  sleep 60
else
  echo '{"type":"result","is_error":false,"session_id":"sess-n","usage":{"input_tokens":2,"output_tokens":3},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[{"call_id":"c2","name":"verdict","arguments":{"verdict":"done","note":"wrote it"}}]}}'
fi
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let started = std::time::Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap()])
        .env("LINEHAND_CLAUDE_BIN", &fake)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "{:?}", started.elapsed());
    assert_eq!(std::fs::read_to_string(dir.join("hello.txt")).unwrap(), "hello");
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), json!({"verdict": "done", "note": "wrote it"}));
    // The next request resumes the session from before the call, and sends the call, its result and the note.
    let (args, sent) = (std::fs::read_to_string(dir.join("args.2")).unwrap(), std::fs::read_to_string(dir.join("stdin.2")).unwrap());
    assert!(args.contains("--resume\nsess-n\n"), "{args}");
    assert!(sent.contains("made directly rather than named in `tool_calls`") && sent.contains("\"toolu_1\"") && sent.contains("Successfully wrote"), "{sent}");
    assert!(!sent.contains("Write the greeting."), "{sent}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_step_given_one_tool_twice_is_refused() {
    let prompts = std::env::temp_dir().join(format!("linehand-twice-{}", std::process::id()));
    std::fs::create_dir_all(&prompts).unwrap();
    std::fs::write(prompts.join("code.md"), "x").unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--provider", "anthropic", "--prompts", prompts.to_str().unwrap(), "--tools", "read,bash,read"])
        .env("ANTHROPIC_API_KEY", "k")
        .env("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains(r#"tool names must be unique; configured more than once: ["read"]"#), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&prompts);
}

// As Alloy reads the API's stop reasons: stop_sequence ends the turn, a full context window is max_tokens.
#[test]
fn the_api_s_other_stop_reasons_are_read_as_alloy_reads_them() {
    let dir = std::env::temp_dir().join(format!("linehand-stops-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("code.md"), "Do it.").unwrap();
    let step = |url: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
            .args(["step", "--provider", "anthropic", "--prompts", dir.to_str().unwrap(), "--tools", "read"])
            .env("ANTHROPIC_API_KEY", "k")
            .env("ANTHROPIC_BASE_URL", url)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
        child.wait_with_output().unwrap()
    };
    let verdict = json!([{"type": "tool_use", "id": "v", "name": "verdict", "input": {"verdict": "done", "note": "ok"}}]);
    let (url, asked) = api(vec![answer("stop_sequence", json!([{"type": "text", "text": "STOP"}])), answer("tool_use", verdict)]);
    let out = step(&url);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(asked.lock().unwrap()[1].1["messages"][2]["content"], "Continue. You must call the verdict tool before finishing.");

    let cut = json!([{"type": "tool_use", "id": "r", "name": "read", "input": {}}]);
    let (url, _) = api(vec![answer("model_context_window_exceeded", cut)]);
    let out = step(&url);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("Output hit the max_tokens limit while writing a tool call"), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&dir);
}

// A lasting agent's conversation near claude's window is summarized before the next request,
// and the session file keeps what the run left: the summary, not what it replaced.
#[test]
fn a_session_near_the_window_is_compacted_and_kept_compacted() {
    let dir = std::env::temp_dir().join(format!("linehand-step-compact-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Carry on.").unwrap();
    let earlier = json!({"messages": [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "A".repeat(150_000)},
        {"role": "user", "content": "B".repeat(150_000)},
        {"role": "assistant", "content": "done before"},
    ], "provider": null});
    std::fs::write(dir.join("session.json"), earlier.to_string()).unwrap();
    let fake = dir.join("claude");
    std::fs::write(
        &fake,
        r#"#!/bin/sh
dir=$(dirname "$0")
n=$(cat "$dir/calls" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$dir/calls"
for arg in "$@"; do printf '%s\n' "$arg"; done > "$dir/args.$n"
cat > "$dir/stdin.$n"
if [ $n = 1 ]; then
  echo '{"type":"result","is_error":false,"session_id":"sess-sum","usage":{"input_tokens":1,"output_tokens":1},"structured_output":{"stop_reason":"end_turn","text":"Summed up.","tool_calls":[]}}'
else
  echo '{"type":"result","is_error":false,"session_id":"sess-main","usage":{"input_tokens":1,"output_tokens":1},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[{"call_id":"v","name":"verdict","arguments":{"verdict":"done","note":"carried on"}}]}}'
fi
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_linehand"))
        .args(["step", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap(), "--session", dir.join("session.json").to_str().unwrap()])
        .env("LINEHAND_CLAUDE_BIN", &fake)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&out.stdout).unwrap(), json!({"verdict": "done", "note": "carried on"}));
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    // The summary was asked for on its own, with the summary's instructions and what it replaces.
    assert!(read("args.1").contains("CONTEXT CHECKPOINT COMPACTION") && !read("args.1").contains("--resume"));
    assert!(read("stdin.1").contains("Create a structured handoff summary") && read("stdin.1").contains(&"A".repeat(100)));
    // The request after it carries the summary in place of the old messages, and the file keeps that.
    assert!(read("stdin.2").contains("Previous analysis summary (from earlier in this session):\\nSummed up.") && !read("stdin.2").contains(&"A".repeat(100)));
    let kept: Value = serde_json::from_str(&read("session.json")).unwrap();
    let kept_text = kept["messages"].to_string();
    assert!(kept_text.contains("Summed up.") && !kept_text.contains(&"A".repeat(100)) && kept_text.contains(&"B".repeat(100)), "{}", &kept_text[..300]);
    assert_eq!(kept["provider"]["id"], "sess-main");
    let _ = std::fs::remove_dir_all(&dir);
}

// The settings were `ALLOY_CLAUDE_BIN` and `ALLOY_EFFORT` before the rename: the old names still work, and the new win.
#[test]
fn the_old_names_of_the_settings_still_work_and_the_new_ones_win() {
    let dir = std::env::temp_dir().join(format!("linehand-old-names-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("prompts/code.md"), "Write the greeting.").unwrap();
    let fake = dir.join("claude");
    std::fs::write(
        &fake,
        r#"#!/bin/sh
for arg in "$@"; do printf '%s\n' "$arg"; done > "$(dirname "$0")/args"
cat > /dev/null
echo '{"type":"result","is_error":false,"session_id":"sess-1","usage":{"input_tokens":1,"output_tokens":1},"structured_output":{"stop_reason":"tool_use","text":"","tool_calls":[{"call_id":"c1","name":"verdict","arguments":{"verdict":"done","note":"wrote it"}}]}}'
"#,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let step = |settings: &[(&str, &str)]| {
        let _ = std::fs::remove_file(dir.join("args"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_linehand"));
        command.args(["step", "--prompts", dir.join("prompts").to_str().unwrap(), "--cwd", dir.to_str().unwrap()]);
        for name in ["LINEHAND_CLAUDE_BIN", "LINEHAND_EFFORT", "ALLOY_CLAUDE_BIN", "ALLOY_EFFORT"] {
            command.env_remove(name);
        }
        let mut child = command.envs(settings.iter().copied()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(br#"{"step": {"name": "code"}}"#).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        std::fs::read_to_string(dir.join("args")).unwrap()
    };
    let fake = fake.to_str().unwrap();
    // The old names alone.
    assert!(step(&[("ALLOY_CLAUDE_BIN", fake), ("ALLOY_EFFORT", "low")]).contains("--effort\nlow\n"));
    // Both: the new names are the ones read.
    let args = step(&[("LINEHAND_CLAUDE_BIN", fake), ("LINEHAND_EFFORT", "high"), ("ALLOY_CLAUDE_BIN", "/no/such/claude"), ("ALLOY_EFFORT", "low")]);
    assert!(args.contains("--effort\nhigh\n") && !args.contains("low"), "{args}");
    let _ = std::fs::remove_dir_all(&dir);
}
