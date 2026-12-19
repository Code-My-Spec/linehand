//! Tools from MCP servers, named in a standard `mcpServers` file:
//!
//!   {"mcpServers": {"docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"}},
//!                   "local": {"command": "my-server", "args": ["--stdio"], "env": {"KEY": "${KEY}"}}}}
//!
//! A server with a `url` is spoken to over streamable HTTP, one with a `command`
//! over its standard input and output. `${NAME}` in any string is the
//! environment variable, so a token is never written in the file. Each tool is
//! offered to the agent as `mcp__<server>__<tool>`.

use crate::Tool;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

const VERSION: &str = "2025-06-18";

enum Wire {
    Http { url: String, headers: Vec<(String, String)>, session: Option<String> },
    Stdio { child: Child, stdin: ChildStdin, stdout: BufReader<ChildStdout> },
}

struct Server {
    wire: Wire,
    asked: u64,
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Wire::Stdio { child, .. } = &mut self.wire {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Server {
    /// One JSON-RPC message: a request's result, or null for a notification (`answered` false).
    fn send(&mut self, method: &str, params: Value, answered: bool) -> Result<Value, String> {
        let mut message = json!({"jsonrpc": "2.0", "method": method, "params": params});
        if answered {
            self.asked += 1;
            message["id"] = json!(self.asked);
        }
        let id = self.asked;
        let answer = match &mut self.wire {
            Wire::Http { url, headers, session } => {
                let mut request = ureq::post(url).set("Accept", "application/json, text/event-stream").set("MCP-Protocol-Version", VERSION);
                for (name, value) in headers.iter() {
                    request = request.set(name, value);
                }
                if let Some(session) = session {
                    request = request.set("Mcp-Session-Id", session);
                }
                let response = request.send_json(&message).map_err(|e| format!("{url}: {e}"))?;
                if let Some(given) = response.header("Mcp-Session-Id") {
                    *session = Some(given.to_string());
                }
                if !answered {
                    return Ok(Value::Null);
                }
                // The answer is the body, or one event of a stream.
                let stream = response.content_type() == "text/event-stream";
                let body = response.into_string().map_err(|e| format!("{url}: {e}"))?;
                let mut answers: Vec<Value> = match stream {
                    true => body.lines().filter_map(|line| line.strip_prefix("data:")).filter_map(|data| serde_json::from_str(data.trim()).ok()).collect(),
                    false => serde_json::from_str(&body).into_iter().collect(),
                };
                answers.retain(|a| a["id"] == id);
                answers.pop().ok_or(format!("{url} gave no answer to {method}"))?
            }
            Wire::Stdio { stdin, stdout, .. } => {
                writeln!(stdin, "{message}").and_then(|_| stdin.flush()).map_err(|e| format!("the server's input: {e}"))?;
                if !answered {
                    return Ok(Value::Null);
                }
                // Anything else it says meanwhile (its own notifications and requests) is passed over.
                loop {
                    let mut line = String::new();
                    if stdout.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                        return Err(format!("the server ended before it answered {method}"));
                    }
                    match serde_json::from_str::<Value>(&line) {
                        Ok(said) if said["id"] == id && said.get("method").is_none() => break said,
                        _ => {}
                    }
                }
            }
        };
        match answer["error"].is_null() {
            true => Ok(answer["result"].clone()),
            false => Err(answer["error"]["message"].as_str().unwrap_or("the server refused").to_string()),
        }
    }
}

// `${NAME}` is the environment variable NAME, empty when it is not set.
fn filled(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("${") {
        let Some((name, after)) = after.split_once('}') else { break };
        out += before;
        out += &std::env::var(name).unwrap_or_default();
        rest = after;
    }
    out + rest
}

fn pairs(map: &Value) -> Vec<(String, String)> {
    map.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), filled(v.as_str().unwrap_or_default()))).collect()
}

/// Every tool of every server the file names. A server that cannot be reached, or does not answer as MCP, is an error naming it.
pub fn tools(config: &str) -> Result<Vec<Tool>, String> {
    let text = std::fs::read_to_string(config).map_err(|e| format!("{config}: {e}"))?;
    let file: Value = serde_json::from_str(&text).map_err(|e| format!("{config}: {e}"))?;
    let mut tools = vec![];
    for (name, entry) in file["mcpServers"].as_object().into_iter().flatten() {
        let wire = match (entry["url"].as_str(), entry["command"].as_str()) {
            (Some(url), _) => Wire::Http { url: filled(url), headers: pairs(&entry["headers"]), session: None },
            (None, Some(command)) => {
                let args: Vec<String> = entry["args"].as_array().into_iter().flatten().map(|a| filled(a.as_str().unwrap_or_default())).collect();
                let mut child = Command::new(filled(command))
                    .args(args)
                    .envs(pairs(&entry["env"]))
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .map_err(|e| format!("the MCP server {name}: {command}: {e}"))?;
                let (stdin, stdout) = (child.stdin.take().ok_or("no standard input")?, child.stdout.take().ok_or("no standard output")?);
                Wire::Stdio { child, stdin, stdout: BufReader::new(stdout) }
            }
            _ => return Err(format!("the MCP server {name} has neither a url nor a command")),
        };
        let server = Arc::new(Mutex::new(Server { wire, asked: 0 }));
        let ask = |method: &str, params: Value, answered: bool| server.lock().map_err(|_| "a call to it failed".to_string())?.send(method, params, answered).map_err(|why| format!("the MCP server {name}: {why}"));
        ask("initialize", json!({"protocolVersion": VERSION, "capabilities": {}, "clientInfo": {"name": "linehand", "version": env!("CARGO_PKG_VERSION")}}), true)?;
        ask("notifications/initialized", json!({}), false)?;
        let mut cursor = Value::Null;
        loop {
            let listed = ask("tools/list", if cursor.is_null() { json!({}) } else { json!({"cursor": cursor}) }, true)?;
            for tool in listed["tools"].as_array().into_iter().flatten() {
                let (theirs, server) = (tool["name"].as_str().unwrap_or_default().to_string(), server.clone());
                tools.push(Tool::new(&format!("mcp__{name}__{theirs}"), tool["description"].as_str().unwrap_or_default(), tool["inputSchema"].clone(), move |input, _| {
                    // A call left behind on a timeout still holds the server: one made meanwhile waits, and times out too.
                    let result = server.lock().map_err(|_| "an earlier call to it failed".to_string())?.send("tools/call", json!({"name": theirs, "arguments": input}), true)?;
                    let said: Vec<&str> = result["content"].as_array().into_iter().flatten().filter_map(|block| block["text"].as_str()).collect();
                    match result["isError"] == true {
                        true => Err(said.join("\n")),
                        false => Ok(said.join("\n")),
                    }
                }));
            }
            cursor = listed["nextCursor"].clone();
            if cursor.is_null() {
                break;
            }
        }
    }
    Ok(tools)
}
