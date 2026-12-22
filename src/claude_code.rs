//! Claude through the `claude` command. Ported from `AlloyClaudeCode`.

use crate::stream_json::Seen;
use crate::*;
use serde_json::{json, Value};
use std::path::PathBuf;

/// Claude through the `claude` command, on whatever it is signed in with (a
/// subscription, usually). Ported from `AlloyClaudeCode`.
///
/// Claude Code is used as a completion backend only: it is given no tools of
/// its own, shown the transcript and the tools this loop has, and made to
/// answer in a fixed JSON shape naming the tool calls it wants. That is what
/// the flags are for; with any tool of its own it would do the work itself and
/// answer in prose. Each answer's session is resumed for the next request, so
/// only the new messages are sent.
///
/// Its output is read as it arrives (`stream-json`), to see the model call a
/// tool directly, which it does now and then however it is told. A call to one
/// of the loop's tools stops claude before it can refuse it, and is run as if
/// named in `tool_calls`; a call to any other is refused by claude, and the next
/// request says which tools there are.
pub struct ClaudeCode {
    pub bin: String,
    pub model: String,
    /// Where `claude` runs. Keep it the same for a whole conversation, and make it the
    /// tools' working directory: the model is told this path and writes its own from it.
    pub workdir: PathBuf,
    /// How long one request may go without claude writing anything; every line it writes starts it again.
    pub idle: std::time::Duration,
    /// The most one request may take, writing or not.
    pub max_run: std::time::Duration,
    /// How hard the model thinks (`claude --effort`); claude's own default when none.
    pub effort: Option<String>,
    /// Set in claude's environment, never on its command line: a token for a machine with no claude login.
    pub env: Vec<(String, String)>,
    /// `CLAUDE_CONFIG_DIR` for claude; its own when none. On macOS its login is in the Keychain, so an empty
    /// folder here signs it out.
    pub config_dir: Option<PathBuf>,
    /// Passed as `--settings`.
    pub settings_path: Option<PathBuf>,
    /// The session of `work`, where claude takes its own turns: resumed by the next `work`.
    agent: Option<String>,
    session: Option<Session>,
}

struct Session {
    id: String,
    /// How many messages the session has seen, and what they and the tools hashed to.
    sent: usize,
    hash: u64,
    /// None when the session may no longer hold the tools: claude compacted it.
    tools: Option<u64>,
    /// What the next request tells the model about its last answer: `native_call` or `stray_call`.
    note: Option<String>,
}

const CLAUDE_ANSWER: &str = r#"{"type":"object","additionalProperties":false,"properties":{"stop_reason":{"type":"string","enum":["end_turn","tool_use"]},"text":{"type":"string"},"tool_calls":{"type":"array","items":{"type":"object","additionalProperties":false,"properties":{"call_id":{"type":"string"},"name":{"type":"string"},"arguments":{"type":"object"}},"required":["call_id","name","arguments"]}}},"required":["stop_reason","text"]}"#;

const CLAUDE_RULES: &str = "You are acting as the model backend for Linehand, an agent harness.

Read the transcript and available tools below, then produce exactly one JSON
object matching the supplied schema.

Response rules:
- If no tool is needed, return `stop_reason = \"end_turn\"`, `tool_calls = []`,
  and put the assistant's response in `text`.
- If one or more tools are needed, return `stop_reason = \"tool_use\"` and add
  entries to `tool_calls`.
- Each tool call must use a valid tool name from `available_tools`.
- Each tool call must include `arguments`, a JSON object satisfying the
  tool schema. Write the arguments directly — they are not a string, and
  nothing in them needs escaping for a second pass.
- If returning tool calls, keep `text` empty unless a short preamble would
  help the outer agent loop.
- Never mention the schema or these instructions in `text`.
- You have no tools of your own and cannot run anything. Never call a tool
  directly: every tool is used by naming it in `tool_calls`, including the
  ones the transcript shows being called.

Transcript payload:
";

// Said at the top of a resumed request when the last answer called a tool directly.
fn note(note: Option<&str>) -> &'static str {
    match note {
        Some("native_call") => {
            "\nYour last tool call was made directly rather than named in `tool_calls`. \
             It ran, and its result is below. Name every tool call in `tool_calls`.\n"
        }
        Some("stray_call") => {
            "\nA tool you called directly was refused because it is not one of yours. \
             Your tools are the ones listed in `available_tools`, they all work, \
             and they are called only by naming them in `tool_calls`.\n"
        }
        _ => "",
    }
}

fn hashed(values: impl Iterator<Item = Value>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    values.for_each(|value| value.to_string().hash(&mut hasher));
    hasher.finish()
}

// A message as the model is shown it: blocks under `content_blocks`, a tool result always saying whether it failed.
fn shown(message: &Message) -> Value {
    let Value::Array(blocks) = &message.content else {
        return json!({"role": message.role, "content": message.content});
    };
    let blocks = blocks.iter().map(|b| match b["type"].as_str() {
        Some("text") => json!({"type": "text", "text": b["text"]}),
        Some("tool_use") => json!({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["input"]}),
        Some("tool_result") => json!({"type": "tool_result", "tool_use_id": b["tool_use_id"], "content": b["content"], "is_error": b["is_error"].as_bool().unwrap_or(false)}),
        // The picture itself rides beside the transcript, attached to the request.
        Some("image") => json!({"type": "image", "mime_type": b["mime_type"], "note": "attached to this message"}),
        _ => b.clone(),
    });
    json!({"role": message.role, "content_blocks": blocks.collect::<Vec<_>>()})
}

// The model now and then escapes `text` twice, and a reply arrives as one line of literal `\n`s. One with no
// line break that reads cleanly as the body of a JSON string is taken as such; anything else is left as written.
fn unescaped(text: &str) -> String {
    match (text.contains('\n'), text.contains("\\n")) {
        (false, true) => serde_json::from_str::<String>(&format!("\"{text}\"")).unwrap_or(text.into()),
        _ => text.into(),
    }
}

/// One run of `claude`: everything it wrote, how it ended (none when it was stopped at a call), and what was seen.
struct Ran {
    out: String,
    err: String,
    status: Option<std::process::ExitStatus>,
    seen: Seen,
}

// TERM, a moment's grace, then KILL, to claude's whole process group: whatever it started goes with it.
fn stop(child: &mut std::process::Child) {
    use std::process::{Command, Stdio};
    for signal in ["TERM", "KILL"] {
        let _ = Command::new("/bin/sh")
            .args(["-c", r#"kill -s "$1" -- "-$2""#, "linehand-kill", signal, &child.id().to_string()])
            .env_clear()
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if signal == "TERM" {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    let _ = child.wait();
}

impl ClaudeCode {
    pub fn new(model: &str) -> ClaudeCode {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ClaudeCode {
            bin: "claude".into(),
            model: model.into(),
            // A directory of its own, so no project's settings are picked up from where it runs.
            workdir: std::env::temp_dir().join(format!("linehand-claude-{}-{n}", std::process::id())),
            idle: std::time::Duration::from_secs(120),
            max_run: std::time::Duration::from_secs(30 * 60),
            effort: None,
            env: vec![],
            config_dir: None,
            settings_path: None,
            agent: None,
            session: None,
        }
    }

    // Runs `claude` with `prompt` on its standard input, reading what it writes as it comes.
    // With images the input is one stream-json user message carrying the prompt and each picture.
    #[allow(clippy::too_many_arguments)]
    fn claude(&self, input: &str, images: bool, system: Option<&str>, resume: Option<&str>, known: Vec<String>, mut on_chunk: Option<&mut (dyn FnMut(&str) + '_)>) -> Result<Ran, Error> {
        use std::io::{BufRead, Read, Write};
        use std::os::unix::process::CommandExt;
        use std::process::{Command, Stdio};
        use std::time::Instant;
        std::fs::create_dir_all(&self.workdir).map_err(|e| failed(format!("failed to prepare Claude Code temp directory: {}: {e}", self.workdir.display())))?;
        let mut command = Command::new(&self.bin);
        // A session compacted behind our back loses the rules and the tools.
        command.env("DISABLE_AUTO_COMPACT", "1");
        command
            .args(["-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--json-schema", CLAUDE_ANSWER])
            .args(["--tools", "", "--strict-mcp-config", "--safe-mode", "--permission-prompts", "none", "--model", &self.model]);
        if let Some(system) = system.filter(|system| !system.is_empty()) {
            command.args(["--append-system-prompt", system]);
        }
        if let Some(effort) = &self.effort {
            command.args(["--effort", effort]);
        }
        if let Some(path) = &self.settings_path {
            command.arg("--settings").arg(path);
        }
        if let Some(id) = resume {
            command.args(["--resume", id]);
        }
        if images {
            command.args(["--input-format", "stream-json"]);
        }
        if let Some(dir) = &self.config_dir {
            command.env("CLAUDE_CONFIG_DIR", dir);
        }
        command.envs(self.env.iter().map(|(k, v)| (k, v)));
        // Its own process group, so stopping it stops everything it started.
        let mut child = command
            .current_dir(&self.workdir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|e| failed(format!("claude exec failed to start: {}: {e}", self.bin)))?;
        let mut stdin = child.stdin.take().ok_or_else(|| failed("claude has no standard input".into()))?;
        let input = input.to_string();
        std::thread::spawn(move || stdin.write_all(input.as_bytes()));
        let (send, lines) = std::sync::mpsc::channel::<String>();
        let stdout = std::io::BufReader::new(child.stdout.take().ok_or_else(|| failed("claude has no standard output".into()))?);
        std::thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let mut stderr = child.stderr.take().ok_or_else(|| failed("claude has no standard error".into()))?;
        let err = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });

        // Two limits: `idle` for going quiet, restarted by every line, and `max_run` for a run that writes forever.
        let started = Instant::now();
        let (mut quiet_until, run_until) = (started + self.idle, started + self.max_run);
        let (mut out, mut seen, mut open) = (String::new(), Seen::new(known), true);
        let timed_out = |child: &mut std::process::Child| {
            stop(child);
            Error::new(Kind::Timeout, match Instant::now() >= run_until {
                true => format!("claude exec timed out after {}ms, its limit for one run, while still writing", self.max_run.as_millis()),
                false => format!("claude exec timed out after {}ms with no output", self.idle.as_millis()),
            })
        };
        let status = loop {
            let wait = quiet_until.min(run_until).saturating_duration_since(Instant::now());
            if open {
                match lines.recv_timeout(wait) {
                    Ok(line) => {
                        seen.line(&line, &mut on_chunk);
                        out.push_str(&line);
                        out.push('\n');
                        // Stopped here, before claude's refusal reaches the model; the call is run by the loop instead.
                        if seen.call.is_some() {
                            stop(&mut child);
                            return Ok(Ran { out, err: String::new(), status: None, seen });
                        }
                        quiet_until = Instant::now() + self.idle;
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return Err(timed_out(&mut child)),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => open = false,
                }
            }
            match child.try_wait().map_err(|e| failed(e.to_string()))? {
                Some(status) => break status,
                None if wait.is_zero() => return Err(timed_out(&mut child)),
                None => std::thread::sleep(std::time::Duration::from_millis(10).min(wait)),
            }
        };
        Ok(Ran { out, err: err.join().unwrap_or_default(), status: Some(status), seen })
    }
}

// Every failure here is a provider error, too long a prompt read off its text.
fn failed(message: String) -> Error {
    Error::new(if error::overflow_text(&message) { Kind::ContextOverflow } else { Kind::Unknown }, message)
}

// Why claude failed, as AlloyClaudeCode says it: its own message, then what it wrote to standard error.
fn claude_error(ran: &Ran, message: &str) -> String {
    let status = ran.status.and_then(|s| s.code()).map_or("nil".to_string(), |code| code.to_string());
    let said: Vec<&str> = [message.trim(), ran.err.trim()].into_iter().filter(|s| !s.is_empty()).collect();
    let said = said.join(" | stderr: ");
    let said = match said.chars().count() > 2000 {
        true => format!("{}...", said.chars().take(2000).collect::<String>()),
        false => said,
    };
    format!("claude exec failed with status {status}: {said}")
}

/// What claude is told in place of its own instructions when it takes its own turns (`ClaudeCode::work`).
const CLAUDE_AGENT: &str = "You do one step of work on a software project. The tools you are given are the \
only way to read, write or run anything, and their results are all you know of what happened. Do the step in as \
few turns as you can: where several things can be done at once, call several tools in one turn. When the step is \
finished, or cannot be, call the tool your instructions end on, then stop.";

/// What the tool that ends the run answers: claude goes on taking turns until it has nothing more to do.
const CLAUDE_OVER: &str = "Recorded. The step is over: end your turn now, and call no more tools.";

impl ClaudeCode {
    /// Does the work with claude as the agent: it is given `opts.tools` as tools of its own, served to it over
    /// MCP on a local port for as long as it runs, and takes its own turns in one process. Only tool calls are
    /// kept (`Run::tool_calls`): the conversation is claude's, resumed by the next `work` on a restored provider.
    ///
    /// Observed in real runs, with claude answering one request at a time in a fixed JSON shape instead: in a third of its
    /// steps the model called the tools directly, was refused, and wrote the same calls out again, a whole app
    /// twice. Telling it not to changed nothing. Here the tools are real, so there is nothing to write twice.
    // shortcut: a session claude no longer has fails the step; send the work afresh when that is seen.
    pub fn work(&mut self, prompt: &str, opts: &Options) -> Run {
        let mut r = Run::new(vec![]);
        let mut say = prompt.to_string();
        // Asked again for the tool it must end on, as the loop asks: twice at most.
        for _ in 0..3 {
            if let Err(why) = self.turns(&say, opts, &mut r) {
                r.error = Some(why);
                r.status = Status::Error;
                return r;
            }
            match &opts.until_tool {
                Some(name) if until_pending(opts, &r) => say = format!("Continue. You must call the {name} tool before finishing."),
                _ => return r,
            }
        }
        r.status = Status::MaxTurns;
        r
    }

    // One run of `claude`, from `prompt` until it has nothing more to do, its tool calls answered here meanwhile.
    fn turns(&mut self, prompt: &str, opts: &Options, r: &mut Run) -> Result<(), String> {
        use std::io::{Read, Write};
        use std::process::{Command, Stdio};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("no local port to serve the tools on: {e}"))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let servers = json!({"mcpServers": {"linehand": {"type": "http", "url": format!("http://127.0.0.1:{port}/mcp")}}}).to_string();
        std::fs::create_dir_all(&self.workdir).map_err(|e| format!("{}: {e}", self.workdir.display()))?;
        let mut command = Command::new(&self.bin);
        // A session compacted behind our back loses the rules and the tools.
        command.env("DISABLE_AUTO_COMPACT", "1");
        // No tools of its own and no one's settings, skills or servers: only what is served here, all of it allowed.
        command
            .args(["-p", "--output-format", "json", "--tools", "", "--mcp-config", &servers, "--strict-mcp-config", "--allowedTools", "mcp__linehand"])
            .args(["--setting-sources", "", "--disable-slash-commands", "--permission-prompts", "none", "--model", &self.model])
            .args(["--system-prompt", opts.system_prompt.as_deref().unwrap_or(CLAUDE_AGENT)])
            // A tool may run as long as bash lets it: claude must not give up on the call first.
            .env("MCP_TOOL_TIMEOUT", "3600000");
        if let Some(effort) = &self.effort {
            command.args(["--effort", effort]);
        }
        if let Some(id) = &self.agent {
            command.args(["--resume", id]);
        }
        let mut child = command
            .current_dir(&self.workdir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{}: {e}", self.bin))?;
        let mut stdin = child.stdin.take().ok_or("claude has no standard input")?;
        let prompt = prompt.to_string();
        std::thread::spawn(move || stdin.write_all(prompt.as_bytes()));
        let read = |mut pipe: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut text = String::new();
                let _ = pipe.read_to_string(&mut text);
                text
            })
        };
        let out = read(Box::new(child.stdout.take().ok_or("claude has no standard output")?));
        let err = read(Box::new(child.stderr.take().ok_or("claude has no standard error")?));
        // The whole step is one run here, where the other way a run is one answer.
        let (started, most) = (std::time::Instant::now(), self.max_run * 4);
        let status = loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    served(stream, opts, r);
                    continue;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(format!("the tools' port failed: {e}")),
            }
            match child.try_wait().map_err(|e| e.to_string())? {
                Some(status) => break status,
                None if started.elapsed() > most => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("claude was stopped after {} seconds", most.as_secs()));
                }
                None => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        };
        let (out, err) = (out.join().unwrap_or_default(), err.join().unwrap_or_default());
        let envelope = out.lines().rev().filter_map(|line| serde_json::from_str::<Value>(line).ok()).find(|v| v["type"] == "result");
        let envelope = match envelope {
            Some(envelope) if envelope["is_error"] == false => envelope,
            Some(envelope) => return Err(format!("claude failed with {status}: {} {}", envelope["result"].as_str().unwrap_or("no result"), err.trim())),
            None => return Err(format!("claude failed with {status}: {} {}", out.trim(), err.trim())),
        };
        self.agent = envelope["session_id"].as_str().map(str::to_string).or(self.agent.take());
        r.turns += envelope["num_turns"].as_u64().unwrap_or(1) as usize;
        r.input_tokens += envelope["usage"]["input_tokens"].as_u64().unwrap_or(0);
        r.output_tokens += envelope["usage"]["output_tokens"].as_u64().unwrap_or(0);
        r.text = envelope["result"].as_str().map(str::to_string);
        r.stop_reason = Some("end_turn".into());
        Ok(())
    }
}

// One HTTP request from claude's MCP client, answered. A request that cannot be read is dropped: claude asks again.
fn served(mut stream: std::net::TcpStream, opts: &Options, r: &mut Run) {
    use std::io::{Read, Write};
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let (mut seen, mut chunk) = (Vec::new(), [0u8; 8192]);
    let head = loop {
        if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
        match stream.read(&mut chunk) {
            Ok(n) if n > 0 => seen.extend_from_slice(&chunk[..n]),
            _ => return,
        }
    };
    let headers = String::from_utf8_lossy(&seen[..head]).to_string();
    let length = headers.lines().filter_map(|line| line.split_once(':')).find(|(name, _)| name.eq_ignore_ascii_case("content-length")).and_then(|(_, n)| n.trim().parse::<usize>().ok()).unwrap_or(0);
    while seen.len() < head + length {
        match stream.read(&mut chunk) {
            Ok(n) if n > 0 => seen.extend_from_slice(&chunk[..n]),
            _ => return,
        }
    }
    let request = serde_json::from_slice::<Value>(&seen[head..head + length]).ok();
    let (status, body) = match (headers.starts_with("POST "), request) {
        // A notification wants no answer; claude's GET asks for a stream this server does not offer.
        (true, Some(request)) if request["id"].is_null() => ("202 Accepted", String::new()),
        (true, Some(request)) => ("200 OK", answered(&request, opts, r).to_string()),
        (true, None) => ("400 Bad Request", String::new()),
        (false, _) => ("405 Method Not Allowed", String::new()),
    };
    let _ = stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
}

// The answer to one MCP request. A tool call is run as the loop runs one, and kept on the run.
fn answered(request: &Value, opts: &Options, r: &mut Run) -> Value {
    let result = match request["method"].as_str().unwrap_or_default() {
        "initialize" => json!({
            "protocolVersion": request["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "linehand", "version": env!("CARGO_PKG_VERSION")},
        }),
        "ping" => json!({}),
        "tools/list" => json!({"tools": opts.tools.iter().map(|t| json!({"name": t.name, "description": t.description, "inputSchema": t.input_schema})).collect::<Vec<_>>()}),
        "tools/call" => {
            let params = &request["params"];
            let id = params["_meta"]["claudecode/toolUseId"].as_str().map_or(format!("call_{}", r.tool_calls.len() + 1), str::to_string);
            let (block, made) = execute(&json!({"id": id, "name": params["name"], "input": params["arguments"]}), &opts.tools, &opts.context, None);
            let failed = made.error.is_some();
            let last = !failed && opts.stop_after_tool.as_deref() == Some(made.name.as_str());
            r.tool_calls.push(made);
            let text = if last { CLAUDE_OVER } else { block["content"].as_str().unwrap_or_default() };
            json!({"content": [{"type": "text", "text": text}], "isError": failed})
        }
        other => return json!({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": format!("Method not found: {other}")}}),
    };
    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
}

impl Provider for ClaudeCode {
    fn kept(&self) -> Value {
        // Whichever way the conversation was last carried: one request at a time, or claude's own turns.
        match (&self.session, &self.agent) {
            // The hashes are strings: a u64 does not survive JSON's numbers.
            (Some(s), _) => {
                let mut kept = json!({"id": s.id, "sent": s.sent, "hash": s.hash.to_string(), "tools": s.tools.map(|t| t.to_string())});
                if let Some(note) = &s.note {
                    kept["note"] = json!(note);
                }
                kept
            }
            (None, Some(id)) => json!({"agent": id}),
            (None, None) => Value::Null,
        }
    }

    fn restore(&mut self, kept: &Value) {
        self.agent = kept["agent"].as_str().map(str::to_string);
        let number = |key: &str| kept[key].as_str().and_then(|n| n.parse::<u64>().ok());
        self.session = match (kept["id"].as_str(), kept["sent"].as_u64(), number("hash")) {
            (Some(id), Some(sent), Some(hash)) => {
                Some(Session { id: id.into(), sent: sent as usize, hash, tools: number("tools"), note: kept["note"].as_str().map(str::to_string) })
            }
            _ => None,
        };
    }

    fn complete(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error> {
        self.answer(messages, tools, system, None)
    }

    fn stream(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>, on_chunk: &mut dyn FnMut(&str)) -> Result<Response, Error> {
        self.answer(messages, tools, system, Some(on_chunk))
    }

    // A fresh session that is then forgotten: the conversation's own is neither resumed nor replaced.
    fn complete_apart(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error> {
        let session = self.session.take();
        let answer = self.answer(messages, tools, system, None);
        self.session = session;
        answer
    }

    fn model(&self) -> Option<&str> {
        Some(&self.model)
    }
}

impl ClaudeCode {
    fn answer(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>, mut on_chunk: Option<&mut (dyn FnMut(&str) + '_)>) -> Result<Response, Error> {
        let listed = || tools.iter().map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.input_schema}));
        let tools_hash = hashed(listed());
        // Resumed only when the session saw exactly the messages this request starts with, and there is something
        // new to send; on any doubt, everything is sent again.
        let resume = self.session.as_ref().filter(|s| messages.len() > s.sent && hashed(messages[..s.sent].iter().map(Message::to_json)) == s.hash);
        let resumed = resume.map(|s| s.id.clone());
        let sent = &messages[resume.map_or(0, |s| s.sent)..];
        let prompt = match resume {
            Some(session) => {
                let mut payload = json!({"conversation": sent.iter().map(shown).collect::<Vec<_>>()});
                // The session holds the tools it was last sent; they go again only when they changed or were compacted away.
                if session.tools != Some(tools_hash) {
                    payload["available_tools"] = listed().collect();
                }
                format!(
                    "Continuing the same conversation. Produce exactly one JSON object\nmatching the schema and response rules already given, based on the new\ntranscript entries below.\n{}\nNew transcript entries:\n{payload}\n",
                    note(session.note.as_deref())
                )
            }
            None => {
                let payload = json!({
                    "system_prompt": system,
                    "conversation": messages.iter().map(shown).collect::<Vec<_>>(),
                    "available_tools": listed().collect::<Vec<_>>(),
                });
                format!("{CLAUDE_RULES}{payload}\n")
            }
        };
        // The transcript is text, which carries no picture: the images of what is sent ride beside it.
        let images: Vec<Value> = sent.iter().flat_map(|m| m.content.as_array().into_iter().flatten()).filter(|b| b["type"] == "image").cloned().collect();
        let input = match images.is_empty() {
            true => prompt,
            false => {
                let pictures = images.iter().map(|i| json!({"type": "image", "source": {"type": "base64", "media_type": i["mime_type"], "data": i["data"]}}));
                let content: Vec<Value> = std::iter::once(json!({"type": "text", "text": prompt})).chain(pictures).collect();
                format!("{}\n", json!({"type": "user", "message": {"role": "user", "content": content}}))
            }
        };
        let known = tools.iter().map(|t| t.name.clone()).collect();
        let streamed = on_chunk.is_some();
        let ran = self.claude(&input, !images.is_empty(), system, resumed.as_deref(), known, on_chunk.as_deref_mut())?;
        let tools_kept = (!ran.seen.compacted).then_some(tools_hash);

        // The model called one of the loop's tools directly, and claude was stopped before refusing it: it is run as
        // if named in `tool_calls`. Claude never recorded the call, so its session is resumed from before it, and
        // the next request sends the call and its result as new entries, with a note to use `tool_calls`.
        if let Some(call) = ran.seen.call {
            eprintln!("claude called {} directly; it is run as a tool call", call["name"]);
            self.session = resumed.or(ran.seen.session_id).map(|id| Session {
                id,
                sent: messages.len(),
                hash: hashed(messages.iter().map(Message::to_json)),
                tools: tools_kept,
                note: Some("native_call".into()),
            });
            return Ok(Response { stop_reason: "tool_use".into(), messages: vec![Message::assistant_blocks(vec![call])], ..Response::default() });
        }

        // The result is the last line that is a JSON object of type result; anything else on the way is ignored.
        let envelope = ran.out.lines().rev().filter_map(|line| serde_json::from_str::<Value>(line).ok()).find(|v| v["type"] == "result");
        let why = match &envelope {
            Some(envelope) if envelope["is_error"] == false && envelope["structured_output"].is_object() => None,
            Some(envelope) => Some(claude_error(&ran, envelope["result"].as_str().unwrap_or(&envelope.to_string()))),
            None => Some(claude_error(&ran, &ran.out)),
        };
        match why {
            // Claude's copy of a session can be gone (moved off a full disk, for one). Everything is sent again, in a
            // fresh one.
            Some(why) if resumed.is_some() && why.contains("resume_target_not_found") && !streamed => {
                self.session = None;
                return self.answer(messages, tools, system, on_chunk);
            }
            Some(why) => return Err(failed(why)),
            None => {}
        }
        let envelope = envelope.unwrap_or_default();
        let said = &envelope["structured_output"];
        // An answer is two turns inside claude: the answer, and the end. More is the model calling a tool of its
        // own, being refused, and writing its answer out again. Said where the step's log is read, to be counted.
        if let Some(turns) = envelope["num_turns"].as_u64().filter(|turns| *turns > 2) {
            eprintln!("claude took {turns} turns for one answer");
        }
        let unexpected = || failed(format!("unexpected Claude Code response payload: {said}"));
        let text = said["text"].as_str().ok_or_else(unexpected)?;
        // An end_turn answer may leave `tool_calls` out: it means none. A tool_use answer may not.
        let calls = match (said["stop_reason"].as_str(), &said["tool_calls"]) {
            (Some("end_turn"), Value::Null) => vec![],
            (_, Value::Array(calls)) => calls.clone(),
            _ => return Err(unexpected()),
        };
        let bad = |why: String| Err(failed(why));
        let (stop_reason, reply) = match (said["stop_reason"].as_str(), calls.is_empty(), text.trim().is_empty()) {
            // A tool_use naming no tool, with text, ends the turn on the text: it has already streamed.
            (Some("end_turn"), true, _) | (Some("tool_use"), true, false) => ("end_turn", Message::assistant(&unescaped(text))),
            // With nothing to show it is a malformed reply, which the loop asks for again.
            (Some("tool_use"), true, true) => return Err(Error::new(Kind::MalformedReply, "Claude Code returned tool_use without any tool calls")),
            // An end_turn naming a tool means the call. Seen live: the tool that ends an agent's step was called so, and its verdict lost.
            (Some("tool_use" | "end_turn"), false, _) => {
                let text = unescaped(text);
                let mut blocks = if text.trim().is_empty() { vec![] } else { vec![json!({"type": "text", "text": text.trim()})] };
                for (i, call) in calls.iter().enumerate() {
                    let id = match &call["call_id"] {
                        Value::Null => format!("call_{}", i + 1),
                        Value::String(id) if !id.is_empty() => id.clone(),
                        other => return bad(format!("invalid Claude Code tool call id: {}", inspect(other))),
                    };
                    let name = match &call["name"] {
                        Value::String(name) if !name.is_empty() => name,
                        other => return bad(format!("invalid Claude Code field \"name\": {}", inspect(other))),
                    };
                    match &call["arguments"] {
                        Value::Object(_) => {}
                        Value::Null => return bad("Claude Code tool call is missing its arguments object".into()),
                        other => return bad(format!("Claude Code tool call arguments must be an object, got: {}", inspect(other))),
                    }
                    blocks.push(json!({"type": "tool_use", "id": id, "name": name, "input": call["arguments"]}));
                }
                ("tool_use", Message::assistant_blocks(blocks))
            }
            _ => return Err(unexpected()),
        };
        // Whatever of the final text the stream did not already deliver, so the chunks add up to the reply.
        if let (Some(on_chunk), Some(text)) = (on_chunk, said["text"].as_str()) {
            if text.starts_with(&ran.seen.streamed) && text != ran.seen.streamed {
                on_chunk(&text[ran.seen.streamed.len()..]);
            }
        }
        self.session = envelope["session_id"].as_str().map(|id| Session {
            id: id.into(),
            sent: messages.len() + 1,
            hash: hashed(messages.iter().chain([&reply]).map(Message::to_json)),
            tools: tools_kept,
            // The model called a tool claude does not have and was told so: the next request says which tools work.
            note: ran.seen.stray.then(|| "stray_call".into()),
        });
        // Including the cached halves, which are nearly all of it: `input_tokens` is only the uncached remainder.
        let usage = |key: &str| envelope["usage"][key].as_u64().unwrap_or(0);
        Ok(Response {
            stop_reason: stop_reason.into(),
            messages: vec![reply],
            input_tokens: usage("input_tokens"),
            output_tokens: usage("output_tokens"),
            cache_creation_input_tokens: usage("cache_creation_input_tokens"),
            cache_read_input_tokens: usage("cache_read_input_tokens"),
            stop_details: None,
        })
    }
}
