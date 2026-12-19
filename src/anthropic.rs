//! Claude over the Messages API. Ported from `Alloy.Provider.Anthropic`.

use crate::*;
use serde_json::{json, Map, Value};

const CODE_EXECUTION_TOOL: &str = "code_execution_20260521";
const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";

/// Given the model's thinking as it streams.
pub type OnThinking = Box<dyn FnMut(&str) + Send>;

/// Claude, over the Messages API.
pub struct Anthropic {
    pub api_key: String,
    pub model: String,
    /// Thinking counts toward it and is on by default on Claude 5.x; 16,000 is what Anthropic's examples use.
    pub max_tokens: u64,
    /// `https://api.anthropic.com` unless a test or a gateway says otherwise.
    pub base_url: String,
    pub api_version: String,
    /// Mark the system prompt, the last tool and the conversation's tail for prompt caching.
    pub cache: bool,
    /// Sent as well; `anthropic-beta` values are joined into the one header the API reads.
    pub extra_headers: Vec<(String, String)>,
    /// Merged into the request body last, so it may set anything (`thinking`, `context_management`, ...).
    pub extra_body: Map<String, Value>,
    /// Tools Anthropic runs itself, sent exactly as given.
    pub server_tools: Vec<Value>,
    /// Offer the code execution tool.
    pub code_execution: bool,
    /// The code execution container of the last answer, and when it expires: reused while it lives.
    container: Option<(String, Option<String>)>,
    /// How long a request may wait for its answer: what is left of the run, set by the loop.
    timeout: std::time::Duration,
    /// Given the thinking as it streams; text goes to `on_chunk`. Alloy's `on_event` with `{:thinking_delta, text}`.
    pub on_thinking: Option<OnThinking>,
}

impl Anthropic {
    pub fn new(api_key: &str, model: &str) -> Anthropic {
        Anthropic {
            api_key: api_key.into(),
            model: model.into(),
            max_tokens: 16_000,
            base_url: "https://api.anthropic.com".into(),
            api_version: "2023-06-01".into(),
            cache: false,
            extra_headers: vec![],
            extra_body: Map::new(),
            server_tools: vec![],
            code_execution: false,
            container: None,
            timeout: std::time::Duration::from_secs(600),
            on_thinking: None,
        }
    }

    /// The key from `ANTHROPIC_API_KEY`, the base URL from `ANTHROPIC_BASE_URL` when set.
    pub fn from_env(model: &str) -> Result<Anthropic, String> {
        let mut api = Anthropic::new(&std::env::var("ANTHROPIC_API_KEY").map_err(|_| "ANTHROPIC_API_KEY is not set")?, model);
        api.base_url = std::env::var("ANTHROPIC_BASE_URL").unwrap_or(api.base_url);
        Ok(api)
    }

    fn body(&self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Value {
        let mut formatted: Vec<Value> = messages.iter().map(format_message).collect();
        if self.cache {
            if let Some(last) = formatted.last_mut() {
                match &last["content"] {
                    Value::String(text) => last["content"] = json!([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]),
                    Value::Array(blocks) if !blocks.is_empty() => {
                        last["content"] = Value::Array(cache_last(blocks.clone(), |b| !matches!(b["type"].as_str(), Some("thinking" | "redacted_thinking"))));
                    }
                    _ => {}
                }
            }
        }
        // Thinking is left to the model's default, and no tool is forced: current models refuse both settings.
        let mut body = json!({"model": self.model, "max_tokens": self.max_tokens, "messages": formatted});
        match (system, self.cache) {
            (Some(prompt), true) => body["system"] = json!([{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]),
            (Some(prompt), false) => body["system"] = json!(prompt),
            (None, _) => {}
        }
        let mut client: Vec<Value> = tools.iter().map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.input_schema})).collect();
        if self.cache {
            client = cache_last(client, |t| t["defer_loading"] != true);
        }
        let code = self.code_execution.then(|| json!({"type": CODE_EXECUTION_TOOL, "name": "code_execution"}));
        let all: Vec<Value> = client.into_iter().chain(code).chain(self.server_tools.iter().cloned()).collect();
        if !all.is_empty() {
            body["tools"] = Value::Array(all);
        }
        // An idle container is reclaimed after about five minutes; an expired one is not sent, so a fresh one starts.
        if let Some((id, expires)) = &self.container {
            if expires.as_deref().and_then(unix_ms).is_none_or(|at| at > now_ms()) {
                body["container"] = json!(id);
            }
        }
        for (key, value) in &self.extra_body {
            body[key] = value.clone();
        }
        body
    }

    fn post(&self, body: &Value) -> Result<ureq::Response, Error> {
        let is_beta = |name: &str| name.eq_ignore_ascii_case("anthropic-beta");
        let mut betas: Vec<String> = vec![];
        let required = body.get("context_management").map(|_| CONTEXT_MANAGEMENT_BETA.to_string());
        let given = self.extra_headers.iter().filter(|(name, _)| is_beta(name)).flat_map(|(_, v)| v.split(','));
        for beta in given.map(|b| b.trim().to_string()).chain(required) {
            if !beta.is_empty() && !betas.contains(&beta) {
                betas.push(beta);
            }
        }
        let mut request = ureq::post(&format!("{}/v1/messages", self.base_url))
            .timeout(self.timeout)
            .set("x-api-key", &self.api_key)
            .set("anthropic-version", &self.api_version)
            .set("content-type", "application/json");
        if !betas.is_empty() {
            request = request.set("anthropic-beta", &betas.join(","));
        }
        for (name, value) in self.extra_headers.iter().filter(|(name, _)| !is_beta(name)) {
            request = request.set(name, value);
        }
        // No retry here: the loop retries, with its backoff and deadline.
        match request.send_string(&body.to_string()) {
            Ok(response) => Ok(response),
            Err(ureq::Error::Status(status, response)) => {
                let retry = error::retry_after_ms(response.header("retry-after-ms"), response.header("retry-after"));
                Err(Error::from_response(status, retry, &response.into_string().unwrap_or_default()))
            }
            Err(ureq::Error::Transport(why)) => Err(transport(&why)),
        }
    }

    // A Messages API message, from the response or assembled from the stream.
    fn answered(&mut self, said: &Value) -> Result<Response, Error> {
        if said["type"] == "error" {
            return Err(Error::from_body(&said.to_string()));
        }
        // Merged into what is kept, as Alloy merges provider_state: a container given without an expiry keeps the last one's.
        if let Some(id) = said["container"]["id"].as_str() {
            let expires = said["container"]["expires_at"].as_str().map(str::to_string);
            let kept = self.container.take().and_then(|(_, expires)| expires);
            self.container = Some((id.into(), expires.or(kept)));
        }
        // https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons; an unknown one ends the turn.
        let stop_reason = match said["stop_reason"].as_str().unwrap_or_default() {
            "max_tokens" | "model_context_window_exceeded" => "max_tokens",
            reason @ ("tool_use" | "refusal" | "pause_turn") => reason,
            _ => "end_turn",
        };
        let content = said["content"].as_array().map(|blocks| blocks.iter().map(parse_block).collect()).unwrap_or_default();
        let usage = |key: &str| said["usage"][key].as_u64().unwrap_or(0);
        Ok(Response {
            stop_reason: stop_reason.into(),
            messages: vec![Message::assistant_blocks(content)],
            input_tokens: usage("input_tokens"),
            output_tokens: usage("output_tokens"),
            cache_creation_input_tokens: usage("cache_creation_input_tokens"),
            cache_read_input_tokens: usage("cache_read_input_tokens"),
            stop_details: said["stop_details"].as_object().map(|d| Value::Object(d.clone())),
        })
    }
}

fn transport(why: &ureq::Transport) -> Error {
    let text = why.to_string();
    let kind = match why.kind() {
        ureq::ErrorKind::ConnectionFailed => Kind::Network,
        ureq::ErrorKind::Io if text.contains("timed out") || text.contains("timeout") => Kind::Timeout,
        ureq::ErrorKind::Io if ["reset", "closed", "refused", "broken pipe"].iter().any(|w| text.to_lowercase().contains(w)) => Kind::Network,
        _ => Kind::Unknown,
    };
    Error::new(kind, format!("HTTP request failed: {text}"))
}

// Marks the last item that may carry a cache breakpoint; none if none may.
fn cache_last(mut items: Vec<Value>, cacheable: impl Fn(&Value) -> bool) -> Vec<Value> {
    if let Some(item) = items.iter_mut().rev().find(|i| cacheable(i)) {
        item["cache_control"] = json!({"type": "ephemeral"});
    }
    items
}

fn format_message(message: &Message) -> Value {
    let Value::Array(blocks) = &message.content else { return json!({"role": message.role, "content": message.content}) };
    // Blocks the API rejects are dropped so the transcript still works: results Alloy once wrote for server tools,
    // and opaque items from another provider.
    let sendable = blocks.iter().filter(|b| match b["type"].as_str() {
        Some("server_tool_result" | "reasoning" | "output_item") => false,
        Some("thinking") => signed(b) || b["thinking"].as_str().is_some_and(|t| !t.trim().is_empty()),
        _ => true,
    });
    json!({"role": message.role, "content": sendable.map(format_block).collect::<Vec<_>>()})
}

fn signed(block: &Value) -> bool {
    block["signature"].as_str().is_some_and(|s| !s.is_empty())
}

fn format_block(b: &Value) -> Value {
    match b["type"].as_str() {
        Some("thinking") if signed(b) => json!({"type": "thinking", "thinking": b["thinking"], "signature": b["signature"]}),
        // The API wants every thinking block signed: unsigned thinking is kept as text rather than failing the request.
        Some("thinking") => json!({"type": "text", "text": b["thinking"]}),
        Some("text") => json!({"type": "text", "text": b["text"]}),
        Some("tool_use") => {
            let mut block = json!({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["input"]});
            if !b["caller"].is_null() {
                block["caller"] = b["caller"].clone();
            }
            block
        }
        Some("tool_result") => {
            let mut block = json!({"type": "tool_result", "tool_use_id": b["tool_use_id"], "content": b["content"]});
            if b["is_error"] == true {
                block["is_error"] = json!(true);
            }
            block
        }
        Some("server_tool_use") => json!({"type": "server_tool_use", "id": b["id"], "name": b["name"], "input": b["input"]}),
        Some("image") if b["mime_type"].is_string() => json!({"type": "image", "source": {"type": "base64", "media_type": b["mime_type"], "data": b["data"]}}),
        Some(kind @ ("audio" | "video")) => json!({"type": "text", "text": format!("[Unsupported media type for Anthropic provider: {kind}]")}),
        Some("document") if b["mime_type"].is_string() => json!({
            "type": "text",
            "text": format!("[Unsupported inline document ({}) for Anthropic provider: use the Files API]", b["mime_type"].as_str().unwrap_or_default())
        }),
        _ => b.clone(),
    }
}

// A block of the answer as the loop keeps it: only what goes back. A programmatic call's `caller` goes back too.
fn parse_block(b: &Value) -> Value {
    let has = |keys: &[&str]| keys.iter().all(|key| b.get(key).is_some());
    match b["type"].as_str() {
        Some("thinking") if has(&["thinking"]) => {
            let mut block = json!({"type": "thinking", "thinking": b["thinking"]});
            if !b["signature"].is_null() {
                block["signature"] = b["signature"].clone();
            }
            block
        }
        Some("text") if has(&["text"]) => json!({"type": "text", "text": b["text"]}),
        Some("tool_use") if has(&["id", "name", "input"]) => {
            let mut block = json!({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["input"]});
            if !b["caller"].is_null() {
                block["caller"] = b["caller"].clone();
            }
            block
        }
        Some("server_tool_use") if has(&["id", "name", "input"]) => {
            json!({"type": "server_tool_use", "id": b["id"], "name": b["name"], "input": b["input"]})
        }
        _ => {
            let mut block = b.clone();
            if block.get("type").is_none() {
                block["type"] = json!("unknown");
            }
            block
        }
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

// An ISO-8601 time (`2026-12-11T10:00:00Z`, with fractions or an offset) as Unix milliseconds.
fn unix_ms(iso: &str) -> Option<i64> {
    let (date, rest) = iso.split_once('T')?;
    let d: Vec<i64> = date.split('-').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    let [year, month, day] = d[..] else { return None };
    let at = rest.find(['Z', '+', '-'])?;
    let (time, offset) = (&rest[..at], &rest[at..]);
    let time = time.split('.').next()?;
    let t: Vec<i64> = time.split(':').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    let [h, m, s] = t[..] else { return None };
    let offset = match offset {
        "Z" => 0,
        o => {
            let sign = if o.starts_with('-') { -1 } else { 1 };
            let (oh, om) = o[1..].split_once(':')?;
            sign * (oh.parse::<i64>().ok()? * 3600 + om.parse::<i64>().ok()? * 60)
        }
    };
    let (y, mo) = if month <= 2 { (year - 1, month + 9) } else { (year, month - 3) };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + (153 * mo + 2) / 5 + day - 1 - 719_468;
    Some((days * 86_400 + h * 3600 + m * 60 + s - offset) * 1000)
}

impl Provider for Anthropic {
    fn complete(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error> {
        let body = self.body(messages, tools, system);
        let text = self.post(&body)?.into_string().map_err(|e| Error::new(Kind::Network, format!("HTTP request failed: {e}")))?;
        let said: Value = serde_json::from_str(&text).map_err(|_| Error::from("Failed to decode response JSON"))?;
        self.answered(&said)
    }

    // Server-sent events, the text sent on as each delta arrives; the answer assembled as `complete` gives it.
    fn stream(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>, on_chunk: &mut dyn FnMut(&str)) -> Result<Response, Error> {
        use std::io::BufRead;
        let mut body = self.body(messages, tools, system);
        body["stream"] = json!(true);
        let response = self.post(&body)?;
        let mut stream = Stream { message: json!({}), ..Default::default() };
        // An event is its first `event:` and every `data:` line, ended by a blank line; one with no data is none.
        // One the stream ends inside was never whole and is not read.
        let (mut event, mut data) = (None::<String>, None::<String>);
        let lines = std::io::BufReader::new(response.into_reader()).lines();
        for line in lines.map_while(Result::ok) {
            if line.is_empty() {
                if let (Some(event), Some(data)) = (event.take(), data.take()) {
                    // Alloy's events always carry JSON; one that does not is skipped.
                    if let Ok(said) = serde_json::from_str::<Value>(&data) {
                        stream.take(&event, &said, on_chunk, &mut self.on_thinking);
                    }
                }
                (event, data) = (None, None);
            } else if let Some(name) = line.strip_prefix("event:") {
                event.get_or_insert_with(|| name.trim_start_matches(' ').to_string());
            } else if let Some(more) = line.strip_prefix("data:") {
                let more = more.trim_start_matches(' ');
                data = Some(data.map_or(more.to_string(), |data| format!("{data}\n{more}")));
            }
        }
        if let Some(failure) = stream.failure {
            return Err(failure);
        }
        // Only the last message_delta carries a stop_reason: a stream that ends without one was cut off.
        let mut message = stream.message;
        if !message["stop_reason"].is_string() {
            return Err(Error::new(Kind::Network, "Anthropic stream ended before a stop_reason was received"));
        }
        message["content"] = Value::Array(stream.blocks.into_values().collect());
        message["type"] = json!("message");
        self.answered(&message)
    }

    fn model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn deadline(&mut self, by: std::time::Instant) {
        self.timeout = by.saturating_duration_since(std::time::Instant::now()).max(std::time::Duration::from_secs(1));
    }

    fn kept(&self) -> Value {
        match &self.container {
            Some((id, expires)) => json!({"container_id": id, "container_expires_at": expires}),
            None => Value::Null,
        }
    }

    fn restore(&mut self, kept: &Value) {
        self.container = kept["container_id"].as_str().map(|id| (id.to_string(), kept["container_expires_at"].as_str().map(str::to_string)));
    }
}

// What a stream has said so far.
#[derive(Default)]
struct Stream {
    message: Value,
    blocks: std::collections::BTreeMap<u64, Value>,
    inputs: std::collections::HashMap<u64, String>,
    failure: Option<Error>,
}

impl Stream {
    // An event Alloy does not know, or one without the fields it reads, changes nothing.
    fn take(&mut self, event: &str, said: &Value, on_chunk: &mut dyn FnMut(&str), on_thinking: &mut Option<OnThinking>) {
        let index = said["index"].as_u64();
        let delta = &said["delta"];
        match (event, index, delta["type"].as_str()) {
            ("message_start", _, _) if said.get("message").is_some() => self.message = said["message"].clone(),
            ("content_block_start", Some(index), _) if said.get("content_block").is_some() => {
                self.blocks.insert(index, said["content_block"].clone());
            }
            ("content_block_delta", Some(index), Some("thinking_delta")) if delta["thinking"].is_string() => {
                let text = delta["thinking"].as_str().unwrap_or_default();
                if let Some(on_thinking) = on_thinking {
                    on_thinking(text);
                }
                self.append(index, "thinking", text);
            }
            ("content_block_delta", Some(index), Some("signature_delta")) if delta.get("signature").is_some() => {
                self.blocks.entry(index).or_insert(json!({"type": "thinking", "thinking": ""}))["signature"] = delta["signature"].clone();
            }
            ("content_block_delta", Some(index), Some("text_delta")) if delta["text"].is_string() => {
                let text = delta["text"].as_str().unwrap_or_default();
                on_chunk(text);
                self.append(index, "text", text);
            }
            ("content_block_delta", Some(index), Some("input_json_delta")) if delta["partial_json"].is_string() => {
                self.inputs.entry(index).or_default().push_str(delta["partial_json"].as_str().unwrap_or_default());
            }
            ("content_block_stop", Some(index), _) => {
                if let Some(input) = self.inputs.get(&index).and_then(|json| serde_json::from_str::<Value>(json).ok()) {
                    self.blocks.entry(index).or_insert(json!({}))["input"] = input;
                    self.inputs.remove(&index);
                }
            }
            // It carries the message's last fields; its usage is cumulative, so it replaces the start's counts.
            // A null means not reported here.
            ("message_delta", _, _) if delta.is_object() => {
                let mut usage = match self.message["usage"].take() {
                    Value::Object(usage) => usage,
                    _ => Map::new(),
                };
                present(&mut usage, &said["usage"]);
                let Value::Object(message) = &mut self.message else { return };
                let mut merged = std::mem::take(message);
                present(&mut merged, delta);
                merged.insert("usage".into(), Value::Object(usage));
                self.message = Value::Object(merged);
            }
            // The loop retries a retryable one only when no output was streamed yet.
            ("error", _, _) => self.failure = Some(Error::from_body(&said.to_string())),
            _ => {}
        }
    }

    // A block Alloy has not seen started is the kind its delta is for.
    fn append(&mut self, index: u64, field: &str, text: &str) {
        let block = self.blocks.entry(index).or_insert(json!({"type": field, field: ""}));
        block[field] = json!(format!("{}{text}", block[field].as_str().unwrap_or_default()));
    }
}

fn present(into: &mut Map<String, Value>, updates: &Value) {
    for (key, value) in updates.as_object().into_iter().flatten().filter(|(_, v)| !v.is_null()) {
        into.insert(key.clone(), value.clone());
    }
}
