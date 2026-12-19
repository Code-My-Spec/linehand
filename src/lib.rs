//! The agent loop of Alloy (Elixir), in Rust: send the conversation to a
//! provider, run the tools it calls, loop until it is done.
//!
//! Ported from `Alloy.Agent.Turn`, `Alloy.Tool.Executor` and the core tools, and
//! held to them by `oracle/`: the same scripted scenarios run through the
//! Elixir library, and `tests/oracle.rs` compares every message.
//!
//! `Anthropic` is the one provider that speaks HTTP. Not here: events,
//! middleware, schema validation, and running tool calls in parallel.

use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::{Duration, Instant};

mod anthropic;
mod claude_code;
pub mod compactor;
pub mod error;
pub mod mcp;
pub mod models;
pub mod stream_json;
pub mod step;
pub mod tools;
pub mod transcript;

pub use anthropic::Anthropic;
pub use claude_code::ClaudeCode;
pub use compactor::Compaction;
pub use error::{Error, Kind};

/// One message of the conversation: text, or content blocks
/// (`text`, `tool_use`, `tool_result`) as Anthropic shapes them.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: &'static str,
    pub content: Value,
}

impl Message {
    pub fn user(text: &str) -> Message {
        Message { role: "user", content: json!(text) }
    }

    pub fn assistant(text: &str) -> Message {
        Message { role: "assistant", content: json!(text) }
    }

    pub fn assistant_blocks(blocks: Vec<Value>) -> Message {
        Message { role: "assistant", content: Value::Array(blocks) }
    }

    pub fn tool_results(blocks: Vec<Value>) -> Message {
        Message { role: "user", content: Value::Array(blocks) }
    }

    /// An inline image block: `data` is the base64 of the image's bytes.
    pub fn image(mime_type: &str, data: &str) -> Value {
        json!({"type": "image", "mime_type": mime_type, "data": data})
    }

    /// The message's text blocks, joined by newlines; empty when it has none.
    pub fn text(&self) -> String {
        match &self.content {
            Value::String(text) => text.clone(),
            content => blocks(content, "text").filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("\n"),
        }
    }

    pub fn tool_calls(&self) -> Vec<&Value> {
        blocks(&self.content, "tool_use").collect()
    }

    pub fn to_json(&self) -> Value {
        json!({"role": self.role, "content": self.content})
    }

    /// A message as `to_json` wrote it; none for a role that is not user or assistant.
    pub fn from_json(value: &Value) -> Option<Message> {
        let role = ["user", "assistant"].into_iter().find(|role| value["role"] == *role)?;
        Some(Message { role, content: value["content"].clone() })
    }
}

fn blocks<'a>(content: &'a Value, kind: &'a str) -> impl Iterator<Item = &'a Value> {
    content.as_array().into_iter().flatten().filter(move |b| b["type"] == kind)
}

fn tool_result(id: &str, content: &str, is_error: bool) -> Value {
    let mut block = json!({"type": "tool_result", "tool_use_id": id, "content": content});
    if is_error {
        block["is_error"] = json!(true);
    }
    block
}

/// What a provider answers one request with.
#[derive(Clone, Debug, Default)]
pub struct Response {
    /// `end_turn`, `tool_use`, `max_tokens`, `pause_turn` or `refusal`.
    pub stop_reason: String,
    pub messages: Vec<Message>,
    /// The uncached input; the cached halves are counted apart.
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_creation_input_tokens: u64,
    pub cache_read_input_tokens: u64,
    /// Why a refusal was made, as the API says it; none for any other stop reason.
    pub stop_details: Option<Value>,
}

pub trait Provider {
    fn complete(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error>;

    /// The same, with the reply's text sent to `on_chunk` as it arrives. A provider that cannot stream answers
    /// whole and sends nothing.
    fn stream(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>, on_chunk: &mut dyn FnMut(&str)) -> Result<Response, Error> {
        let _ = on_chunk;
        self.complete(messages, tools, system)
    }

    /// One request outside the conversation, as a compaction summary is: it neither carries on the provider's
    /// own session nor changes it.
    fn complete_apart(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error> {
        self.complete(messages, tools, system)
    }

    /// The model it asks, for the window compaction works to; none when it has no model.
    fn model(&self) -> Option<&str> {
        None
    }

    /// When the request being made must be answered by: a provider that waits on the network waits no longer.
    fn deadline(&mut self, _by: Instant) {}

    /// What the provider must be given back (`restore`) to carry the conversation on in another process; null for none.
    fn kept(&self) -> Value {
        Value::Null
    }

    fn restore(&mut self, _kept: &Value) {}
}

/// A provider that answers from a script, in order. As Alloy's test provider, it streams an end_turn
/// answer's text a character at a time, and anything else whole.
pub struct Scripted(pub VecDeque<Result<Response, Error>>);

impl Scripted {
    fn next(&mut self) -> Result<Response, Error> {
        self.0.pop_front().unwrap_or(Err(":no_more_responses".into()))
    }
}

impl Provider for Scripted {
    fn complete(&mut self, _messages: &[Message], _tools: &[Tool], _system: Option<&str>) -> Result<Response, Error> {
        self.next()
    }

    fn stream(&mut self, _messages: &[Message], _tools: &[Tool], _system: Option<&str>, on_chunk: &mut dyn FnMut(&str)) -> Result<Response, Error> {
        let response = self.next()?;
        if response.stop_reason == "end_turn" {
            for c in response.messages.iter().map(Message::text).collect::<String>().chars() {
                on_chunk(&c.to_string());
            }
        }
        Ok(response)
    }
}

/// Runs a bash command in place of bash: the command and the folder in, the output and exit code out.
pub type BashExecutor = std::sync::Arc<dyn Fn(&str, &std::path::Path) -> (String, i32) + Send + Sync>;

/// What every tool call is given.
#[derive(Clone)]
pub struct Context {
    /// Where file paths resolve from and where bash runs; the process's own when none.
    pub working_directory: Option<PathBuf>,
    /// Run bash as `bash -r`. It guards against accidents, not against escape.
    pub bash_restricted: bool,
    /// Set on top of bash's environment: a value sets a variable, `None` removes it.
    pub bash_env: HashMap<String, Option<String>>,
    /// When the call must be over by: bash stops what it runs then. Set by the loop from `tool_timeout`.
    pub deadline: Option<std::time::Instant>,
    /// The directories read, write and edit may touch; any path when none. Bash is not held to them.
    pub allowed_paths: Option<Vec<PathBuf>>,
    /// The most a bash call may ask for, in milliseconds (`timeout`); 600,000 when none.
    pub bash_max_timeout: Option<u64>,
    /// Give bash this process's whole environment, secrets and all, with no `bash_env` on top.
    pub bash_env_inherit: bool,
    /// Runs commands in place of bash, under the same timeout and output limits.
    pub bash_executor: Option<BashExecutor>,
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("working_directory", &self.working_directory)
            .field("bash_restricted", &self.bash_restricted)
            .field("bash_env", &self.bash_env)
            .field("deadline", &self.deadline)
            .field("allowed_paths", &self.allowed_paths)
            .field("bash_max_timeout", &self.bash_max_timeout)
            .field("bash_env_inherit", &self.bash_env_inherit)
            .field("bash_executor", &self.bash_executor.as_ref().map(|_| "fn"))
            .finish()
    }
}

impl Default for Context {
    fn default() -> Context {
        Context { working_directory: None, bash_restricted: true, bash_env: HashMap::new(), deadline: None, allowed_paths: None, bash_max_timeout: None, bash_env_inherit: false, bash_executor: None }
    }
}

// Shared and sendable: a call runs on a thread of its own, so one that overruns can be left behind.
type Execute = std::sync::Arc<dyn Fn(&Value, &Context) -> Result<String, String> + Send + Sync>;

pub struct Tool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// Longer results keep their first four fifths and their end.
    pub max_result_chars: Option<usize>,
    /// Safe to run beside other calls. A call to a tool that is not waits for those before it and runs alone.
    pub concurrent: bool,
    pub execute: Execute,
}

impl Tool {
    pub fn new(
        name: &str,
        description: &str,
        input_schema: Value,
        execute: impl Fn(&Value, &Context) -> Result<String, String> + Send + Sync + 'static,
    ) -> Tool {
        Tool { name: name.into(), description: description.into(), input_schema, max_result_chars: None, concurrent: true, execute: std::sync::Arc::new(execute) }
    }
}

/// Given the reply's text as it arrives.
pub type OnChunk = Box<dyn FnMut(&str)>;

/// Given each event envelope: `{"v": 1, "seq", "correlation_id", "turn", "ts_ms", "event", "payload"}`.
pub type OnEvent = Box<dyn FnMut(&Value)>;

// Numbers the envelopes of one run and stamps them with its correlation id.
struct Events {
    on_event: OnEvent,
    seq: u64,
    correlation_id: String,
    turn: usize,
}

impl Events {
    fn emit(&mut self, event: &str, payload: Value) -> u64 {
        self.seq += 1;
        let ts_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        let envelope = json!({"v": 1, "seq": self.seq, "correlation_id": self.correlation_id, "turn": self.turn, "ts_ms": ts_ms, "event": event, "payload": payload});
        (self.on_event)(&envelope);
        self.seq
    }
}

pub struct Options {
    pub tools: Vec<Tool>,
    pub system_prompt: Option<String>,
    /// The conversation so far; the prompt is added after it.
    pub messages: Vec<Message>,
    pub max_turns: usize,
    /// A tool that must be called successfully before the run may complete.
    pub until_tool: Option<String>,
    /// Complete as soon as this tool succeeds, with its output as the run's text.
    pub stop_after_tool: Option<String>,
    /// The most one tool call may take; one that overruns is answered with an error and left behind.
    pub tool_timeout: Duration,
    pub context: Context,
    /// How often a failed request that may pass is asked again, and the wait before the first retry
    /// (doubled each time, then jittered).
    pub max_retries: u32,
    pub retry_backoff: Duration,
    /// How long the whole run may go on retrying: no retry waits past it, less five seconds' headroom.
    pub timeout: Duration,
    /// The model's window in tokens, which compaction works to; the provider model's, else 200,000.
    pub max_tokens: Option<u64>,
    /// None turns compaction off.
    pub compaction: Option<Compaction>,
    /// Tried in turn, with the same retries, when the provider fails for good.
    pub fallbacks: Vec<Box<dyn Provider>>,
    /// Given the reply's text as it arrives, from a provider that streams.
    pub on_chunk: Option<OnChunk>,
    /// The most calls run at once; the machine's cores when none.
    pub tool_concurrency: Option<usize>,
    /// Given an envelope for each tool call's start and end, and, while streaming, each piece of text.
    pub on_event: Option<OnEvent>,
    /// What the run's envelopes are stamped with; a fresh id when none.
    pub correlation_id: Option<String>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            tools: vec![],
            system_prompt: None,
            messages: vec![],
            max_turns: 25,
            until_tool: None,
            stop_after_tool: None,
            tool_timeout: Duration::from_secs(120),
            context: Context::default(),
            max_retries: 3,
            retry_backoff: Duration::from_millis(1000),
            timeout: Duration::from_secs(120),
            max_tokens: None,
            compaction: Some(Compaction::default()),
            fallbacks: vec![],
            on_chunk: None,
            tool_concurrency: None,
            on_event: None,
            correlation_id: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    Completed,
    MaxTurns,
    Error,
}

/// One tool call the run made. `error` is what the model was shown when it failed.
#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input: Value,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Run {
    pub status: Status,
    /// The last assistant message's text; `None` with no assistant message.
    pub text: Option<String>,
    pub messages: Vec<Message>,
    pub tool_calls: Vec<ToolCall>,
    pub stop_reason: Option<String>,
    pub turns: usize,
    pub error: Option<String>,
    /// The provider's error the run ended on, when it ended on one.
    pub provider_error: Option<Error>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_creation_input_tokens: u64,
    pub cache_read_input_tokens: u64,
}

impl Run {
    pub(crate) fn new(messages: Vec<Message>) -> Run {
        Run {
            status: Status::Completed,
            text: None,
            messages,
            tool_calls: vec![],
            stop_reason: None,
            turns: 0,
            error: None,
            provider_error: None,
            input_tokens: 0,
            output_tokens: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
        }
    }

    fn count(&mut self, response: &Response) {
        self.input_tokens += response.input_tokens;
        self.output_tokens += response.output_tokens;
        self.cache_creation_input_tokens += response.cache_creation_input_tokens;
        self.cache_read_input_tokens += response.cache_read_input_tokens;
    }

    fn fail(&mut self, error: Error) -> Status {
        self.error = Some(error.to_string());
        self.provider_error = Some(error);
        Status::Error
    }
}

// A random wait in [1, 2 * base]: full jitter, so agents that hit one rate limit together do not retry together.
fn jitter(base: u64) -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(Instant::now().elapsed().as_nanos());
    1 + hasher.finish() % (2 * base).max(1)
}

/// How a run asks again.
struct Retries {
    max: u32,
    backoff: Duration,
    deadline: Instant,
}

impl Retries {
    // One provider's call, asked again while its error may pass, there is time, and nothing was streamed yet.
    // Says whether anything was streamed.
    fn ask(&self, call: &mut dyn FnMut(&mut bool) -> Result<Response, Error>) -> (Result<Response, Error>, bool) {
        let mut left = self.max;
        loop {
            let mut streamed = false;
            match call(&mut streamed) {
                Err(why) if left > 0 && why.retryable() && !streamed => {
                    let attempt = self.max - left + 1;
                    let base = self.backoff.as_millis() as u64 * 2u64.pow(attempt - 1);
                    let wait = Duration::from_millis(jitter(base).max(why.retry_after_ms.unwrap_or(0)));
                    // Not enough time left: the error, rather than a sleep past the deadline.
                    if self.deadline.saturating_duration_since(Instant::now()) < wait {
                        return (Err(why), false);
                    }
                    std::thread::sleep(wait);
                    left -= 1;
                }
                other => return (other, streamed),
            }
        }
    }
}

/// One request to the provider, then to each fallback in turn once it has failed for good. Never switched once
/// anything has streamed: one reply must not mix two providers' text.
#[allow(clippy::too_many_arguments)]
fn request(
    provider: &mut dyn Provider,
    fallbacks: &mut [Box<dyn Provider>],
    retries: &Retries,
    messages: &[Message],
    tools: &[Tool],
    system: Option<&str>,
    on_chunk: &mut Option<OnChunk>,
    apart: bool,
) -> Result<Response, Error> {
    let mut one = |provider: &mut dyn Provider| {
        retries.ask(&mut |streamed: &mut bool| {
            // The receive timeout of a provider that waits on the network: what is left, and at least a second.
            provider.deadline(Instant::now() + retries.deadline.saturating_duration_since(Instant::now()).max(Duration::from_secs(1)));
            match (apart, on_chunk.as_mut()) {
                (true, _) => provider.complete_apart(messages, tools, system),
                // A caller's callback that panics loses its chunk, not the reply: it is said and the stream goes on.
                (false, Some(f)) => provider.stream(messages, tools, system, &mut |chunk| {
                    *streamed = true;
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(chunk))).is_err() {
                        eprintln!("[linehand] on_chunk callback failed; the stream continues.");
                    }
                }),
                (false, None) => provider.complete(messages, tools, system),
            }
        })
    };
    let (mut result, streamed) = one(provider);
    if streamed {
        return result;
    }
    for fallback in fallbacks.iter_mut() {
        if result.is_ok() || Instant::now() >= retries.deadline {
            break;
        }
        let (next, streamed) = one(fallback.as_mut());
        result = next;
        if streamed {
            break;
        }
    }
    result
}

struct Window<'a> {
    compaction: Option<&'a Compaction>,
    max_tokens: u64,
    overhead: u64,
}

// Compacts the run's messages when they near the window, or whatever the estimate says when `forced`; the summary
// is asked for as any request is, and its usage counted. Says whether the messages changed.
fn compact(r: &mut Run, provider: &mut dyn Provider, fallbacks: &mut [Box<dyn Provider>], retries: &Retries, window: &Window, forced: bool) -> bool {
    let Some(compaction) = window.compaction else { return false };
    let budget = compactor::Budget { compaction, max_tokens: window.max_tokens, overhead: window.overhead };
    let mut usage = Response::default();
    let mut summarize = |prompt: &str, system: &str| {
        let asked = request(provider, fallbacks, retries, &[Message::user(prompt)], &[], Some(system), &mut None, true);
        asked.map(|said| {
            usage.count(&said);
            said.messages
        })
    };
    let compacted = match forced {
        true => Some(compactor::force_compact(&r.messages, &budget, &mut summarize)),
        false => compactor::maybe_compact(&r.messages, &budget, &mut summarize),
    };
    r.count(&usage);
    match compacted {
        Some(compacted) if compacted != r.messages => {
            r.messages = compacted;
            true
        }
        _ => false,
    }
}

/// Runs the loop until the provider is done, fails, or `max_turns` responses came back.
pub fn run(prompt: Option<&str>, provider: &mut dyn Provider, mut opts: Options) -> Run {
    let mut r = Run::new(opts.messages.clone());
    r.messages.extend(prompt.map(Message::user));
    let mut final_tool = None;
    let (mut on_chunk, mut fallbacks) = (opts.on_chunk.take(), std::mem::take(&mut opts.fallbacks));
    let correlation_id = opts.correlation_id.take().unwrap_or_else(|| format!("linehand:{:016x}", jitter(u64::MAX / 2)));
    let events = opts.on_event.take().map(|on_event| std::rc::Rc::new(std::cell::RefCell::new(Events { on_event, seq: 0, correlation_id, turn: 0 })));
    // While streaming, each piece of text is an event too.
    if let (Some(events), true) = (events.clone(), on_chunk.is_some()) {
        let mut chunk = on_chunk.take().expect("checked just above");
        on_chunk = Some(Box::new(move |text: &str| {
            chunk(text);
            events.borrow_mut().emit("text_delta", json!(text));
        }));
    }
    // One deadline for the whole run, with headroom, so retries never wait past the caller's own timeout.
    let retries = Retries { max: opts.max_retries, backoff: opts.retry_backoff, deadline: Instant::now() + opts.timeout.saturating_sub(Duration::from_secs(5)) };
    let max_tokens = opts.max_tokens.unwrap_or_else(|| provider.model().map_or(models::DEFAULT_WINDOW, models::window));
    let tool_defs: Value = opts.tools.iter().map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.input_schema})).collect();
    let overhead = compactor::overhead(opts.system_prompt.as_deref(), &tool_defs);
    let system = opts.system_prompt.clone();

    r.status = loop {
        if r.turns >= opts.max_turns {
            break Status::MaxTurns;
        }
        // Compacted before each request when it nears the window; when the provider refuses it as too long all
        // the same, compacted whatever the estimate says and asked once more.
        let mut overflowed = false;
        let response = loop {
            if let Some(events) = &events {
                events.borrow_mut().turn = r.turns + 1;
            }
            let window = Window { compaction: opts.compaction.as_ref(), max_tokens, overhead };
            compact(&mut r, provider, &mut fallbacks, &retries, &window, false);
            match request(provider, &mut fallbacks, &retries, &r.messages, &opts.tools, system.as_deref(), &mut on_chunk, false) {
                Err(why) if why.overflow() && !overflowed => {
                    overflowed = true;
                    if !compact(&mut r, provider, &mut fallbacks, &retries, &window, true) {
                        break Err(why);
                    }
                }
                other => break other,
            }
        };
        let response = match response {
            Ok(response) => response,
            Err(why) => break r.fail(why),
        };
        r.turns += 1;
        r.stop_reason = Some(response.stop_reason.clone());
        r.count(&response);
        // Refused output is discarded: its messages are not kept.
        if response.stop_reason == "refusal" {
            r.error = Some(match &response.stop_details {
                Some(details) => format!("The model refused to continue (stop_reason: refusal): {}", inspect(details)),
                None => "The model refused to continue (stop_reason: refusal)".into(),
            });
            break Status::Error;
        }
        let calls: Vec<Value> = response.messages.iter().flat_map(Message::tool_calls).cloned().collect();
        r.messages.extend(response.messages);

        let done = match (response.stop_reason.as_str(), calls.is_empty()) {
            ("end_turn", _) | ("tool_use", true) | ("max_tokens", true) => true,
            ("pause_turn", _) => false,
            ("tool_use", false) => {
                let first = r.tool_calls.len();
                let concurrency = opts.tool_concurrency.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
                let mut results = vec![];
                let mut emit = |event: &str, payload: Value| events.as_ref().map_or(0, |e| e.borrow_mut().emit(event, payload));
                for (block, made) in execute_all(&calls, &opts.tools, &opts.context, opts.tool_timeout, concurrency, &mut emit) {
                    results.push(block);
                    r.tool_calls.push(made);
                }
                r.messages.push(Message::tool_results(results.clone()));
                let hit = opts.stop_after_tool.as_ref().and_then(|name| {
                    r.tool_calls[first..].iter().position(|c| &c.name == name && c.error.is_none())
                });
                match hit {
                    Some(i) if !until_pending(&opts, &r) => {
                        final_tool = results[i]["content"].as_str().map(str::to_string);
                        true
                    }
                    _ => false,
                }
            }
            // A call cut off by max_tokens has incomplete arguments and must not
            // run. Each is answered with an error so the transcript stays valid.
            ("max_tokens", false) => {
                let why = "Output hit the max_tokens limit while writing a tool call; raise :max_tokens";
                let answers = calls.iter().map(|c| tool_result(c["id"].as_str().unwrap_or(""), &format!("Not executed: {why}"), true));
                r.messages.push(Message::tool_results(answers.collect()));
                r.error = Some(why.into());
                break Status::Error;
            }
            (other, _) => {
                r.error = Some(format!("Provider returned an unsupported stop_reason: :{other}"));
                break Status::Error;
            }
        };
        if !done {
            continue;
        }
        match &opts.until_tool {
            Some(name) if until_pending(&opts, &r) => {
                r.messages.push(Message::user(&format!("Continue. You must call the {name} tool before finishing.")));
            }
            _ => break Status::Completed,
        }
    };

    r.text = match (r.status, final_tool) {
        (Status::Completed, Some(content)) => Some(content),
        _ => r.messages.iter().rev().find(|m| m.role == "assistant").map(Message::text),
    };
    r
}

impl Response {
    fn count(&mut self, other: &Response) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_creation_input_tokens += other.cache_creation_input_tokens;
        self.cache_read_input_tokens += other.cache_read_input_tokens;
    }
}

/// A JSON value as Elixir's `inspect` shows the same term: what Alloy's messages carry.
pub fn inspect(value: &Value) -> String {
    match value {
        Value::Null => "nil".into(),
        Value::Object(map) => {
            let pairs: Vec<String> = map.iter().map(|(k, v)| format!("{} => {}", inspect(&json!(k)), inspect(v))).collect();
            format!("%{{{}}}", pairs.join(", "))
        }
        Value::Array(list) => format!("[{}]", list.iter().map(inspect).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

// Only a successful call counts: a failed or unknown one has not produced what was asked for.
fn until_pending(opts: &Options, r: &Run) -> bool {
    opts.until_tool.as_ref().is_some_and(|name| !r.tool_calls.iter().any(|c| &c.name == name && c.error.is_none()))
}

// Calls run in the order the model made them, so a call that must run alone sees the effects of every call before
// it ([read f, edit f] reads first). Consecutive calls that may run together share a batch, run at once.
// Each call's start and end are emitted: the starts of a batch before it runs, each end as it is collected.
fn execute_all(calls: &[Value], tools: &[Tool], ctx: &Context, within: Duration, concurrency: usize, emit: &mut dyn FnMut(&str, Value) -> u64) -> Vec<(Value, ToolCall)> {
    let together = |call: &Value| tools.iter().find(|t| call["name"] == t.name.as_str()).is_none_or(|t| t.concurrent);
    let mut done = vec![];
    let mut at = 0;
    while at < calls.len() {
        let size = match together(&calls[at]) {
            true => calls[at..].iter().take_while(|c| together(c)).count().min(concurrency.max(1)),
            false => 1,
        };
        let batch = &calls[at..at + size];
        let input = |call: &Value| if call["input"].is_null() { json!({}) } else { call["input"].clone() };
        let starts: Vec<u64> = batch.iter().map(|c| emit("tool_start", json!({"id": c["id"], "name": c["name"], "input": input(c)}))).collect();
        std::thread::scope(|scope| {
            let running: Vec<_> = batch
                .iter()
                .map(|call| {
                    scope.spawn(move || {
                        let started = Instant::now();
                        (execute(call, tools, ctx, Some(within)), started.elapsed())
                    })
                })
                .collect();
            for ((call, thread), start) in batch.iter().zip(running).zip(starts) {
                let ((block, made), took) = thread.join().expect("a call's thread catches its panics");
                let payload = json!({"id": call["id"], "name": call["name"], "input": input(call), "duration_ms": took.as_millis() as u64, "error": made.error, "start_event_seq": start});
                emit("tool_end", payload);
                done.push((block, made));
            }
        });
        at += size;
    }
    done
}

// `within`, when given, is the most the call may take.
fn execute(call: &Value, tools: &[Tool], ctx: &Context, within: Option<std::time::Duration>) -> (Value, ToolCall) {
    let id = call["id"].as_str().unwrap_or("");
    let name = call["name"].as_str().unwrap_or("");
    let input = match &call["input"] {
        Value::Null => json!({}),
        input => input.clone(),
    };
    let outcome = match tools.iter().find(|t| t.name == name) {
        None => Err(format!("Unknown tool: {name}")),
        Some(tool) => check_input(&input, tool)
            .and_then(|_| called(tool, &input, ctx, within))
            .map(|text| truncate(text, tool.max_result_chars)),
    };
    let (text, error) = match outcome {
        Ok(text) => (text, None),
        Err(why) => (why.clone(), Some(why)),
    };
    (tool_result(id, &text, error.is_some()), ToolCall { id: id.into(), name: name.into(), input, error })
}

// One call, on a thread of its own when it has a limit: a tool that overruns it, or panics, is an error
// result rather than the end of the run.
fn called(tool: &Tool, input: &Value, ctx: &Context, within: Option<std::time::Duration>) -> Result<String, String> {
    let Some(within) = within else { return (tool.execute)(input, ctx) };
    let deadline = std::time::Instant::now() + within;
    let (execute, input, mut ctx) = (tool.execute.clone(), input.clone(), ctx.clone());
    ctx.deadline = Some(ctx.deadline.map_or(deadline, |d| d.min(deadline)));
    let (send, outcome) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = send.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| execute(&input, &ctx))));
    });
    let timed_out = || format!("Tool {} timed out after {}ms. Try a smaller input or raise :tool_timeout.", tool.name, within.as_millis());
    match outcome.recv_timeout(within) {
        // A bash cut off at the deadline answers just after it: that is the overrun, not bash's own timeout.
        Ok(_) if std::time::Instant::now() >= deadline => Err(timed_out()),
        Ok(Ok(result)) => result,
        Ok(Err(panic)) => {
            let why = panic.downcast_ref::<&str>().map(|s| s.to_string()).or(panic.downcast_ref::<String>().cloned()).unwrap_or("panic".into());
            Err(format!("Tool {} crashed: {why} (unknown location). Check the input and try again.", tool.name))
        }
        Err(_) => Err(timed_out()),
    }
}

fn check_input(input: &Value, tool: &Tool) -> Result<(), String> {
    let Some(given) = input.as_object() else {
        return Err(format!("Input for {} must be a JSON object, got: {input}", tool.name));
    };
    let missing: Vec<&str> = tool.input_schema["required"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|key| !given.contains_key(*key))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "Missing required parameter(s) for {}: {}. Call the tool again with every required parameter.",
        tool.name,
        missing.join(", ")
    ))
}

// shortcut: counts chars where Alloy counts graphemes, so text with combining marks can cut a few chars apart; count graphemes if a transcript ever differs.
fn truncate(text: String, max: Option<usize>) -> String {
    let len = text.chars().count();
    match max {
        Some(max) if max > 0 && len > max => {
            let head = max * 4 / 5;
            let start: String = text.chars().take(head).collect();
            let end: String = text.chars().skip(len - (max - head)).collect();
            format!("{start}\n\n[truncated {len} -> {max} chars]\n\n{end}")
        }
        _ => text,
    }
}
