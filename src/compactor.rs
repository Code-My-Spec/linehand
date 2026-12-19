//! Keeps a long conversation inside the model's window. Ported from
//! `Alloy.Context.Compactor`.
//!
//! When the estimated request nears the window, the first message is kept, a
//! recent stretch is kept word for word, and what lies between is replaced by
//! a handoff summary the provider writes. If no summary can be had, old
//! messages are cut down instead. A tool round is never split. Thinking
//! blocks go, as signed thinking is bound to the history it followed. A
//! request still over budget has its largest tool results shortened.

use crate::{Error, Message};
use serde_json::{json, Value};

pub const SUMMARY_PREFIX: &str = "Previous analysis summary (from earlier in this session):";
const CLEARED_PREFIX: &str = "[tool result cleared: ";
const DEFAULT_KEEP_RECENT: usize = 10;
const TRUNCATE_LENGTH: usize = 200;
const MIN_KEPT_RESULT_BYTES: usize = 2_000;
const TRUNCATION_MARKER_BYTES: usize = 64;

pub const SUMMARY_SYSTEM_PROMPT: &str = "You are performing CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work.
";

pub const SUMMARY_PROMPT: &str = "Create a structured handoff summary for another language model that will resume this task.

Use this EXACT structure:

## Goal
[What the user is trying to accomplish]

## Constraints & Preferences
- [Important constraints, preferences, or requirements]
- [(none) if not applicable]

## Progress
### Done
- [Completed tasks, findings, or verified facts]

### In Progress
- [Current work that is not finished yet]

### Blocked
- [Active blockers or \"(none)\"]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Evidence & References
- [Evidence chains, exact file paths, tool names, function names, or error messages]
- [(none) if not applicable]

## Next Steps
1. [Ordered next action]

## Critical Context
- [Anything the next model must preserve exactly]
- [(none) if not applicable]

Requirements:
- Preserve exact file paths, function names, tool names, error messages, and user preferences.
- Preserve evidence chains and clearly mark when a conclusion depends on a specific source or tool result.
- Only include information supported by the provided conversation and previous summary.
- Keep the summary concise but decision-complete enough for the next model to continue without rereading the discarded messages.
";

/// How compaction works. The token budgets default from the window (`Options::max_tokens`).
#[derive(Clone, Debug)]
pub struct Compaction {
    /// Room kept free in the window; compaction starts when the request would eat into it.
    pub reserve_tokens: Option<u64>,
    /// How much recent conversation is kept word for word.
    pub keep_recent_tokens: Option<u64>,
    /// Clear old tool results before summarizing.
    pub clear_tool_results: bool,
    /// The newest tool results kept when clearing.
    pub keep_recent_tool_results: usize,
    pub summary_system_prompt: String,
    pub summary_prompt: String,
}

impl Default for Compaction {
    fn default() -> Compaction {
        Compaction {
            reserve_tokens: None,
            keep_recent_tokens: None,
            clear_tool_results: true,
            keep_recent_tool_results: 3,
            summary_system_prompt: SUMMARY_SYSTEM_PROMPT.into(),
            summary_prompt: SUMMARY_PROMPT.into(),
        }
    }
}

/// What one compaction works with: the budgets resolved, and what every request carries beside the messages.
pub struct Budget<'a> {
    pub compaction: &'a Compaction,
    pub max_tokens: u64,
    /// The system prompt's and the tool definitions' tokens.
    pub overhead: u64,
}

impl Budget<'_> {
    fn reserve(&self) -> u64 {
        self.compaction.reserve_tokens.unwrap_or((self.max_tokens / 10).clamp(1, 16_384))
    }

    fn keep_recent(&self) -> u64 {
        self.compaction.keep_recent_tokens.unwrap_or((self.max_tokens / 8).clamp(1, 20_000))
    }

    fn budget(&self) -> u64 {
        self.max_tokens.saturating_sub(self.reserve())
    }

    fn request(&self, messages: &[Message]) -> u64 {
        self.overhead + messages.iter().map(message_tokens).sum::<u64>()
    }

    pub fn within(&self, messages: &[Message]) -> bool {
        self.request(messages) <= self.budget()
    }
}

/// Asks for a summary: the prompt and the system prompt in, the summary out. Usage is the caller's to count.
pub type Summarize<'a> = &'a mut dyn FnMut(&str, &str) -> Result<Vec<Message>, Error>;

/// The messages compacted when the request would not fit; none when it fits.
pub fn maybe_compact(messages: &[Message], budget: &Budget, summarize: Summarize) -> Option<Vec<Message>> {
    if budget.within(messages) {
        return None;
    }
    let compacted = match clear_tool_results(messages, budget) {
        Cleared::Done(cleared) => cleared,
        Cleared::Continue(messages) => summarize_or_fallback(&messages, budget, summarize),
    };
    Some(finalize(compacted, budget))
}

/// Compacts whatever the estimate says: the provider has just refused a request the estimate let through.
pub fn force_compact(messages: &[Message], budget: &Budget, summarize: Summarize) -> Vec<Message> {
    let messages = match clear_tool_results(messages, budget) {
        Cleared::Done(m) | Cleared::Continue(m) => m,
    };
    finalize(summarize_or_fallback(&messages, budget, summarize), budget)
}

// --- Token estimates: four bytes a token, good enough to budget by.

fn tokens(text: &str) -> u64 {
    text.len() as u64 / 4
}

fn json_tokens(value: &Value) -> u64 {
    tokens(&value.to_string())
}

/// The tokens of what is sent with every request: the system prompt and the tool definitions.
pub fn overhead(system: Option<&str>, tool_defs: &Value) -> u64 {
    system.map_or(0, tokens) + json_tokens(tool_defs)
}

fn message_tokens(message: &Message) -> u64 {
    match &message.content {
        Value::String(text) => tokens(text),
        Value::Array(blocks) => blocks.iter().map(block_tokens).sum(),
        other => json_tokens(other),
    }
}

fn block_tokens(block: &Value) -> u64 {
    match (block["type"].as_str(), &block["content"]) {
        (Some("text"), _) if block["text"].is_string() => tokens(block["text"].as_str().unwrap_or_default()),
        (Some("tool_use" | "server_tool_use"), _) => tokens(block["name"].as_str().unwrap_or_default()) + json_tokens(&block["input"]),
        (Some("tool_result" | "server_tool_result"), Value::String(content)) => tokens(content),
        // With display omitted the text is empty and the signature carries the reasoning.
        (Some("thinking"), _) if block["thinking"].is_string() => {
            tokens(block["thinking"].as_str().unwrap_or_default()) + tokens(block["signature"].as_str().unwrap_or_default())
        }
        // Media payloads say little about their token cost.
        (Some("image"), _) => 1_000,
        (Some("audio"), _) => 500,
        (Some("video"), _) => 2_000,
        (Some("document"), _) => 3_000,
        _ => json_tokens(block),
    }
}

// --- What a message is.

fn tool_result_message(message: &Message) -> bool {
    message.role == "user" && message.content.as_array().is_some_and(|b| b.iter().any(|b| matches!(b["type"].as_str(), Some("tool_result" | "server_tool_result"))))
}

fn summary_message(message: &Message) -> bool {
    message.role == "user" && message.content.as_str().is_some_and(|c| c.starts_with(SUMMARY_PREFIX))
}

fn real_user_message(message: &Message) -> bool {
    message.role == "user" && !tool_result_message(message) && !summary_message(message)
}

fn thinking(block: &Value) -> bool {
    matches!(block["type"].as_str(), Some("thinking" | "redacted_thinking"))
}

// The turn in progress is everything after the last real user message.
fn in_flight_start(messages: &[Message]) -> usize {
    messages.iter().rposition(real_user_message).map_or(0, |i| i + 1)
}

// Where the recent stretch starts: about `keep` tokens from the end, at a real user message if one follows,
// else an assistant message, else the nearest earlier message a cut may start at.
fn cut_point(messages: &[Message], keep: u64) -> usize {
    if messages.is_empty() {
        return 0;
    }
    let mut seen = 0;
    let threshold = (0..messages.len()).rev().find(|&i| {
        seen += message_tokens(&messages[i]);
        seen >= keep
    });
    let threshold = threshold.unwrap_or(0);
    let after = |pick: &dyn Fn(&Message) -> bool| (threshold..messages.len()).find(|&i| pick(&messages[i]));
    after(&real_user_message)
        .or_else(|| after(&|m: &Message| m.role == "assistant"))
        .or_else(|| (0..=threshold).rev().find(|&i| real_user_message(&messages[i]) || messages[i].role == "assistant"))
        .unwrap_or(0)
}

// --- Clearing old tool results.

enum Cleared {
    /// Cleared, and now it fits.
    Done(Vec<Message>),
    Continue(Vec<Message>),
}

fn result_bytes(block: &Value) -> usize {
    match &block["content"] {
        Value::String(content) => content.len(),
        Value::Null => 0,
        other => other.to_string().len(),
    }
}

fn clear_tool_results(messages: &[Message], budget: &Budget) -> Cleared {
    if !budget.compaction.clear_tool_results || messages.is_empty() {
        return Cleared::Continue(messages.to_vec());
    }
    // The old messages: after the first (and a summary after it), before the recent stretch.
    let offset = if messages.len() > 1 && summary_message(&messages[1]) { 2 } else { 1 };
    let tail = &messages[offset.min(messages.len())..];
    let old = offset..offset + if tail.is_empty() { 0 } else { cut_point(tail, budget.keep_recent()) };
    let positions: Vec<(usize, usize)> = messages
        .iter()
        .enumerate()
        .flat_map(|(m, message)| {
            message.content.as_array().into_iter().flatten().enumerate().filter(|(_, b)| matches!(b["type"].as_str(), Some("tool_result" | "server_tool_result"))).map(move |(b, _)| (m, b))
        })
        .collect();
    let kept = &positions[positions.len().saturating_sub(budget.compaction.keep_recent_tool_results)..];
    let mut cleared = 0;
    let messages: Vec<Message> = messages
        .iter()
        .enumerate()
        .map(|(m, message)| {
            let (true, Value::Array(blocks)) = (old.contains(&m), &message.content) else { return message.clone() };
            let blocks = blocks.iter().enumerate().map(|(b, block)| {
                let result = matches!(block["type"].as_str(), Some("tool_result" | "server_tool_result"));
                // Clearing it again would change bytes the provider has already cached.
                let already = block["content"].as_str().is_some_and(|c| c.starts_with(CLEARED_PREFIX));
                if !result || already || kept.contains(&(m, b)) {
                    return block.clone();
                }
                cleared += 1;
                let mut block = block.clone();
                block["content"] = json!(format!("{CLEARED_PREFIX}{} bytes]", result_bytes(&block)));
                block
            });
            Message { role: message.role, content: Value::Array(blocks.collect()) }
        })
        .collect();
    match (cleared > 0, budget.within(&messages)) {
        (true, true) => Cleared::Done(messages),
        (true, false) => Cleared::Continue(messages),
        (false, _) => Cleared::Continue(messages),
    }
}

// --- Summarizing, or cutting down when no summary can be had.

fn summarize_or_fallback(messages: &[Message], budget: &Budget, summarize: Summarize) -> Vec<Message> {
    let Some((first, rest)) = messages.split_first() else { return vec![] };
    let (previous, tail) = match rest.first() {
        Some(message) if summary_message(message) => (Some(message), &rest[1..]),
        _ => (None, rest),
    };
    let cut = cut_point(tail, budget.keep_recent());
    if tail.is_empty() || cut == 0 {
        return fallback(messages);
    }
    let prompt = summary_prompt(&tail[..cut], previous, &budget.compaction.summary_prompt);
    let summary = summarize(&prompt, &budget.compaction.summary_system_prompt).and_then(|said| {
        said.iter().rev().filter(|m| m.role == "assistant").map(|m| m.text().trim().to_string()).find(|t| !t.is_empty()).ok_or(Error::from("empty_summary"))
    });
    match summary {
        Ok(summary) => {
            let mut compacted = vec![first.clone(), Message::user(&format!("{SUMMARY_PREFIX}\n{summary}"))];
            compacted.extend_from_slice(&tail[cut..]);
            compacted
        }
        Err(why) => {
            eprintln!("summary compaction failed, falling back to truncation: {why}");
            fallback(messages)
        }
    }
}

fn summary_prompt(messages: &[Message], previous: Option<&Message>, instructions: &str) -> String {
    let previous = previous.map_or(String::new(), |m| {
        let body = m.content.as_str().unwrap_or_default().strip_prefix(SUMMARY_PREFIX).unwrap_or_default().trim().to_string();
        format!("<previous-summary>\n{body}\n</previous-summary>\n\n")
    });
    let said: Vec<String> = messages.iter().map(serialized).filter(|s| !s.is_empty()).collect();
    format!("{previous}<conversation>\n{}\n</conversation>\n\n{instructions}\n", said.join("\n\n"))
}

fn label(role: &str) -> &'static str {
    if role == "user" { "User" } else { "Assistant" }
}

// shortcut: a block of a kind the summary does not know is shown as JSON where Alloy shows Elixir's `inspect`.
fn serialized(message: &Message) -> String {
    let role = label(message.role);
    let Value::Array(blocks) = &message.content else { return format!("[{role}]\n{}", message.content.as_str().unwrap_or_default()) };
    let blocks = blocks.iter().filter(|b| !thinking(b)).map(|b| match (b["type"].as_str(), &b["content"]) {
        (Some("text"), _) if b["text"].is_string() => format!("[{role}]\n{}", b["text"].as_str().unwrap_or_default()),
        (Some("tool_use" | "server_tool_use"), _) if message.role == "assistant" => format!("[Assistant tool call] {}({})", b["name"].as_str().unwrap_or_default(), b["input"]),
        (Some("tool_result" | "server_tool_result"), Value::String(content)) => format!("[Tool result]\n{content}"),
        (Some("tool_result" | "server_tool_result"), content) => format!("[Tool result]\n{content}"),
        (kind, _) => format!("[{role} block {}]\n{b}", kind.unwrap_or("unknown")),
    });
    blocks.filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n")
}

// The turn in progress is kept whole; what came before it is cut down.
fn fallback(messages: &[Message]) -> Vec<Message> {
    let count = messages.len();
    let in_flight = count - in_flight_start(messages);
    let keep = DEFAULT_KEEP_RECENT.min(count.saturating_sub(2).max(1)).max(in_flight);
    compact_messages(messages, keep)
}

/// The first message, the last `keep_recent` (back to the start of their tool round) and, between, each
/// message cut down: tool results to `[compacted]`, long text and thinking to their start.
pub fn compact_messages(messages: &[Message], keep_recent: usize) -> Vec<Message> {
    if messages.len() <= keep_recent + 1 {
        return messages.to_vec();
    }
    let (first, rest) = messages.split_first().expect("not empty");
    let mut split = rest.len() - keep_recent;
    // A kept tool result keeps the call before it.
    while split > 0 && tool_result_message(&rest[split]) {
        split -= 1;
    }
    let mut compacted = vec![first.clone()];
    compacted.extend(rest[..split].iter().map(cut_down));
    compacted.extend_from_slice(&rest[split..]);
    compacted
}

fn cut_down(message: &Message) -> Message {
    let short = |text: &str| match text.chars().count() > TRUNCATE_LENGTH {
        true => format!("{}...", text.chars().take(TRUNCATE_LENGTH).collect::<String>()),
        false => text.to_string(),
    };
    let content = match &message.content {
        Value::Array(blocks) => Value::Array(
            blocks
                .iter()
                .filter_map(|b| match b["type"].as_str() {
                    Some("tool_result" | "server_tool_result") => {
                        let mut b = b.clone();
                        b["content"] = json!("[compacted]");
                        Some(b)
                    }
                    Some("thinking") if b["signature"].is_string() => None,
                    Some("redacted_thinking") => None,
                    Some("thinking") if b["thinking"].as_str().is_some_and(|t| t.len() > TRUNCATE_LENGTH) => {
                        let mut b = b.clone();
                        b["thinking"] = json!(short(b["thinking"].as_str().unwrap_or_default()));
                        Some(b)
                    }
                    _ => Some(b.clone()),
                })
                .collect(),
        ),
        Value::String(text) if message.role == "assistant" => json!(short(text)),
        other => other.clone(),
    };
    Message { role: message.role, content }
}

// --- After any compaction: no thinking, and no request over budget.

fn finalize(messages: Vec<Message>, budget: &Budget) -> Vec<Message> {
    let messages: Vec<Message> = messages
        .into_iter()
        .filter_map(|m| match &m.content {
            Value::Array(blocks) if blocks.iter().any(thinking) => {
                let kept: Vec<Value> = blocks.iter().filter(|b| !thinking(b)).cloned().collect();
                (!kept.is_empty()).then_some(Message { role: m.role, content: Value::Array(kept) })
            }
            _ => Some(m),
        })
        .collect();
    match budget.request(&messages).checked_sub(budget.budget()) {
        Some(over) if over > 0 => shrink_tool_results(messages, over as usize * 4),
        _ => messages,
    }
}

// The largest retained results are shortened, keeping their beginning and a marker, until it fits.
fn shrink_tool_results(mut messages: Vec<Message>, excess: usize) -> Vec<Message> {
    let mut results: Vec<((usize, usize), usize)> = vec![];
    for (m, message) in messages.iter().enumerate() {
        for (b, block) in message.content.as_array().into_iter().flatten().enumerate() {
            if let (Some("tool_result" | "server_tool_result"), Some(content)) = (block["type"].as_str(), block["content"].as_str()) {
                if content.len() > MIN_KEPT_RESULT_BYTES + TRUNCATION_MARKER_BYTES {
                    results.push(((m, b), content.len()));
                }
            }
        }
    }
    results.sort_by_key(|r| std::cmp::Reverse(r.1));
    let mut remaining = excess as i64;
    for ((m, b), bytes) in results {
        let keep = MIN_KEPT_RESULT_BYTES.max((bytes as i64 - remaining - TRUNCATION_MARKER_BYTES as i64).max(0) as usize);
        let block = &mut messages[m].content[b];
        let content = block["content"].as_str().unwrap_or_default().to_string();
        // A byte cut can split a character: its leading bytes go.
        let mut head = keep.min(content.len());
        while !content.is_char_boundary(head) {
            head -= 1;
        }
        block["content"] = json!(format!("{}\n\n[tool result truncated: kept {head} of {bytes} bytes]", &content[..head]));
        remaining -= bytes as i64 - keep as i64 - TRUNCATION_MARKER_BYTES as i64;
        if remaining <= 0 {
            break;
        }
    }
    messages
}
