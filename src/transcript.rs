//! Checks that every tool call in a conversation has its result, and supplies
//! the missing ones. Ported from `Alloy.Transcript`: neither runs by itself.
//!
//! A result missing before the next message, or at the end, is supplied as an
//! error saying the outcome is unknown; it never runs the tool. Duplicate,
//! orphaned or malformed calls and results are ambiguous and are not repaired.

use crate::Message;
use serde_json::{json, Value};

/// What is wrong with a conversation: `missing_result`, `orphan_result`, `duplicate_result`,
/// `duplicate_call`, `invalid_call`, `invalid_result`, `misplaced_result` or `wrong_role`.
#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub kind: &'static str,
    pub id: Value,
}

const INTERRUPTED: &str = "Interrupted: no tool result was recorded; execution outcome is unknown.";

#[derive(Default)]
struct Scan {
    messages: Vec<Message>,
    errors: Vec<Issue>,
    pending: Vec<Value>,
    answered: Vec<Value>,
}

/// Every issue found; none is `Ok`.
pub fn validate(messages: &[Message]) -> Result<(), Vec<Issue>> {
    match scan(messages).errors {
        errors if errors.is_empty() => Ok(()),
        errors => Err(errors),
    }
}

/// The conversation with each missing result supplied, or the issues that cannot be repaired.
pub fn repair(messages: &[Message]) -> Result<Vec<Message>, Vec<Issue>> {
    let scanned = scan(messages);
    let ambiguous: Vec<Issue> = scanned.errors.into_iter().filter(|e| e.kind != "missing_result").collect();
    match ambiguous.is_empty() {
        true => Ok(scanned.messages),
        false => Err(ambiguous),
    }
}

fn blocks<'a>(message: &'a Message, kind: &str) -> Vec<&'a Value> {
    message.content.as_array().into_iter().flatten().filter(|b| b["type"] == kind).collect()
}

fn valid(id: &Value) -> bool {
    id.as_str().is_some_and(|id| !id.is_empty())
}

fn scan(messages: &[Message]) -> Scan {
    let mut s = Scan::default();
    for message in messages {
        match (message.role, &message.content) {
            ("assistant", _) => {
                flush(&mut s);
                let ids: Vec<Value> = blocks(message, "tool_use").iter().map(|b| b["id"].clone()).collect();
                for id in ids.iter().filter(|id| !valid(id)) {
                    s.errors.push(Issue { kind: "invalid_call", id: id.clone() });
                }
                let mut seen: Vec<&Value> = vec![];
                for id in &ids {
                    if ids.iter().filter(|other| *other == id).count() > 1 && !seen.contains(&id) {
                        seen.push(id);
                        s.errors.push(Issue { kind: "duplicate_call", id: id.clone() });
                    }
                }
                wrong_role(&mut s, message, "tool_result");
                s.messages.push(message.clone());
                s.pending = ids.iter().fold(vec![], |mut unique, id| {
                    if !unique.contains(id) {
                        unique.push(id.clone());
                    }
                    unique
                });
                s.answered.clear();
            }
            ("user", Value::Array(content)) => {
                wrong_role(&mut s, message, "tool_use");
                let (results, other): (Vec<&Value>, Vec<&Value>) = content.iter().partition(|b| b["type"] == "tool_result");
                if results.is_empty() {
                    flush(&mut s);
                    s.messages.push(message.clone());
                    continue;
                }
                results.iter().for_each(|r| consume(&mut s, r));
                if other.is_empty() {
                    s.messages.push(message.clone());
                    continue;
                }
                let missing = missing(&mut s);
                let ordered: Vec<&Value> = results.iter().chain(&other).copied().collect();
                if content.iter().collect::<Vec<_>>() != ordered {
                    s.errors.push(Issue { kind: "misplaced_result", id: Value::Null });
                    s.messages.push(message.clone());
                } else if missing.is_empty() {
                    s.messages.push(message.clone());
                } else {
                    let content: Vec<Value> = results.into_iter().cloned().chain(missing).chain(other.into_iter().cloned()).collect();
                    s.messages.push(Message { role: "user", content: Value::Array(content) });
                }
            }
            _ => {
                flush(&mut s);
                s.messages.push(message.clone());
            }
        }
    }
    flush(&mut s);
    s
}

fn wrong_role(s: &mut Scan, message: &Message, kind: &str) {
    for block in blocks(message, kind) {
        let id = if block["id"].is_null() { block["tool_use_id"].clone() } else { block["id"].clone() };
        s.errors.push(Issue { kind: "wrong_role", id });
    }
}

fn consume(s: &mut Scan, result: &Value) {
    let id = result["tool_use_id"].clone();
    let kind = match () {
        _ if !valid(&id) => "invalid_result",
        _ if s.answered.contains(&id) => "duplicate_result",
        _ if !s.pending.contains(&id) => "orphan_result",
        _ => {
            s.pending.retain(|p| *p != id);
            s.answered.push(id);
            return;
        }
    };
    s.errors.push(Issue { kind, id });
}

fn missing(s: &mut Scan) -> Vec<Value> {
    let pending = std::mem::take(&mut s.pending);
    s.answered.clear();
    pending
        .into_iter()
        .map(|id| {
            s.errors.push(Issue { kind: "missing_result", id: id.clone() });
            json!({"type": "tool_result", "tool_use_id": id, "content": INTERRUPTED, "is_error": true})
        })
        .collect()
}

fn flush(s: &mut Scan) {
    let missing = missing(s);
    if !missing.is_empty() {
        s.messages.push(Message::tool_results(missing));
    }
}
