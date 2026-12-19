//! Reads `claude -p --output-format stream-json` as it arrives, for two things.
//! Ported from `AlloyClaudeCode.StreamJson`.
//!
//! The reply text. Under `--json-schema` the answer is not text: the model calls
//! Claude Code's StructuredOutput tool, and what streams is fragments of its JSON
//! input. The growing `text` value inside it is decoded again per fragment and
//! only what is new goes to the caller. Only StructuredOutput's input is read so.
//!
//! Tools called directly. One naming a tool the loop has is `call`, to be run by
//! the loop instead; any other makes the session `stray`.

use serde_json::{json, Value};

const STRUCTURED: &str = "StructuredOutput";

#[derive(Default)]
pub struct Seen {
    /// The names of the loop's tools: a direct call to one is run, any other is refused by claude.
    pub known: Vec<String>,
    /// The first direct call to one of the loop's tools: claude is stopped there.
    pub call: Option<Value>,
    /// The session claude named as it started, so a run stopped at a call can still be resumed.
    pub session_id: Option<String>,
    pub stray: bool,
    /// Claude summarized the session; the tools it was sent once went with it.
    pub compacted: bool,
    /// The StructuredOutput input so far, and how much of its text has been sent on.
    json: String,
    pub streamed: String,
    in_structured: bool,
}

impl Seen {
    pub fn new(known: Vec<String>) -> Seen {
        Seen { known, ..Seen::default() }
    }

    /// One line of claude's output; text that is new goes to `on_chunk`.
    pub fn line(&mut self, line: &str, on_chunk: &mut Option<&mut (dyn FnMut(&str) + '_)>) {
        let Some(said) = self.call.is_none().then(|| serde_json::from_str::<Value>(line).ok()).flatten() else { return };
        let event = &said["event"];
        match (said["type"].as_str(), said["subtype"].as_str(), event["type"].as_str()) {
            (Some("stream_event"), _, Some("content_block_start")) => {
                self.json.clear();
                self.in_structured = event["content_block"]["name"] == STRUCTURED;
            }
            (Some("stream_event"), _, Some("content_block_delta")) if event["delta"]["type"] == "input_json_delta" => {
                if let (true, Some(fragment)) = (self.in_structured, event["delta"]["partial_json"].as_str()) {
                    self.json.push_str(fragment);
                    self.emit(on_chunk);
                }
            }
            (Some("assistant"), _, _) => {
                for block in said["message"]["content"].as_array().into_iter().flatten() {
                    match block["name"].as_str() {
                        Some(STRUCTURED) | None => {}
                        Some(_) if block["type"] != "tool_use" || self.call.is_some() => {}
                        Some(name) if self.known.iter().any(|known| known == name) => {
                            let input = if block["input"].is_null() { json!({}) } else { block["input"].clone() };
                            self.call = Some(json!({"type": "tool_use", "id": block["id"], "name": name, "input": input}));
                        }
                        Some(_) => self.stray = true,
                    }
                }
            }
            (Some("system"), Some("init"), _) => self.session_id = said["session_id"].as_str().map(str::to_string).or(self.session_id.take()),
            (Some("system"), Some("compact_boundary"), _) => self.compacted = true,
            _ => {}
        }
    }

    fn emit(&mut self, on_chunk: &mut Option<&mut (dyn FnMut(&str) + '_)>) {
        let Some(on_chunk) = on_chunk else { return };
        if let Some(text) = text_prefix(&self.json) {
            if text.len() > self.streamed.len() && text.starts_with(&self.streamed) {
                on_chunk(&text[self.streamed.len()..]);
                self.streamed = text;
            }
        }
    }
}

/// The decoded prefix of the top-level `"text"` string in a partial JSON object; none before it starts.
pub fn text_prefix(json: &str) -> Option<String> {
    decode(&walk(json.as_bytes())?)
}

// Depth 1 is the payload object: a string there is a key until a `:` makes the next one its value, and a `,`
// goes back to keys. Nested strings (tool call arguments may have a "text" key) are skipped whole.
fn walk(json: &[u8]) -> Option<String> {
    let (mut i, mut depth, mut key, mut value) = (0, 0i32, None::<Vec<u8>>, false);
    while i < json.len() {
        match json[i] {
            b'"' if depth == 1 && value && key.as_deref() == Some(b"text") => return Some(raw_prefix(&json[i + 1..])),
            b'"' => {
                let (raw, end) = read_string(&json[i + 1..])?;
                if depth == 1 && !value {
                    key = Some(raw);
                }
                i += 1 + end;
                continue;
            }
            b':' if depth == 1 && !value => value = true,
            b',' if depth == 1 => (key, value) = (None, false),
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    None
}

// A whole string's raw bytes and where it ended (past the closing quote); none when it has not ended yet.
fn read_string(s: &[u8]) -> Option<(Vec<u8>, usize)> {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'\\' if i + 1 < s.len() => i += 2,
            b'\\' => return None,
            b'"' => return Some((s[..i].to_vec(), i + 1)),
            _ => i += 1,
        }
    }
    None
}

// The string's raw content so far, cut before an escape that has not finished arriving.
fn raw_prefix(s: &[u8]) -> String {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'\\' if i + 1 < s.len() => i += 2,
            b'\\' | b'"' => break,
            _ => i += 1,
        }
    }
    String::from_utf8_lossy(&s[..i.min(s.len())]).into_owned()
}

// A `\uXXXX` still arriving, or the high half of a surrogate pair whose low half has not, is held back.
fn decode(raw: &str) -> Option<String> {
    let cut = |raw: &str, max: usize| match raw.rfind("\\u") {
        Some(at) if raw.len() - at - 2 <= max && raw[at + 2..].bytes().all(|b| b.is_ascii_hexdigit()) => raw[..at].to_string(),
        _ => raw.to_string(),
    };
    let raw = cut(raw, 3);
    serde_json::from_str::<String>(&format!("\"{raw}\"")).ok().or_else(|| serde_json::from_str::<String>(&format!("\"{}\"", cut(&raw, 4))).ok())
}
