//! `ClaudeCode` against a stand-in for the `claude` command: the tests of AlloyClaudeCode, ported.

use linehand::*;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// A stand-in for claude in a folder of its own: keeps its arguments and standard input as `args.N` and
/// `stdin.N`, prints `answer.N` when there is one, then runs `then`.
struct Fake {
    dir: PathBuf,
    claude: ClaudeCode,
}

impl Fake {
    fn new(name: &str, answers: &[String], then: &str) -> Fake {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("linehand-cc-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (i, answer) in answers.iter().enumerate() {
            std::fs::write(dir.join(format!("answer.{}", i + 1)), answer).unwrap();
        }
        let script = format!(
            r#"#!/bin/sh
dir=$(dirname "$0")
n=$(cat "$dir/calls" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$dir/calls"
for arg in "$@"; do printf '%s\n' "$arg"; done > "$dir/args.$n"
cat > "$dir/stdin.$n"
if [ -f "$dir/answer.$n" ]; then cat "$dir/answer.$n"; fi
{then}
"#
        );
        std::fs::write(dir.join("claude"), script).unwrap();
        std::fs::set_permissions(dir.join("claude"), std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut claude = ClaudeCode::new("claude-sonnet-5");
        claude.bin = dir.join("claude").to_string_lossy().into_owned();
        claude.workdir = dir.join("work");
        Fake { dir, claude }
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.dir.join(name)).unwrap_or_default()
    }

    fn calls(&self) -> usize {
        self.read("calls").trim().parse().unwrap_or(0)
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn envelope(structured: Value, session: &str) -> String {
    json!({
        "type": "result", "subtype": "success", "is_error": false, "result": structured.to_string(),
        "structured_output": structured, "session_id": session, "total_cost_usd": 0.001,
        "usage": {"input_tokens": 5, "output_tokens": 7}
    })
    .to_string()
        + "\n"
}

fn end_turn(text: &str) -> String {
    envelope(json!({"stop_reason": "end_turn", "text": text, "tool_calls": []}), "sess_test")
}

fn read_tool() -> Tool {
    Tool::new("read", "Read a file", json!({"type": "object", "properties": {"file_path": {"type": "string"}}}), |_, _| Ok(String::new()))
}

fn said(fake: &mut Fake, messages: &[Message], tools: &[Tool]) -> Result<Response, String> {
    fake.claude.complete(messages, tools, None).map_err(|e| e.to_string())
}

fn reply(response: &Response) -> &Message {
    &response.messages[0]
}

// complete/3

#[test]
fn an_end_turn_answer_is_the_assistant_s_message() {
    let mut fake = Fake::new("end-turn", &[end_turn("All done")], "");
    let response = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!(response.stop_reason, "end_turn");
    assert_eq!(response.messages, vec![Message::assistant("All done")]);
    assert_eq!((response.input_tokens, response.output_tokens), (5, 7));
}

// Taken from a real reply: the model's StructuredOutput call held the literal two characters `\n`.
#[test]
fn a_reply_the_model_escaped_twice_arrives_with_its_line_breaks() {
    let mut fake = Fake::new("escaped", &[end_turn(r#"Reviewed the check-in.\n\n- QA is waiting on (\"Subscription Sync\")."#)], "");
    let response = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!(reply(&response), &Message::assistant("Reviewed the check-in.\n\n- QA is waiting on (\"Subscription Sync\")."));
}

#[test]
fn text_beside_a_tool_call_is_unescaped_the_same_way() {
    let answer = envelope(json!({"stop_reason": "tool_use", "text": r"Checking.\nOne moment.", "tool_calls": [{"call_id": "c1", "name": "read", "arguments": {}}]}), "s");
    let mut fake = Fake::new("escaped-tool", &[answer], "");
    let response = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!(reply(&response).content[0], json!({"type": "text", "text": "Checking.\nOne moment."}));
}

#[test]
fn a_reply_with_real_line_breaks_or_a_bare_quote_is_left_as_written() {
    for text in ["Use `\\n` in the regex.\nThat is all.", r#"Split on "\n" here."#] {
        let mut fake = Fake::new("as-written", &[end_turn(text)], "");
        assert_eq!(reply(&said(&mut fake, &[Message::user("Hi")], &[]).unwrap()), &Message::assistant(text));
    }
}

#[test]
fn a_tool_use_naming_no_tool_ends_the_turn_on_its_text() {
    let answer = envelope(json!({"stop_reason": "tool_use", "text": "Here is the help page.", "tool_calls": []}), "s");
    let mut fake = Fake::new("no-tool-text", &[answer], "");
    let response = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!(response.stop_reason, "end_turn");
    assert_eq!(reply(&response), &Message::assistant("Here is the help page."));
}

// A malformed reply the loop asks for again (see step.rs `an_answer_that_asks_for_tools_and_names_none_is_asked_for_again`).
#[test]
fn a_tool_use_naming_no_tool_and_saying_nothing_is_a_retryable_malformed_reply() {
    let empty = envelope(json!({"stop_reason": "tool_use", "text": " ", "tool_calls": []}), "s");
    let mut fake = Fake::new("no-tool-empty", &[empty], "");
    let why = fake.claude.complete(&[Message::user("Hi")], &[], None).unwrap_err();
    assert_eq!((why.kind, why.message.as_str()), (Some(Kind::MalformedReply), "Claude Code returned tool_use without any tool calls"));
    assert!(why.retryable());
    assert_eq!(fake.calls(), 1);
}

#[test]
fn an_end_turn_reply_omitting_tool_calls_entirely_still_ends_the_turn() {
    let mut fake = Fake::new("end-no-calls", &[envelope(json!({"stop_reason": "end_turn", "text": "All set up."}), "s")], "");
    let response = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!((response.stop_reason.as_str(), reply(&response)), ("end_turn", &Message::assistant("All set up.")));
}

#[test]
fn a_tool_use_reply_omitting_tool_calls_entirely_is_refused() {
    let mut fake = Fake::new("tool-no-calls", &[envelope(json!({"stop_reason": "tool_use", "text": "doing it"}), "s")], "");
    let why = said(&mut fake, &[Message::user("Hi")], &[]).unwrap_err();
    assert!(why.contains("unexpected Claude Code response payload"), "{why}");
}

// The payload that broke `arguments_json`: a module with a regex in it.
#[test]
fn tool_arguments_are_read_as_an_object() {
    let arguments = json!({"path": "lib/a.ex", "content": "defmodule A do\n  @re ~r/\\d+/\nend"});
    let answer = envelope(json!({"stop_reason": "tool_use", "text": "", "tool_calls": [{"call_id": "call_1", "name": "write_project_file", "arguments": arguments}]}), "s");
    let mut fake = Fake::new("arguments", &[answer], "");
    let response = said(&mut fake, &[Message::user("write it")], &[]).unwrap();
    assert_eq!(response.stop_reason, "tool_use");
    assert_eq!(reply(&response), &Message::assistant_blocks(vec![json!({"type": "tool_use", "id": "call_1", "name": "write_project_file", "input": arguments})]));
}

#[test]
fn a_call_without_an_id_is_numbered_and_a_bad_call_fails_saying_why() {
    let answer = envelope(json!({"stop_reason": "tool_use", "text": "", "tool_calls": [{"name": "read", "arguments": {}}, {"name": "read", "arguments": {}}]}), "s");
    let mut fake = Fake::new("call-ids", &[answer], "");
    let response = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    let ids: Vec<&Value> = reply(&response).tool_calls().iter().map(|c| &c["id"]).collect();
    assert_eq!(ids, [&json!("call_1"), &json!("call_2")]);

    for (call, wanted) in [
        (json!({"call_id": "c", "name": "read", "arguments": "not an object"}), "must be an object"),
        (json!({"call_id": "c", "name": "read"}), "missing its arguments object"),
        (json!({"call_id": "c", "name": "", "arguments": {}}), "invalid Claude Code field \"name\""),
        (json!({"call_id": 7, "name": "read", "arguments": {}}), "invalid Claude Code tool call id"),
    ] {
        let mut fake = Fake::new("bad-call", &[envelope(json!({"stop_reason": "tool_use", "text": "", "tool_calls": [call]}), "s")], "");
        let why = said(&mut fake, &[Message::user("Hi")], &[]).unwrap_err();
        assert!(why.contains(wanted), "{why}");
    }
}

#[test]
fn tool_calls_on_an_end_turn_answer_are_run() {
    let answer = envelope(json!({"stop_reason": "end_turn", "text": "", "tool_calls": [{"call_id": "call_1", "name": "verdict", "arguments": {"verdict": "done"}}]}), "s");
    let mut fake = Fake::new("end-turn-calls", &[answer], "");
    let response = said(&mut fake, &[Message::user("go")], &[]).unwrap();
    assert_eq!(response.stop_reason, "tool_use");
    assert_eq!(reply(&response), &Message::assistant_blocks(vec![json!({"type": "tool_use", "id": "call_1", "name": "verdict", "input": {"verdict": "done"}})]));
}

#[test]
fn the_first_request_carries_the_rules_the_system_prompt_the_transcript_and_the_tools() {
    let mut fake = Fake::new("prompt", &[end_turn("OK")], "");
    let tool = Tool::new("search_examples", "Find similar inbox examples", json!({"type": "object", "properties": {"query": {"type": "string"}}}), |_, _| Ok(String::new()));
    let messages = [
        Message::user("Need a decision"),
        Message::assistant_blocks(vec![
            json!({"type": "tool_use", "id": "call_1", "name": "search_examples", "input": {"query": "urgent"}}),
            json!({"type": "text", "text": "Checking similar examples."}),
        ]),
        Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "call_1", "content": "Found two examples"})]),
    ];
    fake.claude.complete(&messages, &[tool], Some("You are an inbox triage harness.")).unwrap();
    let args = fake.read("args.1");
    for flag in ["--append-system-prompt\nYou are an inbox triage harness.\n", "--tools\n\n", "--strict-mcp-config\n", "--safe-mode\n", "--output-format\nstream-json\n"] {
        assert!(args.contains(flag), "{flag:?} is missing from {args}");
    }
    let prompt = fake.read("stdin.1");
    assert!(prompt.starts_with("You are acting as the model backend for Linehand"), "{prompt}");
    for part in ["You are an inbox triage harness.", "\"name\":\"search_examples\"", "\"tool_result\"", "\"Found two examples\"", "\"is_error\":false", "\"content_blocks\""] {
        assert!(prompt.contains(part), "{part} is missing from {prompt}");
    }
    // An empty system prompt is not passed on.
    let mut fake = Fake::new("prompt-empty", &[end_turn("OK")], "");
    fake.claude.complete(&[Message::user("Hi")], &[], Some("")).unwrap();
    assert!(!fake.read("args.1").contains("--append-system-prompt"));
}

#[test]
fn is_error_false_is_trusted_even_when_claude_exits_non_zero() {
    let mut fake = Fake::new("exit-1", &[end_turn("Recovered")], "exit 1");
    assert_eq!(reply(&said(&mut fake, &[Message::user("Hi")], &[]).unwrap()), &Message::assistant("Recovered"));
}

#[test]
fn a_failed_envelope_fails_with_its_result_and_what_claude_wrote_to_standard_error() {
    let failed = json!({"type": "result", "is_error": true, "result": "There's an issue with the selected model.", "session_id": "sess_err", "usage": {}}).to_string();
    let mut fake = Fake::new("is-error", &[failed], "echo 'model trouble' >&2; exit 1");
    let why = said(&mut fake, &[Message::user("Hi")], &[]).unwrap_err();
    assert_eq!(why, "claude exec failed with status 1: There's an issue with the selected model. | stderr: model trouble");
}

#[test]
fn output_with_no_result_object_fails_generically() {
    let mut fake = Fake::new("not-json", &["not json at all".into()], "exit 1");
    let why = said(&mut fake, &[Message::user("Hi")], &[]).unwrap_err();
    assert!(why.starts_with("claude exec failed with status 1: not json at all"), "{why}");
}

#[test]
fn stray_lines_and_standard_error_do_not_hide_the_result() {
    let noisy = format!("some stray banner line\n{}", end_turn("clean"));
    let mut fake = Fake::new("noisy", &[noisy], "echo 'some warning banner' >&2");
    assert_eq!(reply(&said(&mut fake, &[Message::user("Hi")], &[]).unwrap()), &Message::assistant("clean"));
}

#[test]
fn the_prompt_goes_on_standard_input_and_never_as_an_argument() {
    let mut fake = Fake::new("stdin", &[end_turn("stdin ok")], "");
    said(&mut fake, &[Message::user("Need a decision")], &[]).unwrap();
    assert!(fake.read("stdin.1").contains("Need a decision"));
    let args = fake.read("args.1");
    assert!(!args.contains("Need a decision") && !args.lines().any(|arg| arg == "-"), "{args}");
}

#[test]
fn a_claude_that_exits_at_once_is_still_read() {
    let mut fake = Fake::new("fast", &[], &format!("printf '%s' '{}'", end_turn("fast exit").trim()));
    for _ in 0..20 {
        assert_eq!(reply(&said(&mut fake, &[Message::user("Hi")], &[]).unwrap()), &Message::assistant("fast exit"));
    }
}

#[test]
fn a_claude_that_goes_quiet_is_stopped_at_the_idle_limit() {
    let mut fake = Fake::new("quiet", &[], "sleep 30");
    fake.claude.idle = Duration::from_millis(200);
    let started = Instant::now();
    let why = said(&mut fake, &[Message::user("hang")], &[]).unwrap_err();
    assert_eq!(why, "claude exec timed out after 200ms with no output");
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
}

#[test]
fn a_claude_that_keeps_writing_is_not_cut_off_at_the_idle_limit() {
    let then = format!(
        "i=0; while [ $i -lt 50 ]; do echo '{{\"type\":\"system\",\"subtype\":\"status\"}}'; sleep 0.1; i=$((i+1)); done; printf '%s\\n' '{}'",
        end_turn("slow but steady").trim()
    );
    let mut fake = Fake::new("steady", &[], &then);
    // Five seconds of writing against a limit of two seconds of quiet.
    fake.claude.idle = Duration::from_millis(2000);
    assert_eq!(reply(&said(&mut fake, &[Message::user("go")], &[]).unwrap()), &Message::assistant("slow but steady"));
}

#[test]
fn a_claude_that_writes_forever_still_stops_at_max_run() {
    let mut fake = Fake::new("forever", &[], "while true; do echo '{\"type\":\"system\",\"subtype\":\"status\"}'; sleep 0.1; done");
    // The run's limit comes first: a line every tenth of a second keeps it from going quiet for three.
    fake.claude.idle = Duration::from_millis(3000);
    fake.claude.max_run = Duration::from_millis(2000);
    let started = Instant::now();
    let why = said(&mut fake, &[Message::user("go")], &[]).unwrap_err();
    assert_eq!(why, "claude exec timed out after 2000ms, its limit for one run, while still writing");
    assert!(started.elapsed() < Duration::from_secs(8));
}

// What claude started dies with it: a stopped run leaves nothing behind holding its output open.
#[test]
fn a_stopped_claude_takes_what_it_started_with_it() {
    let mut fake = Fake::new("group", &[], "(sleep 30; echo late > \"$dir/late\") & sleep 30");
    fake.claude.idle = Duration::from_millis(200);
    said(&mut fake, &[Message::user("hang")], &[]).unwrap_err();
    let pids = std::process::Command::new("pgrep").args(["-f", &fake.dir.to_string_lossy()]).output().unwrap();
    assert!(String::from_utf8_lossy(&pids.stdout).trim().is_empty(), "left running: {}", String::from_utf8_lossy(&pids.stdout));
}

// session continuation (--resume)

#[test]
fn a_first_call_has_no_session_and_keeps_one_for_the_next() {
    let mut fake = Fake::new("first", &[envelope(json!({"stop_reason": "end_turn", "text": "All done", "tool_calls": []}), "sess_abc123")], "");
    said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert!(!fake.read("args.1").contains("--resume"));
    let kept = fake.claude.kept();
    assert_eq!((&kept["id"], &kept["sent"]), (&json!("sess_abc123"), &json!(2)));
    assert!(kept["tools"].is_string() && kept.get("note").is_none(), "{kept}");
}

#[test]
fn a_second_call_whose_start_still_matches_resumes_with_only_the_new_messages() {
    let session = |text: &str| envelope(json!({"stop_reason": "end_turn", "text": text, "tool_calls": []}), "sess_1");
    let mut fake = Fake::new("resume", &[session("First reply"), session("Second reply")], "");
    let first = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    let messages = [Message::user("Hi"), reply(&first).clone(), Message::user("Follow-up question")];
    said(&mut fake, &messages, &[]).unwrap();
    assert!(fake.read("args.2").contains("--resume\nsess_1\n"));
    let prompt = fake.read("stdin.2");
    assert!(prompt.starts_with("Continuing the same conversation") && prompt.contains("Follow-up question"), "{prompt}");
    assert!(!prompt.contains("\"Hi\"") && !prompt.contains("model backend for Linehand"), "{prompt}");
    assert_eq!(fake.claude.kept()["sent"], 4);
}

#[test]
fn a_resumed_call_sends_the_tools_only_when_they_changed() {
    let ok = || envelope(json!({"stop_reason": "end_turn", "text": "ok", "tool_calls": []}), "sess_t");
    let mut fake = Fake::new("tools-changed", &[ok(), ok(), ok()], "");
    let other = Tool::new("write_file", "Write a file", json!({"type": "object"}), |_, _| Ok(String::new()));
    let mut messages = vec![Message::user("Hi")];
    let r1 = said(&mut fake, &messages, &[read_tool()]).unwrap();
    assert!(fake.read("stdin.1").contains("\"read\""));
    messages.extend([reply(&r1).clone(), Message::user("Again")]);
    let r2 = said(&mut fake, &messages, &[read_tool()]).unwrap();
    assert!(fake.read("args.2").contains("--resume") && !fake.read("stdin.2").contains("available_tools"));
    messages.extend([reply(&r2).clone(), Message::user("New tools")]);
    said(&mut fake, &messages, &[read_tool(), other]).unwrap();
    assert!(fake.read("args.3").contains("--resume"));
    assert!(fake.read("stdin.3").contains("available_tools") && fake.read("stdin.3").contains("write_file"));
}

#[test]
fn a_turn_that_compacted_the_session_resends_the_tools_on_the_next_resume() {
    let compacted = format!("{}\n{}", json!({"type": "system", "subtype": "compact_boundary"}), envelope(json!({"stop_reason": "end_turn", "text": "ok", "tool_calls": []}), "sess_c"));
    let mut fake = Fake::new("compacted", &[compacted.clone(), compacted], "");
    let r1 = said(&mut fake, &[Message::user("Hi")], &[read_tool()]).unwrap();
    said(&mut fake, &[Message::user("Hi"), reply(&r1).clone(), Message::user("Again")], &[read_tool()]).unwrap();
    assert!(fake.read("args.2").contains("--resume\nsess_c\n"));
    assert!(fake.read("stdin.2").contains("available_tools"));
}

#[test]
fn a_start_that_no_longer_matches_goes_out_whole_in_a_fresh_session() {
    let mut fake = Fake::new("mismatch", &[envelope(json!({"stop_reason": "end_turn", "text": "Fresh again", "tool_calls": []}), "sess_new")], "");
    fake.claude.restore(&json!({"id": "sess_stale", "sent": 1, "hash": "12345", "tools": "1"}));
    said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert!(!fake.read("args.1").contains("sess_stale"));
    assert!(fake.read("stdin.1").contains("model backend for Linehand"));
    assert_eq!(fake.claude.kept()["id"], "sess_new");
}

// A session file written before notes were kept, or with its tools forgotten, is still read and resumed.
#[test]
fn a_kept_session_of_the_earlier_shape_is_resumed() {
    let ok = |text: &str| envelope(json!({"stop_reason": "end_turn", "text": text, "tool_calls": []}), "sess_k");
    let mut fake = Fake::new("kept", &[ok("one"), ok("two")], "");
    let first = said(&mut fake, &[Message::user("Hi")], &[read_tool()]).unwrap();
    let kept = fake.claude.kept();
    let earlier = json!({"id": kept["id"], "sent": kept["sent"], "hash": kept["hash"], "tools": kept["tools"]});
    let mut again = ClaudeCode::new("claude-sonnet-5");
    (again.bin, again.workdir) = (fake.claude.bin.clone(), fake.claude.workdir.clone());
    again.restore(&earlier);
    again.complete(&[Message::user("Hi"), reply(&first).clone(), Message::user("More")], &[read_tool()], None).unwrap();
    assert!(fake.read("args.2").contains("--resume\nsess_k\n"));
    assert!(!fake.read("stdin.2").contains("available_tools"));
}

// a tool the model calls natively

// The shape from a real session: claude answers a direct call with a refusal the model then acts on.
fn native_call(name: &str, input: Value) -> String {
    [
        json!({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "toolu_native", "name": name, "input": input}]}}),
        json!({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_native", "content": format!("<tool_use_error>Error: No such tool available: {name}</tool_use_error>")}]}}),
    ]
    .iter()
    .map(|line| line.to_string() + "\n")
    .collect::<String>()
        + &end_turn("Every tool call fails; this looks like a total tool-execution outage.")
}

fn init(session: &str) -> String {
    json!({"type": "system", "subtype": "init", "session_id": session}).to_string() + "\n"
}

#[test]
fn a_direct_call_to_one_of_the_loop_s_tools_is_run_as_a_tool_call_and_the_session_resumes_from_before_it() {
    let earlier = envelope(json!({"stop_reason": "end_turn", "text": "ok", "tool_calls": []}), "sess_old");
    let mut fake = Fake::new("native", &[earlier, native_call("read", json!({"file_path": "lib/a.ex"}))], "");
    let first = said(&mut fake, &[Message::user("earlier")], &[read_tool()]).unwrap();
    let messages = [Message::user("earlier"), reply(&first).clone(), Message::user("go")];
    let response = said(&mut fake, &messages, &[read_tool()]).unwrap();
    assert_eq!(response.stop_reason, "tool_use");
    assert_eq!(response.messages, vec![Message::assistant_blocks(vec![json!({"type": "tool_use", "id": "toolu_native", "name": "read", "input": {"file_path": "lib/a.ex"}})])]);
    assert!(!format!("{:?}", response.messages).contains("outage"));
    let kept = fake.claude.kept();
    assert_eq!((&kept["id"], &kept["sent"], &kept["note"]), (&json!("sess_old"), &json!(3), &json!("native_call")), "{kept}");
}

#[test]
fn on_a_fresh_call_the_session_is_the_one_claude_named_as_it_started() {
    let mut fake = Fake::new("native-init", &[init("sess_new") + &native_call("read", json!({}))], "");
    let response = said(&mut fake, &[Message::user("go")], &[read_tool()]).unwrap();
    assert_eq!(reply(&response).tool_calls()[0]["input"], json!({}));
    let kept = fake.claude.kept();
    assert_eq!((&kept["id"], &kept["sent"], &kept["note"]), (&json!("sess_new"), &json!(1), &json!("native_call")), "{kept}");
}

#[test]
fn the_next_call_resumes_with_the_call_its_result_and_a_note_to_use_tool_calls() {
    let done = envelope(json!({"stop_reason": "end_turn", "text": "done", "tool_calls": []}), "sess_n");
    let mut fake = Fake::new("native-next", &[init("sess_n") + &native_call("read", json!({"file_path": "lib/a.ex"})), done], "");
    let first = said(&mut fake, &[Message::user("go")], &[read_tool()]).unwrap();
    let messages = [
        Message::user("go"),
        reply(&first).clone(),
        Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "toolu_native", "content": "file body"})]),
    ];
    said(&mut fake, &messages, &[read_tool()]).unwrap();
    assert!(fake.read("args.2").contains("--resume\nsess_n\n"));
    let prompt = fake.read("stdin.2");
    assert!(prompt.starts_with(
        "Continuing the same conversation. Produce exactly one JSON object\nmatching the schema and response rules already given, based on the new\ntranscript entries below.\n\
         \nYour last tool call was made directly rather than named in `tool_calls`. It ran, and its result is below. Name every tool call in `tool_calls`.\n\
         \nNew transcript entries:\n"
    ), "{prompt}");
    assert!(prompt.contains("toolu_native") && prompt.contains("file body") && !prompt.contains("\"go\""), "{prompt}");
    assert!(fake.claude.kept().get("note").is_none());
}

#[test]
fn a_direct_call_to_a_tool_the_loop_does_not_have_keeps_the_session_and_the_next_call_says_which_tools_work() {
    let ok = envelope(json!({"stop_reason": "end_turn", "text": "ok", "tool_calls": []}), "sess_test");
    let mut fake = Fake::new("stray", &[native_call("health", json!({})), ok], "");
    let response = said(&mut fake, &[Message::user("go")], &[read_tool()]).unwrap();
    assert_eq!(response.stop_reason, "end_turn");
    let kept = fake.claude.kept();
    assert_eq!((&kept["id"], &kept["note"]), (&json!("sess_test"), &json!("stray_call")));
    said(&mut fake, &[Message::user("go"), reply(&response).clone(), Message::user("next")], &[read_tool()]).unwrap();
    assert!(fake.read("args.2").contains("--resume\nsess_test\n"));
    assert!(fake.read("stdin.2").contains(
        "\nA tool you called directly was refused because it is not one of yours. Your tools are the ones listed in `available_tools`, they all work, and they are called only by naming them in `tool_calls`.\n"
    ));
}

// StructuredOutput is claude's own way of answering, never a call to run.
#[test]
fn the_answer_itself_is_not_taken_for_a_direct_call() {
    let answer = json!({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t", "name": "StructuredOutput", "input": {}}]}}).to_string() + "\n" + &end_turn("the reply");
    let mut fake = Fake::new("structured", &[answer], "");
    let response = said(&mut fake, &[Message::user("go")], &[read_tool()]).unwrap();
    assert_eq!(reply(&response), &Message::assistant("the reply"));
    assert!(fake.claude.kept().get("note").is_none());
}

#[test]
fn claude_is_stopped_before_it_can_refuse_rather_than_left_to_finish() {
    let line = json!({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}]}});
    // Writes the direct call, then would sit for a minute before refusing.
    let mut fake = Fake::new("native-stop", &[line.to_string() + "\n"], "sleep 60");
    let started = Instant::now();
    let response = said(&mut fake, &[Message::user("go")], &[read_tool()]).unwrap();
    assert_eq!(response.stop_reason, "tool_use");
    assert!(started.elapsed() < Duration::from_secs(10), "{:?}", started.elapsed());
}

// through the loop

#[test]
fn a_tool_round_inside_one_run_resumes_the_session() {
    let call = envelope(json!({"stop_reason": "tool_use", "text": "", "tool_calls": [{"call_id": "c1", "name": "echo", "arguments": {"v": "x"}}]}), "sess_loop");
    let done = envelope(json!({"stop_reason": "end_turn", "text": "done", "tool_calls": []}), "sess_loop");
    let mut fake = Fake::new("loop", &[call, done], "");
    let echo = Tool::new("echo", "Echo v", json!({"type": "object", "properties": {"v": {"type": "string"}}}), |input, _| Ok(input["v"].as_str().unwrap_or("").into()));
    let ran = run(Some("Go"), &mut fake.claude, Options { tools: vec![echo], ..Options::default() });
    assert_eq!(ran.text.as_deref(), Some("done"));
    assert!(!fake.read("args.1").contains("--resume"));
    assert!(fake.read("args.2").contains("--resume\nsess_loop\n"));
}

// A direct call goes through the loop like any other: run, its result sent back, the session resumed from before it.
#[test]
fn a_direct_call_inside_a_run_is_run_by_the_loop() {
    let done = envelope(json!({"stop_reason": "end_turn", "text": "read it", "tool_calls": []}), "sess_r");
    let mut fake = Fake::new("loop-native", &[init("sess_r") + &native_call("echo", json!({"v": "from a direct call"})), done], "");
    let echo = Tool::new("echo", "Echo v", json!({"type": "object", "properties": {"v": {"type": "string"}}}), |input, _| Ok(input["v"].as_str().unwrap_or("").into()));
    let ran = run(Some("Go"), &mut fake.claude, Options { tools: vec![echo], ..Options::default() });
    assert_eq!((ran.status, ran.text.as_deref()), (Status::Completed, Some("read it")));
    assert_eq!(ran.tool_calls[0].name, "echo");
    assert!(fake.read("args.2").contains("--resume\nsess_r\n"));
    assert!(fake.read("stdin.2").contains("from a direct call") && fake.read("stdin.2").contains("made directly"));
}

// :env, :config_dir and :settings_path

#[test]
fn env_reaches_claude_as_its_environment_and_config_dir_and_settings_only_when_set() {
    let mut fake = Fake::new("env", &[end_turn("ok"), end_turn("ok")], r#"env > "$dir/env.$n""#);
    fake.claude.env = vec![("CLAUDE_CODE_OAUTH_TOKEN".into(), "token-value".into()), ("OTHER".into(), "plain".into())];
    fake.claude.config_dir = Some("/tmp/linehand-claude-config".into());
    fake.claude.settings_path = Some("/tmp/linehand-settings.json".into());
    said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    let (env, args) = (fake.read("env.1"), fake.read("args.1"));
    for line in ["CLAUDE_CODE_OAUTH_TOKEN=token-value\n", "OTHER=plain\n", "CLAUDE_CONFIG_DIR=/tmp/linehand-claude-config\n"] {
        assert!(env.contains(line), "{line} is missing from {env}");
    }
    assert!(args.contains("--settings\n/tmp/linehand-settings.json\n") && !args.contains("token-value"), "{args}");
    (fake.claude.env, fake.claude.config_dir, fake.claude.settings_path) = (vec![], None, None);
    said(&mut fake, &[Message::user("Hi again")], &[]).unwrap();
    assert!(!fake.read("env.2").contains("CLAUDE_CONFIG_DIR=/tmp/linehand-claude-config") && !fake.read("args.2").contains("--settings"));
}

// images

#[test]
fn an_image_is_attached_to_claude_s_input_and_left_out_of_the_transcript_text() {
    let mut fake = Fake::new("image", &[end_turn("ok"), end_turn("ok")], "");
    let seen = Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "t1", "content": "shot.png: image/png"}), Message::image("image/png", "QUJDREVGRw==")]);
    said(&mut fake, &[Message::user("Look"), seen], &[]).unwrap();
    assert!(fake.read("args.1").contains("--input-format\nstream-json\n"));
    let input: Value = serde_json::from_str(fake.read("stdin.1").trim()).unwrap();
    assert_eq!((&input["type"], &input["message"]["role"]), (&json!("user"), &json!("user")));
    let content = &input["message"]["content"];
    let prompt = content[0]["text"].as_str().unwrap();
    assert!(prompt.contains("attached to this message") && !prompt.contains("QUJDREVGRw=="), "{prompt}");
    assert_eq!(content[1], json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJDREVGRw=="}}));
    // A request with no image is the prompt as it is.
    said(&mut fake, &[Message::user("Look")], &[]).unwrap();
    assert!(!fake.read("args.2").contains("--input-format"));
}

// stream/4

fn stream_event(event: Value) -> String {
    json!({"type": "stream_event", "event": event}).to_string() + "\n"
}

fn streamed(fake: &mut Fake, messages: &[Message]) -> (Response, Vec<String>) {
    let mut chunks = vec![];
    let response = fake.claude.stream(messages, &[], None, &mut |c| chunks.push(c.to_string())).unwrap();
    (response, chunks)
}

#[test]
fn a_reply_with_no_partial_messages_is_replayed_through_the_callback() {
    let mut fake = Fake::new("replay", &[end_turn("Chunk me")], "");
    let (response, chunks) = streamed(&mut fake, &[Message::user("Hi")]);
    assert_eq!((chunks, reply(&response)), (vec!["Chunk me".to_string()], &Message::assistant("Chunk me")));
}

#[test]
fn the_reply_text_streams_out_of_the_structured_output_deltas_as_they_arrive() {
    let last = "Plums are \"stone\" fruits.\nPrunes 🍑 are dried plums.";
    // Fragments cut mid-escape, mid-\u, and between a surrogate pair's halves.
    let fragments = [r#"{"stop_reason": "end_tur"#, r#"n", "text": "Plums are \"sto"#, r#"ne\" fruits.\"#, r#"nPrunes \ud83"#, r#"c\udf"#, r#"51 are dried plums.", "tool_calls": []}"#];
    let mut out = stream_event(json!({"type": "content_block_start", "content_block": {"type": "thinking"}}));
    out += &stream_event(json!({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "The user wants plums."}}));
    out += &stream_event(json!({"type": "content_block_start", "content_block": {"type": "tool_use", "name": "StructuredOutput"}}));
    for fragment in fragments {
        out += &stream_event(json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": fragment}}));
    }
    out += &end_turn(last);
    let mut fake = Fake::new("deltas", &[out], "");
    let (response, chunks) = streamed(&mut fake, &[Message::user("Plums?")]);
    assert!(chunks.len() > 1, "{chunks:?}");
    assert_eq!(chunks.concat(), last);
    assert_eq!(reply(&response), &Message::assistant(last));
    assert!(fake.read("args.1").contains("--output-format\nstream-json\n--verbose\n--include-partial-messages\n"));
}

#[test]
fn another_tool_s_input_is_not_streamed_as_the_reply() {
    let mut out = stream_event(json!({"type": "content_block_start", "content_block": {"type": "tool_use", "name": "run_script"}}));
    out += &stream_event(json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{\"text\": \"not the reply\"}"}}));
    out += &end_turn("the reply");
    let mut fake = Fake::new("not-reply", &[out], "");
    assert_eq!(streamed(&mut fake, &[Message::user("go")]).1, ["the reply"]);
}

#[test]
fn text_prefix_reads_the_text_value_of_a_partial_answer() {
    use linehand::stream_json::text_prefix;
    // Nil until the text value starts.
    assert_eq!(text_prefix(r#"{"stop_reason": "tool_use", "te"#), None);
    assert_eq!(text_prefix(r#"{"stop_reason": "tool_use", "text": "#), None);
    // A text key nested in tool call arguments is not it.
    assert_eq!(text_prefix(r#"{"stop_reason": "tool_use", "tool_calls": [{"name": "write", "arguments": {"text": "no"}}], "text": "yes"#).as_deref(), Some("yes"));
    // Nor is a value that happens to be the string text.
    assert_eq!(text_prefix(r#"{"stop_reason": "text", "text": "real"#).as_deref(), Some("real"));
    // An escape that has not finished arriving is held back.
    for (json, text) in [(r#"{"text": "a\"#, "a"), (r#"{"text": "a\u00"#, "a"), (r#"{"text": "aé"#, "aé"), (r#"{"text": "a\ud83c"#, "a"), (r#"{"text": "a🍑"#, "a🍑")] {
        assert_eq!(text_prefix(json).as_deref(), Some(text), "{json}");
    }
}

// Alloy.stream through the loop: the reply's text reaches the caller as it arrives.
#[test]
fn a_run_streams_the_reply_to_its_caller() {
    let fragments = [r#"{"stop_reason": "end_turn", "text": "Plums ar"#, "e stone fr", r#"uits.", "tool_calls": []}"#];
    let mut out = stream_event(json!({"type": "content_block_start", "content_block": {"type": "tool_use", "name": "StructuredOutput"}}));
    for fragment in fragments {
        out += &stream_event(json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": fragment}}));
    }
    out += &end_turn("Plums are stone fruits.");
    let mut fake = Fake::new("loop-stream", &[out], "");
    let chunks = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let kept = chunks.clone();
    let ran = run(Some("Plums?"), &mut fake.claude, Options { on_chunk: Some(Box::new(move |c: &str| kept.borrow_mut().push(c.to_string()))), ..Options::default() });
    assert_eq!(ran.text.as_deref(), Some("Plums are stone fruits."));
    assert!(chunks.borrow().len() > 1);
    assert_eq!(chunks.borrow().concat(), "Plums are stone fruits.");
}

// usage

#[test]
fn usage_carries_the_cached_halves_and_zeroes_when_there_are_none() {
    let cached = json!({"type": "result", "is_error": false, "session_id": "s", "structured_output": {"stop_reason": "end_turn", "text": "ok", "tool_calls": []},
        "usage": {"input_tokens": 4, "output_tokens": 11, "cache_creation_input_tokens": 19_628, "cache_read_input_tokens": 25_914}});
    let mut fake = Fake::new("cached", &[cached.to_string() + "\n", end_turn("ok")], "");
    let r = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!((r.input_tokens, r.output_tokens, r.cache_creation_input_tokens, r.cache_read_input_tokens), (4, 11, 19_628, 25_914));
    let r = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    assert_eq!((r.cache_creation_input_tokens, r.cache_read_input_tokens), (0, 0));
}

// The compaction summary: a fresh session that is then forgotten.
#[test]
fn a_request_apart_neither_resumes_nor_replaces_the_session() {
    let session = |text: &str, id: &str| envelope(json!({"stop_reason": "end_turn", "text": text, "tool_calls": []}), id);
    let mut fake = Fake::new("apart", &[session("one", "sess_main"), session("summary", "sess_apart"), session("two", "sess_main")], "");
    let first = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    fake.claude.complete_apart(&[Message::user("Summarize")], &[], Some("You summarize.")).unwrap();
    assert!(!fake.read("args.2").contains("--resume"));
    assert_eq!(fake.claude.kept()["id"], "sess_main");
    said(&mut fake, &[Message::user("Hi"), reply(&first).clone(), Message::user("More")], &[]).unwrap();
    assert!(fake.read("args.3").contains("--resume\nsess_main\n"));
}

// Claude's copy of a session can be gone. On that error it is sent again afresh;
// any other failure of a resumed request is the run's.
#[test]
fn a_session_claude_no_longer_has_is_started_afresh_and_nothing_else_is() {
    let gone = json!({"type": "result", "is_error": true, "result": "resume_target_not_found: no conversation found", "session_id": "x"}).to_string();
    let other = json!({"type": "result", "is_error": true, "result": "There's an issue with the selected model.", "session_id": "x"}).to_string();
    let ok = |id: &str| envelope(json!({"stop_reason": "end_turn", "text": "ok", "tool_calls": []}), id);
    let mut fake = Fake::new("gone", &[ok("sess_a"), gone, ok("sess_b"), other], "");
    let first = said(&mut fake, &[Message::user("Hi")], &[]).unwrap();
    let messages = [Message::user("Hi"), reply(&first).clone(), Message::user("More")];
    let second = said(&mut fake, &messages, &[]).unwrap();
    assert!(fake.read("args.2").contains("--resume\nsess_a\n") && !fake.read("args.3").contains("--resume"));
    assert!(fake.read("stdin.3").contains("model backend for Linehand"));
    let why = said(&mut fake, &[messages.to_vec(), vec![reply(&second).clone(), Message::user("Again")]].concat(), &[]).unwrap_err();
    assert!(why.contains("There's an issue with the selected model.") && fake.read("args.4").contains("--resume\nsess_b\n") && fake.calls() == 4, "{why}");
}

#[test]
fn a_timeout_is_a_retryable_timeout_error() {
    let mut fake = Fake::new("timeout-kind", &[], "sleep 30");
    fake.claude.idle = Duration::from_millis(200);
    let why = fake.claude.complete(&[Message::user("hang")], &[], None).unwrap_err();
    assert_eq!(why.kind, Some(Kind::Timeout));
    assert!(why.retryable());
}

#[test]
fn a_prompt_too_long_is_a_context_overflow() {
    let failed = json!({"type": "result", "is_error": true, "result": "Prompt is too long", "session_id": "x"}).to_string();
    let mut fake = Fake::new("overflow", &[failed], "exit 1");
    let why = fake.claude.complete(&[Message::user("Hi")], &[], None).unwrap_err();
    assert_eq!(why.kind, Some(Kind::ContextOverflow));
}
