//! The loop and its tools where the oracle's scenarios do not reach: timing, processes, and edges of
//! until_tool and stop_after_tool. Each is a test of Alloy's, named where it came from.

use linehand::*;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

fn calls(calls: Value) -> Result<Response, Error> {
    Ok(Response { stop_reason: "tool_use".into(), messages: vec![Message::assistant_blocks(calls.as_array().unwrap().clone())], input_tokens: 1, output_tokens: 1, ..Default::default() })
}

fn text(text: &str) -> Result<Response, Error> {
    Ok(Response { stop_reason: "end_turn".into(), messages: vec![Message::assistant(text)], input_tokens: 1, output_tokens: 1, ..Default::default() })
}

fn scripted(responses: Vec<Result<Response, Error>>) -> Scripted {
    Scripted(VecDeque::from(responses))
}

fn tool(name: &str, execute: impl Fn(&Value, &Context) -> Result<String, String> + Send + Sync + 'static) -> Tool {
    Tool::new(name, "A test tool.", json!({"type": "object", "properties": {}}), execute)
}

fn dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("linehand-loop-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn bash(command: &str, timeout: u64, wd: &std::path::Path) -> Result<String, String> {
    let ctx = Context { working_directory: Some(wd.into()), ..Context::default() };
    (tools::bash().execute)(&json!({"command": command, "timeout": timeout}), &ctx)
}

// executor_test.exs: "tool exceeding tool_timeout returns error with original tool_use_id", and the fast one beside it.
#[test]
fn a_tool_that_overruns_tool_timeout_is_answered_with_an_error_and_the_others_with_theirs() {
    let mut provider = scripted(vec![
        calls(json!([{"type": "tool_use", "id": "c_fast", "name": "success", "input": {}}, {"type": "tool_use", "id": "c_slow", "name": "slow_echo", "input": {}}])),
        text("done"),
    ]);
    let opts = Options {
        tools: vec![tool("success", |_, _| Ok("it worked".into())), tool("slow_echo", |_, _| {
            std::thread::sleep(Duration::from_millis(500));
            Ok("hi".into())
        })],
        tool_timeout: Duration::from_millis(50),
        ..Options::default()
    };
    let started = Instant::now();
    let ran = run(Some("go"), &mut provider, opts);
    assert!(started.elapsed() < Duration::from_millis(400), "{:?}", started.elapsed());
    let results = &ran.messages[2].content;
    assert_eq!(results[0], json!({"type": "tool_result", "tool_use_id": "c_fast", "content": "it worked"}));
    assert_eq!(
        results[1],
        json!({"type": "tool_result", "tool_use_id": "c_slow", "content": "Tool slow_echo timed out after 50ms. Try a smaller input or raise :tool_timeout.", "is_error": true})
    );
    assert_eq!(ran.status, Status::Completed);
}

#[test]
fn tool_timeout_defaults_to_two_minutes() {
    assert_eq!(Options::default().tool_timeout, Duration::from_secs(120));
}

// executor_test.exs: "returns error block when tool raises an exception".
#[test]
fn a_tool_that_panics_is_answered_with_an_error_and_the_run_goes_on() {
    let mut provider = scripted(vec![calls(json!([{"type": "tool_use", "id": "c_crash", "name": "crasher", "input": {}}])), text("noted")]);
    let opts = Options { tools: vec![tool("crasher", |_, _| panic!("boom!"))], ..Options::default() };
    let ran = run(Some("go"), &mut provider, opts);
    let block = &ran.messages[2].content[0];
    assert_eq!(block["content"], "Tool crasher crashed: boom! (unknown location). Check the input and try again.");
    assert_eq!((block["is_error"].as_bool(), ran.status, ran.text.as_deref()), (Some(true), Status::Completed, Some("noted")));
}

// bash_test.exs: a bash call past tool_timeout is stopped, with everything it started.
#[test]
fn bash_past_tool_timeout_is_stopped_with_what_it_started() {
    let wd = dir("bash-tool-timeout");
    let mut provider = scripted(vec![
        calls(json!([{"type": "tool_use", "id": "b", "name": "bash", "input": {"command": "(sleep 1; touch marker) & sleep 5", "timeout": 600000}}])),
        text("done"),
    ]);
    let mut opts = Options { tools: vec![tools::bash()], tool_timeout: Duration::from_millis(200), ..Options::default() };
    opts.context.working_directory = Some(wd.clone());
    let ran = run(Some("go"), &mut provider, opts);
    assert_eq!(ran.messages[2].content[0]["content"], "Tool bash timed out after 200ms. Try a smaller input or raise :tool_timeout.");
    std::thread::sleep(Duration::from_millis(1500));
    assert!(!wd.join("marker").exists());
    let _ = std::fs::remove_dir_all(&wd);
}

// bash_test.exs: "a command that floods output still times out and is killed".
#[test]
fn a_command_that_floods_output_still_times_out_and_is_killed() {
    let wd = dir("flood");
    let tag = format!("linehand-flood-{}", std::process::id());
    let started = Instant::now();
    let why = bash(&format!("yes {tag}"), 300, &wd).unwrap_err();
    assert!(why.contains("Command timed out after 300ms."), "{}", &why[why.len().saturating_sub(300)..]);
    assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
    std::thread::sleep(Duration::from_millis(200));
    let left = std::process::Command::new("pgrep").args(["-f", &tag]).output().unwrap();
    assert!(left.stdout.is_empty(), "{}", String::from_utf8_lossy(&left.stdout));
    let _ = std::fs::remove_dir_all(&wd);
}

// bash_test.exs: "kills the command on timeout" and "kills background children on timeout".
#[test]
fn a_timeout_kills_the_command_and_its_background_children() {
    let wd = dir("bash-group");
    assert!(bash("sleep 1; touch marker1", 200, &wd).unwrap_err().contains("timed out"));
    assert!(bash("(sleep 1; touch marker2) & sleep 5", 200, &wd).unwrap_err().contains("timed out"));
    std::thread::sleep(Duration::from_millis(1500));
    assert!(!wd.join("marker1").exists() && !wd.join("marker2").exists());
    let _ = std::fs::remove_dir_all(&wd);
}

// bash_test.exs: a working directory that is not there, and bash_env removing a variable.
#[test]
fn bash_says_when_its_working_directory_is_missing_and_bash_env_can_remove_a_variable() {
    let missing = std::env::temp_dir().join("linehand-loop-no-such-dir");
    assert_eq!(bash("true", 1000, &missing).unwrap_err(), format!("Working directory does not exist: {}", missing.display()));
    let wd = dir("bash-env");
    let mut ctx = Context { working_directory: Some(wd.clone()), ..Context::default() };
    ctx.bash_env.insert("HOME".into(), None);
    assert_eq!((tools::bash().execute)(&json!({"command": "echo ${HOME-unset}"}), &ctx).unwrap(), "unset\n\nexit code: 0");
    let _ = std::fs::remove_dir_all(&wd);
}

// turn_test.exs: "max_turns still wins" with until_tool pending.
#[test]
fn max_turns_ends_a_run_whose_until_tool_was_never_called() {
    let mut provider = scripted((0..5).map(|_| text("thinking")).collect());
    let ran = run(Some("go"), &mut provider, Options { tools: vec![tool("submit", |_, _| Ok("ok".into()))], until_tool: Some("submit".into()), max_turns: 3, ..Options::default() });
    assert_eq!((ran.status, ran.turns), (Status::MaxTurns, 3));
    assert_eq!(ran.messages[2], Message::user("Continue. You must call the submit tool before finishing."));
}

// turn_test.exs: an until_tool that is not one of the run's tools is never satisfied by calling it.
#[test]
fn an_until_tool_that_is_not_a_tool_is_not_satisfied_by_calling_it() {
    let mut provider = scripted((0..3).map(|_| calls(json!([{"type": "tool_use", "id": "s", "name": "submit", "input": {}}]))).collect());
    let ran = run(Some("go"), &mut provider, Options { until_tool: Some("submit".into()), max_turns: 3, ..Options::default() });
    assert_eq!(ran.status, Status::MaxTurns);
    assert_eq!(ran.messages[2].content[0]["content"], "Unknown tool: submit");
}

// loop_controls_test.exs: with several stop_after_tool calls in one round, the first that succeeded is the result.
#[test]
fn the_first_successful_stop_after_tool_call_of_a_round_is_the_result() {
    let mut provider = scripted(vec![calls(json!([
        {"type": "tool_use", "id": "a", "name": "done", "input": {"v": "bad"}},
        {"type": "tool_use", "id": "b", "name": "done", "input": {"v": "first"}},
        {"type": "tool_use", "id": "c", "name": "done", "input": {"v": "second"}},
    ]))]);
    let done = tool("done", |input, _| match input["v"].as_str() {
        Some("bad") => Err("no".into()),
        other => Ok(other.unwrap_or_default().into()),
    });
    let ran = run(Some("go"), &mut provider, Options { tools: vec![done], stop_after_tool: Some("done".into()), ..Options::default() });
    assert_eq!((ran.status, ran.text.as_deref(), ran.turns), (Status::Completed, Some("first"), 1));
    assert_eq!(ran.messages[2].content.as_array().unwrap().len(), 3);
}

fn rate_limited(retry_after_ms: Option<u64>) -> Result<Response, Error> {
    let mut why = Error::new(Kind::RateLimited, "slow down");
    why.retry_after_ms = retry_after_ms;
    Err(why)
}

// retry_test.exs: "waits at least retry_after_ms before retrying".
#[test]
fn a_retry_waits_at_least_as_long_as_the_provider_asks() {
    let mut provider = scripted(vec![rate_limited(Some(300)), text("ok")]);
    let started = Instant::now();
    let ran = run(Some("go"), &mut provider, Options { retry_backoff: Duration::from_millis(1), ..Options::default() });
    assert_eq!((ran.status, ran.turns), (Status::Completed, 1));
    assert!(started.elapsed() >= Duration::from_millis(300), "{:?}", started.elapsed());
}

/// Records what the loop tells it, then answers from a script; streams one chunk first when asked to.
struct Watched {
    script: Scripted,
    deadlines: Vec<Duration>,
    asked: usize,
    apart: usize,
}

impl Provider for Watched {
    fn complete(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error> {
        self.asked += 1;
        self.script.complete(messages, tools, system)
    }

    fn stream(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>, on_chunk: &mut dyn FnMut(&str)) -> Result<Response, Error> {
        on_chunk("partial");
        self.complete(messages, tools, system)
    }

    fn complete_apart(&mut self, messages: &[Message], tools: &[Tool], system: Option<&str>) -> Result<Response, Error> {
        self.apart += 1;
        self.script.complete(messages, tools, system)
    }

    fn deadline(&mut self, by: Instant) {
        self.deadlines.push(by.saturating_duration_since(Instant::now()));
    }
}

fn watched(responses: Vec<Result<Response, Error>>) -> Watched {
    Watched { script: scripted(responses), deadlines: vec![], asked: 0, apart: 0 }
}

// turn_test.exs: the receive timeout is what is left of the run's deadline, and never under a second.
#[test]
fn each_request_is_told_what_is_left_of_the_run_and_at_least_a_second() {
    let mut provider = watched(vec![text("ok")]);
    run(Some("go"), &mut provider, Options { timeout: Duration::from_secs(65), ..Options::default() });
    assert!(provider.deadlines[0] > Duration::from_secs(55) && provider.deadlines[0] <= Duration::from_secs(60), "{:?}", provider.deadlines);
    let mut provider = watched(vec![text("ok")]);
    run(Some("go"), &mut provider, Options { timeout: Duration::from_secs(5), ..Options::default() });
    assert!(provider.deadlines[0] >= Duration::from_millis(999), "{:?}", provider.deadlines);
}

// turn_test.exs "run_loop/2 with retry and streaming": once a chunk is out, a retryable error is not retried,
// and no fallback is tried, so one reply never mixes two answers.
#[test]
fn a_retryable_error_after_text_has_streamed_is_not_retried() {
    let mut provider = watched(vec![rate_limited(None), text("ok")]);
    let ran = run(
        Some("go"),
        &mut provider,
        Options { on_chunk: Some(Box::new(|_: &str| {})), fallbacks: vec![Box::new(scripted(vec![text("from the fallback")]))], retry_backoff: Duration::from_millis(1), ..Options::default() },
    );
    assert_eq!((ran.status, ran.error.as_deref(), provider.asked), (Status::Error, Some("slow down"), 1));
}

// A compaction summary is asked for apart from the conversation, so a provider's own session is not disturbed.
#[test]
fn a_compaction_summary_is_asked_for_apart() {
    let mut provider = watched(vec![text("The summary."), text("ok")]);
    let messages = vec![Message::user("start"), Message::assistant(&"A".repeat(400)), Message::user(&"B".repeat(400)), Message::assistant(&"C".repeat(400))];
    let ran = run(Some("now finish"), &mut provider, Options { messages, max_tokens: Some(300), ..Options::default() });
    assert_eq!((ran.status, provider.apart, provider.asked), (Status::Completed, 1, 1));
    assert_eq!((ran.input_tokens, ran.output_tokens), (2, 2));
}

// executor: consecutive calls to tools that may run together run at once; one that may not runs alone, after them.
#[test]
fn calls_that_may_run_together_run_at_once_and_one_that_may_not_runs_alone_in_order() {
    let order = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let slow = |name: &'static str, order: std::sync::Arc<std::sync::Mutex<Vec<String>>>| {
        tool(name, move |input, _| {
            std::thread::sleep(Duration::from_millis(300));
            order.lock().unwrap().push(format!("{name}:{}", input["n"]));
            Ok(format!("{name} done"))
        })
    };
    let mut alone = slow("alone", order.clone());
    alone.concurrent = false;
    let calls_made = json!([
        {"type": "tool_use", "id": "a", "name": "together", "input": {"n": 1}},
        {"type": "tool_use", "id": "b", "name": "together", "input": {"n": 2}},
        {"type": "tool_use", "id": "c", "name": "alone", "input": {"n": 3}},
    ]);
    let mut provider = scripted(vec![calls(calls_made), text("done")]);
    let started = Instant::now();
    let ran = run(Some("go"), &mut provider, Options { tools: vec![slow("together", order.clone()), alone], tool_concurrency: Some(4), ..Options::default() });
    let took = started.elapsed();
    // Two together, then one alone: about two waits, not three.
    assert!(took >= Duration::from_millis(600) && took < Duration::from_millis(850), "{took:?}");
    assert_eq!(order.lock().unwrap().last().unwrap(), "alone:3");
    let ids: Vec<&Value> = ran.messages[2].content.as_array().unwrap().iter().map(|b| &b["tool_use_id"]).collect();
    assert_eq!(ids, [&json!("a"), &json!("b"), &json!("c")]);
}

// retry_test.exs: "a raising on_chunk is logged and the full text is kept".
#[test]
fn a_panicking_on_chunk_is_said_and_the_full_text_is_kept() {
    let mut provider = scripted(vec![text("Hello")]);
    let ran = run(Some("go"), &mut provider, Options { on_chunk: Some(Box::new(|chunk: &str| if chunk == "l" { panic!("bad callback") })), ..Options::default() });
    assert_eq!((ran.status, ran.text.as_deref()), (Status::Completed, Some("Hello")));
}

fn recording() -> (std::rc::Rc<std::cell::RefCell<Vec<Value>>>, OnEvent) {
    let seen = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let kept = seen.clone();
    (seen, Box::new(move |envelope: &Value| kept.borrow_mut().push(envelope.clone())))
}

// streaming_test.exs: "text deltas share a correlation id and carry increasing seq numbers".
#[test]
fn text_deltas_share_a_correlation_id_and_carry_increasing_seq_numbers() {
    let (seen, on_event) = recording();
    let ran = run(Some("Hello"), &mut scripted(vec![text("Hi")]), Options { on_chunk: Some(Box::new(|_: &str| {})), on_event: Some(on_event), ..Options::default() });
    assert_eq!(ran.status, Status::Completed);
    let seen = seen.borrow();
    assert_eq!((&seen[0]["v"], &seen[0]["event"], &seen[0]["payload"], &seen[0]["turn"]), (&json!(1), &json!("text_delta"), &json!("H"), &json!(1)));
    assert_eq!((&seen[1]["event"], &seen[1]["payload"]), (&json!("text_delta"), &json!("i")));
    assert_eq!(seen[0]["correlation_id"], seen[1]["correlation_id"]);
    assert!(seen[1]["seq"].as_u64() > seen[0]["seq"].as_u64() && seen[0]["ts_ms"].as_u64().unwrap() > 0);
}

// streaming_test.exs: "tool_start and tool_end envelopes bracket a tool call"; events_test.exs: a caller's id is used.
#[test]
fn tool_start_and_tool_end_envelopes_bracket_a_tool_call() {
    let (seen, on_event) = recording();
    let echo = tool("echo", |input, _| Ok(format!("Echo: {}", input["text"].as_str().unwrap_or(""))));
    let mut provider = scripted(vec![calls(json!([{"type": "tool_use", "id": "tool_1", "name": "echo", "input": {"text": "world"}}])), text("Tool said: Echo: world")]);
    let ran = run(Some("Echo world"), &mut provider, Options { tools: vec![echo], on_event: Some(on_event), correlation_id: Some("req-42".into()), ..Options::default() });
    assert_eq!(ran.status, Status::Completed);
    let seen = seen.borrow();
    // Not streaming: no text deltas, only the call's two envelopes.
    assert_eq!(seen.len(), 2, "{seen:?}");
    let (start, end) = (&seen[0], &seen[1]);
    assert_eq!((&start["event"], &start["correlation_id"]), (&json!("tool_start"), &json!("req-42")));
    assert_eq!(start["payload"], json!({"id": "tool_1", "name": "echo", "input": {"text": "world"}}));
    assert_eq!((&end["event"], &end["correlation_id"], &end["payload"]["id"], &end["payload"]["error"]), (&json!("tool_end"), &json!("req-42"), &json!("tool_1"), &Value::Null));
    assert!(end["payload"]["duration_ms"].is_u64() && end["payload"]["start_event_seq"] == start["seq"] && end["seq"].as_u64() > start["seq"].as_u64());
}
