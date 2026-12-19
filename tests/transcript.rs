//! Tool calls and their results checked and repaired: Alloy's transcript_test.exs, ported.

use linehand::transcript::{repair, validate};
use linehand::Message;
use serde_json::{json, Value};

fn calls(ids: &[Value]) -> Message {
    Message::assistant_blocks(ids.iter().map(|id| json!({"type": "tool_use", "id": id, "name": "read", "input": {}})).collect())
}

fn results(ids: &[Value]) -> Message {
    Message::tool_results(ids.iter().map(|id| json!({"type": "tool_result", "tool_use_id": id, "content": "ok"})).collect())
}

fn kinds(issues: &[linehand::transcript::Issue]) -> Vec<&str> {
    issues.iter().map(|i| i.kind).collect()
}

#[test]
fn empty_and_ordinary_transcripts_are_unchanged() {
    for messages in [vec![], vec![Message::user("hello"), Message::assistant("hi")]] {
        assert_eq!(validate(&messages), Ok(()));
        assert_eq!(repair(&messages), Ok(messages));
    }
}

#[test]
fn partial_batches_retain_existing_results_and_repair_at_end() {
    let first = results(&[json!("a")]);
    let repaired = repair(&[calls(&[json!("a"), json!("b")]), first.clone()]).unwrap();
    assert_eq!(repaired.len(), 3);
    assert_eq!(repaired[1], first);
    let block = &repaired[2].content[0];
    assert_eq!((&block["tool_use_id"], &block["is_error"]), (&json!("b"), &json!(true)));
    assert_eq!(block["content"], "Interrupted: no tool result was recorded; execution outcome is unknown.");
}

#[test]
fn results_can_arrive_in_separate_messages_and_out_of_call_order() {
    let messages = vec![calls(&[json!("a"), json!("b")]), results(&[json!("b")]), results(&[json!("a")])];
    assert_eq!(validate(&messages), Ok(()));
    assert_eq!(repair(&messages), Ok(messages));
}

#[test]
fn missing_outcomes_precede_subsequent_messages_and_repair_is_idempotent() {
    let assistant = calls(&[json!("a")]);
    for next in [Message::assistant("next"), Message::user("continue")] {
        let messages = vec![assistant.clone(), next.clone()];
        let issues = validate(&messages).unwrap_err();
        assert_eq!((kinds(&issues), &issues[0].id), (vec!["missing_result"], &json!("a")));
        let repaired = repair(&messages).unwrap();
        assert_eq!((&repaired[0], &repaired[2]), (&assistant, &next));
        assert_eq!(repaired[1].role, "user");
        assert_eq!((&repaired[1].content[0]["tool_use_id"], &repaired[1].content[0]["is_error"]), (&json!("a"), &json!(true)));
        assert_eq!(validate(&repaired), Ok(()));
        assert_eq!(repair(&repaired), Ok(repaired));
    }
}

#[test]
fn mixed_result_and_user_content_places_missing_outcomes_before_user_text() {
    let message = Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "a", "content": "ok"}), json!({"type": "text", "text": "continue"})]);
    let repaired = repair(&[calls(&[json!("a"), json!("b")]), message]).unwrap();
    let content = repaired[1].content.as_array().unwrap();
    assert_eq!((&content[0]["tool_use_id"], &content[1]["tool_use_id"], &content[1]["is_error"], &content[2]["text"]), (&json!("a"), &json!("b"), &json!(true), &json!("continue")));
    assert_eq!(validate(&[calls(&[json!("a"), json!("b")]), repaired[1].clone()]), Ok(()));
}

#[test]
fn ambiguous_outcomes_are_rejected_rather_than_dropped_or_reassigned() {
    let a = json!("a");
    for (messages, kind) in [
        (vec![results(std::slice::from_ref(&a))], "orphan_result"),
        (vec![calls(&[a.clone(), a.clone()]), results(std::slice::from_ref(&a))], "duplicate_call"),
        (vec![calls(std::slice::from_ref(&a)), results(&[a.clone(), a.clone()])], "duplicate_result"),
        (vec![calls(&[Value::Null])], "invalid_call"),
        (vec![results(&[Value::Null])], "invalid_result"),
        (vec![Message::assistant_blocks(results(std::slice::from_ref(&a)).content.as_array().unwrap().clone())], "wrong_role"),
        (vec![Message::tool_results(calls(std::slice::from_ref(&a)).content.as_array().unwrap().clone())], "wrong_role"),
    ] {
        let issues = repair(&messages).unwrap_err();
        assert!(kinds(&issues).contains(&kind), "{kind} not in {issues:?}");
    }
}

#[test]
fn mixed_messages_preserve_order_and_reject_results_placed_after_user_text() {
    let valid = Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "a", "content": "ok"}), json!({"type": "text", "text": "next"})]);
    let messages = vec![calls(&[json!("a")]), valid.clone()];
    assert_eq!(repair(&messages), Ok(messages));
    let mut misplaced = valid;
    misplaced.content.as_array_mut().unwrap().reverse();
    assert_eq!(kinds(&repair(&[calls(&[json!("a")]), misplaced]).unwrap_err()), ["misplaced_result"]);
}

#[test]
fn call_ids_may_be_reused_in_later_rounds_without_cross_round_matching() {
    let messages = vec![calls(&[json!("a")]), results(&[json!("a")]), calls(&[json!("a")])];
    let issues = validate(&messages).unwrap_err();
    assert_eq!((kinds(&issues), &issues[0].id), (vec!["missing_result"], &json!("a")));
    assert_eq!(validate(&repair(&messages).unwrap()), Ok(()));
}

#[test]
fn restored_blocks_are_paired_and_server_tools_remain_untouched() {
    let messages = vec![
        Message::assistant_blocks(vec![
            json!({"type": "tool_use", "id": "a", "name": "read"}),
            json!({"type": "server_tool_use", "id": "server", "name": "search"}),
            json!({"type": "text", "text": "looking"}),
        ]),
        Message::tool_results(vec![json!({"type": "tool_result", "tool_use_id": "a", "content": "ok"})]),
    ];
    assert_eq!(validate(&messages), Ok(()));
    assert_eq!(repair(&messages), Ok(messages));
}
