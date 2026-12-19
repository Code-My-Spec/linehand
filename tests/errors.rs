//! Ported from Alloy's test/alloy/provider/error_test.exs and the `retryable?/1` blocks of retry_test.exs.

use linehand::error::retry_after_ms;
use linehand::{Error, Kind};
use serde_json::{json, Value};

fn anthropic(r#type: &str, message: &str) -> String {
    json!({"type": "error", "error": {"type": r#type, "message": message}}).to_string()
}

fn openai(r#type: &str, code: &str, message: &str) -> String {
    json!({"error": {"type": r#type, "code": code, "message": message}}).to_string()
}

fn gemini_value(code: u16, status: &str, message: &str) -> Value {
    json!({"error": {"code": code, "status": status, "message": message}})
}

fn gemini(code: u16, status: &str, message: &str) -> String {
    gemini_value(code, status, message).to_string()
}

// from_response/3 classification

#[test]
fn anthropic_rate_limit_overload_server_and_timeout_errors_are_retryable() {
    for (status, r#type, kind) in [
        (429, "rate_limit_error", Kind::RateLimited),
        (529, "overloaded_error", Kind::Overloaded),
        (500, "api_error", Kind::ServerError),
        (504, "timeout_error", Kind::Timeout),
    ] {
        let error = Error::from_response(status, None, &anthropic(r#type, "msg"));
        assert_eq!(error.kind, Some(kind));
        assert!(error.retryable());
        assert_eq!(error.to_string(), format!("{type}: msg"));
    }
}

#[test]
fn openai_503_overloaded_and_429_slow_down_are_retryable() {
    let overloaded = Error::from_response(503, None, &openai("service_unavailable_error", "server_is_overloaded", "busy"));
    let slow_down = Error::from_response(429, None, &openai("rate_limit_error", "slow_down", "slow"));
    assert_eq!(overloaded.kind, Some(Kind::Overloaded));
    assert_eq!(slow_down.kind, Some(Kind::RateLimited));
    assert!(overloaded.retryable() && slow_down.retryable());
}

#[test]
fn quota_and_spend_limit_429s_are_not_retried() {
    for code in ["insufficient_quota", "project_spend_limit_exceeded", "credit_balance_exhausted", "subscription_sharing_usage_limit_exceeded"] {
        let error = Error::from_response(429, None, &openai("rate_limit_error", code, "pay up"));
        assert_eq!(error.kind, Some(Kind::Quota));
        assert!(!error.retryable());
    }
}

#[test]
fn context_overflow_is_detected_across_providers() {
    let cases = [
        (400, anthropic("invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum")),
        (400, openai("invalid_request_error", "context_length_exceeded", "Your input exceeds the context window of this model.")),
        (400, gemini(400, "INVALID_ARGUMENT", "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).")),
        (400, json!({"error": {"message": "This model's maximum prompt length is 131072 but the request contains 140000 tokens."}}).to_string()),
    ];
    for (status, body) in cases {
        let error = Error::from_response(status, None, &body);
        assert_eq!(error.kind, Some(Kind::ContextOverflow), "not detected: {body}");
        assert!(!error.retryable());
    }
}

#[test]
fn a_429_that_mentions_tokens_is_a_rate_limit_not_an_overflow() {
    let body = openai("tokens", "rate_limit_exceeded", "Request too large: context window tokens per min");
    assert_eq!(Error::from_response(429, None, &body).kind, Some(Kind::RateLimited));
}

#[test]
fn gemini_status_labels_classify_and_keep_the_legacy_message_shape() {
    let error = Error::from_response(429, None, &gemini(429, "RESOURCE_EXHAUSTED", "quota"));
    assert_eq!(error.kind, Some(Kind::RateLimited));
    assert_eq!(error.code, None);
    assert_eq!(error.to_string(), "RESOURCE_EXHAUSTED: quota");
}

#[test]
fn list_wrapped_error_bodies_are_read() {
    let body = Value::Array(vec![gemini_value(400, "INVALID_ARGUMENT", "bad")]).to_string();
    let error = Error::from_response(400, None, &body);
    assert_eq!(error.kind, Some(Kind::InvalidRequest));
    assert_eq!(error.r#type.as_deref(), Some("INVALID_ARGUMENT"));
}

#[test]
fn auth_failures_and_unknown_bodies_fall_back_to_the_http_status() {
    assert_eq!(Error::from_response(401, None, "nope").kind, Some(Kind::Auth));

    let error = Error::from_response(502, None, "<html>Bad Gateway</html>");
    assert_eq!(error.kind, Some(Kind::ServerError));
    assert_eq!(error.to_string(), "HTTP 502: <html>Bad Gateway</html>");
}

#[test]
fn json_string_bodies_are_decoded() {
    let error = Error::from_response(429, None, &anthropic("rate_limit_error", "slow down"));
    assert_eq!(error.kind, Some(Kind::RateLimited));
    assert_eq!(error.r#type.as_deref(), Some("rate_limit_error"));
}

// retry-after: Rust's from_response takes the wait already read, so these go through `error::retry_after_ms`
// with the two header values (ureq's lookup is already case-insensitive, which the tuple-list test covers in Elixir).

#[test]
fn reads_retry_after_seconds() {
    let error = Error::from_response(429, retry_after_ms(None, Some("2")), "");
    assert_eq!(error.retry_after_ms, Some(2_000));
}

#[test]
fn prefers_retry_after_ms() {
    assert_eq!(retry_after_ms(Some("1500"), Some("9")), Some(1_500));
}

// `%a, %d %b %Y %H:%M:%S GMT` for a Unix time in seconds, without a date crate.
fn http_date(unix: i64) -> String {
    let (days, secs) = (unix.div_euclid(86_400), unix.rem_euclid(86_400));
    let weekday = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"][days.rem_euclid(7) as usize];
    // Civil date from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let name = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][month as usize - 1];
    format!("{weekday}, {day:02} {name} {year} {:02}:{:02}:{:02} GMT", secs / 3600, secs % 3600 / 60, secs % 60)
}

#[test]
fn reads_future_http_dates_and_clamps_past_dates_to_zero() {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let wait = retry_after_ms(None, Some(&http_date(now + 60))).unwrap();
    assert!((58_000..=60_000).contains(&wait), "{wait}");

    assert_eq!(retry_after_ms(None, Some("Wed, 21 Oct 2015 07:28:00 GMT")), Some(0));
}

#[test]
fn ignores_invalid_durations_and_dates() {
    for value in [
        "garbage",
        "-1",
        "1 second",
        "Wed, 99 Oct 2026 07:28:00 GMT",
        "Wed, 29 Feb 2025 07:28:00 GMT",
        "Wed, 01 Oct 2026 24:28:00 GMT",
        "Wed, 01 Oct 2026 07:28:00 UTC",
        "Wed, 01 Oct 2026 07:28:00 GMT\nextra",
    ] {
        assert_eq!(retry_after_ms(None, Some(value)), None, "{value:?}");
    }
}

// from_body/1

#[test]
fn classifies_in_band_errors_by_code_and_type_without_an_http_status() {
    let error = Error::from_body(&json!({"error": {"code": "server_error", "message": "Model failed"}}).to_string());
    assert_eq!(error.kind, Some(Kind::ServerError));
    assert_eq!(error.status, None);
    assert_eq!(error.code.as_deref(), Some("server_error"));
    assert!(error.retryable());
    assert_eq!(error.to_string(), "Model failed");

    assert_eq!(Error::from_body(&anthropic("overloaded_error", "Overloaded")).kind, Some(Kind::Overloaded));
    assert_eq!(Error::from_body(&openai("invalid_request_error", "context_length_exceeded", "long")).kind, Some(Kind::ContextOverflow));
    assert_eq!(Error::from_body(&json!({"error": {"code": "invalid_prompt"}}).to_string()).kind, Some(Kind::Unknown));
}

#[test]
fn interpolates_like_the_string_errors_it_replaces() {
    let error = Error::from_response(429, None, &anthropic("rate_limit_error", "slow"));
    assert_eq!(format!("failed: {error}"), "failed: rate_limit_error: slow");
}

// retryable?/1 with Alloy.Provider.Error

#[test]
fn retries_transient_kinds() {
    for kind in [Kind::RateLimited, Kind::Overloaded, Kind::ServerError, Kind::Timeout, Kind::Network, Kind::MalformedReply] {
        assert!(Error::new(kind, "x").retryable(), "{kind:?}");
    }
}

#[test]
fn does_not_retry_quota_auth_overflow_or_invalid_requests() {
    for kind in [Kind::Quota, Kind::Auth, Kind::ContextOverflow, Kind::InvalidRequest, Kind::Unknown] {
        assert!(!Error::new(kind, "x").retryable(), "{kind:?}");
    }
}

// retryable?/1 on the string errors custom providers return

#[test]
fn string_errors_that_are_retryable() {
    for message in [
        "HTTP 408: Request Timeout",
        "HTTP 429: Too Many Requests",
        "HTTP 500: Internal Server Error",
        "HTTP 502: Bad Gateway",
        "HTTP 503: Service Unavailable",
        "HTTP 504: Gateway Timeout",
        "rate_limit_error: rate limited",
        "rate_limit_exceeded: quota exceeded",
        "overloaded_error: model overloaded",
        "server_error: internal error",
        "RESOURCE_EXHAUSTED: quota exceeded",
        "INTERNAL: server error",
        "UNAVAILABLE: service down",
        "HTTP request failed: econnrefused",
        "HTTP request failed: closed",
        "HTTP request failed: timeout",
        "HTTP request failed: unprocessed",
    ] {
        assert!(Error::from(message).retryable(), "{message}");
    }
}

#[test]
fn string_errors_that_are_not_retryable() {
    for message in ["HTTP 400: Bad Request", "HTTP 401: Unauthorized", "unknown error"] {
        assert!(!Error::from(message).retryable(), "{message}");
    }
}
