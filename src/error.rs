//! A provider failure with enough structure for the loop to act on it: retry,
//! wait, or compact and try again. Ported from `Alloy.Provider.Error`.

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    RateLimited,
    Overloaded,
    ServerError,
    Timeout,
    Network,
    MalformedReply,
    SessionUncertain,
    ContextOverflow,
    Quota,
    Auth,
    InvalidRequest,
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    /// None for a plain message from a provider that says nothing more: read as Alloy reads a string error.
    pub kind: Option<Kind>,
    pub message: String,
    pub status: Option<u16>,
    /// The API's own label (`rate_limit_error`, ...).
    pub r#type: Option<String>,
    pub code: Option<String>,
    pub retry_after_ms: Option<u64>,
}

const OVERFLOW: [&str; 6] = [
    "prompt is too long",
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "exceeds the maximum number of tokens",
    "maximum prompt length",
];

const QUOTA: [&str; 4] = ["insufficient_quota", "billing_hard_limit_reached", "credit_balance_exhausted", "subscription_sharing_usage_limit_exceeded"];

// A string error's prefixes that mean it may pass, as `Alloy.Provider.Retry.retryable?/1` reads them.
const RETRYABLE_PREFIXES: [&str; 13] = [
    "HTTP 408:", "HTTP 429:", "HTTP 500:", "HTTP 502:", "HTTP 503:", "HTTP 504:", "rate_limit_error:", "rate_limit_exceeded:", "overloaded_error:",
    "server_error:", "RESOURCE_EXHAUSTED:", "INTERNAL:", "UNAVAILABLE:",
];

impl Error {
    pub fn new(kind: Kind, message: impl Into<String>) -> Error {
        Error { kind: Some(kind), message: message.into(), status: None, r#type: None, code: None, retry_after_ms: None }
    }

    /// Whether the loop should ask again.
    pub fn retryable(&self) -> bool {
        use Kind::*;
        match self.kind {
            Some(kind) => matches!(kind, RateLimited | Overloaded | ServerError | Timeout | Network | MalformedReply),
            None if RETRYABLE_PREFIXES.iter().any(|p| self.message.starts_with(p)) => true,
            None => match self.message.strip_prefix("HTTP request failed: ") {
                Some(rest) => ["econnrefused", "closed", "timeout", "unprocessed"].iter().any(|w| rest.contains(w)),
                None => false,
            },
        }
    }

    /// Whether the provider refused the request as too long for the model.
    pub fn overflow(&self) -> bool {
        match self.kind {
            Some(kind) => kind == Kind::ContextOverflow,
            None => overflow_text(&self.message),
        }
    }

    /// From an HTTP response that failed: Anthropic's, OpenAI's and Gemini's error bodies are read.
    pub fn from_response(status: u16, retry_after_ms: Option<u64>, body: &str) -> Error {
        let (r#type, code, message) = fields(body);
        Error { kind: Some(classify(Some(status), &r#type, &code, &message)), message, status: Some(status), r#type, code, retry_after_ms }
    }

    /// From an error reported inside a successful response.
    pub fn from_body(body: &str) -> Error {
        let (r#type, code, message) = fields(body);
        Error { kind: Some(classify(None, &r#type, &code, &message)), message, status: None, r#type, code, retry_after_ms: None }
    }
}

/// Whether a plain error message says the prompt was too long.
pub fn overflow_text(text: &str) -> bool {
    overflow(&None, text)
}

fn overflow(code: &Option<String>, message: &str) -> bool {
    let text = format!("{} {message}", code.as_deref().unwrap_or("")).to_lowercase();
    OVERFLOW.iter().any(|phrase| text.contains(phrase))
}

fn label(value: &Value) -> Option<String> {
    value.as_str().filter(|s| !s.is_empty()).map(str::to_string)
}

fn fields(body: &str) -> (Option<String>, Option<String>, String) {
    match serde_json::from_str::<Value>(body) {
        Ok(decoded) => decoded_fields(&decoded),
        Err(_) => (None, None, body.to_string()),
    }
}

fn decoded_fields(decoded: &Value) -> (Option<String>, Option<String>, String) {
    match (decoded, &decoded["error"]) {
        // `error["type"] || error["status"]`: only a null or false type falls through to the status.
        (_, error @ Value::Object(_)) => (
            label(if matches!(error["type"], Value::Null | Value::Bool(false)) { &error["status"] } else { &error["type"] }),
            label(&error["code"]),
            label(&error["message"]).unwrap_or(error.to_string()),
        ),
        (_, Value::String(error)) => (None, None, error.clone()),
        (Value::Array(list), _) if !list.is_empty() => decoded_fields(&list[0]),
        (Value::String(text), _) => (None, None, text.clone()),
        _ => (None, None, decoded.to_string()),
    }
}

fn classify(status: Option<u16>, r#type: &Option<String>, code: &Option<String>, message: &str) -> Kind {
    let quota = |label: &Option<String>| label.as_deref().is_some_and(|l| QUOTA.contains(&l) || l.ends_with("_spend_limit_exceeded"));
    if status != Some(429) && overflow(code, message) {
        return Kind::ContextOverflow;
    }
    if quota(r#type) || quota(code) {
        return Kind::Quota;
    }
    by_label(code.as_deref()).or(by_label(r#type.as_deref())).unwrap_or(match status {
        Some(429) => Kind::RateLimited,
        Some(529) => Kind::Overloaded,
        Some(408 | 504) => Kind::Timeout,
        Some(500..=599) => Kind::ServerError,
        Some(401 | 403) => Kind::Auth,
        Some(400..=499) => Kind::InvalidRequest,
        _ => Kind::Unknown,
    })
}

fn by_label(label: Option<&str>) -> Option<Kind> {
    Some(match label? {
        "rate_limit_error" | "rate_limit_exceeded" | "slow_down" | "RESOURCE_EXHAUSTED" => Kind::RateLimited,
        "overloaded_error" | "server_is_overloaded" | "service_unavailable_error" | "UNAVAILABLE" => Kind::Overloaded,
        "timeout_error" | "DEADLINE_EXCEEDED" => Kind::Timeout,
        "api_error" | "server_error" | "INTERNAL" => Kind::ServerError,
        "authentication_error" | "permission_error" | "UNAUTHENTICATED" | "PERMISSION_DENIED" => Kind::Auth,
        _ => return None,
    })
}

/// `Retry-After-Ms`, else `Retry-After` in seconds or as an HTTP date.
pub fn retry_after_ms(retry_after_ms: Option<&str>, retry_after: Option<&str>) -> Option<u64> {
    match (retry_after_ms, retry_after) {
        (Some(ms), _) => duration(ms, 1.0),
        (None, Some(value)) => duration(value, 1000.0).or_else(|| http_date(value.trim())),
        _ => None,
    }
}

// The whole text must be a number as `Float.parse/1` reads one: Rust's parser also takes `.5`, `5.`, `inf` and `NaN`.
fn duration(value: &str, scale: f64) -> Option<u64> {
    let value = value.trim();
    let mantissa = value.split(['e', 'E']).next().unwrap_or_default();
    let mantissa = mantissa.strip_prefix(['+', '-']).unwrap_or(mantissa);
    let whole = mantissa.split('.').all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()));
    if !whole {
        return None;
    }
    value.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0).map(|n| (n * scale).round() as u64)
}

fn digits(text: &str, len: usize) -> Option<i64> {
    (text.len() == len && text.bytes().all(|b| b.is_ascii_digit())).then(|| text.parse().ok())?
}

// `Sun, 06 Nov 1994 08:49:37 GMT`, as milliseconds from now; none when it is not one or names no real time.
fn http_date(value: &str) -> Option<u64> {
    let parts: Vec<&str> = value.split(' ').collect();
    let ["Mon," | "Tue," | "Wed," | "Thu," | "Fri," | "Sat," | "Sun,", day, month, year, time, "GMT"] = parts[..] else { return None };
    let month = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"].iter().position(|m| *m == month)? as i64 + 1;
    let (day, year) = (digits(day, 2)?, digits(year, 4)?);
    let hms: Vec<i64> = time.split(':').map(|n| digits(n, 2)).collect::<Option<_>>()?;
    let [h, m, s] = hms[..] else { return None };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let month_days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month as usize - 1];
    // `DateTime.from_iso8601/1` refuses these, so Alloy reads no wait from them.
    if !(1..=month_days).contains(&day) || h > 23 || m > 59 || s > 59 {
        return None;
    }
    // Days from the civil date (Howard Hinnant's algorithm).
    let (y, mo) = if month <= 2 { (year - 1, month + 9) } else { (year, month - 3) };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * mo + 2) / 5 + day - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    let at = (days * 86_400 + h * 3600 + m * 60 + s) * 1000;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_millis() as i64;
    Some((at - now).max(0) as u64)
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (&self.r#type, self.status) {
            (Some(t), _) => write!(f, "{t}: {}", self.message),
            (None, Some(status)) => write!(f, "HTTP {status}: {}", self.message),
            _ => write!(f, "{}", self.message),
        }
    }
}

impl From<String> for Error {
    fn from(message: String) -> Error {
        Error { kind: None, message, status: None, r#type: None, code: None, retry_after_ms: None }
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Error {
        Error::from(message.to_string())
    }
}
