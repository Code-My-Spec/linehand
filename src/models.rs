//! How many input tokens each model takes: the window compaction works to.
//! Ported from `Alloy.ModelMetadata`, its families matched by hand.

/// The window of a model the catalog does not know.
pub const DEFAULT_WINDOW: u64 = 200_000;

fn dated(name: &str, digits: &[usize]) -> bool {
    // A suffix of `-` then groups of digits joined by `-`: `-20251001`, `-2025-08-07`.
    let Some(rest) = name.strip_prefix('-') else { return false };
    let groups: Vec<&str> = rest.split('-').collect();
    groups.len() == digits.len() && groups.iter().zip(digits).all(|(g, n)| g.len() == *n && g.bytes().all(|b| b.is_ascii_digit()))
}

// The name without an optional dated suffix, when it has one of `digits`' shape.
fn undated(name: &str, base: &str, digits: &[usize]) -> bool {
    name == base || name.strip_prefix(base).is_some_and(|suffix| dated(suffix, digits))
}

/// The known window of a model; none for a model the catalog does not know (it gets `DEFAULT_WINDOW`).
pub fn context_window(model: &str) -> Option<u64> {
    const CLAUDE_1M: [&str; 14] = [
        "opus-4-6", "opus-4-7", "opus-4-8", "opus-5", "opus-5-5", "sonnet-4-6", "sonnet-5", "sonnet-5-5", "haiku-5-5", "fable-5", "fable-5-1", "mythos-5",
        "mythos-5-1", "mythos-preview",
    ];
    const GPT_922K: [&str; 11] = ["6-astra", "6-sol", "6-luna", "6.1-sol", "5.6-sol", "5.6-terra", "5.6-luna", "5.4", "5.5", "5.4-pro", "5.5-pro"];
    const GPT_272K: [&str; 10] = ["5", "5-mini", "5-nano", "5.1", "5.2", "5.2-pro", "5.3-codex", "5.4-mini", "5.4-nano", "5.6-cyber"];
    const GEMINI: [&str; 13] = [
        "2.5-pro", "2.5-flash", "2.5-flash-lite", "3-flash-preview", "3.1-pro-preview", "3.1-pro-preview-customtools", "3.1-flash-lite", "3.5-flash-lite",
        "3.5-flash", "3.6-flash", "3.7-flash", "3.8-flash", "flash-latest",
    ];
    if let Some(claude) = model.strip_prefix("claude-") {
        if CLAUDE_1M.contains(&claude) {
            return Some(1_000_000);
        }
        if ["opus-4-5", "sonnet-4-5", "haiku-4-5"].iter().any(|base| undated(claude, base, &[8])) {
            return Some(200_000);
        }
    }
    if let Some(gpt) = model.strip_prefix("gpt-") {
        if GPT_922K.iter().any(|base| undated(gpt, base, &[4, 2, 2])) {
            return Some(922_000);
        }
        if GPT_272K.iter().any(|base| undated(gpt, base, &[4, 2, 2])) {
            return Some(272_000);
        }
    }
    if model.strip_prefix("gemini-").is_some_and(|g| GEMINI.contains(&g)) {
        return Some(1_048_576);
    }
    if let Some(grok) = model.strip_prefix("grok-") {
        let tail_ok = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if ["4.3", "4.3-latest", "4.20"].contains(&grok) || grok.strip_prefix("4.20-").is_some_and(tail_ok) {
            return Some(1_000_000);
        }
        if ["4.5", "4.6", "4.7", "4.5-latest", "4.6-latest", "4.7-latest", "build-latest"].contains(&grok) {
            return Some(500_000);
        }
        if grok == "build-0.1" {
            return Some(256_000);
        }
    }
    None
}

/// The window compaction works to for `model`: the catalog's, else the default.
pub fn window(model: &str) -> u64 {
    context_window(model).unwrap_or(DEFAULT_WINDOW)
}

/// What may follow an override's name in a model id: an exact text, or a test standing in for Alloy's regex.
#[derive(Clone, Copy, Debug)]
pub enum Suffix<'a> {
    Exact(&'a str),
    Matches(fn(&str) -> bool),
}

/// One `:model_metadata_overrides` entry. `suffixes: None` is the limit-only form.
#[derive(Clone, Copy, Debug)]
pub struct Override<'a> {
    pub name: &'a str,
    pub limit: u64,
    pub suffixes: Option<&'a [Suffix<'a>]>,
}

// Vendors stamp snapshots after the name: -20251001, -2025-08-07, -0309-reasoning.
fn snapshot(suffix: &str) -> bool {
    suffix.strip_prefix('-').is_some_and(|rest| rest.len() >= 4 && rest.bytes().take(4).all(|b| b.is_ascii_digit()))
}

/// The window `overrides` alone give `model`: the first entry that matches.
pub fn override_window(model: &str, overrides: &[Override]) -> Option<u64> {
    overrides.iter().find_map(|o| {
        // A limit-only override on a model the catalog knows also covers its snapshots; on an unknown one it is exact.
        let known = [Suffix::Exact(""), Suffix::Matches(snapshot)];
        let suffixes = o.suffixes.unwrap_or(if context_window(o.name).is_some() { &known } else { &known[..1] });
        let suffix = model.strip_prefix(o.name)?;
        let hit = suffixes.iter().any(|s| match s {
            Suffix::Exact(text) => *text == suffix,
            Suffix::Matches(test) => test(suffix),
        });
        (o.limit > 0 && hit).then_some(o.limit)
    })
}

/// `context_window/2`: overrides win over the catalog.
pub fn context_window_with(model: &str, overrides: &[Override]) -> Option<u64> {
    override_window(model, overrides).or_else(|| context_window(model))
}
