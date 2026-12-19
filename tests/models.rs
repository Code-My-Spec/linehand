//! Ported from Alloy's test/alloy/model_metadata_test.exs.

use linehand::models::{context_window, context_window_with, override_window, Override, Suffix, DEFAULT_WINDOW};

fn assert_windows(models: &str, expected: Option<u64>) {
    for model in models.split_whitespace() {
        assert_eq!(context_window(model), expected, "{model}");
    }
}

fn limit(name: &str, limit: u64) -> Override<'_> {
    Override { name, limit, suffixes: None }
}

// context_window/1 family rows

#[test]
fn claude_models_with_a_1m_window() {
    assert_windows(
        "claude-fable-5-1 claude-fable-5 claude-mythos-5-1 claude-mythos-5 claude-mythos-preview
         claude-opus-5-5 claude-opus-5 claude-opus-4-8 claude-opus-4-7 claude-opus-4-6
         claude-sonnet-5-5 claude-sonnet-5 claude-sonnet-4-6 claude-haiku-5-5",
        Some(1_000_000),
    );
}

#[test]
fn claude_4_5_models_keep_a_200k_window_with_or_without_their_snapshot_date() {
    assert_windows(
        "claude-opus-4-5 claude-opus-4-5-20251101 claude-sonnet-4-5 claude-sonnet-4-5-20250929
         claude-haiku-4-5 claude-haiku-4-5-20251001",
        Some(200_000),
    );
}

#[test]
fn openai_1_05m_window_models_are_capped_at_their_922k_maximum_input() {
    assert_windows(
        "gpt-6-astra gpt-6-sol gpt-6-luna gpt-6.1-sol gpt-5.6-sol gpt-5.6-terra gpt-5.6-luna
         gpt-5.5 gpt-5.5-2026-04-23 gpt-5.5-pro gpt-5.5-pro-2026-04-23
         gpt-5.4 gpt-5.4-2026-03-05 gpt-5.4-pro gpt-5.4-pro-2026-03-05",
        Some(922_000),
    );
}

#[test]
fn openai_400k_window_models_are_capped_at_their_272k_maximum_input() {
    assert_windows(
        "gpt-5 gpt-5-2025-08-07 gpt-5-mini gpt-5-mini-2025-08-07 gpt-5-nano gpt-5-nano-2025-08-07
         gpt-5.1 gpt-5.1-2025-11-13 gpt-5.2 gpt-5.2-2025-12-11 gpt-5.2-pro gpt-5.2-pro-2025-12-11
         gpt-5.3-codex gpt-5.4-mini gpt-5.4-mini-2026-03-17 gpt-5.4-nano gpt-5.4-nano-2026-03-17
         gpt-5.6-cyber",
        Some(272_000),
    );
}

#[test]
fn gemini_2_5_and_3_x_text_models() {
    assert_windows(
        "gemini-3.8-flash gemini-3.7-flash gemini-3.6-flash gemini-3.5-flash gemini-3.5-flash-lite
         gemini-3.1-flash-lite gemini-3.1-pro-preview gemini-3.1-pro-preview-customtools
         gemini-3-flash-preview gemini-2.5-pro gemini-2.5-flash gemini-2.5-flash-lite
         gemini-flash-latest",
        Some(1_048_576),
    );
}

#[test]
fn grok_4_3_and_the_4_20_family_including_date_stamped_ids_and_aliases() {
    assert_windows(
        "grok-4.3 grok-4.3-latest grok-4.20 grok-4.20-0309-reasoning grok-4.20-0309-non-reasoning
         grok-4.20-multi-agent-0309 grok-4.20-multi-agent grok-4.20-reasoning-latest",
        Some(1_000_000),
    );
}

#[test]
fn grok_4_5_to_4_7() {
    assert_windows("grok-4.7 grok-4.6 grok-4.5 grok-4.5-latest grok-build-latest", Some(500_000));
}

#[test]
fn grok_build() {
    assert_eq!(context_window("grok-build-0.1"), Some(256_000));
}

// context_window/1 unknown and retired ids

#[test]
fn returns_none_for_unknown_models() {
    assert_eq!(context_window("unknown-model"), None);
}

#[test]
fn retired_ids_do_not_match_so_they_fall_back_to_the_default_window() {
    assert_windows(
        "grok-4 grok-4-0709 grok-4-fast-reasoning grok-4-fast-non-reasoning
         grok-4-1-fast-reasoning grok-4-1-fast-non-reasoning grok-4.1-fast grok-4.1-fast-reasoning
         grok-code-fast-1 grok-3 grok-3-mini
         gemini-3-pro-preview gemini-3-pro-preview-11-2025 gemini-3.1-flash-lite-preview
         gemini-2.5-flash-preview-09-2025 gemini-2.0-flash
         gpt-5-codex gpt-5.1-codex gpt-5.1-codex-max gpt-5.2-codex gpt-5-chat-latest
         gpt-5.1-chat-latest gpt-5.4-cyber
         claude-opus-4-1-20250805 claude-opus-4-20250514 claude-sonnet-4-20250514
         claude-3-7-sonnet-20250219",
        None,
    );
}

#[test]
fn long_tail_openai_compatible_models_are_no_longer_listed() {
    assert_windows("kimi-k2.5 kimi-k2.6 qwen3-max qwen3-coder-plus glm-4.6 mistral-large-2512 gemma-4-31b-it", None);
}

#[test]
fn family_rows_do_not_match_lookalike_ids() {
    assert_windows(
        "claude-opus-4-9 claude-opus-5-6 claude-fable-5-1-20260901 gpt-5-pro gpt-5.4-mini-pro
         gpt-6-astra-mini gemini-3.8-flash-tts gemini-3.1-flash-image grok-4.8 grok-build-0.2",
        None,
    );
}

// context_window/2

#[test]
fn falls_back_to_the_catalog_when_no_override_matches() {
    assert_eq!(context_window_with("gpt-5.5", &[limit("acme", 1)]), Some(922_000));
}

#[test]
fn overrides_win_over_the_catalog() {
    assert_eq!(context_window_with("claude-opus-4-8", &[limit("claude-opus-4-8", 1)]), Some(1));
}

#[test]
fn allows_exact_match_overrides_for_custom_models() {
    let overrides = [limit("acme-reasoner", 512_000)];
    assert_eq!(context_window_with("acme-reasoner", &overrides), Some(512_000));
    assert_eq!(context_window_with("acme-reasoner-2026-03-05", &overrides), None);
}

#[test]
fn a_limit_only_override_on_a_known_model_also_covers_its_dated_snapshots() {
    assert_eq!(context_window_with("gpt-5.4-2026-03-05", &[limit("gpt-5.4", 900_000)]), Some(900_000));
    assert_eq!(context_window_with("claude-haiku-4-5-20251001", &[limit("claude-haiku-4-5", 150_000)]), Some(150_000));
    assert_eq!(context_window_with("grok-4.20-0309-reasoning", &[limit("grok-4.20", 600_000)]), Some(600_000));
}

#[test]
fn a_limit_only_override_does_not_spread_to_sibling_models() {
    let overrides = [limit("gpt-5", 100_000), limit("claude-sonnet-5", 100_000)];
    assert_eq!(context_window_with("gpt-5-mini", &overrides), Some(272_000));
    assert_eq!(context_window_with("gpt-5.4", &overrides), Some(922_000));
    assert_eq!(context_window_with("claude-sonnet-5-5", &overrides), Some(1_000_000));
}

// `~r/^-\d{4}\.\d{2}$/`
fn year_dot_month(suffix: &str) -> bool {
    let b = suffix.as_bytes();
    b.len() == 8 && b[0] == b'-' && b[5] == b'.' && [1, 2, 3, 4, 6, 7].iter().all(|&i| b[i].is_ascii_digit())
}

#[test]
fn accepts_custom_suffix_patterns_for_unknown_families() {
    let suffixes = [Suffix::Exact(""), Suffix::Matches(year_dot_month)];
    let overrides = [Override { name: "acme-reasoner", limit: 640_000, suffixes: Some(&suffixes) }];
    assert_eq!(context_window_with("acme-reasoner", &overrides), Some(640_000));
    assert_eq!(context_window_with("acme-reasoner-2026.03", &overrides), Some(640_000));
    assert_eq!(context_window_with("acme-reasoner-mini", &overrides), None);
}

#[test]
fn custom_suffix_patterns_replace_the_dated_snapshot_default_for_known_models() {
    let overrides = [Override { name: "gpt-5", limit: 100_000, suffixes: Some(&[Suffix::Exact("-mini")]) }];
    assert_eq!(context_window_with("gpt-5-mini", &overrides), Some(100_000));
    assert_eq!(context_window_with("gpt-5", &overrides), Some(272_000));
    assert_eq!(context_window_with("gpt-5-2025-08-07", &overrides), Some(272_000));
}

#[test]
fn ignores_a_zero_limit() {
    assert_eq!(context_window_with("acme-zero", &[limit("acme-zero", 0)]), None);
}

// override_window/2

#[test]
fn override_window_consults_only_the_overrides() {
    assert_eq!(override_window("gpt-5", &[]), None);
    assert_eq!(override_window("gpt-5", &[limit("gpt-5", 123_456)]), Some(123_456));
    assert_eq!(override_window("gpt-5-2025-08-07", &[limit("gpt-5", 123_456)]), Some(123_456));
    assert_eq!(override_window("acme", &[limit("acme", 7)]), Some(7));
}

#[test]
fn default_context_window_is_200k() {
    assert_eq!(DEFAULT_WINDOW, 200_000);
    assert_eq!(linehand::models::window("unknown-model"), 200_000);
}
