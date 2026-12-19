//! Alloy's own tests of its core tools (test/alloy/tool_test.exs and
//! test/alloy/tool/core/*_test.exs), for what oracle/scenarios.json does not
//! already hold the port to. Each names the Elixir test it ports.

use linehand::*;
use serde_json::{json, Value};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};
use std::{env, fs};

fn call(tool: Tool, input: Value, ctx: &Context) -> Result<String, String> {
    (tool.execute)(&input, ctx)
}

// A fresh directory, by its real path: macOS puts temp dirs under /var, a symlink to /private/var.
fn tmp(name: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!("linehand-tools-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir.canonicalize().unwrap()
}

fn at(dir: &Path, path: &str) -> String {
    dir.join(path).to_string_lossy().into_owned()
}

fn in_dir(dir: &Path) -> Context {
    Context { working_directory: Some(dir.to_path_buf()), ..Default::default() }
}

// A read of a missing file names the path it resolved to.
fn resolved(file: &str, ctx: &Context) -> String {
    let message = call(tools::read(), json!({"file_path": file}), ctx).unwrap_err();
    message.strip_prefix("File does not exist or is not a readable file: ").unwrap_or(&message).to_string()
}

// tool_test.exs:66, :73, :78, :83, :89, :100
#[test]
fn paths_resolve_as_alloy_resolves_them() {
    let other = Context { working_directory: Some("/other".into()), ..Default::default() };
    assert_eq!(resolved("/linehand-none/test.txt", &Context::default()), "/linehand-none/test.txt");
    assert_eq!(resolved("/linehand-none/test.txt", &other), "/linehand-none/test.txt");
    let project = Context { working_directory: Some("/project".into()), ..Default::default() };
    assert_eq!(resolved("mix.exs", &project), "/project/mix.exs");
    assert_eq!(resolved("lib/alloy.ex", &project), "/project/lib/alloy.ex");
    let lib = Context { working_directory: Some("/project/lib".into()), ..Default::default() };
    assert_eq!(resolved("../other/file.ex", &lib), "/project/other/file.ex");
    let cwd = env::current_dir().unwrap();
    assert_eq!(resolved("linehand-none.exs", &Context::default()), at(&cwd, "linehand-none.exs"));
}

// Path.expand/2: a leading `~` is home, in the path and in the working directory.
#[test]
fn a_leading_tilde_is_the_home_directory() {
    let home = PathBuf::from(env::var("HOME").unwrap());
    let other = Context { working_directory: Some("/other".into()), ..Default::default() };
    assert_eq!(resolved("~/linehand-none.txt", &other), at(&home, "linehand-none.txt"));
    assert_eq!(resolved("~/a/../linehand-none.txt", &other), at(&home, "linehand-none.txt"));
    assert_eq!(resolved("~linehand/x", &other), "/other/~linehand/x");
    let tilde = Context { working_directory: Some("~/linehand-none".into()), ..Default::default() };
    assert_eq!(resolved("a", &tilde), at(&home, "linehand-none/a"));
}

// The setup of tool_test.exs:106: <tmp>/project is allowed, <tmp>/project-secrets is not.
fn allowed(name: &str) -> (PathBuf, PathBuf, PathBuf, Context) {
    let tmp = tmp(name);
    let (project, secrets) = (tmp.join("project"), tmp.join("project-secrets"));
    fs::create_dir_all(project.join("lib")).unwrap();
    fs::create_dir_all(&secrets).unwrap();
    fs::write(project.join("lib/app.ex"), "app").unwrap();
    fs::write(secrets.join("key.txt"), "SECRET").unwrap();
    let ctx = Context { allowed_paths: Some(vec![project.clone()]), ..in_dir(&project) };
    (tmp, project, secrets, ctx)
}

fn read(file: &str, ctx: &Context) -> Result<String, String> {
    call(tools::read(), json!({"file_path": file}), ctx)
}

fn write(file: &str, ctx: &Context) -> Result<String, String> {
    call(tools::write(), json!({"file_path": file, "content": "x"}), ctx)
}

fn outside(result: Result<String, String>) -> bool {
    result.is_err_and(|message| message.contains("outside allowed directories"))
}

// tool_test.exs:125
#[test]
fn allowed_paths_admit_the_root_and_what_is_inside() {
    let (_, project, _, ctx) = allowed("inside");
    assert!(read(&at(&project, "lib/app.ex"), &ctx).unwrap().contains("app"));
    let root = project.to_string_lossy();
    assert_eq!(read(&root, &ctx).unwrap_err(), format!("File does not exist or is not a readable file: {root}"));
}

// tool_test.exs:132, read_test.exs:122
#[test]
fn allowed_paths_refuse_a_sibling_sharing_the_prefix() {
    let (_, project, secrets, ctx) = allowed("sibling");
    let key = at(&secrets, "key.txt");
    assert_eq!(read(&key, &ctx).unwrap_err(), format!("Path {key} is outside allowed directories"));
    fs::write(project.join("ok.txt"), "fine\n").unwrap();
    assert!(read("ok.txt", &ctx).unwrap().contains("fine"));
}

// tool_test.exs:140, :145
#[test]
fn allowed_paths_hold_relative_paths_and_dot_dot() {
    let (_, project, _, ctx) = allowed("dotdot");
    assert!(read("lib/app.ex", &ctx).is_ok());
    assert!(outside(read("../project-secrets/key.txt", &ctx)));
    assert!(outside(read(&at(&project, "../project-secrets/key.txt"), &ctx)));
    assert!(outside(read(&at(&project, "lib/../../"), &ctx)));
    assert!(read(&at(&project, "lib/../lib/app.ex"), &ctx).unwrap().contains("app"));
}

// tool_test.exs:155, write_test.exs:73
#[test]
fn allowed_paths_admit_a_new_file_inside_and_refuse_one_outside() {
    let (tmp, project, _, ctx) = allowed("new");
    let written = write("new/dir/file.ex", &ctx).unwrap();
    assert_eq!(written, format!("Successfully wrote to {}", at(&project, "new/dir/file.ex")));
    assert_eq!(fs::read_to_string(project.join("new/dir/file.ex")).unwrap(), "x");
    assert!(outside(write("../project-secrets/new.txt", &ctx)));
    assert!(outside(write("../project-evil/file.txt", &ctx)));
    assert!(!tmp.join("project-evil").exists());
}

// tool_test.exs:165
#[test]
fn allowed_paths_refuse_a_symlink_that_points_outside() {
    let (_, project, secrets, ctx) = allowed("escape");
    symlink(&secrets, project.join("escape")).unwrap();
    symlink(secrets.join("key.txt"), project.join("key_link")).unwrap();
    symlink(secrets.join("missing.txt"), project.join("dangling")).unwrap();
    assert!(outside(read("escape/key.txt", &ctx)));
    assert!(outside(read("key_link", &ctx)));
    assert!(outside(write("dangling", &ctx)));
    assert!(!secrets.join("missing.txt").exists());
}

// tool_test.exs:179
#[test]
fn allowed_paths_give_the_real_path_that_was_checked() {
    let (_, project, _, ctx) = allowed("real");
    symlink("lib/app.ex", project.join("alias.ex")).unwrap();
    assert_eq!(write("alias.ex", &ctx).unwrap(), format!("Successfully wrote to {}", at(&project, "lib/app.ex")));
    assert!(project.join("alias.ex").is_symlink());
}

// tool_test.exs:188
#[test]
fn an_allowed_root_reached_through_a_symlink_still_matches() {
    let (tmp, project, _, _) = allowed("rootlink");
    let link = tmp.join("project_link");
    symlink(&project, &link).unwrap();
    let ctx = Context { allowed_paths: Some(vec![link.clone()]), ..Default::default() };
    let written = write(&at(&link, "lib/app.ex"), &ctx).unwrap();
    assert_eq!(written, format!("Successfully wrote to {}", at(&project, "lib/app.ex")));
}

// tool_test.exs:200
#[test]
fn a_symlink_loop_is_an_error_not_an_infinite_loop() {
    let (_, project, _, ctx) = allowed("loop");
    symlink("loop", project.join("loop")).unwrap();
    symlink("b", project.join("a")).unwrap();
    symlink("a", project.join("b")).unwrap();
    let looped = at(&project, "loop");
    assert_eq!(
        read("loop", &ctx).unwrap_err(),
        format!("Path {looped} cannot be resolved: too many levels of symbolic links")
    );
    assert!(read("a/x", &ctx).unwrap_err().contains("symbolic links"));
}

// tool_test.exs:211
#[test]
fn allowing_the_root_allows_every_absolute_path() {
    let (_, _, secrets, _) = allowed("slash");
    let ctx = Context { allowed_paths: Some(vec!["/".into()]), ..Default::default() };
    assert_eq!(read(&at(&secrets, "key.txt"), &ctx).unwrap(), "     1\tSECRET\n");
}

// The edit tool is held to them too.
#[test]
fn allowed_paths_hold_the_edit_tool() {
    let (_, _, secrets, ctx) = allowed("edit");
    let edit = json!({"file_path": "../project-secrets/key.txt", "old_string": "SECRET", "new_string": "x"});
    assert!(outside(call(tools::edit(), edit, &ctx)));
    assert_eq!(fs::read_to_string(secrets.join("key.txt")).unwrap(), "SECRET");
}

// read_test.exs:95
#[test]
fn read_gives_valid_utf8_for_text_that_is_not() {
    let dir = tmp("latin1");
    fs::write(dir.join("mixed.bin"), b"\x89PNG\r\n\x1a\xff\xfe\ncaf\xe9\n").unwrap();
    let result = read(&at(&dir, "mixed.bin"), &Context::default()).unwrap();
    assert_eq!(result, "     1\t\u{fffd}PNG\n     2\t\u{1a}\u{fffd}\u{fffd}\n     3\tcaf\u{fffd}\n");
}

// read_test.exs:104
#[test]
fn an_unreadable_file_is_an_error() {
    let dir = tmp("unreadable");
    let file = dir.join("secret.txt");
    fs::write(&file, "hidden\n").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o000)).unwrap();
    let result = read(&file.to_string_lossy(), &Context::default());
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(result.unwrap_err(), format!("Cannot read {}: permission denied", file.display()));
}

// read_test.exs:114
#[test]
fn a_nul_after_the_first_8kb_is_not_binary() {
    let dir = tmp("late-nul");
    fs::write(dir.join("late.txt"), format!("{}\n\0\n", "a".repeat(8_192))).unwrap();
    let result = call(tools::read(), json!({"file_path": at(&dir, "late.txt"), "limit": 1}), &Context::default());
    assert!(result.unwrap().starts_with("     1\taaaa"));
}

// read_test.exs:140, the values the oracle does not try
#[test]
fn offset_and_limit_must_be_positive_integers() {
    let dir = tmp("params");
    let file = at(&dir, "params.txt");
    fs::write(&file, "1\n2\n3\n").unwrap();
    for (name, bad) in [("offset", json!(-2)), ("offset", json!("2")), ("limit", json!(0)), ("limit", json!(-1)), ("limit", json!(1.5))] {
        let message = call(tools::read(), json!({"file_path": file, name: bad}), &Context::default()).unwrap_err();
        assert_eq!(message, format!("{name} must be an integer >= 1 (lines are numbered from 1), got: {bad}"));
    }
}

// read_test.exs:190
#[test]
fn read_stops_at_a_whole_line_before_the_size_limit() {
    let dir = tmp("wide");
    let line = "x".repeat(99);
    fs::write(dir.join("wide.txt"), vec![line.as_str(); 1_500].join("\n")).unwrap();
    let result = read(&at(&dir, "wide.txt"), &Context::default()).unwrap();
    assert!(result.chars().count() <= 50_000);
    let hint = result.rsplit_once("\n[Showing lines 1-").unwrap().1;
    let (last, rest) = hint.split_once(" of 1500. Use offset=").unwrap();
    let next = rest.strip_suffix(" to continue.]").unwrap();
    assert_eq!(next.parse::<usize>().unwrap(), last.parse::<usize>().unwrap() + 1);
    assert!(result.contains(&format!("{last}\t{line}\n\n[Showing")));
}

// read_test.exs:228
#[test]
fn read_of_an_absolute_path_ignores_the_working_directory() {
    let dir = tmp("read-abs");
    fs::write(dir.join("abs.txt"), "absolute\n").unwrap();
    let other = Context { working_directory: Some("/some/other/dir".into()), ..Default::default() };
    assert_eq!(read(&at(&dir, "abs.txt"), &other).unwrap(), "     1\tabsolute\n");
}

// read_test.exs:238
#[test]
fn read_pages_deep_into_a_long_file() {
    let dir = tmp("large");
    let lines: Vec<String> = (1..=10_000).map(|n| format!("line {n}")).collect();
    fs::write(dir.join("large.txt"), lines.join("\n")).unwrap();
    let input = json!({"file_path": at(&dir, "large.txt"), "offset": 9_998, "limit": 3});
    let result = call(tools::read(), input, &Context::default()).unwrap();
    assert_eq!(result, "  9998\tline 9998\n  9999\tline 9999\n 10000\tline 10000\n");
}

// write_test.exs:61
#[test]
fn write_of_an_absolute_path_ignores_the_working_directory() {
    let dir = tmp("write-abs");
    let other = Context { working_directory: Some("/some/other".into()), ..Default::default() };
    let file = at(&dir, "abs.txt");
    assert_eq!(write(&file, &other).unwrap(), format!("Successfully wrote to {file}"));
    assert_eq!(fs::read_to_string(&file).unwrap(), "x");
}

// write_test.exs:92
#[test]
fn a_parent_that_cannot_be_created_is_an_error() {
    let dir = tmp("locked");
    let locked = dir.join("locked");
    fs::create_dir(&locked).unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
    let result = write(&at(&locked, "subdir/file.txt"), &Context::default());
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(result.unwrap_err(), "Cannot create directory: :eacces");
}

// Alloy edits a file's bytes, so text that is not UTF-8 is edited, not refused.
#[test]
fn edit_changes_a_file_that_is_not_utf8() {
    let dir = tmp("edit-latin1");
    let file = at(&dir, "latin1.txt");
    fs::write(&file, b"caf\xe9 au lait\r\ncaf\xe9\r\n").unwrap();
    let input = json!({"file_path": file, "old_string": "au lait\ncaf", "new_string": "noir\nth"});
    assert_eq!(call(tools::edit(), input, &Context::default()).unwrap(), format!("Successfully edited {file}"));
    assert_eq!(fs::read(&file).unwrap(), b"caf\xe9 noir\r\nth\xe9\r\n");
    // Matches do not overlap, as Alloy counts them.
    fs::write(&file, "aaaa").unwrap();
    let ambiguous = call(tools::edit(), json!({"file_path": file, "old_string": "aa", "new_string": "b"}), &Context::default());
    assert_eq!(ambiguous.unwrap_err(), "old_string appears 2 times (ambiguous). Use replace_all: true to replace all occurrences.");
}

fn bash(command: &str, timeout: u64, ctx: &Context) -> Result<String, String> {
    call(tools::bash(), json!({"command": command, "timeout": timeout}), ctx)
}

// bash_test.exs:85
#[test]
fn a_timeout_kills_the_command() {
    let dir = tmp("bash-timeout");
    let result = bash(&format!("sleep 1; touch {}", at(&dir, "marker")), 200, &in_dir(&dir));
    assert!(result.unwrap_err().contains("timed out"));
    sleep(Duration::from_millis(1_500));
    assert!(!dir.join("marker").exists());
}

// bash_test.exs:99
#[test]
fn a_timeout_kills_background_children_too() {
    let dir = tmp("bash-bg");
    let result = bash(&format!("(sleep 1; touch {}) & sleep 5", at(&dir, "bg_marker")), 200, &in_dir(&dir));
    assert!(result.is_err());
    sleep(Duration::from_millis(1_500));
    assert!(!dir.join("bg_marker").exists());
}

const ORPHAN: &str = "LINEHAND_TOOLS_ORPHAN_DIR";

// Not a test of its own: the child process `the_command_dies_with_the_process_that_ran_it` kills.
#[test]
fn runs_bash_until_killed() {
    let Ok(dir) = env::var(ORPHAN) else { return };
    let _ = bash("touch started; sleep 1; touch marker", 10_000, &in_dir(Path::new(&dir)));
}

// bash_test.exs:112
#[test]
fn the_command_dies_with_the_process_that_ran_it() {
    let dir = tmp("bash-orphan");
    let mut caller = Command::new(env::current_exe().unwrap())
        .args(["runs_bash_until_killed", "--exact", "--test-threads=1"])
        .env(ORPHAN, &dir)
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let started = Instant::now();
    while !dir.join("started").exists() && started.elapsed() < Duration::from_secs(5) {
        sleep(Duration::from_millis(10));
    }
    assert!(dir.join("started").exists(), "the command never started");
    caller.kill().unwrap(); // SIGKILL: nothing in the caller gets to clean up
    caller.wait().unwrap();
    sleep(Duration::from_millis(1_500));
    assert!(!dir.join("marker").exists());
}

// bash_test.exs:133
#[test]
fn a_command_that_floods_output_still_times_out_and_is_killed() {
    let dir = tmp("bash-flood");
    let tag = format!("linehand-flood-{}", std::process::id());
    let started = Instant::now();
    let result = bash(&format!("yes {tag}"), 300, &in_dir(&dir));
    assert!(result.unwrap_err().contains("timed out after 300ms"));
    assert!(started.elapsed() < Duration::from_secs(2));
    sleep(Duration::from_millis(200));
    let found = Command::new("pgrep").args(["-f", &tag]).output().unwrap();
    assert_eq!((found.stdout.as_slice(), found.status.code()), (&b""[..], Some(1)));
}

// bash_test.exs:165
#[test]
fn a_missing_working_directory_is_an_error() {
    let missing = tmp("bash-missing").join("nope");
    let result = bash("pwd", 10_000, &in_dir(&missing));
    assert_eq!(result.unwrap_err(), format!("Working directory does not exist: {}", missing.display()));
}

// bash_test.exs:172
#[test]
fn bash_honors_an_explicit_timeout_above_the_default() {
    let dir = tmp("bash-long");
    assert!(bash("sleep 11", 12_000, &in_dir(&dir)).unwrap().ends_with("exit code: 0"));
}

// bash_test.exs:182
#[test]
fn bash_runs_in_bash_not_sh() {
    let dir = tmp("bash-zero");
    let result = bash("echo $0", 10_000, &in_dir(&dir)).unwrap();
    assert!(result.lines().next().unwrap().ends_with("/bash"), "{result}");
}

// bash_test.exs:193
#[test]
fn bash_runs_in_this_process_directory_by_default() {
    let result = bash("pwd -P", 10_000, &Context::default()).unwrap();
    let cwd = env::current_dir().unwrap().canonicalize().unwrap();
    assert_eq!(result, format!("{}\n\nexit code: 0", cwd.display()));
}

static UNIQUE: AtomicUsize = AtomicUsize::new(0);

// Unique names: the environment is the whole test process's.
fn variables() -> (String, String, String) {
    let n = format!("{}_{}", std::process::id(), UNIQUE.fetch_add(1, Ordering::Relaxed));
    let names = (format!("LINEHAND_TEST_{n}_API_KEY"), format!("linehand_test_{n}_token"), format!("LINEHAND_TEST_{n}_PLAIN"));
    env::set_var(&names.0, "sk-secret");
    env::set_var(&names.1, "tok-secret");
    env::set_var(&names.2, "visible");
    names
}

fn printenv(names: [&str; 3], ctx: &Context) -> String {
    let command: Vec<String> = names.iter().map(|name| format!(r#"echo "{name}=${{{name}-unset}}""#)).collect();
    bash(&command.join("; "), 10_000, ctx).unwrap()
}

// bash_test.exs:212
#[test]
fn secret_looking_variables_are_not_inherited() {
    let (secret, token, plain) = variables();
    let out = printenv([&secret, &token, &plain], &Context::default());
    assert_eq!(out, format!("{secret}=unset\n{token}=unset\n{plain}=visible\n\nexit code: 0"));
}

// bash_test.exs:221
#[test]
fn bash_env_sets_or_removes_variables() {
    let (secret, token, plain) = variables();
    let mut ctx = Context::default();
    ctx.bash_env.insert(secret.clone(), Some("granted".into()));
    ctx.bash_env.insert(plain.clone(), None);
    let out = printenv([&secret, &token, &plain], &ctx);
    assert_eq!(out, format!("{secret}=granted\n{token}=unset\n{plain}=unset\n\nexit code: 0"));
}

// bash_test.exs:239
#[test]
fn bash_keeps_the_head_and_the_tail() {
    let dir = tmp("bash-seq");
    let result = bash("seq 1 100000; echo THE_REAL_TAIL; exit 3", 10_000, &in_dir(&dir)).unwrap();
    assert!(result.starts_with("1\n2\n3\n"));
    assert!(result.contains("bytes of output truncated"));
    assert!(result.ends_with("100000\nTHE_REAL_TAIL\n\nexit code: 3"));
    assert!(result.chars().count() <= 30_000);
}

// bash_test.exs:273, through bash itself: the port has no custom executor.
#[test]
fn multibyte_output_is_only_marked_truncated_when_something_was_cut() {
    let dir = tmp("bash-multibyte");
    let short = bash("printf 'é%.0s' {1..10000}", 10_000, &in_dir(&dir)).unwrap();
    assert_eq!(short, format!("{}\nexit code: 0", "é".repeat(10_000)));
    let long = bash("printf 'é%.0s' {1..20001}", 10_000, &in_dir(&dir)).unwrap();
    assert!(long.contains("truncated"));
    assert!(long.chars().count() < 20_001);
    // One byte ahead puts the head's 8,000-byte cut inside an é, which becomes U+FFFD.
    let cut = bash("printf x; printf 'é%.0s' {1..20001}", 10_000, &in_dir(&dir)).unwrap();
    assert!(cut.starts_with(&format!("x{}\u{fffd}\n\n[... ", "é".repeat(3_999))), "{}", &cut[..40]);
}

// bash_test.exs:302, without the memory sampling
#[test]
fn huge_output_is_capped() {
    let dir = tmp("bash-huge");
    let result = bash("head -c 67108864 /dev/zero | tr '\\0' a", 50_000, &in_dir(&dir)).unwrap();
    assert!(result.contains("truncated"));
    assert!(result.chars().count() <= 30_000);
}

fn executor(run: impl Fn(&str, &Path) -> (String, i32) + Send + Sync + 'static) -> Context {
    Context { bash_executor: Some(std::sync::Arc::new(run)), ..Default::default() }
}

// bash_test.exs:151
#[test]
fn the_model_timeout_is_clamped_to_bash_max_timeout() {
    let dir = tmp("bash-max");
    let ctx = Context { bash_max_timeout: Some(200), ..in_dir(&dir) };
    let started = Instant::now();
    assert!(bash("sleep 5", 600_000, &ctx).unwrap_err().starts_with("Command timed out after 200ms. "));
    assert!(started.elapsed() < Duration::from_secs(2));
}

// bash.ex normalize_timeout/2: no timeout, or a bad one, is the default under the ceiling.
#[test]
fn a_missing_timeout_is_the_default_under_the_ceiling() {
    let ctx = Context { bash_max_timeout: Some(100), ..executor(|_, _| {
        sleep(Duration::from_millis(1_000));
        (String::new(), 0)
    }) };
    for input in [json!({"command": "x"}), json!({"command": "x", "timeout": 0}), json!({"command": "x", "timeout": "5"})] {
        assert_eq!(call(tools::bash(), input, &ctx).unwrap_err(), "Command timed out after 100ms.");
    }
}

// bash_test.exs:230
#[test]
fn bash_env_inherit_passes_the_whole_environment() {
    let (secret, token, plain) = variables();
    let mut ctx = Context { bash_env_inherit: true, ..Default::default() };
    ctx.bash_env.insert(plain.clone(), None);
    let out = printenv([&secret, &token, &plain], &ctx);
    assert_eq!(out, format!("{secret}=sk-secret\n{token}=tok-secret\n{plain}=visible\n\nexit code: 0"));
}

// bash_test.exs:252
#[test]
fn the_loop_does_not_truncate_bash_output_a_second_time() {
    let call = json!({"type": "tool_use", "id": "b", "name": "bash", "input": {"command": "x"}});
    let reply = |stop: &str, content: Vec<Value>| {
        Ok(Response { stop_reason: stop.into(), messages: vec![Message::assistant_blocks(content)], ..Default::default() })
    };
    let mut provider = Scripted(vec![reply("tool_use", vec![call]), reply("end_turn", vec![json!({"type": "text", "text": "ok"})])].into());
    let ctx = executor(|_, _| (format!("{}THE_REAL_TAIL", "a".repeat(39_000)), 1));
    let run = run(Some("go"), &mut provider, Options { tools: vec![tools::bash()], context: ctx, ..Default::default() });
    let out = run.messages.iter().find_map(|m| m.content[0]["content"].as_str().filter(|_| m.content[0]["type"] == "tool_result"));
    let out = out.unwrap();
    assert_eq!(out.matches("truncated").count(), 1);
    assert!(out.ends_with("THE_REAL_TAIL\nexit code: 1"));
}

// bash_test.exs:273
#[test]
fn executor_multibyte_output_is_only_marked_truncated_when_something_was_cut() {
    let short = "é".repeat(10_000);
    let ctx = executor(move |_, _| ("é".repeat(10_000), 0));
    assert_eq!(bash("x", 10_000, &ctx).unwrap(), format!("{short}\nexit code: 0"));
    let result = bash("x", 10_000, &executor(|_, _| ("é".repeat(20_001), 0))).unwrap();
    assert!(result.contains("truncated"));
    assert!(result.chars().count() < 20_001);
}

// bash_test.exs:344
#[test]
fn a_custom_executor_runs_the_command() {
    assert_eq!(bash("echo hello", 10_000, &executor(|_, _| ("custom output".into(), 0))).unwrap(), "custom output\nexit code: 0");
}

// bash_test.exs:357, and with no working directory (Alloy's nil)
#[test]
fn a_custom_executor_is_given_the_command_and_the_working_directory() {
    let dir = tmp("bash-executor");
    let echo = |command: &str, dir: &Path| (format!("{command}|{}", dir.display()), 0);
    let ctx = Context { working_directory: Some(dir.clone()), ..executor(echo) };
    assert_eq!(bash("echo test", 10_000, &ctx).unwrap(), format!("echo test|{}\nexit code: 0", dir.display()));
    assert_eq!(bash("echo test", 10_000, &executor(echo)).unwrap(), "echo test|\nexit code: 0");
}

// bash_test.exs:373
#[test]
fn a_custom_executor_past_the_timeout_is_an_error() {
    let ctx = executor(|_, _| {
        sleep(Duration::from_millis(5_000));
        ("never returned".into(), 0)
    });
    let started = Instant::now();
    assert_eq!(bash("anything", 100, &ctx).unwrap_err(), "Command timed out after 100ms.");
    assert!(started.elapsed() < Duration::from_secs(1));
}

// bash_test.exs:388
#[test]
fn custom_executor_output_is_capped() {
    let result = bash("anything", 10_000, &executor(|_, _| ("x".repeat(40_000), 0))).unwrap();
    assert!(result.chars().count() <= 31_000);
    assert!(result.contains("truncated"));
}

// A raise in Alloy's executor is a crash; a panic is Rust's raise.
#[test]
fn a_custom_executor_that_panics_crashed() {
    let result = bash("anything", 10_000, &executor(|_, _| panic!("boom")));
    assert_eq!(result.unwrap_err(), r#"Executor crashed: {%RuntimeError{message: "boom"}, []}"#);
}
