//! Alloy's core tools: read, edit, write and bash. Each message a model is
//! shown is Alloy's, word for word.
// shortcut: unix only (process groups, `bash`); Alloy's Windows paths are not ported.

use crate::{Context, Tool};
use serde_json::{json, Value};
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use std::{env, fs, io, thread};

pub fn read() -> Tool {
    let schema = json!({
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to the file to read"},
            "offset": {"type": "integer", "description": "Line number to start reading from (1-based, default 1)"},
            "limit": {"type": "integer", "description": "Maximum number of lines to return (default 2000)"}
        },
        "required": ["file_path"]
    });
    let mut tool = Tool::new("read", "Read a file from the filesystem. Returns contents with line numbers.", schema, read_file);
    tool.max_result_chars = Some(50_000);
    tool
}

pub fn edit() -> Tool {
    let schema = json!({
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to the file to edit"},
            "old_string": {"type": "string", "description": "The text to find and replace"},
            "new_string": {"type": "string", "description": "The replacement text"},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences (default: false)", "default": false}
        },
        "required": ["file_path", "old_string", "new_string"]
    });
    // Each of edit, write and bash runs alone: a later call must see what it did.
    let mut tool = Tool::new("edit", "Search and replace text in a file.", schema, edit_file);
    tool.concurrent = false;
    tool
}

pub fn write() -> Tool {
    let schema = json!({
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to the file to write"},
            "content": {"type": "string", "description": "Content to write to the file"}
        },
        "required": ["file_path", "content"]
    });
    let mut tool = Tool::new("write", "Write content to a file. Creates parent directories if needed.", schema, write_file);
    tool.concurrent = false;
    tool
}

pub fn bash() -> Tool {
    let schema = json!({
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute"},
            "timeout": {
                "type": "integer",
                "description": "Timeout in milliseconds (default: 10000, maximum: 600000)",
                "default": 10000
            }
        },
        "required": ["command"]
    });
    let mut tool = Tool::new("bash", "Execute a shell command and return its output.", schema, run_bash);
    tool.max_result_chars = Some(30_000);
    tool.concurrent = false;
    tool
}

// Where a file tool's `file_path` points, as `Alloy.Tool.resolve_path/2`
// gives it: expanded against the working directory and, when
// `allowed_paths` is set, every symlink followed and the real path checked.
fn resolve(input: &Value, ctx: &Context) -> Result<String, String> {
    let file = input["file_path"].as_str().ok_or("file_path must be a string.")?;
    let cwd = env::current_dir().unwrap_or_default();
    let base = match &ctx.working_directory {
        Some(dir) => PathBuf::from(expand(&dir.to_string_lossy(), &cwd)),
        None => cwd.clone(),
    };
    let expanded = expand(file, &base);
    let Some(roots) = &ctx.allowed_paths else { return Ok(expanded) };
    let real = real_path(&expanded)?;
    let inside = |root: &PathBuf| match real_path(&expand(&root.to_string_lossy(), &cwd)) {
        Ok(root) => real == root || real.starts_with(&format!("{}/", root.trim_end_matches('/'))),
        Err(_) => false,
    };
    match roots.iter().any(inside) {
        true => Ok(real),
        false => Err(format!("Path {expanded} is outside allowed directories")),
    }
}

// Elixir's `Path.expand/2`: a leading `~` is the home directory, the rest
// is joined to `base` and tidied, with no symlink followed.
fn expand(path: &str, base: &Path) -> String {
    let home = env::var("HOME").ok().filter(|_| path == "~" || path.starts_with("~/"));
    let path = home.map_or(path.to_string(), |home| format!("{home}{}", &path[1..]));
    let mut tidy = PathBuf::new();
    for part in base.join(path).components() {
        match part {
            Component::ParentDir => {
                tidy.pop();
            }
            Component::CurDir => {}
            other => tidy.push(other),
        }
    }
    tidy.to_string_lossy().into_owned()
}

// Linux's MAXSYMLINKS; a path needing more hops is a loop.
const MAX_SYMLINK_HOPS: usize = 40;

fn segments(path: &Path) -> Vec<String> {
    let name = |part: Component| match part {
        Component::CurDir => ".".to_string(),
        Component::ParentDir => "..".to_string(),
        other => other.as_os_str().to_string_lossy().into_owned(),
    };
    path.components().filter(|part| !matches!(part, Component::RootDir | Component::Prefix(_))).map(name).collect()
}

// Walks the path one component at a time from the root, following symlinks
// and applying ".." to the real directory reached so far (as the kernel
// does), so the result names the file the OS would open. Components that do
// not exist yet (a file about to be written) are taken as they are.
fn real_path(path: &str) -> Result<String, String> {
    let mut pending: Vec<String> = segments(Path::new(path)).into_iter().rev().collect();
    let (mut real, mut hops) = ("/".to_string(), 0);
    loop {
        if hops > MAX_SYMLINK_HOPS {
            return Err(format!("Path {path} cannot be resolved: too many levels of symbolic links"));
        }
        let Some(segment) = pending.pop() else { return Ok(real) };
        match segment.as_str() {
            "." => {}
            ".." => real = Path::new(&real).parent().map_or("/".into(), |up| up.to_string_lossy().into_owned()),
            _ => {
                let candidate = Path::new(&real).join(&segment).to_string_lossy().into_owned();
                match fs::read_link(&candidate) {
                    Ok(target) => {
                        hops += 1;
                        if target.is_absolute() {
                            real = "/".into();
                        }
                        pending.extend(segments(&target).into_iter().rev());
                    }
                    Err(_) => real = candidate,
                }
            }
        }
    }
}

// The name Erlang gives a file error, which is what Alloy's messages carry.
fn posix(error: &io::Error) -> String {
    match error.kind() {
        io::ErrorKind::NotFound => "enoent".into(),
        io::ErrorKind::PermissionDenied => "eacces".into(),
        io::ErrorKind::IsADirectory => "eisdir".into(),
        io::ErrorKind::NotADirectory => "enotdir".into(),
        io::ErrorKind::AlreadyExists => "eexist".into(),
        _ => error.to_string(),
    }
}

// Erlang's `:file.format_error/1`, which read's message carries.
fn described(error: &io::Error) -> String {
    match error.kind() {
        io::ErrorKind::NotFound => "no such file or directory".into(),
        io::ErrorKind::PermissionDenied => "permission denied".into(),
        io::ErrorKind::IsADirectory => "illegal operation on a directory".into(),
        _ => posix(error),
    }
}

fn positive(value: &Value, name: &str, default: usize) -> Result<usize, String> {
    match (value, value.as_i64()) {
        (Value::Null, _) => Ok(default),
        (_, Some(n)) if n >= 1 && !value.is_f64() => Ok(n as usize),
        _ => Err(format!("{name} must be an integer >= 1 (lines are numbered from 1), got: {value}")),
    }
}

fn width(number: usize) -> usize {
    number.to_string().len().max(6)
}

fn read_file(input: &Value, ctx: &Context) -> Result<String, String> {
    // Leaves room under max_result_chars for the continuation hint.
    const MAX_OUTPUT_BYTES: usize = 50_000 - 200;
    let offset = positive(&input["offset"], "offset", 1)?;
    let limit = positive(&input["limit"], "limit", 2000)?;
    let path = resolve(input, ctx)?;
    if !Path::new(&path).is_file() {
        return Err(format!("File does not exist or is not a readable file: {path}"));
    }
    let bytes = fs::read(&path).map_err(|e| format!("Cannot read {path}: {}", described(&e)))?;
    // Same heuristic as git and grep: a NUL byte near the start means binary.
    if bytes[..bytes.len().min(8192)].contains(&0) {
        return Err(format!("{path} is a binary file; read only returns text files."));
    }

    let last_wanted = offset + limit - 1;
    let (mut shown, mut used, mut full, mut total) = (Vec::<(usize, &[u8])>::new(), 0, false, 0);
    for (i, line) in bytes.split_inclusive(|&b| b == b'\n').enumerate() {
        total = i + 1;
        if full || total < offset || total > last_wanted {
            continue;
        }
        let cost = width(last_wanted) + 1 + line.len();
        if !shown.is_empty() && used + cost > MAX_OUTPUT_BYTES {
            full = true;
        } else {
            shown.push((total, line));
            used += cost;
        }
    }

    if offset > total.max(1) {
        return Err(format!(
            "Offset {offset} is beyond the end of the file ({total} lines). Use an offset between 1 and {}.",
            total.max(1)
        ));
    }
    let Some(&(last, _)) = shown.last() else { return Ok(String::new()) };
    let pad = width(last);
    let mut text = String::new();
    for (number, line) in shown {
        let line = line.strip_suffix(b"\n").unwrap_or(line);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        text += &format!("{number:>pad$}\t{}\n", String::from_utf8_lossy(line));
    }
    if last < total {
        text += &format!("\n[Showing lines {offset}-{last} of {total}. Use offset={} to continue.]", last + 1);
    }
    Ok(text)
}

fn edit_file(input: &Value, ctx: &Context) -> Result<String, String> {
    let (Some(old), Some(new)) = (input["old_string"].as_str(), input["new_string"].as_str()) else {
        return Err("old_string and new_string must be strings.".into());
    };
    // The model works from `read` output and writes LF without a BOM, so
    // match on LF text and put the file's BOM and line endings back.
    let (old, new) = (old.replace("\r\n", "\n"), new.replace("\r\n", "\n"));
    if old.is_empty() {
        return Err("old_string must not be empty. Use the write tool to create or overwrite a file.".into());
    }
    if old == new {
        return Err("old_string and new_string are identical; the edit would change nothing.".into());
    }
    let path = resolve(input, ctx)?;
    // Bytes, not text: a Latin-1 file is edited as Alloy edits it.
    let raw = fs::read(&path).map_err(|e| format!("Cannot read {path}: {}", posix(&e)))?;
    let bom: &[u8] = if raw.starts_with(b"\xEF\xBB\xBF") { b"\xEF\xBB\xBF" } else { b"" };
    let content = &raw[bom.len()..];
    // The first line ending decides.
    let crlf = content.iter().position(|&b| b == b'\n').is_some_and(|at| at > 0 && content[at - 1] == b'\r');
    let content = replace(content, b"\r\n", b"\n", usize::MAX);
    let (old, new) = (old.as_bytes(), new.as_bytes());

    // Non-overlapping, as Alloy counts them.
    let (count, _) = content.windows(old.len()).enumerate().fold((0, 0), |(count, free), (at, window)| match at >= free && window == old {
        true => (count + 1, at + old.len()),
        false => (count, free),
    });
    let edited = match (count, input["replace_all"].as_bool().unwrap_or(false)) {
        (0, _) => return Err("No match found for the provided old_string in the file.".into()),
        (count, false) if count > 1 => {
            return Err(format!(
                "old_string appears {count} times (ambiguous). Use replace_all: true to replace all occurrences."
            ));
        }
        (_, true) => replace(&content, old, new, usize::MAX),
        (_, false) => replace(&content, old, new, 1),
    };
    let edited = if crlf { replace(&edited, b"\n", b"\r\n", usize::MAX) } else { edited };
    match fs::write(&path, [bom, &edited].concat()) {
        Ok(()) => Ok(format!("Successfully edited {path}")),
        Err(e) => Err(format!("Failed to write {path}: {}", posix(&e))),
    }
}

// The first `limit` non-overlapping matches, left to right, as `:binary.replace` does.
fn replace(text: &[u8], from: &[u8], to: &[u8], limit: usize) -> Vec<u8> {
    let (mut out, mut at, mut done) = (Vec::with_capacity(text.len()), 0, 0);
    while done < limit && at + from.len() <= text.len() {
        if text[at..].starts_with(from) {
            out.extend_from_slice(to);
            at += from.len();
            done += 1;
        } else {
            out.push(text[at]);
            at += 1;
        }
    }
    out.extend_from_slice(&text[at..]);
    out
}

fn write_file(input: &Value, ctx: &Context) -> Result<String, String> {
    let path = resolve(input, ctx)?;
    let content = input["content"].as_str().ok_or("content must be a string.")?;
    if let Some(parent) = Path::new(&path).parent() {
        // A file in the way is `enotdir` to Erlang, which is what Alloy says.
        fs::create_dir_all(parent).map_err(|e| match e.kind() {
            io::ErrorKind::AlreadyExists => "Cannot create directory: :enotdir".to_string(),
            _ => format!("Cannot create directory: :{}", posix(&e)),
        })?;
    }
    match fs::write(&path, content) {
        Ok(()) => Ok(format!("Successfully wrote to {path}")),
        Err(e) => Err(format!("Failed to write to {path}: :{}", posix(&e))),
    }
}

// The first 8,000 and the last 20,000 bytes of a command's output: errors usually come last.
const HEAD_BYTES: usize = 8_000;
const TAIL_BYTES: usize = 20_000;

#[derive(Default)]
struct Output {
    head: Vec<u8>,
    tail: Vec<u8>,
    total: usize,
}

impl Output {
    fn append(&mut self, data: &[u8]) {
        self.total += data.len();
        let room = (HEAD_BYTES - self.head.len()).min(data.len());
        self.head.extend_from_slice(&data[..room]);
        self.tail.extend_from_slice(&data[room..]);
        if self.tail.len() > 2 * TAIL_BYTES {
            self.tail.drain(..self.tail.len() - TAIL_BYTES);
        }
    }

    fn render(&self) -> String {
        let tail = &self.tail[self.tail.len().saturating_sub(TAIL_BYTES)..];
        let mut bytes = self.head.clone();
        match self.total - self.head.len() - tail.len() {
            0 => {}
            omitted => bytes.extend(format!("\n\n[... {omitted} bytes of output truncated ...]\n\n").bytes()),
        }
        bytes.extend_from_slice(tail);
        // A cut can split a multibyte character; the result must stay UTF-8.
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// Not a sandbox: the command runs as this process's own user.
fn run_bash(input: &Value, ctx: &Context) -> Result<String, String> {
    let command = input["command"].as_str().ok_or("command must be a string.")?;
    let max = ctx.bash_max_timeout.unwrap_or(600_000);
    let timeout = match input["timeout"].as_u64() {
        Some(ms) if ms > 0 => ms.min(max),
        _ => max.min(10_000),
    };
    if let Some(executor) = &ctx.bash_executor {
        return run_executor(executor.clone(), command, ctx, timeout);
    }

    // By its full path, as Alloy starts it: bash names itself by it in its own messages.
    let found = env::split_paths(&env::var_os("PATH").unwrap_or_default()).map(|dir| dir.join("bash")).find(|path| path.is_file());
    let mut bash = Command::new(found.ok_or("bash was not found on PATH.")?);
    bash.args([if ctx.bash_restricted { "-rc" } else { "-c" }, command]);
    if let Some(dir) = &ctx.working_directory {
        if !dir.is_dir() {
            return Err(format!("Working directory does not exist: {}", dir.display()));
        }
        bash.current_dir(dir);
    }
    // The model must not be able to `printenv` this process's own credentials.
    for (name, _) in env::vars_os().filter(|_| !ctx.bash_env_inherit) {
        let upper = name.to_string_lossy().to_uppercase();
        if ["KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"].iter().any(|part| upper.contains(part)) {
            bash.env_remove(&name);
        }
    }
    for (name, value) in ctx.bash_env.iter().filter(|_| !ctx.bash_env_inherit) {
        match value {
            Some(value) => bash.env(name, value),
            None => bash.env_remove(name),
        };
    }

    let crashed = |e: io::Error| format!("Executor crashed: {e}");
    // A watcher leads the command's process group and kills it when its
    // stdin, a pipe only this process writes to, ends: so the command dies
    // with this process however it dies, SIGKILL included. It is apart from
    // bash, so bash's environment and exit status are its own.
    let (alive, held) = io::pipe().map_err(crashed)?;
    let mut watcher = Command::new("/bin/sh")
        .args(["-c", r#"read -r line; kill -s KILL -- "-$$""#, "linehand-watch"])
        .env_clear()
        .stdin(alive)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .map_err(crashed)?;
    let group = watcher.id();

    let spawned = io::pipe().and_then(|(reader, writer)| {
        let both = writer.try_clone()?;
        // The watcher's group, so a timeout kills everything the command started.
        bash.stdin(Stdio::null()).stdout(writer).stderr(both).process_group(group as i32);
        Ok((reader, bash.spawn()?))
    });
    drop(bash); // closes this process's ends of the pipe, so the reader sees the end
    let (mut reader, mut child) = match spawned {
        Ok(spawned) => spawned,
        Err(e) => {
            let _ = watcher.kill();
            let _ = watcher.wait();
            return Err(crashed(e));
        }
    };

    let (send, chunks) = mpsc::channel::<Vec<u8>>();
    thread::spawn(move || {
        let mut buffer = [0u8; 8192];
        while let Ok(n @ 1..) = reader.read(&mut buffer) {
            if send.send(buffer[..n].to_vec()).is_err() {
                break;
            }
        }
    });

    // The call's own deadline too: past it the loop has answered for it, and what it runs must stop.
    let own = Instant::now() + Duration::from_millis(timeout);
    let deadline = ctx.deadline.map_or(own, |by| by.min(own));
    let mut output = Output::default();
    let tick = Duration::from_millis(10);
    let status = loop {
        // A steady flood of output must not put the deadline off: it is checked after every chunk too.
        match chunks.recv_timeout(tick) {
            Ok(chunk) => output.append(&chunk),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            // It closed its output and runs on: wait for it, without spinning.
            Err(mpsc::RecvTimeoutError::Disconnected) => thread::sleep(tick),
        }
        if let Ok(Some(status)) = child.try_wait() {
            // What it printed last may still be on its way.
            while let Ok(chunk) = chunks.recv_timeout(tick) {
                output.append(&chunk);
            }
            break status;
        }
        if Instant::now() >= deadline {
            let _ = Command::new("/bin/sh")
                .args(["-c", r#"kill -s KILL -- "-$1""#, "linehand-kill", &group.to_string()])
                .env_clear()
                .status();
            let _ = child.wait();
            let _ = watcher.wait();
            let message = format!(
                "Command timed out after {timeout}ms. The process may have started a server, \
                 entered an infinite loop, or is waiting for input. Try a non-blocking approach."
            );
            return Err(match output.render() {
                printed if printed.is_empty() => message,
                printed => format!("{printed}\n\n{message}"),
            });
        }
    };
    // What the command left running in the background runs on, as in Alloy;
    // the watcher goes before its pipe closes, or it would kill them.
    let _ = watcher.kill();
    let _ = watcher.wait();
    drop(held);
    let code = status.code().or(status.signal().map(|signal| 128 + signal)).unwrap_or(-1);
    Ok(format!("{}\nexit code: {code}", output.render()))
}

// The caller's own runner: only the timeout applies to it, and its output is capped as bash's is.
fn run_executor(executor: crate::BashExecutor, command: &str, ctx: &Context, timeout: u64) -> Result<String, String> {
    // No directory is Alloy's nil.
    let dir = ctx.working_directory.clone().unwrap_or_default();
    let command = command.to_string();
    let (send, done) = mpsc::channel();
    // Past the timeout the thread is left behind, as Alloy kills the task.
    thread::spawn(move || {
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| executor(&command, &dir)));
        let _ = send.send(ran);
    });
    match done.recv_timeout(Duration::from_millis(timeout)) {
        Ok(Ok((output, code))) => {
            let mut capped = Output::default();
            capped.append(output.as_bytes());
            Ok(format!("{}\nexit code: {code}", capped.render()))
        }
        // A panic is a raise in Alloy; Rust has no stacktrace to give with it.
        Ok(Err(panic)) => {
            let message = panic.downcast_ref::<&str>().map(|text| text.to_string()).or(panic.downcast_ref::<String>().cloned());
            let message = serde_json::to_string(&message.unwrap_or_default()).unwrap_or_default();
            Err(format!("Executor crashed: {{%RuntimeError{{message: {message}}}, []}}"))
        }
        Err(_) => Err(format!("Command timed out after {timeout}ms.")),
    }
}
