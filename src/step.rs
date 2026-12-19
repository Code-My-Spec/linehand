//! One step of work, done by an agent.
//!
//! [`step`] takes its instructions from `<prompts>/<step name>.md`, lets the agent
//! read, edit, write and run bash in `cwd`, and gives back `{"verdict", "note"}`
//! once the agent gives its verdict. The `linehand step` command is this function
//! behind flags; a program that links the crate calls it directly.

use crate::{tools, Anthropic, ClaudeCode, Options, Provider, Status, Tool};
use serde_json::{json, Value};
use std::io::Write;

// A setting from the environment: `LINEHAND_<name>`, or the `ALLOY_<name>` it was called before the rename.
// One set to nothing is not set.
fn setting(name: &str) -> Option<String> {
    ["LINEHAND", "ALLOY"].iter().find_map(|prefix| std::env::var(format!("{prefix}_{name}")).ok().filter(|value| !value.is_empty()))
}

/// How a step is run. The fields are the `linehand step` command's flags.
#[derive(Clone, Debug)]
pub struct Step {
    /// The folder the instructions are in, one `<step name>.md` a step.
    pub prompts: String,
    /// Where the tools run; the current folder when none.
    pub cwd: Option<String>,
    /// `claude-code`, `claude-agent` or `anthropic`.
    pub provider: String,
    /// The model; the provider's default when none.
    pub model: Option<String>,
    pub max_turns: usize,
    /// Bash without its restrictions.
    pub unrestricted: bool,
    /// The tools given, by name and comma separated: `read`, `edit`, `write`, `bash`.
    pub tools: String,
    /// A file that carries one conversation from step to step.
    pub session: Option<String>,
    /// A standard `mcpServers` file: its servers' tools are given beside the step's own.
    pub mcp_config: Option<String>,
    /// Keeps only the MCP tools of these names, comma separated.
    pub mcp_tools: Option<String>,
}

impl Default for Step {
    fn default() -> Self {
        Step { prompts: ".".into(), cwd: None, provider: "claude-code".into(), model: None, max_turns: 50, unrestricted: false, tools: "read,edit,write,bash".into(), session: None, mcp_config: None, mcp_tools: None }
    }
}

/// Does the step `work` names (`{"step": {"name", "on"}, ...}`) and gives back its verdict. What the agent did,
/// one line a tool call, is written to `log`.
pub fn step(step: &Step, work: &Value, log: &mut dyn Write) -> Result<Value, String> {
    let prompts = &step.prompts;
    let name = work["step"]["name"].as_str().ok_or("the work has no step name")?;
    let path = format!("{prompts}/{name}.md");
    let instructions = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;

    // The verdicts the step sends somewhere, beside done; anything else is an exception for a person.
    let routed: Vec<&str> = work["step"]["on"].as_object().into_iter().flat_map(|on| on.keys().map(String::as_str)).collect();
    let verdicts = match routed.is_empty() {
        true => "`done` when the step is finished".to_string(),
        false => format!("`done` when the step is finished, or one of: {}", routed.join(", ")),
    };
    // `--session <file>` carries one conversation from step to step: an agent sent back resumes where it was.
    let session = step.session.clone();
    let kept: Value = session.as_ref().and_then(|file| std::fs::read_to_string(file).ok()).and_then(|text| serde_json::from_str(&text).ok()).unwrap_or(Value::Null);
    let said: Vec<crate::Message> = kept["messages"].as_array().into_iter().flatten().filter_map(crate::Message::from_json).collect();
    // The work goes out once: an agent carrying on already has it.
    // Claude taking its own turns carries on only from a session of that kind: one kept the other way starts afresh.
    let afresh = match step.provider.as_str() {
        "claude-agent" => kept["provider"]["agent"].is_null(),
        _ => said.is_empty(),
    };
    let the_work = match afresh {
        true => format!("\n\nThe work:\n{}", serde_json::to_string_pretty(&work).unwrap_or_default()),
        false => String::new(),
    };
    let prompt = format!(
        "{instructions}\n\nWhen you are finished, call the `verdict` tool: {verdicts}. \
         If you cannot do the step, give a verdict that says why in one word, and explain in the note.{the_work}"
    );

    let verdict = Tool::new(
        "verdict",
        "Ends the step. Call it once, when the work is finished or cannot be.",
        json!({
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "description": "One word for how the step ended."},
                "note": {"type": "string", "description": "What the next worker needs to know."},
                "pointer": {"type": "string", "description": "What the verdict is about, when your instructions ask you to name it."}
            },
            "required": ["verdict", "note"]
        }),
        |input, _| Ok(input.to_string()),
    );
    // A step may be given fewer tools than all four: a reviewer reads and runs, and changes nothing.
    let mut given = vec![];
    for name in step.tools.split(',') {
        given.push(match name {
            "read" => tools::read(),
            "edit" => tools::edit(),
            "write" => tools::write(),
            "bash" => tools::bash(),
            other => return Err(format!("{other} is not a tool: read, edit, write or bash")),
        });
    }
    // Tools from MCP servers, beside its own: `--mcp-config <file>`, a standard `mcpServers` file.
    if let Some(config) = step.mcp_config.clone() {
        // `--mcp-tools a,b` keeps only the servers' tools of those names: a role is given what it needs and no more.
        let only = step.mcp_tools.clone();
        let named = |tool: &Tool| only.as_ref().is_none_or(|only| only.split(',').any(|name| tool.name.rsplit("__").next() == Some(name)));
        given.extend(crate::mcp::tools(&config)?.into_iter().filter(named));
    }
    given.push(verdict);
    // As Alloy's registry: two tools of one name are refused before the model is asked anything.
    let mut twice: Vec<&str> = given.iter().enumerate().filter(|(i, t)| given[..*i].iter().any(|u| u.name == t.name)).map(|(_, t)| t.name.as_str()).collect();
    twice.dedup();
    if !twice.is_empty() {
        return Err(format!("tool names must be unique; configured more than once: {twice:?}"));
    }
    let mut opts = Options {
        tools: given,
        max_turns: step.max_turns,
        // A step's agent runs whole test suites and first compiles: bash's own limit (ten minutes at most) is the one that counts.
        tool_timeout: std::time::Duration::from_secs(600),
        until_tool: Some("verdict".into()),
        stop_after_tool: Some("verdict".into()),
        messages: said,
        // Alloy asks again for a failed request that may pass only while its run's deadline (two minutes by default)
        // allows; a step runs for an hour and more, and a malformed answer late in it must be asked for again too.
        timeout: std::time::Duration::from_secs(24 * 3600),
        ..Options::default()
    };
    opts.context.working_directory = step.cwd.clone().map(Into::into);
    opts.context.bash_restricted = !step.unrestricted;

    // `claude-code` is claude answering one request at a time, the loop here running the tools; `claude-agent` is
    // claude taking its own turns with these tools.
    let claude = |opts: &Options| -> Result<ClaudeCode, String> {
        let mut claude = ClaudeCode::new(&step.model.clone().unwrap_or("claude-sonnet-5-5".into()));
        // A test, or a machine with claude somewhere odd, says where it is.
        claude.bin = setting("CLAUDE_BIN").unwrap_or(claude.bin);
        // At claude's default, half of what a coding step wrote was thinking. The one who runs the step says how hard to think.
        claude.effort = setting("EFFORT");
        // Claude tells the model where it runs, and the model writes its paths from there: it has to be where the tools run.
        claude.workdir = match &opts.context.working_directory {
            Some(dir) => dir.clone(),
            None => std::env::current_dir().map_err(|e| e.to_string())?,
        };
        claude.restore(&kept["provider"]);
        Ok(claude)
    };
    let (run, keeps) = match step.provider.as_str() {
        "claude-agent" => {
            let mut claude = claude(&opts)?;
            (claude.work(&prompt, &opts), claude.kept())
        }
        name => {
            // Claude's CLI holds 200k tokens and the compactor counts four bytes a token where a
            // transcript runs nearer 2.4, so 80k compacts at about 120k real. Any edit to the history starts a fresh,
            // uncached session, so compaction always summarizes rather than only clearing old tool results.
            if name == "claude-code" {
                opts.max_tokens = Some(80_000);
                if let Some(compaction) = &mut opts.compaction {
                    compaction.clear_tool_results = false;
                }
            }
            let mut provider: Box<dyn Provider> = match name {
                "claude-code" => Box::new(claude(&opts)?),
                "anthropic" => {
                    let mut api = Anthropic::from_env(&step.model.clone().unwrap_or("claude-opus-5-5".into()))?;
                    api.restore(&kept["provider"]);
                    Box::new(api)
                }
                other => return Err(format!("{other} is not a provider: claude-code, claude-agent or anthropic")),
            };
            let run = crate::run(Some(&prompt), provider.as_mut(), opts);
            (run, provider.kept())
        }
    };
    if let (Some(file), Status::Completed) = (&session, &run.status) {
        // The conversation as the run left it: compacted, when it grew near the window.
        let keep = json!({"messages": run.messages.iter().map(crate::Message::to_json).collect::<Vec<_>>(), "provider": keeps});
        std::fs::write(file, keep.to_string()).map_err(|e| format!("{file}: {e}"))?;
    }
    // What the agent did goes to the log, for whoever keeps it.
    for call in &run.tool_calls {
        let _ = writeln!(log, "{} {} {}", call.name, call.input, call.error.as_deref().map(|e| format!("FAILED: {e}")).unwrap_or_default());
    }
    let said = run.tool_calls.iter().rev().find(|call| call.name == "verdict" && call.error.is_none());
    match (run.status, said) {
        (Status::Completed, Some(call)) => {
            let mut out = json!({"verdict": call.input["verdict"], "note": call.input["note"]});
            if let Some(pointer) = call.input["pointer"].as_str() {
                out["pointer"] = json!(pointer);
            }
            Ok(out)
        }
        (Status::MaxTurns, _) => Err(format!("the agent gave no verdict in {} turns", run.turns)),
        _ => Err(run.error.unwrap_or("the agent stopped without a verdict".into())),
    }
}
