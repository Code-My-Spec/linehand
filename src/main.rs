//! One step of work, done by an agent, as a command:
//!
//!   linehand step --prompts <dir> [--cwd <dir>] [--provider claude-code|claude-agent|anthropic] [--model <id>]
//!              [--max-turns 50] [--unrestricted] [--tools read,edit,write,bash]
//!
//! `claude-code` (the default) answers through the `claude` command and whatever
//! it is signed in with, one request at a time, the loop here running the tools;
//! its model defaults to claude-sonnet-5-5. `claude-agent` is the same command
//! taking its own turns, the step's tools served to it over MCP. `anthropic`
//! calls the API with `ANTHROPIC_API_KEY`; its model defaults to claude-opus-5-5.
//!
//! It reads the work as JSON on its standard input (`{"step": {"name", "on"}, ...}`),
//! takes its instructions from `<dir>/<step name>.md`, lets the agent read, edit,
//! write and run bash in `--cwd`, and prints `{"verdict", "note"}` once the agent
//! gives its verdict. A run that fails ends with a message on standard error and
//! a non-zero status.

use linehand::step::Step;
use serde_json::Value;
use std::io::Read;

fn main() {
    if let Err(why) = step() {
        eprintln!("{why}");
        std::process::exit(1);
    }
}

fn step() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if args.first().map(String::as_str) != Some("step") {
        return Err("usage: linehand step --prompts <dir> [--cwd <dir>] [--provider claude-code|claude-agent|anthropic] [--model <id>] [--max-turns 50] [--unrestricted] [--tools read,edit,write,bash] [--session <file>] [--mcp-config <file> [--mcp-tools a,b]]".into());
    }
    let default = Step::default();
    let how = Step {
        prompts: flag("--prompts").ok_or("--prompts <dir> is missing")?,
        cwd: flag("--cwd"),
        provider: flag("--provider").unwrap_or(default.provider),
        model: flag("--model"),
        max_turns: flag("--max-turns").and_then(|n| n.parse().ok()).unwrap_or(default.max_turns),
        unrestricted: args.iter().any(|a| a == "--unrestricted"),
        tools: flag("--tools").unwrap_or(default.tools),
        session: flag("--session"),
        mcp_config: flag("--mcp-config"),
        mcp_tools: flag("--mcp-tools"),
    };
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).map_err(|e| e.to_string())?;
    let work: Value = serde_json::from_str(&input).map_err(|e| format!("the work on standard input is not JSON: {e}"))?;
    // What the agent did goes to standard error, for whoever keeps the step's log.
    let out = linehand::step::step(&how, &work, &mut std::io::stderr())?;
    println!("{out}");
    Ok(())
}
