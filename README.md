# linehand

linehand is an agent loop in Rust: it sends a conversation to a model, runs the tools the model calls (read, edit, write and bash), and repeats until the model is done. It comes as a library and as a command, `linehand step`, that runs one step of work through Claude and prints a verdict as JSON.

> **Credit.** linehand is a Rust port of [Alloy](https://github.com/alloy-ex/alloy), the Elixir agent library by Chris O'Halloran. The loop, the tools, the error handling and most of the tests are his design, ported. This is an unofficial port, not affiliated with or endorsed by Alloy or its author. See [NOTICE](NOTICE).

This is early. It has no release and is not on crates.io, so you build it from source.

linehand is the agent runner in the CodeMySpec software factory. For how the parts fit together, read [how to build a software factory](https://codemyspec.com/blog/how-to-build-a-software-factory).

## Install

You need [Rust](https://rustup.rs).

```sh
git clone https://github.com/Code-My-Spec/linehand
cd linehand
cargo install --path .
```

Or build it in place with `cargo build --release` and run `target/release/linehand`.

## Usage

```
linehand step --prompts <dir> [--cwd <dir>] [--provider claude-code|claude-agent|anthropic] [--model <id>]
              [--max-turns 50] [--unrestricted] [--tools read,edit,write,bash]
              [--session <file>] [--mcp-config <file> [--mcp-tools a,b]]
```

`linehand step` reads the work as JSON on its standard input (`{"step": {"name", "on"}, ...}`) and takes its instructions from `<dir>/<step name>.md`. The agent can read, edit, write and run bash in `--cwd`. When the agent gives its verdict, the command prints `{"verdict", "note"}` on standard output. A run that fails ends with a message on standard error and a non-zero status.

A small example:

```sh
mkdir prompts
echo "Write a file named hello.txt that says hello." > prompts/greet.md
echo '{"step": {"name": "greet"}}' | linehand step --prompts prompts --cwd .
```

Other flags:

- `--tools read,edit,write,bash` gives the step fewer tools than all four.
- `--session <file>` keeps the conversation in a file, so the same step run again carries on where it was.
- `--mcp-config <file>` adds tools from MCP servers, from a standard `mcpServers` file. `--mcp-tools a,b` keeps only the tools of those names.
- `--unrestricted` runs bash commands with `bash -c`. Without it they run in bash's restricted mode (`bash -rc`), which is not a sandbox: the agent runs commands as you.
- `--max-turns` limits how many times the model is asked. The default is 50.

## Providers

| Provider | How it reaches Claude | Default model |
| --- | --- | --- |
| `claude-code` (the default) | Through the `claude` command and whatever it is signed in with, one request at a time. The loop here runs the tools. | `claude-sonnet-5-5` |
| `claude-agent` | The same `claude` command taking its own turns, with the step's tools served to it over MCP on a local port. | `claude-sonnet-5-5` |
| `anthropic` | The Messages API, with `ANTHROPIC_API_KEY`. | `claude-opus-5-5` |

`claude-code` and `claude-agent` need [Claude Code](https://claude.com/claude-code) installed and signed in.

## Environment variables

| Variable | What it does |
| --- | --- |
| `ANTHROPIC_API_KEY` | The API key for the `anthropic` provider. Required for that provider. |
| `ANTHROPIC_BASE_URL` | Another base URL for the Messages API. Optional. |
| `LINEHAND_CLAUDE_BIN` | Where the `claude` command is, when it is not on your `PATH`. Optional. |
| `LINEHAND_EFFORT` | The effort passed to `claude` as `--effort`. Unset, no effort is passed. |

`ALLOY_CLAUDE_BIN` and `ALLOY_EFFORT`, the names these had before the rename, still work. The `LINEHAND_` names are read first.

## As a library

The crate is also a library: `linehand::run` is the loop, `linehand::tools` holds the four tools, and `Anthropic` and `ClaudeCode` are the providers. `linehand::step::step` is the `linehand step` command as a function, for a program that links the crate. The API is not stable yet.

## Tests

```sh
cargo test
```

The tests need `bash` and `python3`. They do not call a model: they use stand-ins for the Messages API and for the `claude` command.

One test, `tests/oracle.rs`, holds the port to the real Alloy. `oracle/scenarios.json` is a set of scenarios, and `oracle/expected.json` is what Alloy did with each one. The test runs the same scenarios through the Rust loop and compares.

To regenerate `oracle/expected.json` you need Elixir and Erlang (the versions are in `oracle/.tool-versions`):

```sh
cd oracle && mix deps.get && mix run oracle.exs
```

The oracle runs a [fork of Alloy](https://github.com/Code-My-Spec/alloy) pinned to one commit in `oracle/mix.exs`.

## Platforms

- macOS: tested.
- Linux: untested. It should work, since the code uses only Unix process groups and `bash`.
- Windows: not supported.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Alloy is MIT licensed, copyright Chris O'Halloran. Its notice is reproduced in [NOTICE](NOTICE).
