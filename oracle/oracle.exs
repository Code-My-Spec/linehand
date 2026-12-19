# Runs scenarios.json through the real Alloy and writes what happened to
# expected.json, which tests/oracle.rs holds the Rust port to.
#
#     cd oracle && mix deps.get && mix run oracle.exs

System.put_env("ORACLE_API_KEY", "hidden")

inline = fn name, required, execute ->
  Alloy.Tool.inline(
    name: name,
    description: "A test tool.",
    input_schema: %{type: "object", properties: %{}, required: required},
    execute: execute
  )
end

tools = %{
  "read" => Alloy.Tool.Core.Read,
  "edit" => Alloy.Tool.Core.Edit,
  "write" => Alloy.Tool.Core.Write,
  "bash" => Alloy.Tool.Core.Bash,
  "echo" => inline.("echo", ["text"], fn input, _context -> {:ok, "Echo: #{input["text"]}"} end),
  "fail" => inline.("fail", [], fn _input, _context -> {:error, "nope"} end),
  "done" =>
    inline.("done", ["verdict"], fn input, _context -> {:ok, "verdict: #{input["verdict"]}"} end),
  "big" =>
    Alloy.Tool.inline(
      name: "big",
      description: "A test tool.",
      input_schema: %{type: "object", properties: %{}, required: []},
      max_result_chars: 20,
      execute: fn _input, _context -> {:ok, String.duplicate("0123456789", 10)} end
    )
}

# A block as a provider gives it: its own keys are atoms, a call's input is as the model wrote it.
block = fn block ->
  Map.new(block, fn
    {"input", input} -> {:input, input}
    {key, value} -> {String.to_atom(key), value}
  end)
end

# A structured error is an %Alloy.Provider.Error{}; a string is a provider's plain error.
error = fn
  %{} = e ->
    %Alloy.Provider.Error{
      kind: String.to_atom(e["kind"] || "unknown"),
      message: e["message"],
      status: e["status"],
      type: e["type"],
      retry_after_ms: e["retry_after_ms"]
    }

  why ->
    why
end

usage = fn scripted ->
  Map.merge(
    %{input_tokens: 10, output_tokens: 5},
    Map.new(scripted["usage"] || %{}, fn {key, value} -> {String.to_atom(key), value} end)
  )
end

message = fn
  role, content when is_binary(content) -> %Alloy.Message{role: role, content: content}
  role, content -> %Alloy.Message{role: role, content: Enum.map(content, block)}
end

response = fn
  %{"error" => why} ->
    {:error, error.(why)}

  %{"stop" => stop, "content" => content} = scripted ->
    reply = %{
      stop_reason: String.to_atom(stop),
      messages: [message.(:assistant, content)],
      usage: usage.(scripted)
    }

    reply =
      case scripted["stop_details"] do
        nil -> reply
        details -> Map.put(reply, :response_metadata, %{stop_details: details})
      end

    {:ok, reply}
end

# Options the scenario may set, as Alloy.run takes them.
options_for = fn options ->
  compaction =
    case options["compaction"] do
      nil -> []
      false -> [compaction: false]
      map -> [compaction: Map.new(map, fn {key, value} -> {String.to_atom(key), value} end)]
    end

  [
    max_retries: options["max_retries"],
    retry_backoff_ms: options["retry_backoff_ms"],
    timeout_ms: options["timeout_ms"],
    max_tokens: options["max_tokens"],
    system_prompt: options["system_prompt"]
  ]
  |> Enum.reject(fn {_key, value} -> is_nil(value) end)
  |> Kernel.++(compaction)
end

files = fn dir ->
  for path <- Path.wildcard(Path.join(dir, "**"), match_dot: true),
      File.regular?(path),
      into: %{},
      do: {Path.relative_to(path, dir), File.read!(path)}
end

expected =
  for scenario <- "scenarios.json" |> File.read!() |> Jason.decode!() do
    dir = Path.join(System.tmp_dir!(), "alloy-oracle-#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)

    for {path, content} <- scenario["files"] || %{} do
      File.write!(Path.join(dir, path), content)
    end

    options = scenario["options"] || %{}
    {:ok, script} = Alloy.Provider.Test.start_link(Enum.map(scenario["responses"], response))

    fallbacks =
      for responses <- scenario["fallback_responses"] || [] do
        {:ok, pid} = Alloy.Provider.Test.start_link(Enum.map(responses, response))
        {Alloy.Provider.Test, agent_pid: pid}
      end

    earlier = for m <- scenario["messages"] || [], do: message.(String.to_atom(m["role"]), m["content"])

    opts =
      [
        messages: earlier,
        provider: {Alloy.Provider.Test, agent_pid: script},
        fallback_providers: fallbacks,
        tools: Enum.map(scenario["tools"] || [], &Map.fetch!(tools, &1)),
        working_directory: dir,
        context: %{bash_env: options["bash_env"] || %{}},
        max_turns: options["max_turns"] || 25,
        until_tool: options["until_tool"],
        stop_after_tool: options["stop_after_tool"]
      ] ++ options_for.(options)

    {_tag, result} =
      if options["stream"] do
        parent = self()
        Alloy.stream(scenario["prompt"], &send(parent, {:chunk, &1}), opts)
      else
        Alloy.run(scenario["prompt"], opts)
      end

    chunks = Stream.repeatedly(fn -> receive do {:chunk, c} -> c after 0 -> nil end end) |> Enum.take_while(& &1)

    ran = %{
      status: result.status,
      text: result.text,
      turns: result.turns,
      stop_reason: result.stop_reason,
      error: if(is_binary(result.error) or is_nil(result.error), do: result.error, else: inspect(result.error)),
      usage:
        Map.take(result.usage, [
          :input_tokens,
          :output_tokens,
          :cache_creation_input_tokens,
          :cache_read_input_tokens
        ]),
      chunks: chunks,
      messages: Enum.map(result.messages, &%{role: &1.role, content: &1.content}),
      tool_calls: Enum.map(result.tool_calls, &Map.take(&1, [:id, :name, :input, :error])),
      files: files.(dir)
    }

    File.rm_rf!(dir)
    # The folder differs every run: name it.
    ran = ran |> Jason.encode!() |> String.replace(dir, "$WD") |> Jason.decode!()
    %{name: scenario["name"], ran: ran}
  end

File.write!("expected.json", Jason.encode!(expected, pretty: true))
IO.puts("#{length(expected)} scenarios written to expected.json")
