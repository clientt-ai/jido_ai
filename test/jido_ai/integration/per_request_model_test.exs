defmodule Jido.AI.Integration.PerRequestModelTest do
  @moduledoc """
  End-to-end coverage for request-scoped model selection.

  A per-request `model:` passed to `ask_sync/3` (ReAct) or `draft_sync/3` (CoD)
  must reach the provider for that request only, and `llm_opts_mode: :replace`
  must drop the compile-time `llm_opts` instead of merging onto them.
  """

  use ExUnit.Case, async: false
  use Mimic

  alias Jido.AI.TestSupport.StreamResponseFactory

  @compiled_model "google:gemini-2.5-flash"
  @request_model "openrouter:openai/gpt-4o-mini"

  defmodule ReActModelAgent do
    use Jido.AI.Agent,
      name: "per_request_model_react_agent",
      model: "google:gemini-2.5-flash",
      llm_opts: [google_thinking_level: :medium, temperature: 0.1],
      tools: []
  end

  defmodule CoDModelAgent do
    use Jido.AI.CoDAgent,
      name: "per_request_model_cod_agent",
      model: "google:gemini-2.5-flash",
      llm_opts: [google_thinking_level: :low, temperature: 0.1]
  end

  setup :set_mimic_from_context

  setup do
    if is_nil(Process.whereis(Jido)) do
      start_supervised!({Jido, name: Jido})
    end

    test_pid = self()

    Mimic.stub(ReqLLM.Generation, :stream_text, fn model, _messages, opts ->
      send(test_pid, {:llm_call, model, opts})

      {:ok,
       StreamResponseFactory.build(
         [ReqLLM.StreamChunk.text("ok")],
         %{finish_reason: :stop, usage: %{input_tokens: 3, output_tokens: 1}},
         model
       )}
    end)

    Mimic.stub(ReqLLM.StreamResponse, :usage, fn
      %{usage: usage} -> usage
      _ -> nil
    end)

    :ok
  end

  defp start_agent(module) do
    {:ok, pid} = Jido.AgentServer.start_link(agent: module)
    on_exit(fn -> if Process.alive?(pid), do: Process.exit(pid, :kill) end)
    pid
  end

  describe "ReAct" do
    test "a per-request model reaches the provider, and the next request uses the compiled model again" do
      pid = start_agent(ReActModelAgent)

      assert {:ok, _} = ReActModelAgent.ask_sync(pid, "Q1", model: @request_model, timeout: 5_000)
      assert_receive {:llm_call, @request_model, _opts}, 1_000

      assert {:ok, _} = ReActModelAgent.ask_sync(pid, "Q2", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, _opts}, 1_000
    end

    test "llm telemetry reports the per-request model, not the compiled one" do
      test_pid = self()
      handler_id = "per-request-model-#{System.unique_integer([:positive])}"

      :telemetry.attach_many(
        handler_id,
        [[:jido, :ai, :llm, :start], [:jido, :ai, :llm, :complete]],
        fn event, _measurements, metadata, _ ->
          send(test_pid, {:llm_telemetry, event, metadata[:request_id], metadata[:model]})
        end,
        nil
      )

      on_exit(fn -> :telemetry.detach(handler_id) end)

      pid = start_agent(ReActModelAgent)

      assert {:ok, _} =
               ReActModelAgent.ask_sync(pid, "Q1",
                 model: @request_model,
                 request_id: "req_model_telemetry",
                 timeout: 5_000
               )

      assert_receive {:llm_telemetry, [:jido, :ai, :llm, :start], "req_model_telemetry", @request_model}, 1_000
      assert_receive {:llm_telemetry, [:jido, :ai, :llm, :complete], "req_model_telemetry", @request_model}, 1_000
      refute_received {:llm_telemetry, _, "req_model_telemetry", @compiled_model}
    end

    test "a per-request model alias is resolved like a compile-time alias" do
      pid = start_agent(ReActModelAgent)

      assert {:ok, _} = ReActModelAgent.ask_sync(pid, "Q1", model: :fast, timeout: 5_000)
      expected = Jido.AI.resolve_model(:fast)
      assert_receive {:llm_call, ^expected, _opts}, 1_000
    end

    test "default merge keeps compile-time llm_opts and layers request llm_opts on top" do
      pid = start_agent(ReActModelAgent)

      assert {:ok, _} =
               ReActModelAgent.ask_sync(pid, "Q1",
                 model: @request_model,
                 llm_opts: [temperature: 0.7],
                 timeout: 5_000
               )

      assert_receive {:llm_call, @request_model, opts}, 1_000
      assert Keyword.get(opts, :google_thinking_level) == :medium
      assert Keyword.get(opts, :temperature) == 0.7
    end

    test "with no request options the compiled llm_opts still reach the provider" do
      pid = start_agent(ReActModelAgent)

      assert {:ok, _} = ReActModelAgent.ask_sync(pid, "Q1", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, opts}, 1_000
      assert Keyword.get(opts, :google_thinking_level) == :medium
    end

    test "llm_opts_mode: :replace drops the compile-time google_thinking_level" do
      pid = start_agent(ReActModelAgent)

      assert {:ok, _} =
               ReActModelAgent.ask_sync(pid, "Q1",
                 model: @request_model,
                 llm_opts: [api_key: "or-key"],
                 llm_opts_mode: :replace,
                 timeout: 5_000
               )

      assert_receive {:llm_call, @request_model, opts}, 1_000
      refute Keyword.has_key?(opts, :google_thinking_level)
      assert Keyword.get(opts, :api_key) == "or-key"

      # The replace is request-scoped: the next default request merges again.
      assert {:ok, _} = ReActModelAgent.ask_sync(pid, "Q2", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, next_opts}, 1_000
      assert Keyword.get(next_opts, :google_thinking_level) == :medium
      refute Keyword.has_key?(next_opts, :api_key)
    end

    test "an unknown model alias fails the request instead of crashing the agent" do
      pid = start_agent(ReActModelAgent)

      assert {:error, _} =
               ReActModelAgent.ask_sync(pid, "Q1", model: :__no_such_alias__, timeout: 5_000)

      assert Process.alive?(pid)
      assert {:ok, _} = ReActModelAgent.ask_sync(pid, "Q2", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, _opts}, 1_000
    end
  end

  describe "CoD" do
    test "a per-request model reaches the provider, and the next request uses the compiled model again" do
      pid = start_agent(CoDModelAgent)

      assert {:ok, _} = CoDModelAgent.draft_sync(pid, "Q1", model: @request_model, timeout: 5_000)
      assert_receive {:llm_call, @request_model, _opts}, 1_000

      assert {:ok, _} = CoDModelAgent.draft_sync(pid, "Q2", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, _opts}, 1_000
    end

    test "compile-time llm_opts reach the provider when no request options are given" do
      pid = start_agent(CoDModelAgent)

      assert {:ok, _} = CoDModelAgent.draft_sync(pid, "Q1", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, opts}, 1_000
      assert Keyword.get(opts, :google_thinking_level) == :low
      assert Keyword.get(opts, :temperature) == 0.1
    end

    test "default merge layers request llm_opts (api_key included) onto compile-time llm_opts" do
      pid = start_agent(CoDModelAgent)

      assert {:ok, _} =
               CoDModelAgent.draft_sync(pid, "Q1",
                 model: @request_model,
                 llm_opts: [api_key: "cod-key", temperature: 0.7],
                 timeout: 5_000
               )

      assert_receive {:llm_call, @request_model, opts}, 1_000
      assert Keyword.get(opts, :api_key) == "cod-key"
      assert Keyword.get(opts, :temperature) == 0.7
      assert Keyword.get(opts, :google_thinking_level) == :low
    end

    test "llm_opts_mode: :replace drops compile-time llm_opts, and the next request reverts" do
      pid = start_agent(CoDModelAgent)

      assert {:ok, _} =
               CoDModelAgent.draft_sync(pid, "Q1",
                 model: @request_model,
                 llm_opts: [api_key: "cod-key"],
                 llm_opts_mode: :replace,
                 timeout: 5_000
               )

      assert_receive {:llm_call, @request_model, opts}, 1_000
      assert Keyword.get(opts, :api_key) == "cod-key"
      refute Keyword.has_key?(opts, :google_thinking_level)
      refute Keyword.has_key?(opts, :temperature)

      assert {:ok, _} = CoDModelAgent.draft_sync(pid, "Q2", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, next_opts}, 1_000
      assert Keyword.get(next_opts, :google_thinking_level) == :low
      refute Keyword.has_key?(next_opts, :api_key)
    end

    test "an invalid llm_opts_mode fails the request instead of crashing the agent" do
      pid = start_agent(CoDModelAgent)

      assert {:error, _} = CoDModelAgent.draft_sync(pid, "Q1", llm_opts_mode: :bogus, timeout: 5_000)
      assert Process.alive?(pid)
      assert {:ok, _} = CoDModelAgent.draft_sync(pid, "Q2", timeout: 5_000)
      assert_receive {:llm_call, @compiled_model, _opts}, 1_000
    end
  end
end
