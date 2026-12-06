# DSH client configuration

DSH (DeepSeek Harness) is a local agent harness.
To use this server as a model provider, add a provider entry to the `llm-pi-ai`
plugin config — typically in a profile patch layer (`~/.dsh/profiles/<profile>/cordis.patch.yml`):

```yaml
- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      vllm8000:
        api: openai-completions
        baseURL: http://localhost:8000/v1
        models:
          - id: Qwen4-BF16-FP8
            name: Qwen4-BF16-FP8
            contextWindow: 262144
            maxTokens: 131072
            compat:
              thinkingFormat: chat-template
              chatTemplateKwargs:
                reasoning_effort: "$thinking.effort"
        apiKeyEnv: VLLM8000_API_KEY
```

Set `VLLM8000_API_KEY` to any non-empty value: the server does not check it unless
you launch with `--api-key`.

## Why each field matters

**`contextWindow: 262144`, `maxTokens: 131072`**
The model's native window is 1M tokens, but this deployment serves 262,144. Without
an explicit `contextWindow`, DSH budgets against the larger number and a long agent
session can walk past the server's real limit. `maxTokens` matches the model card's
131,072-token output cap.

The two field sessions peaked at 64,948 prompt tokens — a quarter of the window —
so 262,144 is headroom under real agent load, not a tight fit
([FIELD-SESSIONS.md](FIELD-SESSIONS.md)).

**`thinkingFormat: chat-template` + `chatTemplateKwargs`**
By default DSH sends an OpenAI-shaped top-level `reasoning_effort`. Qwen4's chat
template reads `reasoning_effort` from `chat_template_kwargs`, so the top-level
field is ignored and every effort level behaves like the default (`high`). The
`compat` block routes DSH's effort selector into the right place; `$thinking.effort`
is the placeholder for the selected level (`off` / `low` / `high` / `xhigh`).

## Verifying

- `curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool` — both
  `Qwen4-BF16-FP8` and `/app/qwen4-mixed` should report `max_model_len: 262144`.
- Ask the model to use a tool; DSH should receive structured `tool_calls`, not text.
- Switch thinking effort to `low` and ask for a short answer: reasoning tokens should
  shrink. If nothing changes, the `compat` block is not being applied.

When running DSH from source, `pnpm dsh --profile <profile> --dump-config` shows the
resolved model entry and catches YAML/loader mistakes before a restart.
