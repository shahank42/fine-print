# Fine Print

Fine Print checks a customer support reply against a policy before you send it. It shows which claims the policy supports, flags missing details you asked for, and recommends whether to pass, escalate, or block the reply.

## Try it

From the project folder, start the API with [uv](https://docs.astral.sh/uv/).

```bash
uv run grounded
```

The first run downloads a 233 MB model. After that, the default mode works offline without an API key.

Open the [interactive docs](http://127.0.0.1:8000/docs) or run this in another terminal.

```bash
curl http://127.0.0.1:8000/check \
  -H 'Content-Type: application/json' \
  -d '{
    "reference": "Final sale items are not eligible for returns.",
    "answer": "Final sale items can be returned for a full refund.",
    "mode": "local"
  }'
```

The reply promises a refund the policy rules out. Fine Print marks the claim as `contradicted` and recommends `block`. Try more [examples](http://127.0.0.1:8000/examples) or add a `required_facts` list to check for omissions.

## Choose a mode

Change `mode` in the request. For `hybrid` and `llm`, set `OPENROUTER_API_KEY` before starting the server.

- **`local`** finds relevant policy passages and checks each claim with DeBERTa-v3. Your data stays on your machine.
- **`hybrid`** checks locally first. It sends uncertain cases to Qwen 3.7 Flash through OpenRouter.
- **`llm`** sends the full policy, reply, and required facts to Qwen through OpenRouter every time.

## Results

We tested [64 replies across five policies](examples/cases.json) on a laptop without a GPU. A false pass means the checker let a reply through when it should have flagged it.

| Mode | Correct | False passes | Median time | LLM calls | API cost per 1,000 checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local | 44/64 (68.8%) | 4 | 61 ms | 0 | $0 |
| Hybrid | 60/64 (93.8%) | 0 | 2.3 s | 36 | $0.034 |
| Full LLM | 63/64 (98.4%) | 0 | 2.9 s | 64 | $0.085 |

Full LLM got the most answers right. Hybrid skipped 28 calls but got three fewer answers right. For example, it blocked “three months” locally when the policy said “90 days.” The provider also cached more of the hybrid requests, so the savings may vary.

## Development

Run the tests with `uv run pytest`.

To share one copy of the local model across API processes, run `uv run grounded-nli` in a separate terminal. Then start the API with `NLI_SERVICE_URL=http://127.0.0.1:8001 uv run grounded`. We used this setup for the hybrid benchmark.
