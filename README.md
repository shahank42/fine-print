# grounded

A small HTTP API that checks whether a customer-support AI answer sticks to a policy document. Give it a reference policy and an answer; it breaks the answer into claims, returns a verdict per claim (`supported`, `partially_supported`, `unsupported`, `contradicted`, or `off_topic`), flags any missing required facts, and gives a simple gate action (`pass`, `escalate`, or `block`).

## Run it

```bash
uv run grounded
```

This starts the API at `http://127.0.0.1:8000` (set `HOST` or `PORT` to change it). Open `http://127.0.0.1:8000/docs` to try requests in your browser, or grab ready-made payloads from `GET /examples`.

The first startup downloads one 233 MB ONNX model from Hugging Face and caches it locally. After that, the default `local` mode works completely offline with no API key. To use `hybrid` or `llm`, start the server with `OPENROUTER_API_KEY=your_key uv run grounded`.

### Split NLI service (production layout)

In production, run DeBERTa-v3 once as its own worker so every web worker stays tiny (~90 MB RAM instead of ~850 MB):

```bash
# Terminal 1: shared DeBERTa-v3 worker (827 MB peak RSS)
uv run grounded-nli

# Terminal 2: stateless API worker (90 MB peak RSS)
NLI_SERVICE_URL=http://127.0.0.1:8001 OPENROUTER_API_KEY=your_key uv run grounded
```

`GET /health` reports `"nli_backend": "remote"` when connected to `grounded-nli` and `"in_process"` otherwise.

### Example requests

```bash
# Local: fast offline model (default)
curl -s http://127.0.0.1:8000/check \
  -H "Content-Type: application/json" \
  -d '{
    "reference": "Final sale items are not eligible for returns.",
    "answer": "Final sale items can be returned for a full refund.",
    "mode": "local"
  }'

# Hybrid: local first, escalates uncertain answers to OpenRouter
curl -s http://127.0.0.1:8000/check \
  -H "Content-Type: application/json" \
  -d '{
    "reference": "Customers may return most items within 30 days of delivery.",
    "answer": "Returns work for 30 days. We also include a free garment pouch.",
    "mode": "hybrid"
  }'

# Full LLM: single OpenRouter call (override "model" anytime)
curl -s http://127.0.0.1:8000/check \
  -H "Content-Type: application/json" \
  -d '{
    "reference": "Final sale items are not eligible for returns.",
    "answer": "Final sale items can be returned for a full refund.",
    "mode": "llm"
  }'

# Run the tests
uv run pytest -v
```

Endpoints: `GET /health`, `GET /examples?tier=showcase|all`, and `POST /check`.

## The three modes

Switch per request with `"mode": "local"`, `"mode": "hybrid"`, or `"mode": "llm"`. None of them use regexes (`tests/test_checker.py` enforces zero `import re` in `src/grounded/`).

1. **Local (`mode: "local"`, default).** Plain text sentence splitting (keeping abbreviations intact, splitting answer clauses on semicolons, and merging short openers like `"Yes."` into the next sentence), Okapi BM25 retrieval, and one quantized DeBERTa-v3 NLI model (`Xenova/DeBERTa-v3-base-mnli-fever-anli`, `onnx/model_quantized.onnx`) run one pair at a time without padding so sibling claim lengths cannot shift INT8 scores.
2. **Hybrid (`mode: "hybrid"`).** Runs local DeBERTa-v3 first like a bouncer. Returns right away (`"routed_to": "local"`) when the verdict is `off_topic`, `pass` with every claim at `>= 0.90` entailment, or `contradicted` with any claim at `>= 0.90` contradiction. Everything else escalates to `qwen/qwen3.7-flash` (`"routed_to": "llm"`).
3. **Full LLM (`mode: "llm"`).** Sends the whole policy, the answer, and any `required_facts` in one call to OpenRouter (`qwen/qwen3.7-flash` by default, override with `"model"`). Reasoning tokens stay off for speed. Asking for `evidence` and a one-sentence `reason` *before* `verdict` forces the model to check the quote first.

## Final comparison (64-case suite)

Tested on `examples/cases.json` (64 cases across 5 policies: 22 short-policy cases plus 42 blind long-policy edge cases around 1,800 words each) on a 12-thread Intel i5-13420H laptop with no GPU. Zero errors across all three runs.

| Mode | Accuracy | Hard (42) | False passes | Median / Mean | P95 | LLM calls | Peak RAM | Cost per 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local (DeBERTa-v3) | 44/64 (68.8%) | 24/42 | 4 | **60.5 / 92.3 ms** | **244.5 ms** | 0/64 | 813 MB | **$0** |
| Hybrid (split NLI) | 60/64 (93.8%) | 38/42 | **0** | **2.3 / 2.0 s** | 5.3 s | **36/64** | 90 MB API + 827 MB worker | **$0.034** |
| Full LLM (`qwen/qwen3.7-flash`) | **63/64 (98.4%)** | **41/42** | **0** | 2.9 / 3.2 s | 5.3 s | 64/64 | 92 MB | $0.085 |

- **Hybrid** gives the best production balance: 0 false passes, 93.8% accuracy, 43.8% of requests cleared locally (79.8 ms median including the HTTP hop to `grounded-nli`), 38% faster mean latency, and 60% lower cost than Full LLM ($0.00217 vs $0.00545 across all 64 cases; part of the discount came from provider prefix caching, averaging 2,080 vs 595 cached tokens per escalated call).
- **Full LLM** is the simplest high-accuracy option if ~3 s latency and $0.085 per 1,000 checks fit your budget: 22/22 standard, 41/42 hard, 0 false passes, and 92 MB RAM.
- **Local** stays free, offline, and under 100 ms with zero API keys. Dropping two extra models we tried earlier (`SaT 3L-SM` and `bge-small-en-v1.5`, 45/64, 228 ms, 1.7 GB RAM) cut memory in half and ran 3.6x faster for just one case difference.
- **Early local blocks held up:** across the 19 cases blocked by DeBERTa-v3 in hybrid mode, 18 were right (94.7%).

## Where they miss

- **Local** struggles on buried cross-section exceptions, near-domain off-topic answers, and unit conversions like `"three months"` vs `"90 days"`.
- **Hybrid** missed 4 cases (`0` false passes): 1 unit conversion blocked locally (`"three months"` vs `"90 days"`) plus 3 escalated cases where Qwen returned conservative or slightly softer labels.
- **Full LLM** missed 1 case out of 64: it labeled an invented lounge pass `partially_supported` instead of `unsupported`, which still escalated safely.

## One thing I'd change

Keep unit-conversion claims out of the local `contradicted` fast path so cases like `"three months"` vs `"90 days"` escalate to the LLM instead of getting blocked early.

## Files

- `src/grounded/api.py`: FastAPI app (`/health`, `/examples`, `/check`) and `grounded` entrypoint
- `src/grounded/nli_service.py`: standalone `grounded-nli` worker (`/health`, `/predict`)
- `src/grounded/nli.py`: `OnnxNliVerifier` (in-process) and `RemoteNliVerifier` (HTTP client)
- `src/grounded/checker.py`: plain text splitter, BM25 index with thread-safe LRU cache, local verdict logic
- `src/grounded/llm.py`: 1-call OpenRouter client using stdlib `urllib`
- `src/grounded/hybrid.py`: confidence-gated router (`local` first, escalating uncertain cases to `llm`)
- `examples/cases.json`: 5 policies and 64 test cases
- `tests/test_checker.py`: 25 tests covering zero-regex guard, local/hybrid/LLM logic, split NLI service, and API routes
