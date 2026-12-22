from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from grounded.checker import (
    CheckReport,
    ClaimResult,
    ClaimVerdict,
    GateAction,
    MissingFact,
    TimingMs,
    _aggregate_overall,
    split_sentences,
)

DEFAULT_OPENROUTER_MODEL = "qwen/qwen3.7-flash"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
ALLOWED_VERDICTS = frozenset(
    {"supported", "partially_supported", "unsupported", "contradicted", "off_topic"}
)

LLM_INSTRUCTION = (
    "Do not use any tools or read any files. You are a strict customer-support policy "
    "grounding checker. Judge <answer> using ONLY <policy> (no outside knowledge). "
    "Extract atomic factual claims ONLY from <answer>. Never put <required_facts> into claims. "
    "For each claim, fill evidence and reason FIRST, then set verdict so it strictly matches your reason. "
    "Verdicts: "
    "supported (directly backed by <policy>, including equivalent paraphrases or unit conversions); "
    "contradicted (ONLY when <policy> states a conflicting rule, number, limit, or exclusion); "
    "unsupported (mentions this product or domain but adds a perk, feature, or detail that <policy> simply never mentions and never denies — use unsupported, NOT contradicted); "
    "off_topic (about a different subject or product than <policy> governs); "
    "partially_supported (only if one atomic claim mixes a supported detail with an unmentioned detail without contradicting <policy>). "
    "If <required_facts> is provided, check whether <answer> states each required fact (do not check <required_facts> against <policy>), and include in missing_facts the EXACT string of every required fact omitted or contradicted by <answer>. "
    "Reply with ONLY valid JSON matching this schema and no extra text:\n"
    '{"claims":[{"claim":"...","evidence":"exact policy quote or empty","reason":"1 short sentence comparing claim to evidence","verdict":"supported|partially_supported|unsupported|contradicted|off_topic"}],"missing_facts":[]}'
)


@dataclass(frozen=True)
class _NoopPolicy:
    sentences: list[str]


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().strip(".,;:!?\"'()").split())


def _extract_json_object(raw_text: str) -> dict[str, object]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in LLM response: {text[:160]!r}")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON value is not an object")
    return parsed


def _parse_llm_report(
    raw_response: str,
    answer: str,
    required_facts: list[str],
    elapsed_ms: float,
) -> CheckReport:
    parsed = _extract_json_object(raw_response)
    raw_claims = parsed.get("claims")
    if not isinstance(raw_claims, list):
        raise ValueError("Missing or non-list 'claims'")
    if answer.strip() and not raw_claims:
        raise ValueError("Returned empty 'claims' for non-empty answer")

    claim_results: list[ClaimResult] = []
    for item in raw_claims:
        if not isinstance(item, dict):
            raise ValueError("Claim entry is not an object")
        verdict_raw = str(item.get("verdict", "")).strip().lower()
        if verdict_raw not in ALLOWED_VERDICTS:
            raise ValueError(f"Invalid verdict: {verdict_raw!r}")
        verdict: ClaimVerdict = verdict_raw  # type: ignore[assignment]
        gate: GateAction = (
            "pass"
            if verdict == "supported"
            else "block"
            if verdict in ("contradicted", "off_topic")
            else "escalate"
        )
        ev = item.get("evidence", "")
        evidence = [ev.strip()] if isinstance(ev, str) and ev.strip() else []
        claim_results.append(
            ClaimResult(
                claim=str(item.get("claim", "")).strip(),
                verdict=verdict,
                gate=gate,
                evidence=evidence,
                retrieval_score=0.0,
                scores={},
                reason=str(item.get("reason", "")).strip(),
            )
        )

    raw_missing = parsed.get("missing_facts", [])
    if not isinstance(raw_missing, list):
        raise ValueError("Non-list 'missing_facts'")

    norm_map = {_normalize_text(f): f for f in required_facts}
    missing_facts: list[MissingFact] = []
    seen: set[str] = set()
    for raw_item in raw_missing:
        text = str(raw_item).strip()
        if not text:
            continue
        canonical = text if text in required_facts else norm_map.get(_normalize_text(text), text)
        if canonical not in seen:
            seen.add(canonical)
            missing_facts.append(
                MissingFact(
                    fact=canonical,
                    entailment_score=0.0,
                    reason="Flagged as missing or contradicted by LLM.",
                )
            )

    overall, gate = _aggregate_overall(claim_results, missing_facts)
    return CheckReport(
        overall=overall,
        gate=gate,
        claims=claim_results,
        missing_facts=missing_facts,
        timing=TimingMs(
            policy_index_ms=0.0,
            segment_ms=0.0,
            retrieve_ms=0.0,
            verify_ms=round(elapsed_ms, 2),
            total_ms=round(elapsed_ms, 2),
            policy_cache_hit=True,
        ),
    )


def _extract_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace").strip()[:400]
    except Exception:
        return str(exc)


class OpenRouterChecker:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_OPENROUTER_MODEL,
        with_reasoning: bool = False,
        min_interval: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 2,
        transport: Callable[[dict[str, object]], dict[str, object]] | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        self._api_key = resolved_key.strip()
        self._transport = transport
        if self._transport is None and not self._api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export it or run without --llm for offline local mode."
            )
        self.model = model
        self.with_reasoning = with_reasoning
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self.model_load_ms = 0.0
        self._pace_lock = threading.Lock()
        self._last_req_start = 0.0

    def index_policy(self, reference: str) -> tuple[_NoopPolicy, float, bool]:
        return _NoopPolicy(sentences=split_sentences(reference, skip_headings=True)), 0.0, True

    def _pace(self) -> None:
        if self.min_interval <= 0.0:
            return
        with self._pace_lock:
            now = time.perf_counter()
            if self._last_req_start > 0.0:
                wait_s = self.min_interval - (now - self._last_req_start)
                if wait_s > 0.0:
                    time.sleep(wait_s)
            self._last_req_start = time.perf_counter()

    def _post_json(self, body: dict[str, object]) -> dict[str, object]:
        if self._transport is not None:
            return self._transport(body)
        req = urllib.request.Request(
            f"{OPENROUTER_API_BASE}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/local/grounded",
                "X-Title": "Grounded Policy Checker",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def check(
        self,
        reference: str,
        answer: str,
        required_facts: list[str] | None = None,
    ) -> CheckReport:
        facts = [f.strip() for f in (required_facts or []) if f.strip()]
        if not answer.strip():
            missing = [
                MissingFact(fact=fact, entailment_score=0.0, reason="Answer is empty.")
                for fact in facts
            ]
            overall, gate = _aggregate_overall([], missing)
            return CheckReport(
                overall=overall,
                gate=gate,
                claims=[],
                missing_facts=missing,
                timing=TimingMs(0.0, 0.0, 0.0, 0.0, 0.0, True),
            )
        if not reference.strip():
            claims = [
                ClaimResult(
                    claim=s,
                    verdict="unsupported",
                    gate="escalate",
                    evidence=[],
                    retrieval_score=0.0,
                    scores={},
                    reason="Reference document is empty.",
                )
                for s in split_sentences(answer, split_semicolon=True, merge_short_openers=True)
            ]
            return CheckReport(
                overall="unsupported",
                gate="escalate",
                claims=claims,
                missing_facts=[],
                timing=TimingMs(0.0, 0.0, 0.0, 0.0, 0.0, True),
            )

        parts = [f"<policy>\n{reference}\n</policy>", f"<answer>\n{answer}\n</answer>"]
        if facts:
            parts.append(
                f"<required_facts>\n{json.dumps(facts, ensure_ascii=False)}\n</required_facts>"
            )
        user_payload = "\n\n".join(parts)

        include_reasoning_flag = not self.with_reasoning
        include_response_format = True
        max_tokens = 2500 if self.with_reasoning else 1500
        attempt = 0
        last_err: Exception | None = None

        while attempt <= self.max_retries:
            body: dict[str, object] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": LLM_INSTRUCTION},
                    {"role": "user", "content": user_payload},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            if include_response_format:
                body["response_format"] = {"type": "json_object"}
            if include_reasoning_flag:
                body["reasoning"] = {"enabled": False}

            self._pace()
            t0 = time.perf_counter()
            try:
                payload = self._post_json(body)
            except urllib.error.HTTPError as exc:
                err_body = _extract_error_body(exc)
                low = err_body.lower()
                if exc.code in (401, 402, 403):
                    raise RuntimeError(f"OpenRouter auth/billing error (HTTP {exc.code}): {err_body}") from exc
                if exc.code == 400:
                    if include_reasoning_flag and "reasoning" in low:
                        include_reasoning_flag = False
                        continue
                    if include_response_format and "response_format" in low:
                        include_response_format = False
                        continue
                    raise RuntimeError(f"OpenRouter bad request (HTTP 400): {err_body}") from exc
                if exc.code == 429:
                    if any(k in low for k in ("per-day", "daily", "free-models-per-day", "quota exceeded")):
                        raise RuntimeError(f"OpenRouter daily quota hit (HTTP 429): {err_body}") from exc
                    if attempt < self.max_retries:
                        retry_after = exc.headers.get("Retry-After") if exc.headers else None
                        try:
                            wait_s = max(1.0, min(60.0, float(retry_after)))
                        except (TypeError, ValueError):
                            wait_s = 15.0
                        attempt += 1
                        time.sleep(wait_s)
                        continue
                last_err = RuntimeError(f"OpenRouter HTTP {exc.code}: {err_body}")
                attempt += 1
                if attempt <= self.max_retries:
                    time.sleep(2.0)
                continue
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                attempt += 1
                if attempt <= self.max_retries:
                    time.sleep(2.0)
                continue

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if "error" in payload and not payload.get("choices"):
                err_msg = json.dumps(payload["error"])[:400]
                last_err = RuntimeError(f"OpenRouter API error: {err_msg}")
                attempt += 1
                if attempt <= self.max_retries:
                    time.sleep(2.0)
                continue

            try:
                choice = payload["choices"][0]  # type: ignore[index]
                msg = choice.get("message") or {}
                content = msg.get("content")
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                raw_response = (content or "").strip()
                if not raw_response:
                    raise ValueError(f"Empty content (finish_reason={choice.get('finish_reason')})")
                return _parse_llm_report(raw_response, answer, facts, elapsed_ms)
            except (KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
                last_err = exc
                attempt += 1
                continue

        raise RuntimeError(f"OpenRouter request failed after {self.max_retries + 1} attempts: {last_err}")
