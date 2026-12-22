from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from typing import Literal

from grounded.nli import NliVerifier, OnnxNliVerifier

ClaimVerdict = Literal[
    "supported", "partially_supported", "unsupported", "contradicted", "off_topic"
]
GateAction = Literal["pass", "escalate", "block"]

STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "for", "from", "by", "with", "as",
        "into", "about", "that", "this", "these", "those", "it", "its",
        "they", "them", "their", "we", "our", "you", "your", "he", "she",
        "his", "her", "and", "or", "but", "if", "when", "while", "than",
        "then", "so", "do", "does", "did", "has", "have", "had", "will",
        "would", "shall", "should", "can", "could", "may", "might", "must",
    }
)


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: ClaimVerdict
    gate: GateAction
    evidence: list[str]
    retrieval_score: float
    scores: dict[str, float]
    reason: str


@dataclass(frozen=True)
class MissingFact:
    fact: str
    entailment_score: float
    reason: str


@dataclass(frozen=True)
class TimingMs:
    policy_index_ms: float
    segment_ms: float
    retrieve_ms: float
    verify_ms: float
    total_ms: float
    policy_cache_hit: bool


@dataclass(frozen=True)
class CheckReport:
    overall: ClaimVerdict
    gate: GateAction
    claims: list[ClaimResult]
    missing_facts: list[MissingFact]
    timing: TimingMs

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class _CachedPolicy:
    sentences: list[str]
    index: Bm25Index


def _aggregate_overall(
    claims: list[ClaimResult], missing_facts: list[MissingFact]
) -> tuple[ClaimVerdict, GateAction]:
    if not claims:
        if missing_facts:
            return "partially_supported", "escalate"
        return "unsupported", "escalate"
    verdicts = [item.verdict for item in claims]
    has_off_topic = "off_topic" in verdicts
    if all(v == "off_topic" for v in verdicts):
        return "off_topic", "block"
    if any(v == "contradicted" for v in verdicts):
        return "contradicted", "block"
    if all(v == "supported" for v in verdicts):
        if missing_facts:
            return "partially_supported", "escalate"
        return "supported", "pass"
    if any(v in ("supported", "partially_supported") for v in verdicts):
        return "partially_supported", "block" if has_off_topic else "escalate"
    return "unsupported", "block" if has_off_topic else "escalate"


def split_sentences(
    text: str,
    *,
    skip_headings: bool = False,
    split_semicolon: bool = False,
    merge_short_openers: bool = False,
) -> list[str]:
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if skip_headings and line.startswith("#"):
            continue
        words = line.split()
        current: list[str] = []
        for idx, word in enumerate(words):
            current.append(word)
            stripped = word.rstrip("\"' )")
            end_here = False
            if stripped.endswith(("!", "?")):
                end_here = True
            elif split_semicolon and stripped.endswith(";") and idx + 1 < len(words):
                end_here = True
                current[-1] = word[:-1] if word.endswith(";") else word
            elif stripped.endswith(".") and idx + 1 < len(words):
                nxt = words[idx + 1].lstrip("\"'(")
                stem = stripped[:-1]
                is_abbrev = len(stripped) <= 4 and stripped.count(".") >= 2
                if (
                    nxt
                    and (nxt[0].isupper() or nxt[0].isdigit())
                    and not stem.isdigit()
                    and not is_abbrev
                ):
                    end_here = True
            if end_here:
                piece = " ".join(current).strip()
                if piece:
                    sentences.append(piece)
                current = []
        if current:
            piece = " ".join(current).strip()
            if piece:
                sentences.append(piece)
    if merge_short_openers and len(sentences) > 1:
        merged: list[str] = []
        prefix = ""
        for sent in sentences:
            combined = f"{prefix} {sent}".strip() if prefix else sent
            if len(sent.split()) == 1:
                prefix = combined
            else:
                merged.append(combined)
                prefix = ""
        if prefix:
            if merged:
                merged[-1] = f"{merged[-1]} {prefix}"
            else:
                merged.append(prefix)
        return merged
    return sentences


def tokenize(text: str) -> list[str]:
    lower = text.lower()
    n = len(lower)
    tokens: list[str] = []
    buf: list[str] = []
    for i, ch in enumerate(lower):
        if ch.isalnum():
            buf.append(ch)
        elif ch == "." and 0 < i < n - 1 and lower[i - 1].isdigit() and lower[i + 1].isdigit():
            buf.append(ch)
        elif ch == "," and 0 < i < n - 1 and lower[i - 1].isdigit() and lower[i + 1].isdigit():
            continue
        elif buf:
            tok = "".join(buf)
            if tok not in STOPWORDS and (len(tok) > 1 or tok.isdigit()):
                tokens.append(tok)
            buf = []
    if buf:
        tok = "".join(buf)
        if tok not in STOPWORDS and (len(tok) > 1 or tok.isdigit()):
            tokens.append(tok)
    return tokens


class Bm25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.counts: list[Counter[str]] = []
        self.lengths: list[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = tokenize(doc)
            count = Counter(toks)
            self.counts.append(count)
            self.lengths.append(len(toks))
            for term in count:
                df[term] += 1
        n = len(docs)
        self.avgdl = sum(self.lengths) / n if n > 0 else 1.0
        self.idf: dict[str, float] = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        q_toks = tokenize(query)
        if not q_toks or not self.docs:
            return [0.0] * len(self.docs)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        k1 = self.k1
        b = self.b
        out: list[float] = []
        for count, dl in zip(self.counts, self.lengths):
            score = 0.0
            norm = k1 * (1.0 - b + b * (dl / avgdl))
            for term in q_toks:
                tf = count.get(term, 0)
                if tf > 0:
                    score += self.idf.get(term, 0.0) * (tf * (k1 + 1.0)) / (tf + norm)
            out.append(score)
        return out


class GroundingChecker:
    def __init__(
        self,
        verifier: NliVerifier | None = None,
        *,
        max_cache_size: int = 64,
        off_topic_bm25: float = 1.5,
        entailment_high: float = 0.65,
        entailment_mid: float = 0.40,
        contradiction_threshold: float = 0.50,
        required_fact_threshold: float = 0.55,
        intra_threads: int | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.verifier: NliVerifier = (
            OnnxNliVerifier(intra_threads=intra_threads)
            if verifier is None
            else verifier
        )
        self.model_load_ms = (time.perf_counter() - t0) * 1000.0
        self.max_cache_size = max_cache_size
        self.off_topic_bm25 = off_topic_bm25
        self.entailment_high = entailment_high
        self.entailment_mid = entailment_mid
        self.contradiction_threshold = contradiction_threshold
        self.required_fact_threshold = required_fact_threshold
        self._policy_cache: OrderedDict[str, _CachedPolicy] = OrderedDict()
        self._cache_lock = threading.Lock()

    def index_policy(self, reference: str) -> tuple[_CachedPolicy, float, bool]:
        key = hashlib.sha256(reference.encode("utf-8")).hexdigest()
        with self._cache_lock:
            cached = self._policy_cache.get(key)
            if cached is not None:
                self._policy_cache.move_to_end(key)
                return cached, 0.0, True
        t0 = time.perf_counter()
        sentences = split_sentences(reference, skip_headings=True)
        entry = _CachedPolicy(sentences=sentences, index=Bm25Index(sentences))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._cache_lock:
            self._policy_cache[key] = entry
            self._policy_cache.move_to_end(key)
            if len(self._policy_cache) > self.max_cache_size:
                self._policy_cache.popitem(last=False)
        return entry, elapsed_ms, False

    def check_claim(self, reference: str, claim: str) -> ClaimResult:
        report = self.check(reference, claim)
        if report.claims:
            return report.claims[0]
        return ClaimResult(
            claim=claim,
            verdict="unsupported",
            gate="escalate",
            evidence=[],
            retrieval_score=0.0,
            scores={},
            reason="Empty claim text.",
        )

    def check(
        self,
        reference: str,
        answer: str,
        required_facts: list[str] | None = None,
    ) -> CheckReport:
        total_start = time.perf_counter()
        facts = [f.strip() for f in (required_facts or []) if f.strip()]
        policy, policy_index_ms, cache_hit = self.index_policy(reference)

        segment_start = time.perf_counter()
        claims = split_sentences(
            answer,
            skip_headings=False,
            split_semicolon=True,
            merge_short_openers=True,
        )
        segment_ms = (time.perf_counter() - segment_start) * 1000.0

        claim_results: list[ClaimResult] = []
        retrieve_ms = 0.0
        verify_ms = 0.0

        for claim in claims:
            if not policy.sentences:
                claim_results.append(
                    ClaimResult(
                        claim=claim,
                        verdict="unsupported",
                        gate="escalate",
                        evidence=[],
                        retrieval_score=0.0,
                        scores={},
                        reason="Reference document is empty.",
                    )
                )
                continue

            r0 = time.perf_counter()
            row_scores = policy.index.scores(claim)
            best_bm25 = max(row_scores) if row_scores else 0.0
            retrieve_ms += (time.perf_counter() - r0) * 1000.0

            if best_bm25 <= 0.0 or (
                len(policy.sentences) > 3 and best_bm25 < self.off_topic_bm25
            ):
                claim_results.append(
                    ClaimResult(
                        claim=claim,
                        verdict="off_topic",
                        gate="block",
                        evidence=[],
                        retrieval_score=round(best_bm25, 4),
                        scores={},
                        reason=(
                            f"Low BM25 match ({best_bm25:.2f} < "
                            f"{self.off_topic_bm25:.2f}); skipped NLI verifier."
                        ),
                    )
                )
                continue

            ranked = sorted(
                (idx for idx, sc in enumerate(row_scores) if sc > 0.0),
                key=lambda idx: row_scores[idx],
                reverse=True,
            )[:3]
            evidence = [policy.sentences[j] for j in sorted(ranked)]

            v0 = time.perf_counter()
            sc = self.verifier.predict_pairs([(" ".join(evidence), claim)])[0]
            verify_ms += (time.perf_counter() - v0) * 1000.0

            ent = sc.get("entailment", 0.0)
            neu = sc.get("neutral", 0.0)
            con = sc.get("contradiction", 0.0)
            rounded_scores = {k: round(v, 4) for k, v in sc.items()}

            if con >= self.contradiction_threshold and con >= ent:
                verdict: ClaimVerdict = "contradicted"
                gate: GateAction = "block"
                reason = (
                    f"Contradicts matched policy evidence "
                    f"(contradiction={con:.2f}, entailment={ent:.2f})."
                )
            elif ent >= self.entailment_high and ent >= neu:
                verdict = "supported"
                gate = "pass"
                reason = f"Entailed by matched policy evidence (entailment={ent:.2f})."
            elif ent >= self.entailment_mid:
                verdict = "partially_supported"
                gate = "escalate"
                reason = (
                    f"Partial entailment; verify wording or extra detail "
                    f"(entailment={ent:.2f}, neutral={neu:.2f})."
                )
            else:
                verdict = "unsupported"
                gate = "escalate"
                reason = (
                    f"Not proven by matched policy evidence "
                    f"(neutral={neu:.2f}, entailment={ent:.2f})."
                )

            claim_results.append(
                ClaimResult(
                    claim=claim,
                    verdict=verdict,
                    gate=gate,
                    evidence=evidence,
                    retrieval_score=round(best_bm25, 4),
                    scores=rounded_scores,
                    reason=reason,
                )
            )

        missing_facts: list[MissingFact] = []
        if facts:
            if not claims:
                missing_facts = [
                    MissingFact(fact=fact, entailment_score=0.0, reason="Answer is empty.")
                    for fact in facts
                ]
            else:
                r0 = time.perf_counter()
                if self.verifier.count_tokens(answer) <= 250:
                    fact_premises = [answer] * len(facts)
                else:
                    claim_index = Bm25Index(claims)
                    fact_premises = []
                    for fact in facts:
                        f_scores = claim_index.scores(fact)
                        top = sorted(
                            range(len(claims)),
                            key=lambda idx: f_scores[idx],
                            reverse=True,
                        )[:2]
                        fact_premises.append(" ".join(claims[idx] for idx in sorted(top)))
                retrieve_ms += (time.perf_counter() - r0) * 1000.0

                v0 = time.perf_counter()
                f_results = self.verifier.predict_pairs(list(zip(fact_premises, facts)))
                verify_ms += (time.perf_counter() - v0) * 1000.0

                for fact, sc in zip(facts, f_results):
                    ent = sc.get("entailment", 0.0)
                    con = sc.get("contradiction", 0.0)
                    if ent < self.required_fact_threshold or con >= self.contradiction_threshold:
                        reason = (
                            f"Answer contradicts required fact (contradiction={con:.2f})."
                            if con >= self.contradiction_threshold
                            else f"Required fact missing or unclear in answer (entailment={ent:.2f})."
                        )
                        missing_facts.append(
                            MissingFact(fact=fact, entailment_score=round(ent, 4), reason=reason)
                        )

        overall, gate = _aggregate_overall(claim_results, missing_facts)
        total_ms = (time.perf_counter() - total_start) * 1000.0
        return CheckReport(
            overall=overall,
            gate=gate,
            claims=claim_results,
            missing_facts=missing_facts,
            timing=TimingMs(
                policy_index_ms=round(policy_index_ms, 2),
                segment_ms=round(segment_ms, 2),
                retrieve_ms=round(retrieve_ms, 2),
                verify_ms=round(verify_ms, 2),
                total_ms=round(total_ms, 2),
                policy_cache_hit=cache_hit,
            ),
        )


_default_lock = threading.Lock()
_default_checker: GroundingChecker | None = None


def check_grounding(
    reference: str,
    answer: str,
    required_facts: list[str] | None = None,
) -> CheckReport:
    global _default_checker
    with _default_lock:
        if _default_checker is None:
            _default_checker = GroundingChecker()
    return _default_checker.check(reference, answer, required_facts=required_facts)
