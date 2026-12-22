from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from grounded.checker import CheckReport, GroundingChecker, TimingMs
from grounded.llm import OpenRouterChecker
from grounded.nli import DEFAULT_VERIFIER_REPO

DEFAULT_CONFIDENCE_THRESHOLD = 0.90


def is_high_confidence(
    report: CheckReport, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
) -> bool:
    if report.overall == "off_topic":
        return True
    if (
        report.gate == "pass"
        and bool(report.claims)
        and all(c.scores.get("entailment", 0.0) >= threshold for c in report.claims)
    ):
        return True
    if report.overall == "contradicted" and any(
        c.scores.get("contradiction", 0.0) >= threshold for c in report.claims
    ):
        return True
    return False


@dataclass(frozen=True)
class HybridResult:
    report: CheckReport
    routed_to: Literal["local", "llm"]
    model: str
    local_ms: float


class HybridChecker:
    def __init__(
        self,
        local_checker: GroundingChecker,
        llm_checker: OpenRouterChecker,
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.local_checker = local_checker
        self.llm_checker = llm_checker
        self.confidence_threshold = confidence_threshold

    def check_with_route(
        self,
        reference: str,
        answer: str,
        required_facts: list[str] | None = None,
    ) -> HybridResult:
        local_report = self.local_checker.check(
            reference, answer, required_facts=required_facts
        )
        if is_high_confidence(local_report, self.confidence_threshold):
            return HybridResult(
                report=local_report,
                routed_to="local",
                model=DEFAULT_VERIFIER_REPO,
                local_ms=local_report.timing.total_ms,
            )

        llm_report = self.llm_checker.check(
            reference, answer, required_facts=required_facts
        )
        combined = CheckReport(
            overall=llm_report.overall,
            gate=llm_report.gate,
            claims=llm_report.claims,
            missing_facts=llm_report.missing_facts,
            timing=TimingMs(
                policy_index_ms=local_report.timing.policy_index_ms,
                segment_ms=local_report.timing.segment_ms,
                retrieve_ms=local_report.timing.retrieve_ms,
                verify_ms=round(
                    local_report.timing.verify_ms + llm_report.timing.verify_ms, 2
                ),
                total_ms=round(
                    local_report.timing.total_ms + llm_report.timing.total_ms, 2
                ),
                policy_cache_hit=local_report.timing.policy_cache_hit,
            ),
        )
        return HybridResult(
            report=combined,
            routed_to="llm",
            model=self.llm_checker.model,
            local_ms=local_report.timing.total_ms,
        )

    def check(
        self,
        reference: str,
        answer: str,
        required_facts: list[str] | None = None,
    ) -> CheckReport:
        return self.check_with_route(
            reference, answer, required_facts=required_facts
        ).report
