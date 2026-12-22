from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from grounded.api import create_app
from grounded.checker import ClaimResult, GroundingChecker, _aggregate_overall
from grounded.hybrid import HybridChecker
from grounded.llm import OpenRouterChecker
from grounded.nli import RemoteNliVerifier
from grounded.nli_service import create_nli_app

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "examples" / "cases.json").read_text(encoding="utf-8"))
POLICIES = {pid: entry["text"] for pid, entry in DATA["policies"].items()}
CASES = {case["id"]: case for case in DATA["cases"]}


@pytest.fixture(scope="session")
def checker() -> GroundingChecker:
    return GroundingChecker()


def test_no_regex_or_hardcoded_rules_in_source() -> None:
    for path in (ROOT / "src" / "grounded").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "re" for alias in node.names), path
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", path
        assert "re.compile" not in source, f"Found 're.compile' in {path}"


@pytest.mark.parametrize(
    "case_id",
    [
        "core_supported",
        "core_unsupported",
        "core_in_between",
        "stretch_contradicted",
        "stretch_off_topic",
    ],
)
def test_core_and_stretch_cases(checker: GroundingChecker, case_id: str) -> None:
    case = CASES[case_id]
    report = checker.check(
        POLICIES[case["policy_id"]],
        case["answer"],
        required_facts=case.get("required_facts"),
    )
    if case_id == "core_unsupported":
        assert report.overall in ("unsupported", "contradicted"), report.claims
        assert report.gate != "pass"
        return
    assert report.overall == case["expected_overall"], f"{case_id}: {report.claims}"
    if case_id == "stretch_off_topic":
        assert all(c.scores == {} for c in report.claims)
    if case_id == "stretch_contradicted":
        assert report.gate == "block"


def test_missing_required_facts_flagged(checker: GroundingChecker) -> None:
    case = CASES["stretch_missing_facts"]
    report = checker.check(
        POLICIES[case["policy_id"]],
        case["answer"],
        required_facts=case["required_facts"],
    )
    assert report.overall == "partially_supported"
    assert report.gate == "escalate"
    actual_missing = {m.fact for m in report.missing_facts}
    assert set(case["expected_missing_facts"]).issubset(actual_missing)


def test_policy_cache_reuses_index(checker: GroundingChecker) -> None:
    policy = POLICIES["saas_billing"]
    checker.check(policy, "Workspace admins can cancel anytime from Billing Settings.")
    second = checker.check(
        policy, "Workspace admins can cancel anytime from Billing Settings."
    )
    assert second.timing.policy_cache_hit is True
    assert second.timing.policy_index_ms == 0.0


def test_paraphrase_supported_without_exact_wording(checker: GroundingChecker) -> None:
    case = CASES["retail_paraphrase_refund"]
    report = checker.check(POLICIES[case["policy_id"]], case["answer"])
    assert report.overall == "supported"
    assert report.gate == "pass"
    assert report.claims[0].evidence


def test_empty_answer_and_empty_reference(checker: GroundingChecker) -> None:
    empty_answer = checker.check(
        POLICIES["retail_returns"],
        "   ",
        required_facts=["Final sale items are not eligible for returns."],
    )
    assert empty_answer.claims == []
    assert len(empty_answer.missing_facts) == 1

    empty_ref = checker.check("", "Returns are accepted within 30 days.")
    assert empty_ref.overall == "unsupported"
    assert empty_ref.claims[0].evidence == []


def test_eval_suite_meets_accuracy_floor(checker: GroundingChecker) -> None:
    std_correct = 0
    std_total = 0
    all_correct = 0
    failures: list[str] = []
    for case in DATA["cases"]:
        report = checker.check(
            POLICIES[case["policy_id"]],
            case["answer"],
            required_facts=case.get("required_facts"),
        )
        ok = report.overall == case["expected_overall"]
        expected_missing = case.get("expected_missing_facts")
        if expected_missing is not None:
            ok = ok and set(expected_missing).issubset(
                {m.fact for m in report.missing_facts}
            )
        is_std = case["tier"] != "hard"
        if is_std:
            std_total += 1
        if ok:
            all_correct += 1
            if is_std:
                std_correct += 1
        else:
            failures.append(
                f"{case['id']}: expected {case['expected_overall']}, got {report.overall}"
            )
    std_accuracy = std_correct / std_total
    all_accuracy = all_correct / len(DATA["cases"])
    assert std_accuracy >= 0.90, f"standard={std_accuracy:.2%}; failures={failures}"
    assert all_accuracy >= 0.65, f"all={all_accuracy:.2%}; failures={failures}"


def test_sentence_split_separates_short_followup(checker: GroundingChecker) -> None:
    report = checker.check(
        POLICIES["retail_returns"],
        "Northstar Goods gives loyalty members a $25 birthday voucher every year. Returns are allowed.",
    )
    assert len(report.claims) == 2
    assert report.gate != "pass"


def test_nli_verdict_invariant_to_sibling_claim_length(
    checker: GroundingChecker,
) -> None:
    premise = (
        "Customers may return most items within 30 days of the delivery date. "
        "Customers must include the order number or original receipt with every return shipment."
    )
    target = "Customers automatically earn a $25 loyalty credit for every return shipped before Friday."
    short_sibling = (
        "Customers may return most items within 30 days of the delivery date.",
        "Returns are allowed.",
    )
    long_sibling = (
        "Customers may return most items within 30 days of the delivery date. "
        "Customers can reach support by emailing support@northstargoods.com Monday through Friday from 9am to 6pm ET.",
        "We also send real-time SMS text alerts whenever the package leaves your local sorting facility.",
    )
    with_short = checker.verifier.predict_pairs([(premise, target), short_sibling])[0]
    with_long = checker.verifier.predict_pairs([(premise, target), long_sibling])[0]
    assert with_short == with_long


def test_aggregate_single_partially_supported_claim() -> None:
    claim = ClaimResult(
        claim="Returns take 30 days and include a free pouch.",
        verdict="partially_supported",
        gate="escalate",
        evidence=["Returns within 30 days."],
        retrieval_score=10.0,
        scores={},
        reason="Half supported.",
    )
    overall, gate = _aggregate_overall([claim], [])
    assert overall == "partially_supported"
    assert gate == "escalate"


def test_openrouter_checker_parses_evidence_first_json_and_missing_facts() -> None:
    seen_bodies: list[dict[str, object]] = []

    def fake_transport(body: dict[str, object]) -> dict[str, object]:
        seen_bodies.append(body)
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "```json\n"
                            + json.dumps(
                                {
                                    "claims": [
                                        {
                                            "claim": "Returns are allowed within 30 days.",
                                            "evidence": "Customers may return most items within 30 days.",
                                            "reason": "Direct match.",
                                            "verdict": "supported",
                                        }
                                    ],
                                    "missing_facts": [
                                        "final sale clearance items are not eligible for returns"
                                    ],
                                }
                            )
                            + "\n```"
                        )
                    }
                }
            ]
        }

    llm = OpenRouterChecker(transport=fake_transport)
    req_fact = "Final sale clearance items are not eligible for returns."
    report = llm.check(
        "Customers may return most items within 30 days.",
        "Returns are allowed within 30 days.",
        required_facts=[req_fact],
    )
    assert len(seen_bodies) == 1
    assert seen_bodies[0]["response_format"] == {"type": "json_object"}
    assert seen_bodies[0]["reasoning"] == {"enabled": False}
    assert report.overall == "partially_supported"
    assert report.gate == "escalate"
    assert [m.fact for m in report.missing_facts] == [req_fact]


def test_openrouter_checker_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterChecker()


def test_api_health_and_examples(checker: GroundingChecker) -> None:
    app = create_app(local_checker=checker)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "local_model" in body
        assert "llm_available" in body

        examples = client.get("/examples")
        assert examples.status_code == 200
        ex_body = examples.json()
        assert ex_body["count"] == 6
        assert {"id", "reference", "answer", "expected_overall"} <= set(ex_body["cases"][0])


def test_api_check_local_endpoint(checker: GroundingChecker) -> None:
    app = create_app(local_checker=checker)
    with TestClient(app) as client:
        resp = client.post(
            "/check",
            json={
                "reference": "Final sale items are not eligible for returns.",
                "answer": "Final sale items can be returned for a full refund.",
                "mode": "local",
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["mode"] == "local"
        assert {"overall", "gate", "claims", "missing_facts", "timing"} <= set(payload)
        assert payload["overall"] == "contradicted"
        assert payload["gate"] == "block"


def test_api_check_llm_endpoint_and_missing_key(
    checker: GroundingChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_transport(_body: dict[str, object]) -> dict[str, object]:
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claims": [
                                    {
                                        "claim": "Returns are allowed within 30 days.",
                                        "evidence": "Customers may return items within 30 days.",
                                        "reason": "Matches policy.",
                                        "verdict": "supported",
                                    }
                                ],
                                "missing_facts": ["Final sale items are excluded."],
                            }
                        )
                    }
                }
            ]
        }

    app = create_app(
        local_checker=checker,
        llm_factory=lambda model, with_reasoning: OpenRouterChecker(
            model=model, with_reasoning=with_reasoning, transport=fake_transport
        ),
    )
    with TestClient(app) as client:
        ok = client.post(
            "/check",
            json={
                "reference": "Customers may return items within 30 days.",
                "answer": "Returns are allowed within 30 days.",
                "required_facts": ["Final sale items are excluded."],
                "mode": "llm",
            },
        )
        assert ok.status_code == 200
        payload = ok.json()
        assert payload["mode"] == "llm"
        assert payload["overall"] == "partially_supported"
        assert payload["gate"] == "escalate"

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    app_no_key = create_app(local_checker=checker)
    with TestClient(app_no_key) as client:
        missing = client.post(
            "/check",
            json={
                "reference": "Customers may return items within 30 days.",
                "answer": "Returns are allowed within 30 days.",
                "mode": "llm",
            },
        )
        assert missing.status_code == 400
        assert "OPENROUTER_API_KEY" in missing.json()["detail"]


def test_hybrid_fast_path_skips_llm_on_high_confidence(checker: GroundingChecker) -> None:
    calls: list[dict[str, object]] = []

    def fake_transport(body: dict[str, object]) -> dict[str, object]:
        calls.append(body)
        raise AssertionError("LLM should not be called on high-confidence local verdicts")

    hybrid = HybridChecker(checker, OpenRouterChecker(transport=fake_transport))
    for case_id in ("stretch_off_topic", "stretch_contradicted"):
        case = CASES[case_id]
        result = hybrid.check_with_route(POLICIES[case["policy_id"]], case["answer"])
        assert result.routed_to == "local"
        assert result.report.overall == case["expected_overall"]
    assert calls == []


def test_hybrid_escalates_uncertain_cases_to_llm(checker: GroundingChecker) -> None:
    calls: list[dict[str, object]] = []

    def fake_transport(body: dict[str, object]) -> dict[str, object]:
        calls.append(body)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claims": [
                                    {
                                        "claim": "You can return unused items within 30 days.",
                                        "evidence": "Customers may return most items within 30 days.",
                                        "reason": "Supported.",
                                        "verdict": "supported",
                                    },
                                    {
                                        "claim": "Complimentary garment pouch.",
                                        "evidence": "",
                                        "reason": "Not mentioned.",
                                        "verdict": "unsupported",
                                    },
                                ],
                                "missing_facts": [],
                            }
                        )
                    }
                }
            ]
        }

    case = CASES["core_in_between"]
    hybrid = HybridChecker(checker, OpenRouterChecker(transport=fake_transport))
    result = hybrid.check_with_route(POLICIES[case["policy_id"]], case["answer"])
    assert result.routed_to == "llm"
    assert len(calls) == 1
    assert result.report.overall == "partially_supported"
    assert result.report.timing.total_ms >= result.local_ms


def test_api_check_hybrid_endpoint_and_missing_key(
    checker: GroundingChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_transport(body: dict[str, object]) -> dict[str, object]:
        calls.append(body)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claims": [
                                    {
                                        "claim": "You can return unused items within 30 days.",
                                        "evidence": "30 days.",
                                        "reason": "Supported.",
                                        "verdict": "supported",
                                    },
                                    {
                                        "claim": "Complimentary garment pouch.",
                                        "evidence": "",
                                        "reason": "Unmentioned.",
                                        "verdict": "unsupported",
                                    },
                                ],
                                "missing_facts": [],
                            }
                        )
                    }
                }
            ]
        }

    app = create_app(
        local_checker=checker,
        llm_factory=lambda model, with_reasoning: OpenRouterChecker(
            model=model, with_reasoning=with_reasoning, transport=fake_transport
        ),
    )
    with TestClient(app) as client:
        fast = client.post(
            "/check",
            json={
                "reference": "Final sale items are not eligible for returns.",
                "answer": "Final sale items can be returned for a full refund.",
                "mode": "hybrid",
            },
        )
        assert fast.status_code == 200
        fast_body = fast.json()
        assert fast_body["mode"] == "hybrid"
        assert fast_body["routed_to"] == "local"
        assert fast_body["overall"] == "contradicted"
        assert len(calls) == 0

        case = CASES["core_in_between"]
        esc = client.post(
            "/check",
            json={
                "reference": POLICIES[case["policy_id"]],
                "answer": case["answer"],
                "mode": "hybrid",
            },
        )
        assert esc.status_code == 200
        esc_body = esc.json()
        assert esc_body["mode"] == "hybrid"
        assert esc_body["routed_to"] == "llm"
        assert esc_body["overall"] == "partially_supported"
        assert len(calls) == 1

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    app_no_key = create_app(local_checker=checker)
    with TestClient(app_no_key) as client:
        missing = client.post(
            "/check",
            json={
                "reference": "Final sale items are not eligible for returns.",
                "answer": "Final sale items can be returned for a full refund.",
                "mode": "hybrid",
            },
        )
        assert missing.status_code == 400
        assert "OPENROUTER_API_KEY" in missing.json()["detail"]


def test_nli_service_health_and_predict(checker: GroundingChecker) -> None:
    nli_app = create_nli_app(verifier=checker.verifier)
    pair = (
        "Final sale items are not eligible for returns.",
        "Final sale items can be returned for a full refund.",
    )
    expected = checker.verifier.predict_pairs([pair])
    with TestClient(nli_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        pred = client.post("/predict", json={"pairs": [list(pair)]})
        assert pred.status_code == 200
        assert pred.json()["scores"] == expected


def test_api_remote_nli_backend_skips_local_onnx(
    checker: GroundingChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        payload = json.loads(req.data.decode("utf-8"))
        scores = checker.verifier.predict_pairs([tuple(p) for p in payload["pairs"]])
        return _FakeResp(json.dumps({"scores": scores}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    app = create_app(nli_service_url="http://nli.local:8001")
    assert isinstance(app.state.local_checker.verifier, RemoteNliVerifier)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["nli_backend"] == "remote"

        resp = client.post(
            "/check",
            json={
                "reference": "Final sale items are not eligible for returns.",
                "answer": "Final sale items can be returned for a full refund.",
                "mode": "local",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["overall"] == "contradicted"
        assert resp.json()["gate"] == "block"


def test_api_check_validation_error(checker: GroundingChecker) -> None:
    app = create_app(local_checker=checker)
    with TestClient(app) as client:
        resp = client.post(
            "/check",
            json={"reference": "Returns take 30 days."},
        )
        assert resp.status_code == 422
