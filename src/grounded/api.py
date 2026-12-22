from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from grounded.checker import GroundingChecker
from grounded.hybrid import HybridChecker
from grounded.llm import DEFAULT_OPENROUTER_MODEL, OpenRouterChecker
from grounded.nli import DEFAULT_VERIFIER_REPO, RemoteNliVerifier

_CASES_PATH = Path(__file__).resolve().parents[2] / "examples" / "cases.json"


class CheckRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "reference": (
                    "Customers may return unused items within 30 days of delivery. "
                    "Final sale items are not eligible for returns."
                ),
                "answer": "Final sale items can be returned for a full refund.",
                "required_facts": ["Final sale items are not eligible for returns."],
                "mode": "local",
            }
        }
    )

    reference: str
    answer: str
    required_facts: list[str] | None = None
    mode: Literal["local", "llm", "hybrid"] = "local"
    model: str | None = None
    with_reasoning: bool = False


def create_app(
    local_checker: GroundingChecker | None = None,
    llm_factory: Callable[[str, bool], OpenRouterChecker] | None = None,
    nli_service_url: str | None = None,
) -> FastAPI:
    remote_url = (
        nli_service_url
        if nli_service_url is not None
        else os.environ.get("NLI_SERVICE_URL", "")
    ).strip()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.local_checker is None:
            application.state.local_checker = GroundingChecker()
        yield

    application = FastAPI(
        title="grounded",
        description="Check whether an AI support answer stays grounded in a reference policy.",
        version="0.1.0",
        lifespan=lifespan,
    )
    if local_checker is not None:
        application.state.local_checker = local_checker
        application.state.nli_backend = "remote" if isinstance(local_checker.verifier, RemoteNliVerifier) else "in_process"
    elif remote_url:
        application.state.local_checker = GroundingChecker(
            verifier=RemoteNliVerifier(remote_url)
        )
        application.state.nli_backend = "remote"
    else:
        application.state.local_checker = None
        application.state.nli_backend = "in_process"

    @application.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "local_model": DEFAULT_VERIFIER_REPO,
            "nli_backend": application.state.nli_backend,
            "llm_available": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
            "default_llm_model": DEFAULT_OPENROUTER_MODEL,
        }

    @application.get("/examples")
    def examples(
        tier: Literal["showcase", "all"] = Query(default="showcase"),
    ) -> dict[str, object]:
        data = json.loads(_CASES_PATH.read_text(encoding="utf-8"))
        policies = data["policies"]
        raw_cases = (
            [c for c in data["cases"] if c["tier"] in ("core", "stretch")]
            if tier == "showcase"
            else data["cases"]
        )
        items = [
            {
                "id": case["id"],
                "tier": case["tier"],
                "title": case["title"],
                "reference": policies[case["policy_id"]]["text"],
                "answer": case["answer"],
                "required_facts": case.get("required_facts"),
                "expected_overall": case["expected_overall"],
            }
            for case in raw_cases
        ]
        return {"tier": tier, "count": len(items), "cases": items}

    @application.post("/check")
    def check(req: CheckRequest) -> dict[str, object]:
        if req.mode == "local":
            checker = application.state.local_checker
            if checker is None:
                checker = GroundingChecker()
                application.state.local_checker = checker
            try:
                report = checker.check(
                    req.reference,
                    req.answer,
                    required_facts=req.required_facts,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            return {
                "mode": "local",
                "model": DEFAULT_VERIFIER_REPO,
                **report.to_dict(),
            }

        if req.mode == "hybrid":
            checker = application.state.local_checker
            if checker is None:
                checker = GroundingChecker()
                application.state.local_checker = checker
            model_name = req.model or DEFAULT_OPENROUTER_MODEL
            try:
                llm_checker = (
                    llm_factory(model_name, req.with_reasoning)
                    if llm_factory is not None
                    else OpenRouterChecker(
                        model=model_name,
                        with_reasoning=req.with_reasoning,
                    )
                )
                result = HybridChecker(checker, llm_checker).check_with_route(
                    req.reference,
                    req.answer,
                    required_facts=req.required_facts,
                )
            except RuntimeError as exc:
                status = 400 if "OPENROUTER_API_KEY" in str(exc) else 502
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            return {
                "mode": "hybrid",
                "routed_to": result.routed_to,
                "model": result.model,
                **result.report.to_dict(),
            }

        model_name = req.model or DEFAULT_OPENROUTER_MODEL
        try:
            llm_checker = (
                llm_factory(model_name, req.with_reasoning)
                if llm_factory is not None
                else OpenRouterChecker(
                    model=model_name,
                    with_reasoning=req.with_reasoning,
                )
            )
            report = llm_checker.check(
                req.reference,
                req.answer,
                required_facts=req.required_facts,
            )
        except RuntimeError as exc:
            status = 400 if "OPENROUTER_API_KEY" in str(exc) else 502
            raise HTTPException(status_code=status, detail=str(exc)) from exc

        return {
            "mode": "llm",
            "model": model_name,
            **report.to_dict(),
        }

    return application


app = create_app()


def run() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
