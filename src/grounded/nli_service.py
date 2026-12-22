from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from grounded.nli import DEFAULT_VERIFIER_REPO, NliVerifier, OnnxNliVerifier


class PredictRequest(BaseModel):
    pairs: list[tuple[str, str]]


def create_nli_app(verifier: NliVerifier | None = None) -> FastAPI:
    predict_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.verifier is None:
            application.state.verifier = OnnxNliVerifier()
        yield

    application = FastAPI(
        title="grounded-nli",
        description="Dedicated DeBERTa-v3 ONNX NLI worker service for grounded.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.verifier = verifier

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": DEFAULT_VERIFIER_REPO}

    @application.post("/predict")
    def predict(req: PredictRequest) -> dict[str, list[dict[str, float]]]:
        active = application.state.verifier
        if active is None:
            active = OnnxNliVerifier()
            application.state.verifier = active
        with predict_lock:
            scores = active.predict_pairs(req.pairs)
        return {"scores": scores}

    return application


nli_app = create_nli_app()


def run_nli() -> None:
    host = os.environ.get("NLI_HOST", "127.0.0.1")
    port = int(os.environ.get("NLI_PORT", "8001"))
    uvicorn.run(nli_app, host=host, port=port)
