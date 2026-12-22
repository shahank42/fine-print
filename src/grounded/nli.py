from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import CompiledTokenizer, Encoding, Padding, Tokenizer, Truncation

DEFAULT_VERIFIER_REPO = "Xenova/DeBERTa-v3-base-mnli-fever-anli"
# Xenova's signed model_int8.onnx collapses DeBERTa-v3 logits to neutral; model_quantized.onnx preserves accuracy.
DEFAULT_VERIFIER_ONNX_FILE = "onnx/model_quantized.onnx"
REQUIRED_MODEL_FILES = ("tokenizer.json", "config.json", "tokenizer_config.json")


class NliVerifier(Protocol):
    def count_tokens(self, text: str) -> int: ...
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


def _download_model_files(
    repo_id: str,
    onnx_filename: str = DEFAULT_VERIFIER_ONNX_FILE,
    extra_files: tuple[str, ...] = REQUIRED_MODEL_FILES,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for filename in (onnx_filename, *extra_files):
        paths[filename] = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    return paths


def _make_session(
    onnx_path: Path, intra_threads: int | None = None
) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Capping at 2 threads beat 4 and default (12) on small CPU batches.
    threads = min(2, os.cpu_count() or 1) if intra_threads is None else intra_threads
    if threads > 0:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _load_tokenizer(
    tokenizer_path: Path,
    tokenizer_config_path: Path,
    max_length: int = 512,
) -> CompiledTokenizer:
    config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    raw_pad = config.get("pad_token") or "[PAD]"
    pad_token = raw_pad["content"] if isinstance(raw_pad, dict) else str(raw_pad)

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    pad_id = tokenizer.compile().token_to_id(pad_token)
    tokenizer.padding = Padding(
        pad_id=0 if pad_id is None else pad_id, pad_token=pad_token
    )
    tokenizer.truncation = Truncation(max_length=max_length, strategy="only_first")
    return tokenizer.compile()


def _onnx_dtype(type_str: str) -> type[np.generic]:
    if "float16" in type_str:
        return np.float16
    if "float" in type_str:
        return np.float32
    return np.int64


def _build_feeds(
    session: ort.InferenceSession, encodings: list[Encoding]
) -> dict[str, np.ndarray]:
    inputs = {inp.name: _onnx_dtype(inp.type) for inp in session.get_inputs()}
    feeds: dict[str, np.ndarray] = {
        "input_ids": np.asarray(
            [enc.ids for enc in encodings], dtype=inputs["input_ids"]
        ),
        "attention_mask": np.asarray(
            [enc.attention_mask for enc in encodings], dtype=inputs["attention_mask"]
        ),
    }
    # DeBERTa-v3 exports omit token_type_ids (type_vocab_size=0).
    if "token_type_ids" in inputs:
        feeds["token_type_ids"] = np.asarray(
            [enc.type_ids for enc in encodings], dtype=inputs["token_type_ids"]
        )
    return feeds


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class OnnxNliVerifier:
    def __init__(
        self,
        repo_id: str = DEFAULT_VERIFIER_REPO,
        onnx_filename: str = DEFAULT_VERIFIER_ONNX_FILE,
        max_length: int = 512,
        intra_threads: int | None = None,
    ) -> None:
        self.repo_id = repo_id
        files = _download_model_files(repo_id, onnx_filename)
        config = json.loads(files["config.json"].read_text(encoding="utf-8"))
        # Read label mapping from config.json because checkpoints disagree on 0/1/2 order.
        raw_map = config.get("id2label")
        if not raw_map:
            raise ValueError(f"Model config for {repo_id} is missing id2label")
        self.id2label = {int(idx): str(label).lower() for idx, label in raw_map.items()}
        self.raw_tokenizer = Tokenizer.from_file(str(files["tokenizer.json"])).compile()
        self.tokenizer = _load_tokenizer(
            files["tokenizer.json"],
            files["tokenizer_config.json"],
            max_length=max_length,
        )
        self.session = _make_session(files[onnx_filename], intra_threads=intra_threads)

    def count_tokens(self, text: str) -> int:
        if not text.strip():
            return 0
        return len(self.raw_tokenizer.encode(text, add_special_tokens=False).ids)

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        # Run pairs unpadded so sibling padding lengths cannot shift INT8 quantization scales.
        results: list[dict[str, float]] = []
        for premise, hypothesis in pairs:
            encoding = self.tokenizer.encode((premise, hypothesis))
            feeds = _build_feeds(self.session, [encoding])
            logits = self.session.run(None, feeds)[0].astype(np.float32, copy=False)
            probs = _softmax(logits)[0]
            results.append(
                {self.id2label[idx]: float(probs[idx]) for idx in range(len(probs))}
            )
        return results


class RemoteNliVerifier:
    def __init__(self, base_url: str, *, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def count_tokens(self, text: str) -> int:
        if not text.strip():
            return 0
        return int(len(text.split()) * 1.3)

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        body = json.dumps({"pairs": [[p, h] for p, h in pairs]}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/predict",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(f"NLI service HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"NLI service unreachable at {self.base_url}: {exc}") from exc

        scores = payload.get("scores")
        if not isinstance(scores, list) or len(scores) != len(pairs):
            raise RuntimeError("NLI service returned malformed scores payload")
        return scores
