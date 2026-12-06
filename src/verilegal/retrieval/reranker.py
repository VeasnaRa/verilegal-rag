"""Lazy BGE cross-encoder reranking (top-k -> top-n) with toggle and CUDA OOM back-off."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol, Self, cast

import numpy as np
import structlog
import torch
from numpy.typing import NDArray

from verilegal.config import Device, Settings, get_settings, resolve_device
from verilegal.indexing._validation import validate_texts
from verilegal.retrieval.hybrid import RetrievedChunk

log = structlog.get_logger(__name__)


class Reranker(Protocol):
    """Cross-encoder reranking contract shared by retrieval evaluation and Q&A pipelines."""

    @property
    def enabled(self) -> bool:
        """Return whether cross-encoder scoring is active (`False` truncates in input order)."""
        ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score or pass through `candidates` for `query` and return at most `top_n` ranked hits."""
        ...


class _CrossEncoderModel(Protocol):
    """Minimal backend interface so unit tests can substitute a fake cross-encoder offline."""

    max_length: int | None

    @property
    def num_labels(self) -> int: ...

    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> NDArray[np.float32]: ...

    def to(self, device: str) -> Self: ...

    def float(self) -> Self: ...


def _load_model(model_name: str, device: Device) -> _CrossEncoderModel:
    from sentence_transformers import CrossEncoder

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CrossEncoder(model_name, device=device, model_kwargs={"torch_dtype": dtype})
    return cast(_CrossEncoderModel, model)


def _validate_candidates(candidates: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise TypeError("candidates must be a sequence of RetrievedChunk instances")
    validated: list[RetrievedChunk] = []
    for index, item in enumerate(candidates):
        if not isinstance(item, RetrievedChunk):
            raise TypeError(f"candidate at position {index} must be a RetrievedChunk")
        validated.append(item)
    return validated


class CrossEncoderReranker:
    """Rerank retrieved passages with a Sentence Transformers cross-encoder (`float16` on CUDA)."""

    def __init__(self, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        self._enabled = cfg.reranker_enabled
        self._model_name = cfg.reranker_model_name
        self._max_seq_length = cfg.max_seq_length
        self._batch_size = cfg.rerank_batch_size
        self._top_n = cfg.rerank_top_n
        self._device: Device = resolve_device(cfg.device)
        self._model: _CrossEncoderModel | None = None

    @property
    def enabled(self) -> bool:
        """Return whether cross-encoder scoring is enabled."""
        return self._enabled

    @property
    def device(self) -> Device:
        """Return the active device, including any CPU fallback after a CUDA OOM."""
        return self._device

    @property
    def batch_size(self) -> int:
        """Return the active prediction batch size, including reductions after a CUDA OOM."""
        return self._batch_size

    @property
    def top_n(self) -> int:
        """Return the default number of reranked passages kept per query."""
        return self._top_n

    def _get_model(self) -> _CrossEncoderModel:
        if self._model is not None:
            return self._model
        try:
            self._model = _load_model(self._model_name, self._device)
        except torch.cuda.OutOfMemoryError:
            if self._device != "cuda":
                raise
            # Batch size cannot reduce weight memory; fall back directly to CPU float32.
            self._device = "cpu"
            log.warning("reranker_load_oom_cpu_fallback", model=self._model_name)
        if self._model is None:
            gc.collect()
            torch.cuda.empty_cache()
            self._model = _load_model(self._model_name, "cpu")
        if self._model.num_labels != 1:
            self._model = None
            raise ValueError("the cross-encoder reranker requires a single-score model")
        self._model.max_length = self._max_seq_length
        log.info(
            "reranker_model_loaded",
            model=self._model_name,
            device=self._device,
            gpu_name=torch.cuda.get_device_name(0) if self._device == "cuda" else None,
        )
        return self._model

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return finite relevance scores for `(query, passage)` pairs in input order."""
        checked_query = validate_texts([query])[0]
        documents = validate_texts(passages)
        if not documents:
            return []
        pairs = [(checked_query, doc) for doc in documents]
        model = self._get_model()
        while True:
            try:
                raw_scores = model.predict(
                    pairs,
                    batch_size=self._batch_size,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                break
            except torch.cuda.OutOfMemoryError:
                if self._device != "cuda":
                    raise
                log.warning("reranker_predict_oom", batch_size=self._batch_size)
            # Release exception traceback frames before emptying the CUDA allocator cache.
            if self._batch_size > 1:
                self._batch_size = max(1, self._batch_size // 2)
            else:
                model = model.to("cpu").float()
                self._model = model
                self._device = "cpu"
                log.warning("reranker_predict_oom_cpu_fallback", model=self._model_name)
            gc.collect()
            torch.cuda.empty_cache()

        scores = np.asarray(raw_scores, dtype=np.float32)
        if scores.shape != (len(documents),):
            raise ValueError(f"unexpected reranker score shape: {scores.shape}")
        if not np.isfinite(scores).all():
            raise ValueError("reranker scores must contain finite values")
        return [float(value) for value in scores]

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """Reorder `candidates` by cross-encoder relevance (or slice in place if disabled)."""
        validate_texts([query])
        items = _validate_candidates(candidates)
        limit = self._top_n if top_n is None else top_n
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("top_n must be a positive integer")
        if not items:
            return []

        if not self._enabled:
            passthrough = [
                item.model_copy(update={"rank": rank})
                for rank, item in enumerate(items[:limit], start=1)
            ]
            log.debug(
                "rerank_skipped",
                candidates=len(items),
                returned=len(passthrough),
            )
            return passthrough

        scores = self.score_pairs(query, [item.chunk.text for item in items])
        ordered = sorted(
            enumerate(zip(items, scores, strict=True)),
            key=lambda entry: (-entry[1][1], entry[0]),
        )
        results = [
            RetrievedChunk(
                chunk=candidate.chunk,
                score=score,
                rank=rank,
                parent=candidate.parent,
            )
            for rank, (_, (candidate, score)) in enumerate(ordered[:limit], start=1)
        ]
        log.debug(
            "rerank_completed",
            candidates=len(items),
            returned=len(results),
            device=self._device,
        )
        return results


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    """Return the process-wide cross-encoder reranker; weights load lazily on first active call."""
    return CrossEncoderReranker(get_settings())
