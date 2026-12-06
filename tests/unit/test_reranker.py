"""Offline unit tests for `retrieval/reranker.py`: ordering, toggle, validation, and OOM paths."""

import sys
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from verilegal.config import Settings
from verilegal.domain.models import Chunk, text_sha256
from verilegal.retrieval import CrossEncoderReranker, RetrievedChunk, get_reranker
from verilegal.retrieval import reranker as reranker_module


class FakeCrossEncoder:
    """Deterministic fake cross-encoder backend supporting canned scores and failure injection."""

    def __init__(self) -> None:
        self.max_length: int | None = 8192
        self._num_labels = 1
        self.calls: list[dict[str, Any]] = []
        self.failures: list[Exception] = []
        self.result: NDArray[np.float32] | None = None
        self.score_by_passage: dict[str, float] = {}
        self.moves: list[str] = []
        self.float_calls = 0

    @property
    def num_labels(self) -> int:
        return self._num_labels

    def predict(
        self,
        inputs: list[tuple[str, str]],
        **kwargs: Any,
    ) -> NDArray[np.float32]:
        self.calls.append({"inputs": list(inputs), **kwargs})
        if self.failures:
            raise self.failures.pop(0)
        if self.result is not None:
            return self.result
        scores = [
            self.score_by_passage.get(passage, float(index) * 0.01)
            for index, (_, passage) in enumerate(inputs)
        ]
        return np.asarray(scores, dtype=np.float32)

    def to(self, device: str) -> "FakeCrossEncoder":
        self.moves.append(device)
        return self

    def float(self) -> "FakeCrossEncoder":
        self.float_calls += 1
        return self


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **({"device": "cpu"} | overrides))


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    role: str = "child",
    parent_id: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_type="regulation_article",
        role=role,  # type: ignore[arg-type]
        text=text,
        source_document="RGPD",
        language="fr",
        parent_id=parent_id,
        text_hash=text_sha256(text),
        regulation="RGPD",
        celex="32016R0679",
        jurisdiction="EU",
        article_number=32,
        paragraph=1 if role == "child" else None,
    )


def _candidate(
    chunk_id: str,
    text: str,
    *,
    rank: int,
    score: float = 0.5,
    parent: Chunk | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=_make_chunk(
            chunk_id,
            text,
            parent_id=parent.chunk_id if parent is not None else None,
        ),
        score=score,
        rank=rank,
        parent=parent,
    )


@pytest.fixture(autouse=True)
def isolate_reranker(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    get_reranker.cache_clear()
    monkeypatch.setattr(reranker_module, "resolve_device", lambda value: value)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Fake RTX 3050")
    yield
    get_reranker.cache_clear()


@pytest.fixture
def backend(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[FakeCrossEncoder, list[tuple[str, str]]]:
    model = FakeCrossEncoder()
    loads: list[tuple[str, str]] = []

    def load(name: str, device: str) -> FakeCrossEncoder:
        loads.append((name, device))
        return model

    monkeypatch.setattr(reranker_module, "_load_model", load)
    return model, loads


def test_rerank_reorders_top_20_to_top_5_and_preserves_parents(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
) -> None:
    model, loads = backend
    parent_art32 = _make_chunk(
        "32016R0679_art32",
        "Article 32 — Sécurité du traitement (parent complet).",
        role="parent",
    )
    candidates = [
        _candidate(
            f"32016R0679_art32_p{idx}",
            f"Passage numéro {idx}",
            rank=idx,
            score=1.0 / idx,
            parent=parent_art32 if idx == 17 else None,
        )
        for idx in range(1, 21)
    ]
    model.score_by_passage = {
        "Passage numéro 17": 0.99,
        "Passage numéro 4": 0.88,
        "Passage numéro 12": 0.77,
        "Passage numéro 1": 0.66,
        "Passage numéro 20": 0.55,
    }

    reranker = CrossEncoderReranker(
        _settings(
            reranker_model_name="local/bge-reranker-v2-m3",
            rerank_batch_size=8,
            rerank_top_n=5,
            max_seq_length=384,
        )
    )
    assert loads == []
    assert reranker.enabled is True
    assert reranker.top_n == 5

    results = reranker.rerank("Mesures de chiffrement", candidates)
    assert loads == [("local/bge-reranker-v2-m3", "cpu")]
    assert model.max_length == 384
    assert model.calls[0] == {
        "inputs": [("Mesures de chiffrement", c.chunk.text) for c in candidates],
        "batch_size": 8,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }
    assert [hit.chunk.chunk_id for hit in results] == [
        "32016R0679_art32_p17",
        "32016R0679_art32_p4",
        "32016R0679_art32_p12",
        "32016R0679_art32_p1",
        "32016R0679_art32_p20",
    ]
    assert [hit.rank for hit in results] == [1, 2, 3, 4, 5]
    assert results[0].score == pytest.approx(0.99)
    assert results[0].parent == parent_art32


def test_rerank_tie_breaks_by_original_candidate_order(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
) -> None:
    model, _ = backend
    model.score_by_passage = {"first": 0.75, "second": 0.75, "third": 0.90}
    candidates = [
        _candidate("c1", "first", rank=1),
        _candidate("c2", "second", rank=2),
        _candidate("c3", "third", rank=3),
    ]
    results = CrossEncoderReranker(_settings(rerank_top_n=3)).rerank("query", candidates)
    assert [hit.chunk.chunk_id for hit in results] == ["c3", "c1", "c2"]
    assert [hit.rank for hit in results] == [1, 2, 3]


def test_disabled_reranker_slices_and_renumbers_without_loading_weights(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
) -> None:
    _, loads = backend
    candidates = [
        _candidate("c1", "alpha", rank=3, score=0.9),
        _candidate("c2", "beta", rank=7, score=0.8),
        _candidate("c3", "gamma", rank=9, score=0.7),
    ]
    reranker = CrossEncoderReranker(_settings(reranker_enabled=False, rerank_top_n=2))
    assert reranker.enabled is False

    results = reranker.rerank("query", candidates)
    assert loads == []
    assert [hit.chunk.chunk_id for hit in results] == ["c1", "c2"]
    assert [hit.rank for hit in results] == [1, 2]
    assert [hit.score for hit in results] == [0.9, 0.8]


def test_top_n_override_and_empty_inputs_do_not_load_weights(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
) -> None:
    model, loads = backend
    reranker = CrossEncoderReranker(_settings())
    assert reranker.rerank("query", []) == []
    assert reranker.score_pairs("query", []) == []
    assert loads == []

    model.score_by_passage = {"a": 0.2, "b": 0.9, "c": 0.5}
    candidates = [
        _candidate("c1", "a", rank=1),
        _candidate("c2", "b", rank=2),
        _candidate("c3", "c", rank=3),
    ]
    top_two = reranker.rerank("query", candidates, top_n=2)
    assert [hit.chunk.chunk_id for hit in top_two] == ["c2", "c3"]


@pytest.mark.parametrize("query", ["", " \n\t"])
def test_blank_query_fails_before_loading_weights(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    query: str,
) -> None:
    _, loads = backend
    candidate = _candidate("c1", "valid passage", rank=1)
    with pytest.raises(ValueError, match="blank"):
        CrossEncoderReranker(_settings()).rerank(query, [candidate])
    assert loads == []


@pytest.mark.parametrize("bad_top_n", [0, -3, True])
def test_invalid_top_n_fails_before_loading_weights(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    bad_top_n: Any,
) -> None:
    _, loads = backend
    candidate = _candidate("c1", "valid passage", rank=1)
    with pytest.raises(ValueError, match="top_n"):
        CrossEncoderReranker(_settings()).rerank("query", [candidate], top_n=bad_top_n)
    assert loads == []


@pytest.mark.parametrize("bad_candidates", ["not-a-sequence", b"bytes", [42], ["chunk"]])
def test_invalid_candidates_fail_before_loading_weights(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    bad_candidates: Any,
) -> None:
    _, loads = backend
    with pytest.raises(TypeError, match=r"candidates|RetrievedChunk"):
        CrossEncoderReranker(_settings()).rerank("query", bad_candidates)
    assert loads == []


def test_cuda_predict_oom_halves_batch_and_retains_reduced_size(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, loads = backend
    model.failures = [
        torch.cuda.OutOfMemoryError("batch 8"),
        torch.cuda.OutOfMemoryError("batch 4"),
    ]
    cleared: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))

    reranker = CrossEncoderReranker(_settings(device="cuda", rerank_batch_size=8))
    scores = reranker.score_pairs("query", ["p1", "p2"])
    assert len(scores) == 2
    assert [call["batch_size"] for call in model.calls] == [8, 4, 2]
    assert reranker.device == "cuda"
    assert reranker.batch_size == 2
    assert len(cleared) == 2
    assert loads == [("BAAI/bge-reranker-v2-m3", "cuda")]

    reranker.score_pairs("query", ["p3"])
    assert model.calls[-1]["batch_size"] == 2


def test_cuda_predict_oom_at_batch_one_moves_model_to_float32_cpu(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, loads = backend
    model.failures = [torch.cuda.OutOfMemoryError("oom") for _ in range(3)]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    reranker = CrossEncoderReranker(_settings(device="cuda", rerank_batch_size=4))
    scores = reranker.score_pairs("query", ["passage"])
    assert len(scores) == 1
    assert [call["batch_size"] for call in model.calls] == [4, 2, 1, 1]
    assert reranker.device == "cpu"
    assert model.moves == ["cpu"]
    assert model.float_calls == 1
    assert len(loads) == 1


def test_cuda_weight_loading_oom_falls_back_directly_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    model = FakeCrossEncoder()

    def load(name: str, device: str) -> FakeCrossEncoder:
        calls.append(device)
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("weights")
        return model

    monkeypatch.setattr(reranker_module, "_load_model", load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    reranker = CrossEncoderReranker(_settings(device="cuda"))
    reranker.score_pairs("query", ["p1"])
    reranker.score_pairs("query", ["p2"])
    assert calls == ["cuda", "cpu"]
    assert reranker.device == "cpu"


@pytest.mark.parametrize("error", [RuntimeError("boom"), torch.cuda.OutOfMemoryError()])
def test_cpu_errors_propagate_without_retrying(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    error: Exception,
) -> None:
    model, _ = backend
    model.failures = [error]
    with pytest.raises(type(error)):
        CrossEncoderReranker(_settings()).score_pairs("query", ["p1"])
    assert len(model.calls) == 1


def test_rejects_multi_label_cross_encoder(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
) -> None:
    model, _ = backend
    model._num_labels = 3
    with pytest.raises(ValueError, match="single-score"):
        CrossEncoderReranker(_settings()).score_pairs("query", ["p1"])


@pytest.mark.parametrize("shape", [(1, 1), (2,), ()])
def test_rejects_unexpected_score_shape(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    shape: tuple[int, ...],
) -> None:
    model, _ = backend
    model.result = np.ones(shape, dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        CrossEncoderReranker(_settings()).score_pairs("query", ["p1"])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_scores(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    bad_value: float,
) -> None:
    model, _ = backend
    model.result = np.asarray([bad_value], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        CrossEncoderReranker(_settings()).score_pairs("query", ["p1"])


def test_get_reranker_returns_cached_lazy_singleton(
    backend: tuple[FakeCrossEncoder, list[tuple[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, loads = backend
    monkeypatch.setattr(reranker_module, "get_settings", lambda: _settings())
    first = get_reranker()
    assert first is get_reranker()
    assert loads == []
    first.score_pairs("q", ["a"])
    get_reranker().score_pairs("q", ["b"])
    assert len(loads) == 1


@pytest.mark.parametrize(("device", "dtype"), [("cpu", torch.float32), ("cuda", torch.float16)])
def test_loader_passes_device_and_dtype_to_cross_encoder(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    dtype: torch.dtype,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    fake = FakeCrossEncoder()

    def constructor(name: str, **kwargs: Any) -> FakeCrossEncoder:
        calls.append((name, kwargs))
        return fake

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=constructor),
    )
    loader: Callable[..., Any] = reranker_module._load_model
    assert loader("configured/reranker", device) is fake
    assert calls == [
        ("configured/reranker", {"device": device, "model_kwargs": {"torch_dtype": dtype}})
    ]
