"""Hybrid regulation search: dense Cosine + BM25 IDF prefetch fused with Qdrant RRF."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

import structlog
from pydantic import BaseModel, ConfigDict, PositiveInt, field_validator, model_validator
from qdrant_client import QdrantClient, models

from verilegal.config import Settings, get_settings
from verilegal.domain.models import Chunk, DocType
from verilegal.indexing.qdrant_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantStoreError,
    RegulationStore,
)
from verilegal.indexing.sparse import SparseEncoder, get_sparse_encoder
from verilegal.ingestion.sources import LANGUAGES, SOURCES

if TYPE_CHECKING:
    from verilegal.indexing.embeddings import Embedder

log = structlog.get_logger(__name__)

RetrievalMode = Literal["hybrid", "dense", "bm25"]

_CANONICAL_REGULATIONS: dict[str, str] = {
    lookup: source.name
    for key, source in SOURCES.items()
    for lookup in (key.lower(), source.name.lower())
}


def normalize_regulation_name(value: str) -> str:
    """Normalize a source key (`rgpd`, `aiact`) or title (`RGPD`, `AI Act`) to payload form."""
    cleaned = value.strip().lower()
    canonical = _CANONICAL_REGULATIONS.get(cleaned)
    if canonical is None:
        valid = sorted({*SOURCES.keys(), *(s.name for s in SOURCES.values())})
        raise ValueError(f"unknown regulation {value!r}; expected one of {valid}")
    return canonical


class RetrievalFilter(BaseModel):
    """Metadata constraints applied to Qdrant candidate prefetch and final scoring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    regulations: tuple[str, ...] | None = None
    doc_type: DocType | None = None
    article_number: PositiveInt | None = None
    recital_number: PositiveInt | None = None
    language: str | None = "fr"

    @field_validator("regulations", mode="after")
    @classmethod
    def _normalize_regulations(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("regulations filter cannot be empty; pass None for all regulations")
        normalized = tuple(dict.fromkeys(normalize_regulation_name(item) for item in value))
        return normalized

    @field_validator("language", mode="after")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        if value is not None and value not in LANGUAGES:
            raise ValueError(
                f"unsupported corpus language {value!r}; expected one of {sorted(LANGUAGES)}"
            )
        return value

    @model_validator(mode="after")
    def _disjoint_article_and_recital(self) -> Self:
        if self.article_number is not None and self.recital_number is not None:
            raise ValueError("cannot filter by both article_number and recital_number")
        return self


class RetrievedChunk(BaseModel):
    """A ranked child or recital chunk returned from Qdrant, optionally with its parent article."""

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float
    rank: PositiveInt
    parent: Chunk | None = None


def build_qdrant_filter(filters: RetrievalFilter | None = None) -> models.Filter:
    """Build a Qdrant `Filter` enforcing `role='child'` plus any caller metadata constraints."""
    active = filters or RetrievalFilter()
    conditions: list[models.Condition] = [
        models.FieldCondition(key="role", match=models.MatchValue(value="child"))
    ]
    if active.language is not None:
        conditions.append(
            models.FieldCondition(
                key="language",
                match=models.MatchValue(value=active.language),
            )
        )
    if active.regulations is not None:
        conditions.append(
            models.FieldCondition(
                key="regulation",
                match=models.MatchAny(any=list(active.regulations)),
            )
        )
    if active.doc_type is not None:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(value=active.doc_type),
            )
        )
    if active.article_number is not None:
        conditions.append(
            models.FieldCondition(
                key="article_number",
                match=models.MatchValue(value=active.article_number),
            )
        )
    if active.recital_number is not None:
        conditions.append(
            models.FieldCondition(
                key="recital_number",
                match=models.MatchValue(value=active.recital_number),
            )
        )
    return models.Filter(must=conditions)


class HybridRetriever:
    """Query Qdrant `regulations` using dense Cosine, BM25 IDF, or RRF hybrid fusion."""

    def __init__(
        self,
        client: QdrantClient,
        *,
        collection_name: str | None = None,
        embedder: Embedder | None = None,
        sparse_encoder: SparseEncoder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        resolved_collection = (
            self._settings.qdrant_regulations_collection
            if collection_name is None
            else collection_name
        )
        if not resolved_collection or not resolved_collection.strip():
            raise ValueError("collection_name must be non-empty")
        self._client = client
        self._collection_name = resolved_collection
        self._embedder = embedder
        self._sparse_encoder = sparse_encoder

    @property
    def collection_name(self) -> str:
        """Return the Qdrant collection queried by this retriever."""
        return self._collection_name

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            from verilegal.indexing.embeddings import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    def _get_sparse_encoder(self) -> SparseEncoder:
        if self._sparse_encoder is None:
            self._sparse_encoder = get_sparse_encoder()
        return self._sparse_encoder

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
        prefetch_limit: int | None = None,
        filters: RetrievalFilter | None = None,
        include_parents: bool = False,
    ) -> list[RetrievedChunk]:
        """Return ranked child/recital chunks for `query` under `mode` and optional `filters`."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"unsupported retrieval mode {mode!r}")

        k = self._settings.retrieval_top_k if top_k is None else top_k
        if k <= 0:
            raise ValueError("top_k must be positive")
        prefetch_k = max(2 * k, 40) if prefetch_limit is None else prefetch_limit
        if prefetch_k <= 0:
            raise ValueError("prefetch_limit must be positive")

        qfilter = build_qdrant_filter(filters)
        scored_points = self._query_qdrant(
            query,
            mode=mode,
            limit=k,
            prefetch_limit=prefetch_k,
            qfilter=qfilter,
        )
        if not scored_points:
            return []

        decoded: list[tuple[Chunk, float]] = []
        for point in scored_points:
            if point.payload is None:
                raise QdrantStoreError(f"scored point {point.id!r} has no payload")
            decoded.append((Chunk.model_validate(point.payload), float(point.score)))

        parents_by_id: dict[str, Chunk] = {}
        if include_parents:
            parent_ids = [chunk.parent_id for chunk, _ in decoded if chunk.parent_id is not None]
            if parent_ids:
                store = RegulationStore(self._client, collection_name=self._collection_name)
                parents_by_id = store.get_chunks_by_ids(parent_ids)

        results = [
            RetrievedChunk(
                chunk=chunk,
                score=score,
                rank=rank,
                parent=parents_by_id.get(chunk.parent_id) if chunk.parent_id else None,
            )
            for rank, (chunk, score) in enumerate(decoded, start=1)
        ]
        log.debug(
            "retrieval_completed",
            mode=mode,
            hits=len(results),
            top_k=k,
            include_parents=include_parents,
        )
        return results

    def _query_qdrant(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        limit: int,
        prefetch_limit: int,
        qfilter: models.Filter,
    ) -> list[models.ScoredPoint]:
        if mode == "dense":
            dense_vec = self._get_embedder().embed_query(query)
            return self._client.query_points(
                collection_name=self._collection_name,
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                query_filter=qfilter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            ).points

        if mode == "bm25":
            sparse_vec = self._get_sparse_encoder().embed_query(query)
            if not sparse_vec.indices:
                return []
            qdrant_sparse = models.SparseVector(
                indices=list(sparse_vec.indices),
                values=list(sparse_vec.values),
            )
            return self._client.query_points(
                collection_name=self._collection_name,
                query=qdrant_sparse,
                using=SPARSE_VECTOR_NAME,
                query_filter=qfilter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            ).points

        dense_vec = self._get_embedder().embed_query(query)
        sparse_vec = self._get_sparse_encoder().embed_query(query)
        prefetches: list[models.Prefetch] = [
            models.Prefetch(
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                filter=qfilter,
                limit=prefetch_limit,
            )
        ]
        if sparse_vec.indices:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=list(sparse_vec.indices),
                        values=list(sparse_vec.values),
                    ),
                    using=SPARSE_VECTOR_NAME,
                    filter=qfilter,
                    limit=prefetch_limit,
                )
            )
        return self._client.query_points(
            collection_name=self._collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=qfilter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        ).points
