"""Qdrant hybrid storage for regulation chunks (dense Cosine + BM25 IDF + parent lookup)."""

from __future__ import annotations

import uuid
import warnings
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

import structlog
from qdrant_client import QdrantClient, models

from verilegal.config import Settings, get_settings
from verilegal.domain.models import Chunk
from verilegal.indexing.sparse import SparseVector

if TYPE_CHECKING:
    from verilegal.indexing.embeddings import DenseVector

log = structlog.get_logger(__name__)

DENSE_VECTOR_NAME: Final[str] = "dense"
SPARSE_VECTOR_NAME: Final[str] = "bm25"
CHUNK_ID_NAMESPACE: Final[uuid.UUID] = uuid.UUID("7f9c2a10-6e54-4b8d-9a21-3c4d5e6f7081")

PAYLOAD_INDEX_FIELDS: Final[tuple[tuple[str, models.PayloadSchemaType], ...]] = (
    ("regulation", models.PayloadSchemaType.KEYWORD),
    ("article_number", models.PayloadSchemaType.INTEGER),
    ("doc_type", models.PayloadSchemaType.KEYWORD),
    ("role", models.PayloadSchemaType.KEYWORD),
    ("chunk_id", models.PayloadSchemaType.KEYWORD),
    ("language", models.PayloadSchemaType.KEYWORD),
)


class QdrantStoreError(RuntimeError):
    """Raised when a Qdrant collection schema or stored payload fails validation."""


def chunk_point_id(chunk_id: str) -> str:
    """Map a non-empty `chunk_id` deterministically to a UUIDv5 string accepted by Qdrant."""
    if not chunk_id or not chunk_id.strip():
        raise ValueError("chunk_id must be a non-empty string")
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, chunk_id))


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Open Qdrant via server URL when configured, otherwise embedded persistent disk mode."""
    cfg = settings or get_settings()
    if cfg.qdrant_url is not None:
        log.info("qdrant_client_server", url=cfg.qdrant_url)
        return QdrantClient(url=cfg.qdrant_url, timeout=cfg.qdrant_timeout_seconds)
    cfg.qdrant_path.mkdir(parents=True, exist_ok=True)
    log.info("qdrant_client_local", path=cfg.qdrant_path.as_posix())
    return QdrantClient(path=str(cfg.qdrant_path))


class RegulationStore:
    """Manage the `regulations` hybrid collection, idempotent upserts, and parent lookups."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = "regulations",
        *,
        dense_dim: int = 1024,
        batch_size: int = 128,
    ) -> None:
        if not collection_name or not collection_name.strip():
            raise ValueError("collection_name must be non-empty")
        if dense_dim <= 0:
            raise ValueError("dense_dim must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._client = client
        self._collection_name = collection_name
        self._dense_dim = dense_dim
        self._batch_size = batch_size

    @property
    def collection_name(self) -> str:
        """Return the Qdrant collection name owned by this store."""
        return self._collection_name

    @property
    def dense_dim(self) -> int:
        """Return the expected dense vector dimension."""
        return self._dense_dim

    @property
    def batch_size(self) -> int:
        """Return the point batch size used during upserts."""
        return self._batch_size

    def ensure_collection(self, *, recreate: bool = False) -> bool:
        """Ensure a compatible collection and payload indexes exist; return True if created."""
        exists = self._client.collection_exists(self._collection_name)
        if exists and recreate:
            self._client.delete_collection(self._collection_name)
            log.info("qdrant_collection_deleted", collection=self._collection_name)
            exists = False

        if exists:
            self._validate_existing_collection()
            self._ensure_payload_indexes()
            return False

        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._dense_dim,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )
        self._ensure_payload_indexes()
        log.info(
            "qdrant_collection_created",
            collection=self._collection_name,
            dense_dim=self._dense_dim,
            sparse_modifier="idf",
        )
        return True

    def _validate_existing_collection(self) -> None:
        info = self._client.get_collection(self._collection_name)
        params = info.config.params

        vectors = params.vectors
        if not isinstance(vectors, dict) or DENSE_VECTOR_NAME not in vectors:
            raise QdrantStoreError(
                f"collection {self._collection_name!r} is missing named vector "
                f"{DENSE_VECTOR_NAME!r}; re-run with --recreate"
            )
        dense_cfg = vectors[DENSE_VECTOR_NAME]
        if dense_cfg.size != self._dense_dim or dense_cfg.distance != models.Distance.COSINE:
            raise QdrantStoreError(
                f"collection {self._collection_name!r} has incompatible {DENSE_VECTOR_NAME!r} "
                f"config (size={dense_cfg.size}, distance={dense_cfg.distance}); "
                f"expected size={self._dense_dim}, distance={models.Distance.COSINE}"
            )

        sparse_vectors = params.sparse_vectors
        if not isinstance(sparse_vectors, dict) or SPARSE_VECTOR_NAME not in sparse_vectors:
            raise QdrantStoreError(
                f"collection {self._collection_name!r} is missing sparse vector "
                f"{SPARSE_VECTOR_NAME!r}; re-run with --recreate"
            )
        sparse_cfg = sparse_vectors[SPARSE_VECTOR_NAME]
        if sparse_cfg.modifier != models.Modifier.IDF:
            raise QdrantStoreError(
                f"collection {self._collection_name!r} has incompatible {SPARSE_VECTOR_NAME!r} "
                f"modifier={sparse_cfg.modifier}; expected Modifier.IDF"
            )

    def _ensure_payload_indexes(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Payload indexes have no effect in the local Qdrant.*",
                category=UserWarning,
            )
            for field_name, field_schema in PAYLOAD_INDEX_FIELDS:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                    wait=True,
                )

    def upsert_regulation_chunks(
        self,
        *,
        parents: Sequence[Chunk],
        children: Sequence[Chunk],
        dense_vectors: Sequence[DenseVector],
        sparse_vectors: Sequence[SparseVector],
        prune_stale: bool = True,
    ) -> int:
        """Upsert/Add vectorless parent articles and encoded child chunks; return count."""
        if len(children) != len(dense_vectors) or len(children) != len(sparse_vectors):
            raise ValueError(
                "children, dense_vectors and sparse_vectors must have identical lengths"
            )

        seen_ids: set[str] = set()
        scoped_point_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
        points: list[models.PointStruct] = []

        for parent in parents:
            if parent.role != "parent":
                raise ValueError(f"{parent.chunk_id}: expected role='parent', got {parent.role!r}")
            if parent.chunk_id in seen_ids:
                raise ValueError(f"duplicate chunk_id in upsert batch: {parent.chunk_id}")
            seen_ids.add(parent.chunk_id)

            point_id = chunk_point_id(parent.chunk_id)
            if parent.regulation is not None:
                scoped_point_ids[(parent.regulation, parent.language)].add(point_id)
            parent_vectors: dict[str, models.Vector] = {}
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=parent_vectors,
                    payload=parent.model_dump(mode="json", exclude_none=True),
                )
            )

        for child, dense_vec, sparse_vec in zip(
            children, dense_vectors, sparse_vectors, strict=True
        ):
            if child.role != "child":
                raise ValueError(f"{child.chunk_id}: expected role='child', got {child.role!r}")
            if child.chunk_id in seen_ids:
                raise ValueError(f"duplicate chunk_id in upsert batch: {child.chunk_id}")
            if len(dense_vec) != self._dense_dim:
                raise ValueError(
                    f"{child.chunk_id}: expected {self._dense_dim}-d dense vector, "
                    f"got {len(dense_vec)}"
                )
            seen_ids.add(child.chunk_id)

            point_id = chunk_point_id(child.chunk_id)
            if child.regulation is not None:
                scoped_point_ids[(child.regulation, child.language)].add(point_id)
            child_vectors: dict[str, models.Vector] = {
                DENSE_VECTOR_NAME: list(dense_vec),
                SPARSE_VECTOR_NAME: models.SparseVector(
                    indices=list(sparse_vec.indices),
                    values=list(sparse_vec.values),
                ),
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=child_vectors,
                    payload=child.model_dump(mode="json", exclude_none=True),
                )
            )

        for start in range(0, len(points), self._batch_size):
            batch = points[start : start + self._batch_size]
            self._client.upsert(
                collection_name=self._collection_name,
                points=batch,
                wait=True,
            )

        if prune_stale:
            for (regulation, language), keep_ids in scoped_point_ids.items():
                self._prune_stale_points(
                    regulation=regulation,
                    language=language,
                    keep_ids=keep_ids,
                )

        return len(points)

    def _prune_stale_points(
        self,
        *,
        regulation: str,
        language: str,
        keep_ids: set[str],
    ) -> int:
        scope_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="regulation",
                    match=models.MatchValue(value=regulation),
                ),
                models.FieldCondition(
                    key="language",
                    match=models.MatchValue(value=language),
                ),
            ]
        )
        stale_ids: list[int | str | uuid.UUID] = []
        offset: int | str | uuid.UUID | None = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=scope_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for record in records:
                point_id = str(record.id)
                if point_id not in keep_ids:
                    stale_ids.append(point_id)
            if next_offset is None:
                break
            offset = next_offset

        if stale_ids:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=stale_ids),
                wait=True,
            )
            log.info(
                "qdrant_stale_points_deleted",
                collection=self._collection_name,
                regulation=regulation,
                language=language,
                deleted=len(stale_ids),
            )
        return len(stale_ids)

    def get_chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Retrieve stored chunks (such as parent articles) by `chunk_id` in O(1) ID lookup."""
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return {}
        point_ids: list[int | str | uuid.UUID] = [chunk_point_id(cid) for cid in unique_ids]
        records = self._client.retrieve(
            collection_name=self._collection_name,
            ids=point_ids,
            with_payload=True,
            with_vectors=False,
        )
        by_id: dict[str, Chunk] = {}
        for record in records:
            if record.payload is None:
                raise QdrantStoreError(f"point {record.id!r} has no payload")
            chunk = Chunk.model_validate(record.payload)
            by_id[chunk.chunk_id] = chunk
        return {cid: by_id[cid] for cid in unique_ids if cid in by_id}

    def count_points(
        self,
        *,
        regulation: str | None = None,
        role: str | None = None,
        language: str | None = None,
    ) -> int:
        """Return exact point count in the collection, optionally scoped by payload filters."""
        conditions: list[models.Condition] = []
        if regulation is not None:
            conditions.append(
                models.FieldCondition(key="regulation", match=models.MatchValue(value=regulation))
            )
        if role is not None:
            conditions.append(
                models.FieldCondition(key="role", match=models.MatchValue(value=role))
            )
        if language is not None:
            conditions.append(
                models.FieldCondition(key="language", match=models.MatchValue(value=language))
            )
        count_filter = models.Filter(must=conditions) if conditions else None
        return self._client.count(
            collection_name=self._collection_name,
            count_filter=count_filter,
            exact=True,
        ).count
