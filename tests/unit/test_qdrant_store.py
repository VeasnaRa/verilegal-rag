"""Unit tests for Qdrant hybrid storage, UUIDv5 IDs, parent lookup, and stale pruning."""

import uuid
import warnings
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from verilegal.config import Settings
from verilegal.domain.models import Chunk, text_sha256
from verilegal.indexing import qdrant_store
from verilegal.indexing.qdrant_store import (
    DENSE_VECTOR_NAME,
    PAYLOAD_INDEX_FIELDS,
    SPARSE_VECTOR_NAME,
    QdrantStoreError,
    RegulationStore,
    chunk_point_id,
    create_qdrant_client,
)
from verilegal.indexing.sparse import SparseVector


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    role: str = "child",
    doc_type: str = "regulation_article",
    parent_id: str | None = None,
    regulation: str = "RGPD",
    language: str = "fr",
    article_number: int | None = 32,
    recital_number: int | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        role=role,  # type: ignore[arg-type]
        text=text,
        source_document=regulation,
        language=language,
        parent_id=parent_id,
        text_hash=text_sha256(text),
        section_path=["CHAPITRE IV"],
        regulation=regulation,
        celex="32016R0679",
        jurisdiction="EU",
        chapter="IV",
        article_number=article_number,
        article_title="Sécurité du traitement" if article_number else None,
        paragraph=1 if role == "child" and doc_type == "regulation_article" else None,
        recital_number=recital_number,
        source_url="https://eur-lex.europa.eu/example",
    )


def test_chunk_point_id_is_deterministic_uuid5() -> None:
    first = chunk_point_id("32016R0679_art32_p1")
    second = chunk_point_id("32016R0679_art32_p1")
    other = chunk_point_id("32016R0679_art32_p2")
    assert first == second
    assert first != other
    parsed = uuid.UUID(first)
    assert parsed.version == 5


@pytest.mark.parametrize("bad_id", ["", "   "])
def test_chunk_point_id_rejects_blank(bad_id: str) -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        chunk_point_id(bad_id)


def test_create_qdrant_client_local_and_server_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = tmp_path / "nested" / "qdrant"
    local_settings = Settings(_env_file=None, qdrant_url=None, qdrant_path=local_dir)
    local_client = create_qdrant_client(local_settings)
    try:
        assert local_dir.is_dir()
        assert local_client.get_collections().collections == []
    finally:
        local_client.close()

    captured: dict[str, object] = {}

    class DummyServerClient:
        def __init__(self, *, url: str, timeout: int) -> None:
            captured["url"] = url
            captured["timeout"] = timeout

    monkeypatch.setattr(qdrant_store, "QdrantClient", DummyServerClient)
    server_settings = Settings(
        _env_file=None,
        qdrant_url="http://qdrant.internal:6333",
        qdrant_timeout_seconds=12,
    )
    client = create_qdrant_client(server_settings)
    assert isinstance(client, DummyServerClient)
    assert captured == {"url": "http://qdrant.internal:6333", "timeout": 12}


@pytest.mark.parametrize(
    ("collection_name", "dense_dim", "batch_size"),
    [("", 4, 10), ("   ", 4, 10), ("regulations", 0, 10), ("regulations", 4, 0)],
)
def test_store_constructor_validation(
    collection_name: str, dense_dim: int, batch_size: int
) -> None:
    client = QdrantClient(":memory:")
    try:
        with pytest.raises(ValueError):
            RegulationStore(
                client,
                collection_name=collection_name,
                dense_dim=dense_dim,
                batch_size=batch_size,
            )
    finally:
        client.close()


def test_ensure_collection_creates_validates_and_recreates() -> None:
    client = QdrantClient(":memory:")
    indexed_fields: list[tuple[str, models.PayloadSchemaType]] = []
    original_create_index = client.create_payload_index

    def spy_create_index(
        collection_name: str,
        field_name: str,
        field_schema: models.PayloadSchemaType,
        **kwargs: object,
    ) -> models.UpdateResult:
        indexed_fields.append((field_name, field_schema))
        return original_create_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
            **kwargs,  # type: ignore[arg-type]
        )

    client.create_payload_index = spy_create_index  # type: ignore[method-assign]
    try:
        store = RegulationStore(client, collection_name="regulations", dense_dim=4, batch_size=2)
        assert store.collection_name == "regulations"
        assert store.dense_dim == 4
        assert store.batch_size == 2

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            created = store.ensure_collection()
            reused = store.ensure_collection()
        local_warnings = [w for w in caught if "Payload indexes have no effect" in str(w.message)]
        assert local_warnings == []
        assert created is True
        assert reused is False
        assert indexed_fields[: len(PAYLOAD_INDEX_FIELDS)] == list(PAYLOAD_INDEX_FIELDS)

        recreated = store.ensure_collection(recreate=True)
        assert recreated is True
    finally:
        client.close()


def test_ensure_collection_rejects_incompatible_existing_schemas() -> None:
    client = QdrantClient(":memory:")
    try:
        # 1. Unnamed dense vector instead of named 'dense'
        client.create_collection(
            collection_name="unnamed_vec",
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        with pytest.raises(QdrantStoreError, match="missing named vector 'dense'"):
            RegulationStore(client, "unnamed_vec", dense_dim=4).ensure_collection()

        # 2. Wrong dense dimension
        client.create_collection(
            collection_name="wrong_dim",
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(size=8, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        with pytest.raises(QdrantStoreError, match="incompatible 'dense' config"):
            RegulationStore(client, "wrong_dim", dense_dim=4).ensure_collection()

        # 3. Missing sparse vector
        client.create_collection(
            collection_name="no_sparse",
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(size=4, distance=models.Distance.COSINE)
            },
        )
        with pytest.raises(QdrantStoreError, match="missing sparse vector 'bm25'"):
            RegulationStore(client, "no_sparse", dense_dim=4).ensure_collection()

        # 4. Sparse vector without Modifier.IDF
        client.create_collection(
            collection_name="no_idf",
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(size=4, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE_VECTOR_NAME: models.SparseVectorParams()},
        )
        with pytest.raises(QdrantStoreError, match=r"Modifier\.IDF"):
            RegulationStore(client, "no_idf", dense_dim=4).ensure_collection()
    finally:
        client.close()


def test_upsert_hybrid_rrf_parent_lookup_and_idf_invariance() -> None:
    client = QdrantClient(":memory:")
    try:
        store = RegulationStore(client, dense_dim=4, batch_size=2)
        store.ensure_collection()

        parent = _make_chunk(
            "32016R0679_art32",
            "Article 32 complet : sécurité du traitement et chiffrement.",
            role="parent",
        )
        child_1 = _make_chunk(
            "32016R0679_art32_p1",
            "1. Le responsable met en œuvre la pseudonymisation et le chiffrement.",
            parent_id=parent.chunk_id,
        )
        child_2 = _make_chunk(
            "32016R0679_art32_p2",
            "2. Lors de l'évaluation du niveau de sécurité approprié.",
            parent_id=parent.chunk_id,
        )
        recital = _make_chunk(
            "32016R0679_rct83",
            "(83) Afin de garantir la sécurité et de prévenir tout traitement illicite.",
            doc_type="recital",
            article_number=None,
            recital_number=83,
        )

        # First upsert children ONLY to measure baseline BM25 IDF score
        store.upsert_regulation_chunks(
            parents=[],
            children=[child_1, child_2, recital],
            dense_vectors=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            sparse_vectors=[
                SparseVector(indices=(10, 20), values=(1.5, 1.2)),
                SparseVector(indices=(20, 30), values=(1.1, 0.9)),
                SparseVector(indices=(), values=()),  # empty sparse vector edge case
            ],
        )
        baseline_bm25 = client.query_points(
            collection_name="regulations",
            query=models.SparseVector(indices=[10], values=[1.0]),
            using=SPARSE_VECTOR_NAME,
            limit=5,
        ).points
        assert [p.payload["chunk_id"] for p in baseline_bm25 if p.payload] == [child_1.chunk_id]
        baseline_score = baseline_bm25[0].score

        # Now re-upsert idempotently WITH vectorless parent article
        upserted = store.upsert_regulation_chunks(
            parents=[parent],
            children=[child_1, child_2, recital],
            dense_vectors=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            sparse_vectors=[
                SparseVector(indices=(10, 20), values=(1.5, 1.2)),
                SparseVector(indices=(20, 30), values=(1.1, 0.9)),
                SparseVector(indices=(), values=()),
            ],
        )
        assert upserted == 4
        assert store.count_points() == 4
        assert store.count_points(regulation="RGPD", role="parent", language="fr") == 1
        assert store.count_points(regulation="RGPD", role="child", language="fr") == 3

        # BM25 IDF score must be completely unaffected by vectorless parent point
        after_bm25 = client.query_points(
            collection_name="regulations",
            query=models.SparseVector(indices=[10], values=[1.0]),
            using=SPARSE_VECTOR_NAME,
            limit=5,
        ).points
        assert len(after_bm25) == 1
        assert after_bm25[0].score == pytest.approx(baseline_score)

        # RRF hybrid query never surfaces the vectorless parent chunk
        rrf_hits = client.query_points(
            collection_name="regulations",
            prefetch=[
                models.Prefetch(
                    query=[1.0, 0.0, 0.0, 0.0],
                    using=DENSE_VECTOR_NAME,
                    limit=5,
                ),
                models.Prefetch(
                    query=models.SparseVector(indices=[10, 20], values=[1.0, 1.0]),
                    using=SPARSE_VECTOR_NAME,
                    limit=5,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=5,
        ).points
        hit_ids = [p.payload["chunk_id"] for p in rrf_hits if p.payload]
        assert parent.chunk_id not in hit_ids
        assert hit_ids[0] == child_1.chunk_id

        # O(1) parent lookup by chunk_id reconstructs exact Chunk model
        assert store.get_chunks_by_ids([]) == {}
        fetched = store.get_chunks_by_ids([parent.chunk_id, recital.chunk_id, "nonexistent_id"])
        assert list(fetched) == [parent.chunk_id, recital.chunk_id]
        assert fetched[parent.chunk_id] == parent
        assert fetched[recital.chunk_id] == recital
    finally:
        client.close()


def test_stale_points_are_pruned_per_regulation_and_language_scope() -> None:
    client = QdrantClient(":memory:")
    try:
        store = RegulationStore(client, dense_dim=4)
        store.ensure_collection()

        rgpd_old = _make_chunk("rgpd_old_child", "Ancien paragraphe RGPD.", regulation="RGPD")
        rgpd_keep = _make_chunk("rgpd_keep_child", "Paragraphe RGPD conservé.", regulation="RGPD")
        dora_keep = _make_chunk("dora_keep_child", "Paragraphe DORA conservé.", regulation="DORA")

        vec = [1.0, 0.0, 0.0, 0.0]
        svec = SparseVector(indices=(1,), values=(1.0,))

        store.upsert_regulation_chunks(
            parents=[],
            children=[rgpd_old, rgpd_keep],
            dense_vectors=[vec, vec],
            sparse_vectors=[svec, svec],
        )
        store.upsert_regulation_chunks(
            parents=[],
            children=[dora_keep],
            dense_vectors=[vec],
            sparse_vectors=[svec],
        )
        assert store.count_points() == 3

        # Re-upsert RGPD without rgpd_old -> rgpd_old pruned, dora_keep untouched
        store.upsert_regulation_chunks(
            parents=[],
            children=[rgpd_keep],
            dense_vectors=[vec],
            sparse_vectors=[svec],
            prune_stale=True,
        )
        assert store.count_points(regulation="RGPD") == 1
        assert store.count_points(regulation="DORA") == 1
        assert store.get_chunks_by_ids(["rgpd_old_child"]) == {}
        assert "dora_keep_child" in store.get_chunks_by_ids(["dora_keep_child"])
    finally:
        client.close()


def test_upsert_validation_errors() -> None:
    client = QdrantClient(":memory:")
    try:
        store = RegulationStore(client, dense_dim=4)
        store.ensure_collection()

        parent = _make_chunk("art1", "Article 1", role="parent")
        child = _make_chunk("art1_p1", "1. Paragraphe", parent_id="art1")
        vec = [1.0, 0.0, 0.0, 0.0]
        svec = SparseVector(indices=(1,), values=(1.0,))

        # Mismatched vector count
        with pytest.raises(ValueError, match="identical lengths"):
            store.upsert_regulation_chunks(
                parents=[],
                children=[child],
                dense_vectors=[],
                sparse_vectors=[svec],
            )

        # Child passed in parents
        with pytest.raises(ValueError, match="expected role='parent'"):
            store.upsert_regulation_chunks(
                parents=[child],
                children=[],
                dense_vectors=[],
                sparse_vectors=[],
            )

        # Parent passed in children
        with pytest.raises(ValueError, match="expected role='child'"):
            store.upsert_regulation_chunks(
                parents=[],
                children=[parent],
                dense_vectors=[vec],
                sparse_vectors=[svec],
            )

        # Duplicate chunk_id in batch
        with pytest.raises(ValueError, match="duplicate chunk_id"):
            store.upsert_regulation_chunks(
                parents=[],
                children=[child, child],
                dense_vectors=[vec, vec],
                sparse_vectors=[svec, svec],
            )

        # Wrong dense vector dimension
        with pytest.raises(ValueError, match="expected 4-d dense vector"):
            store.upsert_regulation_chunks(
                parents=[],
                children=[child],
                dense_vectors=[[1.0, 0.0]],
                sparse_vectors=[svec],
            )
    finally:
        client.close()
