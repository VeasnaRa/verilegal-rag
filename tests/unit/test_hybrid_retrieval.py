"""Unit tests for `retrieval/hybrid.py`: RRF fusion, mode isolation, filters, and parent lookup."""

from collections.abc import Sequence

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from verilegal.domain.models import Chunk, text_sha256
from verilegal.indexing.embeddings import DenseVector
from verilegal.indexing.qdrant_store import RegulationStore
from verilegal.indexing.sparse import SparseVector
from verilegal.retrieval import (
    HybridRetriever,
    RetrievalFilter,
    RetrievedChunk,
    build_qdrant_filter,
    normalize_regulation_name,
)


class MappedEmbedder:
    """Deterministic 4-d dense encoder double returning canned query vectors."""

    def __init__(self, query_map: dict[str, DenseVector]) -> None:
        self._query_map = query_map
        self.query_calls: list[str] = []

    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[DenseVector]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> DenseVector:
        self.query_calls.append(text)
        return self._query_map[text]


class MappedSparseEncoder:
    """Deterministic sparse encoder double returning canned query sparse vectors."""

    def __init__(self, query_map: dict[str, SparseVector]) -> None:
        self._query_map = query_map
        self.query_calls: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [SparseVector(indices=(1,), values=(1.0,)) for _ in texts]

    def embed_query(self, text: str) -> SparseVector:
        self.query_calls.append(text)
        return self._query_map[text]


def _chunk(
    chunk_id: str,
    text: str,
    *,
    regulation: str = "RGPD",
    celex: str = "32016R0679",
    role: str = "child",
    doc_type: str = "regulation_article",
    parent_id: str | None = None,
    article_number: int | None = 32,
    recital_number: int | None = None,
    language: str = "fr",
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
        regulation=regulation,
        celex=celex,
        jurisdiction="EU",
        article_number=article_number,
        paragraph=1 if role == "child" and doc_type == "regulation_article" else None,
        recital_number=recital_number,
    )


def _seed_test_corpus(client: QdrantClient) -> dict[str, Chunk]:
    store = RegulationStore(client, collection_name="regulations", dense_dim=4)
    store.ensure_collection()

    rgpd_parent = _chunk(
        "32016R0679_art33",
        "Article 33 — Notification à l'autorité de contrôle d'une violation (texte complet).",
        role="parent",
        article_number=33,
    )
    # Chunk A: #2 on dense [0.98, 0.2, 0, 0] and #2 on BM25 token 10 ("72 heures")
    rgpd_both = _chunk(
        "32016R0679_art33_p1",
        "1. En cas de violation, notification dans un délai de 72 heures.",
        parent_id=rgpd_parent.chunk_id,
        article_number=33,
    )
    # Chunk B: #1 on dense [1, 0, 0, 0], zero overlap on BM25 token 10
    rgpd_dense_only = _chunk(
        "32016R0679_art32_p1",
        "1. Pseudonymisation et chiffrement des données personnelles.",
        article_number=32,
    )
    # Chunk C: #1 on BM25 token 10, last (#5) on dense [-0.9, 0, 0.43, 0]
    rgpd_recital = _chunk(
        "32016R0679_rct85",
        "(85) Une violation de données doit être notifiée dans les 72 heures.",
        doc_type="recital",
        article_number=None,
        recital_number=85,
    )
    # Chunk D: DORA article (#3 on dense) and BM25 token 20
    dora_parent = _chunk(
        "32022R2554_art19",
        "Article 19 — Notification des incidents majeurs liés aux TIC.",
        regulation="DORA",
        celex="32022R2554",
        role="parent",
        article_number=19,
    )
    dora_child = _chunk(
        "32022R2554_art19_p1",
        "1. Les entités financières notifient les incidents majeurs liés aux TIC.",
        regulation="DORA",
        celex="32022R2554",
        parent_id=dora_parent.chunk_id,
        article_number=19,
    )
    # Chunk E: AI Act article (#4 on dense)
    aiact_child = _chunk(
        "32024R1689_art73_p1",
        "1. Signalement des incidents graves liés aux systèmes d'IA à haut risque.",
        regulation="AI Act",
        celex="32024R1689",
        article_number=73,
    )

    store.upsert_regulation_chunks(
        parents=[rgpd_parent, dora_parent],
        children=[rgpd_both, rgpd_dense_only, rgpd_recital, dora_child, aiact_child],
        dense_vectors=[
            [0.98, 0.2, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [-0.9, 0.0, 0.43, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.5, 0.86, 0.0, 0.0],
        ],
        sparse_vectors=[
            SparseVector(indices=(10, 30), values=(1.8, 1.0)),
            SparseVector(indices=(99,), values=(1.2,)),
            SparseVector(indices=(10,), values=(2.1,)),
            SparseVector(indices=(20,), values=(1.9,)),
            SparseVector(indices=(40,), values=(1.1,)),
        ],
    )
    return {
        "rgpd_parent": rgpd_parent,
        "rgpd_both": rgpd_both,
        "rgpd_dense_only": rgpd_dense_only,
        "rgpd_recital": rgpd_recital,
        "dora_parent": dora_parent,
        "dora_child": dora_child,
    }


def test_filter_normalization_and_validation() -> None:
    assert normalize_regulation_name("rgpd") == "RGPD"
    assert normalize_regulation_name("AIACT") == "AI Act"
    assert normalize_regulation_name(" AI Act ") == "AI Act"

    flt = RetrievalFilter(regulations=("rgpd", "RGPD", "aiact"), doc_type="recital")
    assert flt.regulations == ("RGPD", "AI Act")
    qfilter = build_qdrant_filter(flt)
    assert qfilter.must is not None
    assert len(qfilter.must) == 4  # role + language + regulation + doc_type

    with pytest.raises(ValidationError, match="unknown regulation"):
        RetrievalFilter(regulations=("nis2",))

    with pytest.raises(ValidationError, match="cannot be empty"):
        RetrievalFilter(regulations=())

    with pytest.raises(ValidationError, match="unsupported corpus language"):
        RetrievalFilter(language="es")

    with pytest.raises(ValidationError, match="article_number and recital_number"):
        RetrievalFilter(article_number=32, recital_number=83)


def test_hybrid_rrf_boosts_consensus_hit_and_isolates_encoder_modes() -> None:
    client = QdrantClient(":memory:")
    try:
        corpus = _seed_test_corpus(client)
        query = "délai de notification 72 heures RGPD"
        embedder = MappedEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        sparse = MappedSparseEncoder({query: SparseVector(indices=(10,), values=(1.0,))})
        retriever = HybridRetriever(client, embedder=embedder, sparse_encoder=sparse)

        # 1. Dense-only: never touches sparse_encoder; rgpd_dense_only ([1,0,0,0]) is #1
        dense_hits = retriever.retrieve(query, mode="dense", top_k=3)
        assert sparse.query_calls == []
        assert embedder.query_calls == [query]
        assert dense_hits[0].chunk.chunk_id == corpus["rgpd_dense_only"].chunk_id
        assert [h.rank for h in dense_hits] == [1, 2, 3]

        # 2. BM25-only: never touches embedder again; only token-10 chunks match
        bm25_hits = retriever.retrieve(query, mode="bm25", top_k=3)
        assert embedder.query_calls == [query]
        assert sparse.query_calls == [query]
        assert [h.chunk.chunk_id for h in bm25_hits] == [
            corpus["rgpd_recital"].chunk_id,
            corpus["rgpd_both"].chunk_id,
        ]

        # 3. Hybrid RRF: rgpd_both appears near top of BOTH dense and BM25, winning rank #1
        hybrid_hits = retriever.retrieve(
            query,
            mode="hybrid",
            top_k=4,
            include_parents=True,
        )
        assert all(isinstance(h, RetrievedChunk) for h in hybrid_hits)
        assert hybrid_hits[0].chunk.chunk_id == corpus["rgpd_both"].chunk_id
        assert hybrid_hits[0].rank == 1
        assert hybrid_hits[0].parent == corpus["rgpd_parent"]

        # Vectorless parents never appear as direct hits, and recitals have parent=None
        hit_ids = {h.chunk.chunk_id for h in hybrid_hits}
        assert corpus["rgpd_parent"].chunk_id not in hit_ids
        assert corpus["dora_parent"].chunk_id not in hit_ids
        recital_hit = next(
            h for h in hybrid_hits if h.chunk.chunk_id == corpus["rgpd_recital"].chunk_id
        )
        assert recital_hit.parent is None
    finally:
        client.close()


def test_scoped_filters_apply_inside_prefetch_and_results() -> None:
    client = QdrantClient(":memory:")
    try:
        corpus = _seed_test_corpus(client)
        query = "notification incident TIC"
        embedder = MappedEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        sparse = MappedSparseEncoder({query: SparseVector(indices=(10, 20), values=(1.0, 1.0))})
        retriever = HybridRetriever(client, embedder=embedder, sparse_encoder=sparse)

        # Restrict to DORA with tiny prefetch_limit=1: filter inside Prefetch ensures DORA is found
        dora_hits = retriever.retrieve(
            query,
            mode="hybrid",
            top_k=5,
            prefetch_limit=1,
            filters=RetrievalFilter(regulations=("dora",)),
            include_parents=True,
        )
        assert [h.chunk.chunk_id for h in dora_hits] == [corpus["dora_child"].chunk_id]
        assert dora_hits[0].parent == corpus["dora_parent"]

        # Filter to recitals only
        recital_hits = retriever.retrieve(
            query,
            mode="hybrid",
            filters=RetrievalFilter(doc_type="recital", recital_number=85),
        )
        assert [h.chunk.chunk_id for h in recital_hits] == [corpus["rgpd_recital"].chunk_id]

        # Filter to exact article_number=32
        art32_hits = retriever.retrieve(
            query,
            mode="dense",
            filters=RetrievalFilter(regulations=("RGPD",), article_number=32),
        )
        assert [h.chunk.chunk_id for h in art32_hits] == [corpus["rgpd_dense_only"].chunk_id]
    finally:
        client.close()


def test_empty_sparse_query_fallback_and_argument_validation() -> None:
    client = QdrantClient(":memory:")
    try:
        corpus = _seed_test_corpus(client)
        stopword_query = "de la le"
        embedder = MappedEmbedder({stopword_query: [1.0, 0.0, 0.0, 0.0]})
        sparse = MappedSparseEncoder({stopword_query: SparseVector(indices=(), values=())})
        retriever = HybridRetriever(client, embedder=embedder, sparse_encoder=sparse)
        assert retriever.collection_name == "regulations"

        # Empty sparse vector returns [] in bm25 mode without error
        assert retriever.retrieve(stopword_query, mode="bm25") == []

        # In hybrid mode, gracefully falls back to dense prefetch
        hybrid_hits = retriever.retrieve(stopword_query, mode="hybrid", top_k=2)
        assert len(hybrid_hits) == 2
        assert hybrid_hits[0].chunk.chunk_id == corpus["rgpd_dense_only"].chunk_id

        with pytest.raises(ValueError, match="non-empty string"):
            retriever.retrieve("   ")

        with pytest.raises(ValueError, match="top_k must be positive"):
            retriever.retrieve(stopword_query, top_k=0)

        with pytest.raises(ValueError, match="prefetch_limit must be positive"):
            retriever.retrieve(stopword_query, prefetch_limit=0)

        with pytest.raises(ValueError, match="collection_name"):
            HybridRetriever(client, collection_name="  ")
    finally:
        client.close()
