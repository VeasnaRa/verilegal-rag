"""Integration tests requiring a running Qdrant server (e.g. GitHub Actions service container)."""

import uuid

import pytest
from qdrant_client import QdrantClient, models

from verilegal.config import get_settings
from verilegal.domain.models import Chunk, text_sha256
from verilegal.indexing.qdrant_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    RegulationStore,
)
from verilegal.indexing.sparse import SparseVector

pytestmark = pytest.mark.integration


def _server_url() -> str:
    return get_settings().qdrant_url or "http://localhost:6333"


def test_qdrant_is_reachable() -> None:
    client = QdrantClient(url=_server_url(), timeout=5)
    try:
        client.get_collections()
    finally:
        client.close()


def test_regulation_store_hybrid_roundtrip_on_server() -> None:
    client = QdrantClient(url=_server_url(), timeout=10)
    collection = f"test_regulations_{uuid.uuid4().hex[:8]}"
    try:
        store = RegulationStore(client, collection_name=collection, dense_dim=4, batch_size=16)
        assert store.ensure_collection() is True

        parent_text = "Article 32 — Sécurité du traitement"
        child_text = "1. Pseudonymisation et chiffrement des données à caractère personnel."
        parent = Chunk(
            chunk_id="32016R0679_art32",
            doc_type="regulation_article",
            role="parent",
            text=parent_text,
            source_document="RGPD",
            language="fr",
            text_hash=text_sha256(parent_text),
            regulation="RGPD",
            article_number=32,
        )
        child = Chunk(
            chunk_id="32016R0679_art32_p1",
            doc_type="regulation_article",
            role="child",
            parent_id=parent.chunk_id,
            text=child_text,
            source_document="RGPD",
            language="fr",
            text_hash=text_sha256(child_text),
            regulation="RGPD",
            article_number=32,
            paragraph=1,
        )
        store.upsert_regulation_chunks(
            parents=[parent],
            children=[child],
            dense_vectors=[[1.0, 0.0, 0.0, 0.0]],
            sparse_vectors=[SparseVector(indices=(10, 20), values=(1.4, 1.1))],
        )

        hits = client.query_points(
            collection_name=collection,
            prefetch=[
                models.Prefetch(query=[1.0, 0.0, 0.0, 0.0], using=DENSE_VECTOR_NAME, limit=5),
                models.Prefetch(
                    query=models.SparseVector(indices=[10], values=[1.0]),
                    using=SPARSE_VECTOR_NAME,
                    limit=5,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=5,
        ).points
        assert [p.payload["chunk_id"] for p in hits if p.payload] == [child.chunk_id]
        assert store.get_chunks_by_ids([parent.chunk_id])[parent.chunk_id] == parent
    finally:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.close()
