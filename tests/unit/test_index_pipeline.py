"""Unit tests for the regulation indexing pipeline and `verilegal index regulations` CLI."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from verilegal import cli
from verilegal.config import Settings
from verilegal.domain.models import Chunk, text_sha256
from verilegal.indexing.embeddings import DenseVector
from verilegal.indexing.pipeline import IndexingError, IndexStats, index_regulations
from verilegal.indexing.qdrant_store import RegulationStore
from verilegal.indexing.sparse import SparseVector
from verilegal.ingestion.chunking import write_chunks_jsonl

runner = CliRunner()


class FakeEmbedder:
    """Deterministic 4-d dense encoder double recording all encoded batches."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.calls: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[DenseVector]:
        batch = list(texts)
        self.calls.append(batch)
        return [[1.0, float(idx + 1), 0.0, 0.0] for idx in range(len(batch))]

    def embed_query(self, text: str) -> DenseVector:
        return self.embed_documents([text])[0]


class FakeSparseEncoder:
    """Deterministic sparse encoder double recording all encoded batches."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        batch = list(texts)
        self.calls.append(batch)
        return [SparseVector(indices=(idx + 1,), values=(1.0,)) for idx in range(len(batch))]

    def embed_query(self, text: str) -> SparseVector:
        return SparseVector(indices=(1,), values=(1.0,))


def _sample_regulation_chunks(
    regulation: str = "RGPD",
    celex: str = "32016R0679",
    lang: str = "fr",
) -> list[Chunk]:
    parent_text = "Article 32 — Sécurité du traitement\n1. Mesures techniques.\n2. Risques."
    child_1_text = "1. Mesures techniques et organisationnelles appropriées."
    child_2_text = "2. Évaluation des risques liés au traitement."
    recital_text = "(83) Afin de garantir la sécurité et de prévenir tout traitement illicite."
    parent_id = f"{celex}_art32"
    return [
        Chunk(
            chunk_id=parent_id,
            doc_type="regulation_article",
            role="parent",
            text=parent_text,
            source_document=regulation,
            language=lang,
            text_hash=text_sha256(parent_text),
            regulation=regulation,
            celex=celex,
            jurisdiction="EU",
            article_number=32,
        ),
        Chunk(
            chunk_id=f"{parent_id}_p1",
            doc_type="regulation_article",
            role="child",
            parent_id=parent_id,
            text=child_1_text,
            source_document=regulation,
            language=lang,
            text_hash=text_sha256(child_1_text),
            regulation=regulation,
            celex=celex,
            jurisdiction="EU",
            article_number=32,
            paragraph=1,
        ),
        Chunk(
            chunk_id=f"{parent_id}_p2",
            doc_type="regulation_article",
            role="child",
            parent_id=parent_id,
            text=child_2_text,
            source_document=regulation,
            language=lang,
            text_hash=text_sha256(child_2_text),
            regulation=regulation,
            celex=celex,
            jurisdiction="EU",
            article_number=32,
            paragraph=2,
        ),
        Chunk(
            chunk_id=f"{celex}_rct83",
            doc_type="recital",
            role="child",
            text=recital_text,
            source_document=regulation,
            language=lang,
            text_hash=text_sha256(recital_text),
            regulation=regulation,
            celex=celex,
            jurisdiction="EU",
            recital_number=83,
        ),
    ]


def test_index_regulations_encodes_only_children_and_preserves_parents(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=tmp_path / "data" / "qdrant",
        qdrant_url=None,
    )
    chunks = _sample_regulation_chunks()
    write_chunks_jsonl(chunks, settings.processed_dir / "rgpd.fr.jsonl")

    embedder = FakeEmbedder()
    sparse = FakeSparseEncoder()
    client = QdrantClient(":memory:")
    try:
        stats = index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=False,
            settings=settings,
            client=client,
            embedder=embedder,
            sparse_encoder=sparse,
        )
        assert len(stats) == 1
        stat = stats[0]
        assert stat.regulation == "RGPD"
        assert stat.parent_chunks == 1
        assert stat.child_chunks == 2
        assert stat.recital_chunks == 1
        assert stat.upserted_points == 4
        assert stat.collection_points == 4
        assert stat.device == "cpu"
        assert stat.peak_vram_mb is None

        # Only the 3 child chunks (2 paragraphs + 1 recital) were sent to encoders
        expected_texts = [c.text for c in chunks if c.role == "child"]
        assert embedder.calls == [expected_texts]
        assert sparse.calls == [expected_texts]

        # Parent article is stored vectorless and retrievable by parent_id
        store = RegulationStore(client, dense_dim=4)
        parent_lookup = store.get_chunks_by_ids(["32016R0679_art32"])
        assert "32016R0679_art32" in parent_lookup
        assert parent_lookup["32016R0679_art32"].role == "parent"
    finally:
        client.close()


def test_index_regulations_manages_local_disk_client_lifecycle(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "data" / "qdrant"
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        qdrant_path=qdrant_dir,
        qdrant_url=None,
    )
    write_chunks_jsonl(_sample_regulation_chunks(), settings.processed_dir / "rgpd.fr.jsonl")

    # Run twice without passing `client` to verify embedded file lock is cleanly closed
    for _ in range(2):
        stats = index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=False,
            settings=settings,
            embedder=FakeEmbedder(),
            sparse_encoder=FakeSparseEncoder(),
        )
        assert stats[0].collection_points == 4
    assert qdrant_dir.is_dir()


def test_preflight_validation_fails_before_destroying_existing_collection(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", qdrant_url=None)
    write_chunks_jsonl(_sample_regulation_chunks(), settings.processed_dir / "rgpd.fr.jsonl")

    client = QdrantClient(":memory:")
    try:
        index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=False,
            settings=settings,
            client=client,
            embedder=FakeEmbedder(),
            sparse_encoder=FakeSparseEncoder(),
        )
        store = RegulationStore(client, dense_dim=4)
        assert store.count_points() == 4

        # Requesting rgpd + missing dora with recreate=True must fail BEFORE dropping collection
        with pytest.raises(IndexingError, match="ingest regulations"):
            index_regulations(
                ["rgpd", "dora"],
                "fr",
                recreate=True,
                enforce_official_counts=False,
                settings=settings,
                client=client,
                embedder=FakeEmbedder(),
                sparse_encoder=FakeSparseEncoder(),
            )
        assert store.count_points() == 4
    finally:
        client.close()


def test_index_regulations_rejects_invalid_inputs_and_official_count_mismatch(
    tmp_path: Path,
) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", qdrant_url=None)
    rgpd_path = settings.processed_dir / "rgpd.fr.jsonl"
    write_chunks_jsonl(_sample_regulation_chunks(), rgpd_path)

    with pytest.raises(ValueError, match="unsupported language"):
        index_regulations(["rgpd"], "de", settings=settings)

    with pytest.raises(ValueError, match="at least one regulation"):
        index_regulations([], "fr", settings=settings)

    # Official RGPD expects 99 articles and 173 recitals; sample fixture has 1 and 1
    with pytest.raises(IndexingError, match="expected 99 parent articles"):
        index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=True,
            settings=settings,
            embedder=FakeEmbedder(),
            sparse_encoder=FakeSparseEncoder(),
        )

    # Wrong regulation name inside JSONL
    write_chunks_jsonl(
        _sample_regulation_chunks(regulation="DORA", celex="32022R2554"),
        rgpd_path,
    )
    with pytest.raises(IndexingError, match="expected regulation='RGPD'"):
        index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=False,
            settings=settings,
            embedder=FakeEmbedder(),
            sparse_encoder=FakeSparseEncoder(),
        )

    # Empty JSONL file
    rgpd_path.write_text("\n", encoding="utf-8")
    with pytest.raises(IndexingError, match="contains no chunks"):
        index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=False,
            settings=settings,
            embedder=FakeEmbedder(),
            sparse_encoder=FakeSparseEncoder(),
        )


def test_cli_index_regulations_success_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_settings = Settings(_env_file=None, qdrant_url=None, qdrant_path=Path("data/qdrant"))
    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)

    captured: dict[str, object] = {}

    def fake_index(
        sources: Sequence[str] | None,
        lang: str,
        *,
        recreate: bool,
        settings: Settings,
    ) -> list[IndexStats]:
        captured["sources"] = sources
        captured["lang"] = lang
        captured["recreate"] = recreate
        return [
            IndexStats(
                key="rgpd",
                regulation="RGPD",
                language=lang,
                parent_chunks=99,
                child_chunks=522,
                recital_chunks=173,
                upserted_points=794,
                collection_points=794,
                device="cuda",
                peak_vram_mb=1180.4,
            )
        ]

    monkeypatch.setattr(cli, "index_regulations", fake_index)
    result = runner.invoke(app=cli.app, args=["index", "regulations", "-s", "rgpd", "--recreate"])
    assert result.exit_code == 0
    assert captured == {"sources": ["rgpd"], "lang": "fr", "recreate": True}
    assert "RGPD" in result.output
    assert "794" in result.output
    assert "1180.4 MB" in result.output

    def failing_index(*args: object, **kwargs: object) -> list[IndexStats]:
        raise IndexingError("missing processed file")

    monkeypatch.setattr(cli, "index_regulations", failing_index)
    err_result = runner.invoke(app=cli.app, args=["index", "regulations"])
    assert err_result.exit_code == 1
    assert "missing processed file" in err_result.output


def test_index_regulations_tracks_cuda_peak_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    reset_called = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fake_reset() -> None:
        nonlocal reset_called
        reset_called = True

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fake_reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 512 * 1024 * 1024)

    settings = Settings(_env_file=None, data_dir=tmp_path / "data", qdrant_url=None)
    write_chunks_jsonl(_sample_regulation_chunks(), settings.processed_dir / "rgpd.fr.jsonl")

    client = QdrantClient(":memory:")
    try:
        stats = index_regulations(
            ["rgpd"],
            "fr",
            enforce_official_counts=False,
            settings=settings,
            client=client,
            embedder=FakeEmbedder(device="cuda"),
            sparse_encoder=FakeSparseEncoder(),
        )
        assert reset_called is True
        assert stats[0].device == "cuda"
        assert stats[0].peak_vram_mb == 512.0
    finally:
        client.close()
