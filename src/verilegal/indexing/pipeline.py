"""Regulation indexing pipeline: validated JSONL chunks → dense + BM25 vectors → Qdrant."""

from collections.abc import Sequence

import structlog
from pydantic import BaseModel
from qdrant_client import QdrantClient

from verilegal.config import Settings, get_settings
from verilegal.domain.models import Chunk
from verilegal.indexing.embeddings import Embedder, get_embedder
from verilegal.indexing.qdrant_store import RegulationStore, create_qdrant_client
from verilegal.indexing.sparse import SparseEncoder, get_sparse_encoder
from verilegal.ingestion.chunking import read_chunks_jsonl, validate_chunks
from verilegal.ingestion.pipeline import processed_path
from verilegal.ingestion.sources import LANGUAGES, SOURCES, RegulationSource, get_source

log = structlog.get_logger(__name__)


class IndexingError(RuntimeError):
    """Raised when processed chunk files are missing, invalid, or incomplete before indexing."""


class IndexStats(BaseModel):
    """Summary metrics recorded after indexing one regulation into Qdrant."""

    key: str
    regulation: str
    language: str
    parent_chunks: int
    child_chunks: int
    recital_chunks: int
    upserted_points: int
    collection_points: int
    device: str
    peak_vram_mb: float | None = None


def _load_validated_source(
    key: str,
    lang: str,
    settings: Settings,
    *,
    enforce_official_counts: bool,
) -> tuple[RegulationSource, list[Chunk]]:
    source = get_source(key)
    path = processed_path(settings.processed_dir, key, lang)
    if not path.exists():
        raise IndexingError(
            f"{source.name}: processed file {path} is missing; "
            "run `uv run verilegal ingest regulations` first"
        )
    try:
        chunks = read_chunks_jsonl(path)
    except (OSError, ValueError) as exc:
        raise IndexingError(f"{source.name}: failed to read {path}: {exc}") from exc

    if not chunks:
        raise IndexingError(f"{source.name}: {path} contains no chunks")

    problems = validate_chunks(chunks)
    wrong_reg = [c.chunk_id for c in chunks if c.regulation != source.name]
    if wrong_reg:
        problems.append(f"expected regulation={source.name!r}, mismatched chunks: {wrong_reg[:3]}")
    wrong_lang = [c.chunk_id for c in chunks if c.language != lang]
    if wrong_lang:
        problems.append(f"expected language={lang!r}, mismatched chunks: {wrong_lang[:3]}")

    if enforce_official_counts:
        parent_count = sum(c.role == "parent" for c in chunks)
        recital_count = sum(c.doc_type == "recital" for c in chunks)
        if parent_count != source.expected_articles:
            problems.append(
                f"expected {source.expected_articles} parent articles, got {parent_count}"
            )
        if recital_count != source.expected_recitals:
            problems.append(f"expected {source.expected_recitals} recitals, got {recital_count}")

    if problems:
        raise IndexingError(f"{source.name} ({path}): " + "; ".join(problems))
    return source, chunks


def _reset_cuda_peak_if_active(embedder: Embedder) -> bool:
    if getattr(embedder, "device", "cpu") != "cuda":
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    torch.cuda.reset_peak_memory_stats()
    return True


def _read_cuda_peak_mb(embedder: Embedder, tracking_started: bool) -> float | None:
    if not tracking_started or getattr(embedder, "device", "cpu") != "cuda":
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)


def index_regulations(
    sources: Sequence[str] | None = None,
    lang: str = "fr",
    *,
    recreate: bool = False,
    enforce_official_counts: bool = True,
    settings: Settings | None = None,
    client: QdrantClient | None = None,
    embedder: Embedder | None = None,
    sparse_encoder: SparseEncoder | None = None,
) -> list[IndexStats]:
    """Load validated JSONL chunks, encode retrievable children, and upsert into Qdrant."""
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported language {lang!r}; expected one of {sorted(LANGUAGES)}")

    requested = list(SOURCES) if sources is None else list(dict.fromkeys(sources))
    if not requested:
        raise ValueError("at least one regulation source is required")

    cfg = settings or get_settings()
    loaded = [
        _load_validated_source(
            key,
            lang,
            cfg,
            enforce_official_counts=enforce_official_counts,
        )
        for key in requested
    ]

    dense = embedder or get_embedder()
    sparse = sparse_encoder or get_sparse_encoder()
    owns_client = client is None
    qdrant = client or create_qdrant_client(cfg)

    try:
        store = RegulationStore(
            qdrant,
            collection_name=cfg.qdrant_regulations_collection,
            dense_dim=dense.dimension,
            batch_size=cfg.qdrant_upsert_batch_size,
        )
        store.ensure_collection(recreate=recreate)

        results: list[IndexStats] = []
        for source, chunks in loaded:
            parents = [c for c in chunks if c.role == "parent"]
            retrievable = [c for c in chunks if c.role == "child"]
            texts = [c.text for c in retrievable]

            tracking_cuda = _reset_cuda_peak_if_active(dense)
            dense_vectors = dense.embed_documents(texts)
            sparse_vectors = sparse.embed_documents(texts)
            peak_vram_mb = _read_cuda_peak_mb(dense, tracking_cuda)
            device_used = str(getattr(dense, "device", "cpu"))

            upserted = store.upsert_regulation_chunks(
                parents=parents,
                children=retrievable,
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
                prune_stale=True,
            )
            stored = store.count_points(regulation=source.name, language=lang)

            stat = IndexStats(
                key=source.key,
                regulation=source.name,
                language=lang,
                parent_chunks=len(parents),
                child_chunks=sum(c.doc_type == "regulation_article" for c in retrievable),
                recital_chunks=sum(c.doc_type == "recital" for c in retrievable),
                upserted_points=upserted,
                collection_points=stored,
                device=device_used,
                peak_vram_mb=peak_vram_mb,
            )
            log.info(
                "regulation_indexed",
                regulation=stat.regulation,
                language=stat.language,
                parents=stat.parent_chunks,
                children=stat.child_chunks,
                recitals=stat.recital_chunks,
                upserted=stat.upserted_points,
                stored=stat.collection_points,
                device=stat.device,
                peak_vram_mb=stat.peak_vram_mb,
            )
            results.append(stat)

        return results
    finally:
        if owns_client:
            qdrant.close()
