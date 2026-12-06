"""Inspect real Qdrant hybrid retrieval: uv run python tests_components/demo_hybrid.py."""

import argparse

import torch
from _examples import EXAMPLE_QUESTION, ROOT

from verilegal.config import Settings, get_settings
from verilegal.domain.models import Chunk
from verilegal.indexing.embeddings import BgeM3Embedder
from verilegal.indexing.qdrant_store import RegulationStore, create_qdrant_client
from verilegal.indexing.sparse import Bm25Encoder
from verilegal.retrieval import HybridRetriever, RetrievalFilter, RetrievalMode, RetrievedChunk

MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid")


def _resolve_settings() -> Settings:
    """Ensure relative Qdrant disk paths resolve against the repository root."""
    settings = get_settings()
    if settings.qdrant_url is None and not settings.qdrant_path.is_absolute():
        return settings.model_copy(update={"qdrant_path": ROOT / settings.qdrant_path})
    return settings


def _chunk_heading(chunk: Chunk) -> str:
    """Return a compact article or recital label for terminal output."""
    if chunk.doc_type == "recital":
        return f"Recital {chunk.recital_number}"
    title = f" — {chunk.article_title}" if chunk.article_title else ""
    return f"Art. {chunk.article_number}{title}"


def _print_hits(mode: RetrievalMode, hits: list[RetrievedChunk]) -> None:
    """Print ranked chunks for one retrieval mode."""
    print(f"\n--- Mode: {mode} (top {len(hits)}) ---", flush=True)
    if not hits:
        print("  (no matching chunks)")
        return
    for hit in hits:
        chunk = hit.chunk
        excerpt = " ".join(chunk.text.split())[:180]
        print(
            f"  #{hit.rank}  score={hit.score:.6f}  {chunk.chunk_id} | "
            f"{chunk.regulation} | {_chunk_heading(chunk)}"
        )
        print(f"      {excerpt}...")


def main() -> None:
    """Run dense, BM25, and RRF hybrid search against the indexed Qdrant regulations store."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=EXAMPLE_QUESTION, help="Question to search.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results per mode.")
    parser.add_argument(
        "--regulation",
        "-r",
        action="append",
        default=None,
        help="Optional regulation filter (repeatable): rgpd, dora, aiact.",
    )
    args = parser.parse_args()
    question: str = args.question
    top_k: int = args.top_k
    regulations: tuple[str, ...] | None = tuple(args.regulation) if args.regulation else None

    settings = _resolve_settings()
    filters = RetrievalFilter(regulations=regulations)
    target = settings.qdrant_url or settings.qdrant_path.as_posix()

    client = create_qdrant_client(settings)
    try:
        if not client.collection_exists(settings.qdrant_regulations_collection):
            raise RuntimeError(
                f"Missing collection '{settings.qdrant_regulations_collection}' in {target}; "
                "run `uv run verilegal index regulations` first."
            )
        store = RegulationStore(client, collection_name=settings.qdrant_regulations_collection)
        child_count = store.count_points(role="child")
        parent_count = store.count_points(role="parent")
        if child_count == 0:
            raise RuntimeError(
                f"Collection '{settings.qdrant_regulations_collection}' is empty; "
                "run `uv run verilegal index regulations` first."
            )

        embedder = BgeM3Embedder(settings)
        sparse_encoder = Bm25Encoder(settings)
        retriever = HybridRetriever(
            client,
            embedder=embedder,
            sparse_encoder=sparse_encoder,
            settings=settings,
        )

        print(
            f"=== Hybrid retrieval: collection '{retriever.collection_name}' ({target}) ===",
            flush=True,
        )
        print(
            f"Indexed points: {child_count} searchable child/recital chunks, "
            f"{parent_count} parent articles",
            flush=True,
        )
        print(
            f"Encoders: dense={settings.embedding_model_name} ({embedder.device}), "
            f"sparse={settings.sparse_model_name} (cpu)",
            flush=True,
        )
        print(f"Question: {question}")
        print(f"Filter regulations: {filters.regulations or 'ALL'}", flush=True)

        if embedder.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        torch.set_num_threads(min(torch.get_num_threads(), 4))

        hybrid_hits: list[RetrievedChunk] = []
        for mode in MODES:
            include_parents = mode == "hybrid"
            hits = retriever.retrieve(
                question,
                mode=mode,
                top_k=top_k,
                filters=filters,
                include_parents=include_parents,
            )
            _print_hits(mode, hits)
            if mode == "hybrid":
                hybrid_hits = hits

        first_with_parent = next((hit for hit in hybrid_hits if hit.parent is not None), None)
        if first_with_parent is not None and first_with_parent.parent is not None:
            parent = first_with_parent.parent
            parent_excerpt = " ".join(parent.text.split())[:240]
            print(
                f"\n--- Parent article lookup for hybrid hit #{first_with_parent.rank} "
                f"({first_with_parent.chunk.chunk_id}) ---"
            )
            print(
                f"  Parent ID: {parent.chunk_id} | role={parent.role} | "
                f"chars={len(parent.text)} | {_chunk_heading(parent)}"
            )
            print(f"  Excerpt:   {parent_excerpt}...")

        if embedder.device == "cuda":
            peak_gib = torch.cuda.max_memory_allocated() / 1024**3
            print(f"\nCUDA peak allocated memory: {peak_gib:.3f} GiB")
    finally:
        client.close()


if __name__ == "__main__":
    main()
