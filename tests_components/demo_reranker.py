"""Inspect real cross-encoder reranking: uv run python tests_components/demo_reranker.py."""

import argparse

import torch
from _examples import EXAMPLE_QUESTION, ROOT

from verilegal.config import Settings, get_settings
from verilegal.domain.models import Chunk
from verilegal.indexing.embeddings import BgeM3Embedder
from verilegal.indexing.qdrant_store import RegulationStore, create_qdrant_client
from verilegal.indexing.sparse import Bm25Encoder
from verilegal.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    RetrievalFilter,
    RetrievedChunk,
)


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


def _print_candidates_preview(candidates: list[RetrievedChunk], preview_count: int) -> None:
    """Print the top hybrid RRF candidates prior to cross-encoder reranking."""
    shown = candidates[:preview_count]
    print(
        f"\n--- Before reranking: Hybrid RRF top {len(shown)} (of {len(candidates)} fetched) ---",
        flush=True,
    )
    for hit in shown:
        chunk = hit.chunk
        print(
            f"  RRF #{hit.rank:<2d}  rrf_score={hit.score:.6f}  {chunk.chunk_id} | "
            f"{chunk.regulation} | {_chunk_heading(chunk)}"
        )


def _print_reranked(
    reranked: list[RetrievedChunk],
    rrf_rank_by_id: dict[str, int],
) -> None:
    """Print cross-encoder reranked hits alongside their previous RRF rank."""
    print(f"\n--- After reranking: Cross-encoder top {len(reranked)} ---", flush=True)
    if not reranked:
        print("  (no matching chunks)")
        return
    for hit in reranked:
        chunk = hit.chunk
        prev_rank = rrf_rank_by_id.get(chunk.chunk_id)
        movement = f"was RRF #{prev_rank}" if prev_rank is not None else "n/a"
        excerpt = " ".join(chunk.text.split())[:180]
        print(
            f"  #{hit.rank} ({movement})  ce_score={hit.score:.6f}  {chunk.chunk_id} | "
            f"{chunk.regulation} | {_chunk_heading(chunk)}"
        )
        print(f"      {excerpt}...")


def main() -> None:
    """Fetch hybrid candidates from Qdrant and rerank them with the configured cross-encoder."""
    base_settings = _resolve_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=EXAMPLE_QUESTION, help="Question to search.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=base_settings.retrieval_top_k,
        help="Number of hybrid RRF candidates fetched before reranking.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=base_settings.rerank_top_n,
        help="Number of top passages kept after cross-encoder reranking.",
    )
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
    top_n: int = args.top_n
    regulations: tuple[str, ...] | None = tuple(args.regulation) if args.regulation else None

    settings = base_settings.model_copy(update={"reranker_enabled": True})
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
        if store.count_points(role="child") == 0:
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
        reranker = CrossEncoderReranker(settings)

        print(
            f"=== Hybrid + Cross-Encoder Reranking: {top_k} -> {top_n} ({target}) ===",
            flush=True,
        )
        print(
            f"Models: dense={settings.embedding_model_name} ({embedder.device}), "
            f"sparse={settings.sparse_model_name} (cpu), "
            f"reranker={settings.reranker_model_name} ({reranker.device})",
            flush=True,
        )
        print(f"Question: {question}")
        print(f"Filter regulations: {filters.regulations or 'ALL'}", flush=True)

        if embedder.device == "cuda" or reranker.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        torch.set_num_threads(min(torch.get_num_threads(), 4))

        candidates = retriever.retrieve(
            question,
            mode="hybrid",
            top_k=top_k,
            filters=filters,
            include_parents=True,
        )
        rrf_rank_by_id = {hit.chunk.chunk_id: hit.rank for hit in candidates}
        _print_candidates_preview(candidates, preview_count=top_n)

        reranked = reranker.rerank(question, candidates, top_n=top_n)
        _print_reranked(reranked, rrf_rank_by_id)

        first_with_parent = next((hit for hit in reranked if hit.parent is not None), None)
        if first_with_parent is not None and first_with_parent.parent is not None:
            parent = first_with_parent.parent
            parent_excerpt = " ".join(parent.text.split())[:240]
            print(
                f"\n--- Preserved parent article for reranked hit #{first_with_parent.rank} "
                f"({first_with_parent.chunk.chunk_id}) ---"
            )
            print(
                f"  Parent ID: {parent.chunk_id} | role={parent.role} | "
                f"chars={len(parent.text)} | {_chunk_heading(parent)}"
            )
            print(f"  Excerpt:   {parent_excerpt}...")

        if embedder.device == "cuda" or reranker.device == "cuda":
            peak_gib = torch.cuda.max_memory_allocated() / 1024**3
            print(f"\nCombined CUDA peak allocated memory: {peak_gib:.3f} GiB (budget < 3.500 GiB)")
    finally:
        client.close()


if __name__ == "__main__":
    main()
