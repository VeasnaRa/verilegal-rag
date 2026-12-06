"""CLI demo for `ExactReferenceRouter`: citation extraction and deterministic Qdrant routing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from verilegal.config import get_settings
from verilegal.indexing.qdrant_store import RegulationStore, create_qdrant_client
from verilegal.retrieval import (
    ExactReferenceRouter,
    HybridRetriever,
    RetrievalFilter,
    RetrievedChunk,
    extract_references,
    get_reranker,
)

DEFAULT_QUERY = (
    "Comparez l'article 33, paragraphe 1, du RGPD et l'article 19, paragraphe 1, de DORA."
)


def _snippet(text: str, width: int = 92) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= width else compact[: width - 1] + "…"


def _print_hits(title: str, hits: Sequence[RetrievedChunk]) -> None:
    print(f"\n--- {title} ({len(hits)} hits) ---")
    for hit in hits:
        para = f" §{hit.chunk.paragraph}" if hit.chunk.paragraph is not None else ""
        pt = f"({hit.chunk.point})" if hit.chunk.point is not None else ""
        loc = (
            f"Art. {hit.chunk.article_number}{para}{pt}"
            if hit.chunk.article_number is not None
            else f"Rct. {hit.chunk.recital_number}"
        )
        print(
            f"  #{hit.rank}  score={hit.score:7.4f}  "
            f"[{hit.chunk.regulation} | {loc} | {hit.chunk.chunk_id}]"
        )
        print(f"       {_snippet(hit.chunk.text)}")


def main() -> None:
    """Run exact-reference extraction and compare hybrid retrieval before vs. after routing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Regulatory question to route.")
    parser.add_argument(
        "--regulation",
        action="append",
        default=None,
        help="Optional regulation scope (`rgpd`, `dora`, `aiact`); repeatable.",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Final results to display.")
    parser.add_argument(
        "--with-reranker",
        action="store_true",
        help="Enable cross-encoder reranking before/within exact-reference routing.",
    )
    args = parser.parse_args()

    settings = get_settings()
    filters = RetrievalFilter(
        regulations=tuple(args.regulation) if args.regulation else None,
        language="fr",
    )
    default_reg = (
        filters.regulations[0]
        if filters.regulations is not None and len(filters.regulations) == 1
        else None
    )

    refs = extract_references(args.query, default_regulation=default_reg)
    print(f"Question: {args.query}")
    print(f"Extracted references ({len(refs)}):")
    for ref in refs:
        print(f"  - {ref.model_dump(exclude_none=True)}")

    client = create_qdrant_client(settings)
    try:
        store = RegulationStore(client, collection_name=settings.qdrant_regulations_collection)
        if store.count_points(role="child", language="fr") == 0:
            raise SystemExit(
                "Collection 'regulations' is empty; run `uv run verilegal index regulations`."
            )

        retriever = HybridRetriever(client, settings=settings)
        candidates = retriever.retrieve(
            args.query,
            mode="hybrid",
            top_k=settings.retrieval_top_k,
            filters=filters,
        )
        reranker = get_reranker() if args.with_reranker else None
        upstream = (
            reranker.rerank(args.query, candidates, top_n=max(args.top_n, 10))
            if reranker is not None
            else candidates
        )

        router = ExactReferenceRouter(client, settings=settings)
        routed = router.route(
            args.query,
            upstream,
            filters=filters,
            reranker=reranker,
            top_n=args.top_n,
            include_parents=True,
        )

        _print_hits("Before exact-reference router", upstream[: args.top_n])
        _print_hits("After exact-reference router", routed)
    finally:
        client.close()


if __name__ == "__main__":
    main()
