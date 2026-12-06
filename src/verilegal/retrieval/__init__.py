"""Hybrid search, exact-reference routing, and cross-encoder reranking over Qdrant."""

from verilegal.retrieval.hybrid import (
    HybridRetriever,
    RetrievalFilter,
    RetrievalMode,
    RetrievedChunk,
    build_qdrant_filter,
    normalize_regulation_name,
)
from verilegal.retrieval.reranker import CrossEncoderReranker, Reranker, get_reranker
from verilegal.retrieval.router import (
    ExactReferenceRouter,
    ExplicitReference,
    extract_references,
)

__all__ = [
    "CrossEncoderReranker",
    "ExactReferenceRouter",
    "ExplicitReference",
    "HybridRetriever",
    "Reranker",
    "RetrievalFilter",
    "RetrievalMode",
    "RetrievedChunk",
    "build_qdrant_filter",
    "extract_references",
    "get_reranker",
    "normalize_regulation_name",
]
