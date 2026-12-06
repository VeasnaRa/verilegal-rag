"""Real Qdrant hybrid retrieval smoke test; run with pytest -s to inspect live outputs."""

import pytest
import torch
from _examples import ROOT

from verilegal.config import Settings, get_settings
from verilegal.indexing.embeddings import BgeM3Embedder
from verilegal.indexing.qdrant_store import RegulationStore, create_qdrant_client
from verilegal.indexing.sparse import Bm25Encoder
from verilegal.retrieval import HybridRetriever, RetrievalFilter, RetrievalMode

pytestmark = pytest.mark.integration


def _resolve_settings() -> Settings:
    """Ensure relative Qdrant disk paths resolve against the repository root."""
    settings = get_settings()
    if settings.qdrant_url is None and not settings.qdrant_path.is_absolute():
        return settings.model_copy(update={"qdrant_path": ROOT / settings.qdrant_path})
    return settings


def test_real_hybrid_retrieval(example_question: str) -> None:
    """Query indexed French regulations across dense, BM25, and RRF hybrid modes."""
    settings = _resolve_settings()
    client = create_qdrant_client(settings)
    try:
        if not client.collection_exists(settings.qdrant_regulations_collection):
            pytest.skip(
                f"Collection '{settings.qdrant_regulations_collection}' not indexed yet; "
                "run `uv run verilegal index regulations` first."
            )
        store = RegulationStore(client, collection_name=settings.qdrant_regulations_collection)
        if store.count_points(role="child") == 0:
            pytest.skip("Qdrant regulations collection has 0 child chunks.")

        embedder = BgeM3Embedder(settings)
        sparse_encoder = Bm25Encoder(settings)
        retriever = HybridRetriever(
            client,
            embedder=embedder,
            sparse_encoder=sparse_encoder,
            settings=settings,
        )

        cuda_requested = embedder.device == "cuda"
        if cuda_requested:
            torch.cuda.reset_peak_memory_stats()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(min(previous_threads, 4))
        try:
            modes: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid")
            print(f"\n=== REAL HYBRID RETRIEVER: '{retriever.collection_name}' ===")
            print("Question:", example_question)
            for mode in modes:
                hits = retriever.retrieve(
                    example_question,
                    mode=mode,
                    top_k=5,
                    include_parents=(mode == "hybrid"),
                )
                assert hits, f"Expected non-empty results for mode={mode!r}"
                assert all(hit.chunk.role == "child" for hit in hits)
                print(f"\n[{mode}] top 5:")
                for hit in hits:
                    print(
                        f"  #{hit.rank}  {hit.score:.6f}  "
                        f"{hit.chunk.chunk_id} ({hit.chunk.regulation})"
                    )
                if mode == "hybrid":
                    top_ids = {hit.chunk.chunk_id for hit in hits}
                    assert "32016R0679_art32_p1" in top_ids
                    art32_hit = next(
                        hit for hit in hits if hit.chunk.chunk_id == "32016R0679_art32_p1"
                    )
                    assert art32_hit.parent is not None
                    assert art32_hit.parent.chunk_id == "32016R0679_art32"
                    assert art32_hit.parent.role == "parent"

            dora_only = retriever.retrieve(
                example_question,
                mode="hybrid",
                top_k=3,
                filters=RetrievalFilter(regulations=("dora",)),
            )
            assert dora_only
            assert all(hit.chunk.regulation == "DORA" for hit in dora_only)
        finally:
            torch.set_num_threads(previous_threads)

        if cuda_requested:
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"\nCUDA peak allocated memory: {peak:.3f} GiB")
            assert peak < 3.5, "Keep peak allocated VRAM below 3.5 GiB."
    finally:
        client.close()
