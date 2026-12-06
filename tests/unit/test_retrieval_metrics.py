"""Unit tests for `evaluation/retrieval_metrics.py`: IR formulas, slices, and offline ablation."""

import math
from collections.abc import Sequence

import pytest
from qdrant_client import QdrantClient

from verilegal.config import Settings
from verilegal.domain.models import Chunk, text_sha256
from verilegal.evaluation import (
    ABLATION_MODES,
    RelevanceEvidence,
    RetrievalEvalError,
    RetrievalQuery,
    build_configuration_report,
    evaluate_query_ranking,
    full_coverage_at_k,
    hit_at_k,
    ndcg_at_k,
    percentile_ms,
    recall_at_k,
    reciprocal_rank_at_k,
    render_ablation_markdown,
    run_retrieval_evaluation,
    summarize_query_results,
)
from verilegal.indexing.embeddings import DenseVector
from verilegal.indexing.qdrant_store import RegulationStore
from verilegal.indexing.sparse import SparseVector
from verilegal.retrieval.hybrid import RetrievedChunk


class _FakeEmbedder:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[DenseVector]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> DenseVector:
        if "minimisation" in text.lower() or "minimization" in text.lower():
            return [0.0, 1.0, 0.0, 0.0]
        return [1.0, 0.0, 0.0, 0.0]


class _FakeSparseEncoder:
    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [SparseVector(indices=(1,), values=(1.0,)) for _ in texts]

    def embed_query(self, text: str) -> SparseVector:
        if "72 heures" in text.lower() or "article 33" in text.lower():
            return SparseVector(indices=(10,), values=(2.0,))
        return SparseVector(indices=(20,), values=(1.5,))


class _FakeReranker:
    @property
    def enabled(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        limit = len(candidates) if top_n is None else top_n
        lowered = query.lower()
        scored = sorted(
            candidates,
            key=lambda item: (
                1.0
                if (
                    ("minimisation" in lowered and "minimisation" in item.chunk.text.lower())
                    or ("minimization" in lowered and "minimisation" in item.chunk.text.lower())
                    or ("72 heures" in lowered and "72 heures" in item.chunk.text.lower())
                    or ("incidents" in lowered and "incidents" in item.chunk.text.lower())
                )
                else 0.0
            ),
            reverse=True,
        )
        return [
            item.model_copy(update={"score": 5.0 - rank * 0.1, "rank": rank})
            for rank, item in enumerate(scored[:limit], start=1)
        ]


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    regulation: str = "RGPD",
    celex: str = "32016R0679",
    article_number: int = 5,
    paragraph: int = 1,
    point: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_type="regulation_article",
        role="child",
        text=text,
        source_document=regulation,
        language="fr",
        text_hash=text_sha256(text),
        regulation=regulation,
        celex=celex,
        jurisdiction="EU",
        article_number=article_number,
        paragraph=paragraph,
        point=point,
    )


def _make_query(
    qid: str,
    query: str,
    *,
    language: str,
    category: str,
    regulations: list[str],
    chunks: list[Chunk],
) -> RetrievalQuery:
    return RetrievalQuery(
        id=qid,
        query=query,
        language=language,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        regulations=regulations,  # type: ignore[arg-type]
        relevant_chunk_ids=[c.chunk_id for c in chunks],
        evidence=[
            RelevanceEvidence(
                chunk_id=c.chunk_id,
                text_hash=c.text_hash,
                quote=c.text[:40],
            )
            for c in chunks
        ],
    )


class TestIRMetricFormulas:
    def test_single_relevant_at_rank_1(self) -> None:
        ranked = ["a", "b", "c"]
        rel = ["a"]
        assert hit_at_k(ranked, rel, 1) == 1.0
        assert recall_at_k(ranked, rel, 1) == 1.0
        assert recall_at_k(ranked, rel, 3) == 1.0
        assert reciprocal_rank_at_k(ranked, rel, 10) == 1.0
        assert ndcg_at_k(ranked, rel, 10) == pytest.approx(1.0)
        assert full_coverage_at_k(ranked, rel, 1) == 1.0

    def test_single_relevant_at_rank_3_and_rank_8(self) -> None:
        ranked = ["x", "y", "target", "z", "w", "u", "v", "late"]
        assert hit_at_k(ranked, ["target"], 1) == 0.0
        assert recall_at_k(ranked, ["target"], 3) == 1.0
        assert reciprocal_rank_at_k(ranked, ["target"], 10) == pytest.approx(1.0 / 3.0)
        assert ndcg_at_k(ranked, ["target"], 10) == pytest.approx(1.0 / math.log2(4))

        assert recall_at_k(ranked, ["late"], 5) == 0.0
        assert reciprocal_rank_at_k(ranked, ["late"], 10) == pytest.approx(1.0 / 8.0)
        assert ndcg_at_k(ranked, ["late"], 10) == pytest.approx(1.0 / math.log2(9))

    def test_miss_outside_cutoff_k_returns_zero(self) -> None:
        ranked = [f"c{i}" for i in range(1, 15)]
        assert reciprocal_rank_at_k(ranked, ["c12"], 10) == 0.0
        assert ndcg_at_k(ranked, ["c12"], 10) == 0.0

    def test_multi_relevant_cross_regulation_partial_vs_full_coverage(self) -> None:
        ranked = ["rgpd_hit", "n1", "n2", "dora_hit", "n3"]
        rel = ["rgpd_hit", "dora_hit"]
        assert recall_at_k(ranked, rel, 1) == pytest.approx(0.5)
        assert recall_at_k(ranked, rel, 3) == pytest.approx(0.5)
        assert recall_at_k(ranked, rel, 5) == pytest.approx(1.0)
        assert full_coverage_at_k(ranked, rel, 3) == 0.0
        assert full_coverage_at_k(ranked, rel, 5) == 1.0
        assert reciprocal_rank_at_k(ranked, rel, 10) == pytest.approx(1.0)

        expected_dcg = (1.0 / math.log2(2)) + (1.0 / math.log2(5))
        expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
        assert ndcg_at_k(ranked, rel, 10) == pytest.approx(expected_dcg / expected_idcg)

    def test_duplicate_ranked_ids_do_not_inflate_recall_or_ndcg(self) -> None:
        ranked = ["hit1", "hit1", "other"]
        rel = ["hit1", "hit2"]
        assert recall_at_k(ranked, rel, 3) == pytest.approx(0.5)
        expected_ndcg = (1.0 / math.log2(2)) / ((1.0 / math.log2(2)) + (1.0 / math.log2(3)))
        assert ndcg_at_k(ranked, rel, 10) == pytest.approx(expected_ndcg)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            recall_at_k(["a"], ["a"], 0)
        with pytest.raises(ValueError, match="non-empty"):
            ndcg_at_k(["a"], [], 10)
        with pytest.raises(ValueError, match="quantile"):
            percentile_ms([10.0], 1.5)
        with pytest.raises(ValueError, match="non-empty"):
            percentile_ms([], 0.95)
        with pytest.raises(ValueError, match="non-empty"):
            summarize_query_results([])
        with pytest.raises(ValueError, match="non-empty"):
            build_configuration_report("hybrid", [])


class TestOfflineAblationRunnerAndMarkdown:
    def test_runs_all_five_ablation_modes_and_renders_markdown(self) -> None:
        client = QdrantClient(location=":memory:")
        store = RegulationStore(client, collection_name="regulations", dense_dim=4)
        store.ensure_collection()

        c_art5 = _make_chunk(
            "32016R0679_art5_p1_ptc",
            "1. c) minimisation des données personnelles adéquates et pertinentes.",
            article_number=5,
            paragraph=1,
            point="c",
        )
        c_art33 = _make_chunk(
            "32016R0679_art33_p1",
            "1. Notification d'une violation à l'autorité dans les 72 heures.",
            article_number=33,
            paragraph=1,
        )
        c_dora19 = _make_chunk(
            "32022R2554_art19_p1",
            "1. Les entités financières notifient les incidents majeurs liés aux TIC.",
            regulation="DORA",
            celex="32022R2554",
            article_number=19,
            paragraph=1,
        )
        children = [c_art5, c_art33, c_dora19]
        store.upsert_regulation_chunks(
            parents=[],
            children=children,
            dense_vectors=[[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]],
            sparse_vectors=[
                SparseVector(indices=(20,), values=(1.4,)),
                SparseVector(indices=(10,), values=(2.2,)),
                SparseVector(indices=(10, 20), values=(1.8, 1.1)),
            ],
        )

        queries = [
            _make_query(
                "rgpd-001",
                "Que prévoit l'article 33, paragraphe 1, du RGPD ?",
                language="fr",
                category="exact_reference",
                regulations=["rgpd"],
                chunks=[c_art33],
            ),
            _make_query(
                "rgpd-002",
                "What is the data minimization rule in GDPR?",
                language="en",
                category="en_query",
                regulations=["rgpd"],
                chunks=[c_art5],
            ),
            _make_query(
                "cross-001",
                "Comparez les délais de notification de 72 heures et des incidents majeurs.",
                language="fr",
                category="cross_regulation",
                regulations=["rgpd", "dora"],
                chunks=[c_art33, c_dora19],
            ),
        ]

        report = run_retrieval_evaluation(
            queries,
            modes=ABLATION_MODES,
            settings=Settings(device="cpu"),
            client=client,
            embedder=_FakeEmbedder(),
            sparse_encoder=_FakeSparseEncoder(),
            reranker=_FakeReranker(),
        )

        assert [cfg.mode for cfg in report.configurations] == list(ABLATION_MODES)
        assert report.query_count == 3
        assert report.indexed_child_chunks == 3
        assert report.device == "cpu"

        final_cfg = report.configurations[-1]
        assert final_cfg.mode == "hybrid+rerank+router"
        assert final_cfg.by_category["exact_reference"].hit_at_1 == 1.0
        # English question still hits the French RGPD corpus (`language="fr"` filter).
        assert final_cfg.by_language["en"].recall_at_1 == 1.0
        assert final_cfg.cross_regulation_full_coverage_at_5 == 1.0

        markdown = render_ablation_markdown(report)
        assert "| Dense only (BGE-M3) |" in markdown
        assert "| Hybrid + rerank + router |" in markdown
        assert "Exact-Reference `Hit@1` Across Configurations" in markdown
        assert "Full coverage@5" in markdown

    def test_fails_fast_when_collection_missing_or_empty(self) -> None:
        client = QdrantClient(location=":memory:")
        c_art5 = _make_chunk("32016R0679_art5_p1", "1. Principes relatifs au traitement.")
        query = _make_query(
            "rgpd-001",
            "Que dit l'article 5 du RGPD ?",
            language="fr",
            category="exact_reference",
            regulations=["rgpd"],
            chunks=[c_art5],
        )

        with pytest.raises(RetrievalEvalError, match="does not exist"):
            run_retrieval_evaluation(
                [query],
                modes=("bm25",),
                settings=Settings(device="cpu"),
                client=client,
                sparse_encoder=_FakeSparseEncoder(),
            )

        store = RegulationStore(client, collection_name="regulations", dense_dim=4)
        store.ensure_collection()
        with pytest.raises(RetrievalEvalError, match="0 child chunks"):
            run_retrieval_evaluation(
                [query],
                modes=("bm25",),
                settings=Settings(device="cpu"),
                client=client,
                sparse_encoder=_FakeSparseEncoder(),
            )

    def test_evaluate_query_ranking_populates_all_fields(self) -> None:
        c_art5 = _make_chunk("32016R0679_art5_p1", "1. Principes relatifs au traitement.")
        q = _make_query(
            "rgpd-001",
            "Que dit l'article 5 du RGPD ?",
            language="fr",
            category="exact_reference",
            regulations=["rgpd"],
            chunks=[c_art5],
        )
        res = evaluate_query_ranking(q, ["32016R0679_art5_p1"], latency_ms=12.5)
        assert res.hit_at_1 == 1.0
        assert res.latency_ms == 12.5
