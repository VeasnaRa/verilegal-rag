"""Unit tests for `retrieval/router.py`: citation parsing, narrowing, ordering, and scope safety."""

from collections.abc import Sequence

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from verilegal.domain.models import Chunk, text_sha256
from verilegal.indexing.qdrant_store import RegulationStore
from verilegal.indexing.sparse import SparseVector
from verilegal.retrieval import (
    ExactReferenceRouter,
    ExplicitReference,
    RetrievalFilter,
    RetrievedChunk,
    extract_references,
)


class _KeywordReranker:
    """Offline fake `Reranker` scoring chunks by keyword presence for deterministic ordering."""

    def __init__(self, keyword: str, *, enabled: bool = True) -> None:
        self._keyword = keyword.lower()
        self._enabled = enabled
        self.calls: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        self.calls += 1
        limit = len(candidates) if top_n is None else top_n
        if not self._enabled:
            return [
                item.model_copy(update={"rank": rank})
                for rank, item in enumerate(list(candidates)[:limit], start=1)
            ]
        scored = sorted(
            candidates,
            key=lambda item: 1.0 if self._keyword in item.chunk.text.lower() else 0.0,
            reverse=True,
        )
        return [
            item.model_copy(
                update={
                    "score": 9.0 if self._keyword in item.chunk.text.lower() else 1.0,
                    "rank": rank,
                }
            )
            for rank, item in enumerate(scored[:limit], start=1)
        ]


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    regulation: str = "RGPD",
    celex: str = "32016R0679",
    role: str = "child",
    doc_type: str = "regulation_article",
    parent_id: str | None = None,
    article_number: int | None = 32,
    paragraph: int | None = 1,
    point: str | None = None,
    recital_number: int | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        role=role,  # type: ignore[arg-type]
        text=text,
        source_document=regulation,
        language="fr",
        parent_id=parent_id,
        text_hash=text_sha256(text),
        regulation=regulation,
        celex=celex,
        jurisdiction="EU",
        article_number=article_number,
        paragraph=paragraph if role == "child" and doc_type == "regulation_article" else None,
        point=point,
        recital_number=recital_number,
    )


def _seed_router_corpus(client: QdrantClient) -> dict[str, Chunk]:
    store = RegulationStore(client, collection_name="regulations", dense_dim=4)
    store.ensure_collection()

    art5_parent = _make_chunk(
        "32016R0679_art5",
        "Article 5 — Principes relatifs au traitement des données à caractère personnel.",
        role="parent",
        article_number=5,
        paragraph=None,
    )
    art5_p1_a = _make_chunk(
        "32016R0679_art5_p1_pta",
        "1. a) licéité, loyauté, transparence au regard de la personne concernée.",
        parent_id=art5_parent.chunk_id,
        article_number=5,
        paragraph=1,
        point="a",
    )
    art5_p1_c = _make_chunk(
        "32016R0679_art5_p1_ptc",
        "1. c) minimisation des données : adéquates, pertinentes et limitées.",
        parent_id=art5_parent.chunk_id,
        article_number=5,
        paragraph=1,
        point="c",
    )
    art5_p2 = _make_chunk(
        "32016R0679_art5_p2",
        "2. Le responsable du traitement est responsable du respect du paragraphe 1.",
        parent_id=art5_parent.chunk_id,
        article_number=5,
        paragraph=2,
    )
    art4_pt12 = _make_chunk(
        "32016R0679_art4_body_pt12",
        "12) «violation de données à caractère personnel», une violation de la sécurité.",
        article_number=4,
        paragraph=None,
        point="12",
    )
    art33_p1 = _make_chunk(
        "32016R0679_art33_p1",
        "1. Notification à l'autorité de contrôle dans les 72 heures.",
        article_number=33,
        paragraph=1,
    )
    art33_p2 = _make_chunk(
        "32016R0679_art33_p2",
        "2. Le sous-traitant notifie au responsable du traitement toute violation sans délai.",
        article_number=33,
        paragraph=2,
    )
    rct83 = _make_chunk(
        "32016R0679_rct83",
        "(83) Afin de garantir la sécurité et de prévenir tout traitement contraire au RGPD.",
        doc_type="recital",
        article_number=None,
        paragraph=None,
        recital_number=83,
    )
    dora_art19 = _make_chunk(
        "32022R2554_art19_p1",
        "1. Les entités financières notifient les incidents majeurs liés aux TIC.",
        regulation="DORA",
        celex="32022R2554",
        article_number=19,
        paragraph=1,
    )
    aiact_art6 = _make_chunk(
        "32024R1689_art6_p2",
        "2. Les systèmes d'IA visés à l'annexe III sont considérés comme à haut risque.",
        regulation="AI Act",
        celex="32024R1689",
        article_number=6,
        paragraph=2,
    )

    children = [
        art5_p1_a,
        art5_p1_c,
        art5_p2,
        art4_pt12,
        art33_p1,
        art33_p2,
        rct83,
        dora_art19,
        aiact_art6,
    ]
    store.upsert_regulation_chunks(
        parents=[art5_parent],
        children=children,
        dense_vectors=[[1.0, 0.0, 0.0, 0.0] for _ in children],
        sparse_vectors=[SparseVector(indices=(1,), values=(1.0,)) for _ in children],
    )
    return {c.chunk_id: c for c in [art5_parent, *children]}


class TestExplicitReferenceValidation:
    def test_normalizes_regulation_and_point(self) -> None:
        ref = ExplicitReference(
            regulation="aiact",
            doc_type="regulation_article",
            article_number=6,
            paragraph=1,
            point="(C)",
        )
        assert ref.regulation == "AI Act"
        assert ref.point == "c"

    def test_rejects_article_with_recital_number(self) -> None:
        with pytest.raises(ValidationError):
            ExplicitReference(
                regulation="RGPD",
                doc_type="regulation_article",
                article_number=5,
                recital_number=10,
            )

    def test_rejects_recital_with_paragraph_or_article(self) -> None:
        with pytest.raises(ValidationError):
            ExplicitReference(
                regulation="RGPD",
                doc_type="recital",
                recital_number=83,
                paragraph=1,
            )


class TestExtractReferences:
    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            (
                "Que prévoit l'article 5, paragraphe 1, point c), du RGPD ?",
                [
                    ExplicitReference(
                        regulation="RGPD",
                        doc_type="regulation_article",
                        article_number=5,
                        paragraph=1,
                        point="c",
                    )
                ],
            ),
            (
                "What does Article 5(1)(c) of the GDPR require?",
                [
                    ExplicitReference(
                        regulation="RGPD",
                        doc_type="regulation_article",
                        article_number=5,
                        paragraph=1,
                        point="c",
                    )
                ],
            ),
            (
                "Quel est l'objet fixé à l'article premier de DORA ?",
                [
                    ExplicitReference(
                        regulation="DORA",
                        doc_type="regulation_article",
                        article_number=1,
                    )
                ],
            ),
            (
                "Selon le règlement sur l'IA, que prévoit l'article 6, § 2 ?",
                [
                    ExplicitReference(
                        regulation="AI Act",
                        doc_type="regulation_article",
                        article_number=6,
                        paragraph=2,
                    )
                ],
            ),
            (
                "Sous l’AI Act, que prévoit l’art. 6(2) ?",
                [
                    ExplicitReference(
                        regulation="AI Act",
                        doc_type="regulation_article",
                        article_number=6,
                        paragraph=2,
                    )
                ],
            ),
            (
                "Comment l'article 4, point 12), du RGPD définit-il une violation ?",
                [
                    ExplicitReference(
                        regulation="RGPD",
                        doc_type="regulation_article",
                        article_number=4,
                        point="12",
                    )
                ],
            ),
            (
                "Que précise le considérant (83) du RGPD sur la sécurité ?",
                [
                    ExplicitReference(
                        regulation="RGPD",
                        doc_type="recital",
                        recital_number=83,
                    )
                ],
            ),
            (
                "Comparez l'article 33 du RGPD et l'article 19 de DORA.",
                [
                    ExplicitReference(
                        regulation="RGPD",
                        doc_type="regulation_article",
                        article_number=33,
                    ),
                    ExplicitReference(
                        regulation="DORA",
                        doc_type="regulation_article",
                        article_number=19,
                    ),
                ],
            ),
            (
                "Compare GDPR Article 33(1) and DORA Article 19(1).",
                [
                    ExplicitReference(
                        regulation="RGPD",
                        doc_type="regulation_article",
                        article_number=33,
                        paragraph=1,
                    ),
                    ExplicitReference(
                        regulation="DORA",
                        doc_type="regulation_article",
                        article_number=19,
                        paragraph=1,
                    ),
                ],
            ),
        ],
    )
    def test_parses_french_and_english_citations(
        self, query: str, expected: list[ExplicitReference]
    ) -> None:
        assert extract_references(query) == expected

    def test_uses_default_regulation_only_when_query_omits_act(self) -> None:
        assert extract_references("Que dit l'article 33 ?") == []
        assert extract_references("Que dit l'article 33 ?", default_regulation="rgpd") == [
            ExplicitReference(
                regulation="RGPD",
                doc_type="regulation_article",
                article_number=33,
            )
        ]

    def test_ignores_participle_considerant_and_blank_queries(self) -> None:
        assert extract_references("Considérant que les risques TIC augmentent, que faire ?") == []
        assert extract_references("   ") == []


class TestExactReferenceRouter:
    def test_routes_exact_sub_article_first_and_deduplicates_candidates(self) -> None:
        client = QdrantClient(location=":memory:")
        corpus = _seed_router_corpus(client)
        router = ExactReferenceRouter(client)

        upstream = [
            RetrievedChunk(chunk=corpus["32022R2554_art19_p1"], score=0.9, rank=1),
            RetrievedChunk(chunk=corpus["32016R0679_art5_p1_ptc"], score=0.7, rank=2),
            RetrievedChunk(chunk=corpus["32016R0679_art33_p1"], score=0.5, rank=3),
        ]
        routed = router.route(
            "Que prévoit l'article 5, paragraphe 1, point c), du RGPD ?",
            upstream,
            include_parents=True,
            top_n=3,
        )

        assert [r.chunk.chunk_id for r in routed] == [
            "32016R0679_art5_p1_ptc",
            "32022R2554_art19_p1",
            "32016R0679_art33_p1",
        ]
        assert [r.rank for r in routed] == [1, 2, 3]
        assert routed[0].parent is not None
        assert routed[0].parent.chunk_id == "32016R0679_art5"

    def test_definition_article_parenthesized_number_falls_back_to_point(self) -> None:
        client = QdrantClient(location=":memory:")
        _seed_router_corpus(client)
        router = ExactReferenceRouter(client)

        routed = router.route("What does Article 4(12) of the GDPR define?", [], top_n=5)
        assert [r.chunk.chunk_id for r in routed] == ["32016R0679_art4_body_pt12"]

    def test_multi_paragraph_article_uses_reranker_when_enabled(self) -> None:
        client = QdrantClient(location=":memory:")
        _seed_router_corpus(client)
        router = ExactReferenceRouter(client)
        reranker = _KeywordReranker(keyword="sous-traitant", enabled=True)

        routed = router.route(
            "Selon l'article 33 du RGPD, que doit faire le sous-traitant ?",
            [],
            reranker=reranker,
            top_n=5,
        )
        assert reranker.calls == 1
        assert [r.chunk.chunk_id for r in routed] == [
            "32016R0679_art33_p2",
            "32016R0679_art33_p1",
        ]

    def test_multi_reference_comparison_interleaves_both_regulations_at_top_2(self) -> None:
        client = QdrantClient(location=":memory:")
        _seed_router_corpus(client)
        router = ExactReferenceRouter(client)

        routed = router.route(
            "Comparez l'article 33 du RGPD et l'article 19 de DORA.",
            [],
            top_n=5,
        )
        assert [r.chunk.chunk_id for r in routed] == [
            "32016R0679_art33_p1",
            "32022R2554_art19_p1",
            "32016R0679_art33_p2",
        ]
        assert [r.rank for r in routed] == [1, 2, 3]

    def test_enforces_caller_regulation_scope_filter(self) -> None:
        client = QdrantClient(location=":memory:")
        corpus = _seed_router_corpus(client)
        router = ExactReferenceRouter(client)
        upstream = [RetrievedChunk(chunk=corpus["32022R2554_art19_p1"], score=0.8, rank=1)]

        # Query mentions RGPD Art. 33, but caller restricted scope strictly to DORA.
        routed = router.route(
            "Que dit l'article 33 du RGPD ?",
            upstream,
            filters=RetrievalFilter(regulations=("dora",)),
            top_n=3,
        )
        assert [r.chunk.chunk_id for r in routed] == ["32022R2554_art19_p1"]

    def test_single_regulation_filter_resolves_unqualified_article_reference(self) -> None:
        client = QdrantClient(location=":memory:")
        _seed_router_corpus(client)
        router = ExactReferenceRouter(client)

        routed = router.route(
            "Que dit l'article 6, paragraphe 2 ?",
            [],
            filters=RetrievalFilter(regulations=("aiact",)),
            top_n=3,
        )
        assert [r.chunk.chunk_id for r in routed] == ["32024R1689_art6_p2"]

    def test_recital_reference_routes_exact_recital(self) -> None:
        client = QdrantClient(location=":memory:")
        _seed_router_corpus(client)
        router = ExactReferenceRouter(client)

        routed = router.route("Que précise le considérant 83 du RGPD ?", [], top_n=3)
        assert [r.chunk.chunk_id for r in routed] == ["32016R0679_rct83"]

    def test_validates_inputs(self) -> None:
        client = QdrantClient(location=":memory:")
        with pytest.raises(ValueError, match="collection_name"):
            ExactReferenceRouter(client, collection_name=" ")

        router = ExactReferenceRouter(client)
        assert router.collection_name == "regulations"
        with pytest.raises(ValueError, match="query"):
            router.route(" ", [])
        with pytest.raises(ValueError, match="top_n"):
            router.route("Article 5 du RGPD", [], top_n=0)
        with pytest.raises(TypeError, match="sequence"):
            router.route("Article 5 du RGPD", "invalid")  # type: ignore[arg-type]
