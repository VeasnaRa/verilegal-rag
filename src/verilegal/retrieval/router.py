"""Exact legal reference router: deterministic article/recital lookup ahead of hybrid search."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Literal

import structlog
from pydantic import BaseModel, ConfigDict, PositiveInt, field_validator, model_validator
from qdrant_client import QdrantClient

from verilegal.config import Settings, get_settings
from verilegal.domain.models import Chunk
from verilegal.indexing.qdrant_store import QdrantStoreError, RegulationStore
from verilegal.retrieval.hybrid import (
    RetrievalFilter,
    RetrievedChunk,
    build_qdrant_filter,
    normalize_regulation_name,
)
from verilegal.retrieval.reranker import Reranker

log = structlog.get_logger(__name__)

RoutableDocType = Literal["regulation_article", "recital"]

# Ordered patterns mapping French/English regulation names and CELEX IDs to canonical payload names.
_REGULATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "RGPD",
        re.compile(
            r"\b(?:rgpd|gdpr|32016r0679|2016/679)\b"
            r"|r[èe]glement\s+g[ée]n[ée]ral\s+sur\s+la\s+protection\s+des\s+donn[ée]es"
            r"|general\s+data\s+protection\s+regulation",
            re.IGNORECASE,
        ),
    ),
    (
        "DORA",
        re.compile(
            r"\b(?:dora|32022r2554|2022/2554)\b"
            r"|digital\s+operational\s+resilience\s+act"
            r"|r[ée]silience\s+op[ée]rationnelle\s+num[ée]rique",
            re.IGNORECASE,
        ),
    ),
    (
        "AI Act",
        re.compile(
            r"\b(?:(?:eu\s+)?ai\s+act|ia\s+act|32024r1689|2024/1689)\b"
            r"|(?:r[èe]glement|l[ée]gislation|acte|loi)\s+(?:europ[ée]en(?:ne)?\s+)?"
            r"(?:sur\s+l['’]\s*|relatif\s+[àa]\s+l['’]\s*)?"
            r"(?:ia\b|intelligence\s+artificielle)"
            r"|artificial\s+intelligence\s+act",
            re.IGNORECASE,
        ),
    ),
)

# Captures:
#   1: article token ("premier", "1er", "1st", "first", or digits)
#   2: compact parenthesized paragraph, e.g. Article 5(1) -> "1"
#   3: compact parenthesized letter point without paragraph, e.g. Article 5(a) -> "a"
#   4: spelled-out paragraph, e.g. ", paragraphe 1" / "§ 2" -> "1"
#   5: compact parenthesized point after paragraph, e.g. Article 5(1)(c) -> "c"
#   6: spelled-out point, e.g. ", point c)" / ", sous a)" / ", point (12)" -> "c" / "12"
_ARTICLE_PATTERN = re.compile(
    r"\b(?:articles?|art\.?)\s+"
    r"(premier|1er|1st|first|\d+)\b"
    r"(?:"
    r"\s*\(\s*(\d+)\s*\)"
    r"|\s*\(\s*([a-z])\s*\)"
    r"|(?:,?\s*(?:paragraphes?|paragraphs?|par\.|para\.|alin[ée]as?|§)\s*\(?\s*(\d+)\s*\)?)"
    r")?"
    r"(?:"
    r"\s*\(\s*([a-z0-9]+)\s*\)"
    r"|(?:,?\s*(?:points?|pt\.?|sous|lit\.?|letters?)\s*\(?\s*([a-z0-9]+)\s*\)?\)?)"
    r")?",
    re.IGNORECASE,
)

_RECITAL_PATTERN = re.compile(
    r"\b(?:consid[ée]rants?|recitals?)\s*\(?\s*(\d+)\s*\)?(?!\w)",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_PATTERN = re.compile(
    r"[;?!]|\b(?:et|and|vs\.?|versus|avec|with|ou|or|par\s+rapport)\b",
    re.IGNORECASE,
)


class ExplicitReference(BaseModel):
    """A parsed explicit citation to an article (with optional §/point) or recital of one act."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    regulation: str
    doc_type: RoutableDocType
    article_number: PositiveInt | None = None
    paragraph: PositiveInt | None = None
    point: str | None = None
    recital_number: PositiveInt | None = None

    @field_validator("regulation", mode="before")
    @classmethod
    def _canonical_regulation(cls, value: str) -> str:
        if not isinstance(value, str):
            raise TypeError("regulation must be a string")
        return normalize_regulation_name(value)

    @field_validator("point", mode="before")
    @classmethod
    def _normalize_point(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("point must be a string or None")
        cleaned = value.strip().strip("(). ").lower()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_target(self) -> ExplicitReference:
        if self.doc_type == "regulation_article":
            if self.article_number is None or self.recital_number is not None:
                raise ValueError(
                    "regulation_article requires article_number and forbids recital_number"
                )
        else:
            if self.recital_number is None or self.article_number is not None:
                raise ValueError("recital requires recital_number and forbids article_number")
            if self.paragraph is not None or self.point is not None:
                raise ValueError("recital cannot specify paragraph or point")
        return self


def _parse_article_number(token: str) -> int | None:
    lowered = token.lower()
    if lowered in {"premier", "1er", "1st", "first"}:
        return 1
    number = int(lowered)
    return number if number > 0 else None


def _find_regulation_mentions(text: str) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    for canonical, pattern in _REGULATION_PATTERNS:
        for match in pattern.finditer(text):
            mentions.append((match.start(), match.end(), canonical))
    mentions.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    return mentions


def _resolve_local_regulation(
    text: str,
    span_start: int,
    span_end: int,
    prev_end: int,
    next_start: int,
) -> str | None:
    # 1. Prefer regulation immediately following the citation before a conjunction/clause break
    #    (e.g. "l'article 33 du RGPD et l'article 19 de DORA").
    trailing = text[span_end:next_start]
    clause_break = _CLAUSE_SPLIT_PATTERN.search(trailing)
    immediate_trailing = trailing[: clause_break.start()] if clause_break else trailing
    trailing_regs = {reg for _, _, reg in _find_regulation_mentions(immediate_trailing)}
    if len(trailing_regs) == 1:
        return next(iter(trailing_regs))

    # 2. Otherwise inspect text immediately preceding the citation since the last clause break
    #    (e.g. "Compare GDPR Article 33 and DORA Article 19").
    leading = text[prev_end:span_start]
    leading_parts = _CLAUSE_SPLIT_PATTERN.split(leading)
    immediate_leading = leading_parts[-1] if leading_parts else leading
    leading_regs = {reg for _, _, reg in _find_regulation_mentions(immediate_leading)}
    if len(leading_regs) == 1:
        return next(iter(leading_regs))

    return None


def extract_references(
    query: str,
    *,
    default_regulation: str | None = None,
) -> list[ExplicitReference]:
    """Extract unambiguous explicit article and recital citations from `query` in mention order."""
    if not isinstance(query, str) or not query.strip():
        return []

    canonical_default = (
        normalize_regulation_name(default_regulation) if default_regulation is not None else None
    )
    mentions = _find_regulation_mentions(query)
    distinct_query_regs = {reg for _, _, reg in mentions}

    raw_citations: list[
        tuple[int, int, RoutableDocType, int | None, int | None, str | None, int | None]
    ] = []

    for match in _ARTICLE_PATTERN.finditer(query):
        art_num = _parse_article_number(match.group(1))
        if art_num is None:
            continue
        para_str = match.group(2) or match.group(4)
        para_num = int(para_str) if para_str is not None and int(para_str) > 0 else None
        point_str = match.group(3) or match.group(5) or match.group(6)
        raw_citations.append(
            (
                match.start(),
                match.end(),
                "regulation_article",
                art_num,
                para_num,
                point_str,
                None,
            )
        )

    for match in _RECITAL_PATTERN.finditer(query):
        rct_num = int(match.group(1))
        if rct_num <= 0:
            continue
        raw_citations.append((match.start(), match.end(), "recital", None, None, None, rct_num))

    if not raw_citations:
        return []

    raw_citations.sort(key=lambda item: item[0])
    single_query_reg = next(iter(distinct_query_regs)) if len(distinct_query_regs) == 1 else None

    extracted: list[ExplicitReference] = []
    seen: set[ExplicitReference] = set()
    for idx, (start, end, doc_type, c_art, c_para, c_point, c_rct) in enumerate(raw_citations):
        prev_end = raw_citations[idx - 1][1] if idx > 0 else 0
        next_start = raw_citations[idx + 1][0] if idx + 1 < len(raw_citations) else len(query)

        if len(distinct_query_regs) > 1:
            resolved_reg = _resolve_local_regulation(query, start, end, prev_end, next_start)
        elif single_query_reg is not None:
            resolved_reg = single_query_reg
        else:
            resolved_reg = canonical_default

        if resolved_reg is None:
            continue

        ref = ExplicitReference(
            regulation=resolved_reg,
            doc_type=doc_type,
            article_number=c_art,
            paragraph=c_para,
            point=c_point,
            recital_number=c_rct,
        )
        if ref not in seen:
            seen.add(ref)
            extracted.append(ref)

    return extracted


def _norm_point(point: str | None) -> str | None:
    return point.strip().strip("(). ").lower() if point else None


def _chunk_sort_key(chunk: Chunk) -> tuple[int, int, str, str]:
    point = _norm_point(chunk.point) or ""
    numeric_point = int(point) if point.isdigit() else 0
    alpha_point = "" if point.isdigit() else point
    return (chunk.paragraph or 0, numeric_point, alpha_point, chunk.chunk_id)


def _narrow_sub_article_chunks(chunks: list[Chunk], ref: ExplicitReference) -> list[Chunk]:
    if not chunks or ref.doc_type != "regulation_article":
        return chunks

    if ref.paragraph is not None and ref.point is not None:
        exact = [
            c for c in chunks if c.paragraph == ref.paragraph and _norm_point(c.point) == ref.point
        ]
        if exact:
            return exact
        by_para = [c for c in chunks if c.paragraph == ref.paragraph]
        if by_para:
            return by_para
        by_point = [c for c in chunks if _norm_point(c.point) == ref.point]
        return by_point or chunks

    if ref.paragraph is not None:
        by_para = [c for c in chunks if c.paragraph == ref.paragraph]
        if by_para:
            return by_para
        # Definitions articles (e.g. Article 4(12) GDPR, Article 3(5) DORA) store (12) as `point`.
        by_point = [c for c in chunks if _norm_point(c.point) == str(ref.paragraph)]
        return by_point or chunks

    if ref.point is not None:
        by_point = [c for c in chunks if _norm_point(c.point) == ref.point]
        return by_point or chunks

    return chunks


def _validate_candidates(candidates: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise TypeError("candidates must be a sequence of RetrievedChunk instances")
    validated: list[RetrievedChunk] = []
    for index, item in enumerate(candidates):
        if not isinstance(item, RetrievedChunk):
            raise TypeError(f"candidate at position {index} must be a RetrievedChunk")
        validated.append(item)
    return validated


def _reference_in_scope(ref: ExplicitReference, filters: RetrievalFilter | None) -> bool:
    if filters is None:
        return True
    if filters.regulations is not None and ref.regulation not in filters.regulations:
        return False
    if filters.doc_type is not None and ref.doc_type != filters.doc_type:
        return False
    if filters.article_number is not None and ref.article_number != filters.article_number:
        return False
    return not (filters.recital_number is not None and ref.recital_number != filters.recital_number)


class ExactReferenceRouter:
    """Fetch explicitly cited articles/recitals from Qdrant and place them ahead of search hits."""

    def __init__(
        self,
        client: QdrantClient,
        *,
        collection_name: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        resolved = (
            self._settings.qdrant_regulations_collection
            if collection_name is None
            else collection_name
        )
        if not resolved or not resolved.strip():
            raise ValueError("collection_name must be non-empty")
        self._client = client
        self._collection_name = resolved

    @property
    def collection_name(self) -> str:
        """Return the Qdrant collection queried by this router."""
        return self._collection_name

    def _scroll_reference_chunks(
        self,
        ref: ExplicitReference,
        *,
        language: str | None,
    ) -> list[Chunk]:
        qfilter = build_qdrant_filter(
            RetrievalFilter(
                regulations=(ref.regulation,),
                doc_type=ref.doc_type,
                article_number=ref.article_number,
                recital_number=ref.recital_number,
                language=language,
            )
        )
        matched: list[Chunk] = []
        offset: int | str | uuid.UUID | None = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=qfilter,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                if record.payload is None:
                    raise QdrantStoreError(f"scrolled point {record.id!r} has no payload")
                matched.append(Chunk.model_validate(record.payload))
            if next_offset is None:
                break
            offset = next_offset

        matched.sort(key=_chunk_sort_key)
        return _narrow_sub_article_chunks(matched, ref)

    def lookup_references(
        self,
        references: Sequence[ExplicitReference],
        *,
        filters: RetrievalFilter | None = None,
    ) -> list[list[Chunk]]:
        """Return narrowed child/recital chunks per in-scope reference in structural order."""
        language = "fr" if filters is None else filters.language
        groups: list[list[Chunk]] = []
        for ref in references:
            if not _reference_in_scope(ref, filters):
                continue
            chunks = self._scroll_reference_chunks(ref, language=language)
            if chunks:
                groups.append(chunks)
        return groups

    def route(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        filters: RetrievalFilter | None = None,
        reranker: Reranker | None = None,
        top_n: int | None = None,
        include_parents: bool = False,
    ) -> list[RetrievedChunk]:
        """Prepend exact-reference matches for `query` ahead of deduplicated `candidates`."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        validated = _validate_candidates(candidates)
        limit = self._settings.rerank_top_n if top_n is None else top_n
        if limit <= 0:
            raise ValueError("top_n must be positive")

        default_reg = (
            filters.regulations[0]
            if filters is not None
            and filters.regulations is not None
            and len(filters.regulations) == 1
            else None
        )
        refs = [
            ref
            for ref in extract_references(query, default_regulation=default_reg)
            if _reference_in_scope(ref, filters)
        ]
        if not refs:
            return [
                item.model_copy(update={"rank": rank})
                for rank, item in enumerate(validated[:limit], start=1)
            ]

        groups = self.lookup_references(refs, filters=filters)
        if not groups:
            return [
                item.model_copy(update={"rank": rank})
                for rank, item in enumerate(validated[:limit], start=1)
            ]

        candidate_by_id = {item.chunk.chunk_id: item for item in validated}
        ranked_groups: list[list[RetrievedChunk]] = []
        for group in groups:
            wrapped = [
                candidate_by_id[chunk.chunk_id]
                if chunk.chunk_id in candidate_by_id
                else RetrievedChunk(chunk=chunk, score=1.0, rank=1)
                for chunk in group
            ]
            if len(wrapped) > 1 and reranker is not None and reranker.enabled:
                ranked_groups.append(reranker.rerank(query, wrapped, top_n=len(wrapped)))
            elif len(wrapped) > 1:
                in_upstream = [
                    item
                    for item in validated
                    if any(c.chunk_id == item.chunk.chunk_id for c in group)
                ]
                upstream_ids = {item.chunk.chunk_id for item in in_upstream}
                remaining = [item for item in wrapped if item.chunk.chunk_id not in upstream_ids]
                ranked_groups.append(in_upstream + remaining)
            else:
                ranked_groups.append(wrapped)

        # Interleave round-robin across references so multi-act comparisons surface both acts first.
        merged: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        max_group_len = max(len(g) for g in ranked_groups)
        for depth in range(max_group_len):
            for ranked_group in ranked_groups:
                if depth < len(ranked_group):
                    item = ranked_group[depth]
                    cid = item.chunk.chunk_id
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        merged.append(item)

        for item in validated:
            cid = item.chunk.chunk_id
            if cid not in seen_ids:
                seen_ids.add(cid)
                merged.append(item)

        sliced = merged[:limit]
        if include_parents:
            missing_parent_ids = [
                item.chunk.parent_id
                for item in sliced
                if item.parent is None and item.chunk.parent_id is not None
            ]
            if missing_parent_ids:
                store = RegulationStore(self._client, collection_name=self._collection_name)
                parents_by_id = store.get_chunks_by_ids(missing_parent_ids)
                sliced = [
                    item.model_copy(update={"parent": parents_by_id.get(item.chunk.parent_id)})
                    if item.parent is None and item.chunk.parent_id is not None
                    else item
                    for item in sliced
                ]

        routed = [
            item.model_copy(update={"rank": rank}) for rank, item in enumerate(sliced, start=1)
        ]
        log.debug(
            "exact_reference_routed",
            references=len(refs),
            matched_groups=len(groups),
            returned=len(routed),
        )
        return routed
