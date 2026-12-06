"""Retrieval evaluation metrics (Hit@k, Recall@k, MRR@10, nDCG@10) and ablation runner."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import structlog
from pydantic import BaseModel, ConfigDict

from verilegal.config import Settings, get_settings
from verilegal.evaluation.retrieval_dataset import QueryCategory, RetrievalQuery, SourceKey
from verilegal.indexing.qdrant_store import RegulationStore, create_qdrant_client
from verilegal.indexing.sparse import SparseEncoder, get_sparse_encoder
from verilegal.retrieval.hybrid import HybridRetriever, RetrievalFilter, RetrievedChunk
from verilegal.retrieval.reranker import CrossEncoderReranker, Reranker
from verilegal.retrieval.router import ExactReferenceRouter

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from verilegal.indexing.embeddings import Embedder

log = structlog.get_logger(__name__)

AblationMode = Literal["dense", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank+router"]

ABLATION_MODES: Final[tuple[AblationMode, ...]] = (
    "dense",
    "bm25",
    "hybrid",
    "hybrid+rerank",
    "hybrid+rerank+router",
)

MODE_LABELS: Final[dict[AblationMode, str]] = {
    "dense": "Dense only (BGE-M3)",
    "bm25": "BM25 only",
    "hybrid": "Hybrid (RRF)",
    "hybrid+rerank": "Hybrid + rerank",
    "hybrid+rerank+router": "Hybrid + rerank + router",
}

VRAM_BUDGET_MB: Final[float] = 3584.0  # 3.5 GiB ceiling from PROJECT.md Section 7.9


class RetrievalEvalError(RuntimeError):
    """Raised when the Qdrant regulation index is missing or empty before evaluation."""


def _deduplicate_ranked(ranked_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ranked_ids))


def _validate_metric_inputs(relevant_ids: Sequence[str], k: int) -> set[str]:
    if k <= 0:
        raise ValueError("k must be positive")
    rel_set = set(relevant_ids)
    if not rel_set:
        raise ValueError("relevant_ids must be non-empty")
    return rel_set


def hit_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Return `1.0` if at least one relevant chunk appears in the top `k` results, else `0.0`."""
    rel_set = _validate_metric_inputs(relevant_ids, k)
    top_k = _deduplicate_ranked(ranked_ids)[:k]
    return 1.0 if any(cid in rel_set for cid in top_k) else 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Return the fraction of judged relevant chunks retrieved within the top `k` results."""
    rel_set = _validate_metric_inputs(relevant_ids, k)
    top_k = _deduplicate_ranked(ranked_ids)[:k]
    hits = sum(1 for cid in top_k if cid in rel_set)
    return hits / len(rel_set)


def reciprocal_rank_at_k(
    ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 10
) -> float:
    """Return `1 / rank` of the earliest relevant chunk within top `k`, or `0.0` if absent."""
    rel_set = _validate_metric_inputs(relevant_ids, k)
    top_k = _deduplicate_ranked(ranked_ids)[:k]
    for rank, cid in enumerate(top_k, start=1):
        if cid in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 10) -> float:
    """Return binary normalized discounted cumulative gain (`nDCG@k`) over the top `k` results."""
    rel_set = _validate_metric_inputs(relevant_ids, k)
    top_k = _deduplicate_ranked(ranked_ids)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1) for rank, cid in enumerate(top_k, start=1) if cid in rel_set
    )
    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def full_coverage_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Return `1.0` when *every* judged relevant chunk appears within top `k`, else `0.0`."""
    rel_set = _validate_metric_inputs(relevant_ids, k)
    top_k = set(_deduplicate_ranked(ranked_ids)[:k])
    return 1.0 if rel_set.issubset(top_k) else 0.0


def percentile_ms(latencies_ms: Sequence[float], quantile: float) -> float:
    """Return the linear-interpolated latency percentile (`0.0 <= quantile <= 1.0`) in ms."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0.0, 1.0]")
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    return float(np.percentile(latencies_ms, quantile * 100.0))


class QueryEvalResult(BaseModel):
    """Per-query deterministic retrieval metrics and end-to-end query latency."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    category: QueryCategory
    language: Literal["fr", "en"]
    regulations: list[SourceKey]
    relevant_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    hit_at_1: float
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    full_coverage_at_5: float
    full_coverage_at_10: float
    latency_ms: float


class MetricSummary(BaseModel):
    """Mean retrieval effectiveness and latency percentiles across a slice of queries."""

    model_config = ConfigDict(extra="forbid")

    query_count: int
    hit_at_1: float
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    latency_p50_ms: float
    latency_p95_ms: float


class ConfigurationEvalReport(BaseModel):
    """Complete evaluation report for one retrieval pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: AblationMode
    label: str
    overall: MetricSummary
    by_category: dict[str, MetricSummary]
    by_language: dict[str, MetricSummary]
    by_regulation: dict[str, MetricSummary]
    cross_regulation_full_coverage_at_5: float | None = None
    cross_regulation_full_coverage_at_10: float | None = None
    device: str
    gpu_name: str | None = None
    peak_vram_mb: float | None = None
    per_query: list[QueryEvalResult]


class AblationReport(BaseModel):
    """Multi-configuration retrieval benchmark output written to `reports/`."""

    model_config = ConfigDict(extra="forbid")

    generated_at: str
    dataset_path: str
    query_count: int
    collection_name: str
    qdrant_target: str
    indexed_child_chunks: int
    candidate_top_k: int
    eval_top_k: int
    embedding_model: str
    sparse_model: str
    reranker_model: str
    device: str
    gpu_name: str | None = None
    peak_vram_mb: float | None = None
    vram_budget_mb: float = VRAM_BUDGET_MB
    vram_within_budget: bool | None = None
    configurations: list[ConfigurationEvalReport]


def evaluate_query_ranking(
    query: RetrievalQuery,
    ranked_chunk_ids: Sequence[str],
    *,
    latency_ms: float,
) -> QueryEvalResult:
    """Score one ranked chunk list against `query.relevant_chunk_ids`."""
    deduped = _deduplicate_ranked(ranked_chunk_ids)
    relevant = query.relevant_chunk_ids
    return QueryEvalResult(
        query_id=query.id,
        category=query.category,
        language=query.language,
        regulations=list(query.regulations),
        relevant_chunk_ids=list(relevant),
        retrieved_chunk_ids=deduped,
        hit_at_1=hit_at_k(deduped, relevant, 1),
        recall_at_1=recall_at_k(deduped, relevant, 1),
        recall_at_3=recall_at_k(deduped, relevant, 3),
        recall_at_5=recall_at_k(deduped, relevant, 5),
        mrr_at_10=reciprocal_rank_at_k(deduped, relevant, 10),
        ndcg_at_10=ndcg_at_k(deduped, relevant, 10),
        full_coverage_at_5=full_coverage_at_k(deduped, relevant, 5),
        full_coverage_at_10=full_coverage_at_k(deduped, relevant, 10),
        latency_ms=latency_ms,
    )


def summarize_query_results(results: Sequence[QueryEvalResult]) -> MetricSummary:
    """Aggregate mean IR metrics and p50/p95 latency across a non-empty query slice."""
    if not results:
        raise ValueError("results must be non-empty")
    n = len(results)
    latencies = [item.latency_ms for item in results]
    return MetricSummary(
        query_count=n,
        hit_at_1=sum(item.hit_at_1 for item in results) / n,
        recall_at_1=sum(item.recall_at_1 for item in results) / n,
        recall_at_3=sum(item.recall_at_3 for item in results) / n,
        recall_at_5=sum(item.recall_at_5 for item in results) / n,
        mrr_at_10=sum(item.mrr_at_10 for item in results) / n,
        ndcg_at_10=sum(item.ndcg_at_10 for item in results) / n,
        latency_p50_ms=percentile_ms(latencies, 0.50),
        latency_p95_ms=percentile_ms(latencies, 0.95),
    )


def build_configuration_report(
    mode: AblationMode,
    results: Sequence[QueryEvalResult],
    *,
    device: str = "cpu",
    gpu_name: str | None = None,
    peak_vram_mb: float | None = None,
) -> ConfigurationEvalReport:
    """Build overall and sliced summaries (`category`, `language`, `regulation`) for `mode`."""
    if not results:
        raise ValueError("results must be non-empty")

    cat_groups: dict[str, list[QueryEvalResult]] = defaultdict(list)
    lang_groups: dict[str, list[QueryEvalResult]] = defaultdict(list)
    reg_groups: dict[str, list[QueryEvalResult]] = defaultdict(list)

    for item in results:
        cat_groups[item.category].append(item)
        lang_groups[item.language].append(item)
        reg_key = item.regulations[0] if len(item.regulations) == 1 else "cross_regulation"
        reg_groups[reg_key].append(item)

    cross_items = cat_groups.get("cross_regulation", [])
    cross_cov_5 = (
        sum(i.full_coverage_at_5 for i in cross_items) / len(cross_items) if cross_items else None
    )
    cross_cov_10 = (
        sum(i.full_coverage_at_10 for i in cross_items) / len(cross_items) if cross_items else None
    )

    return ConfigurationEvalReport(
        mode=mode,
        label=MODE_LABELS[mode],
        overall=summarize_query_results(results),
        by_category={k: summarize_query_results(v) for k, v in sorted(cat_groups.items())},
        by_language={k: summarize_query_results(v) for k, v in sorted(lang_groups.items())},
        by_regulation={k: summarize_query_results(v) for k, v in sorted(reg_groups.items())},
        cross_regulation_full_coverage_at_5=cross_cov_5,
        cross_regulation_full_coverage_at_10=cross_cov_10,
        device=device,
        gpu_name=gpu_name,
        peak_vram_mb=peak_vram_mb,
        per_query=list(results),
    )


def _active_cuda_info(*components: object) -> tuple[bool, str | None]:
    uses_cuda = any(getattr(comp, "device", "cpu") == "cuda" for comp in components if comp)
    if not uses_cuda:
        return False, None
    import torch

    if not torch.cuda.is_available():
        return False, None
    return True, torch.cuda.get_device_name(0)


def _reset_cuda_peak(active_cuda: bool) -> None:
    if not active_cuda:
        return
    import torch

    torch.cuda.reset_peak_memory_stats()


def _read_cuda_peak_mb(active_cuda: bool) -> float | None:
    if not active_cuda:
        return None
    import torch

    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)


def _warmup_mode(
    mode: AblationMode,
    retriever: HybridRetriever,
    reranker: Reranker | None,
    corpus_language: str,
) -> None:
    base_mode = "hybrid" if mode.startswith("hybrid") else mode
    sample = retriever.retrieve(
        "sécurité des données",
        mode=base_mode,  # type: ignore[arg-type]
        top_k=1,
        prefetch_limit=2,
        filters=RetrievalFilter(language=corpus_language),
    )
    if mode in ("hybrid+rerank", "hybrid+rerank+router") and reranker is not None and sample:
        reranker.rerank("sécurité des données", sample[:1], top_n=1)


def _execute_mode_query(
    query_text: str,
    *,
    mode: AblationMode,
    filters: RetrievalFilter,
    candidate_k: int,
    eval_k: int,
    retriever: HybridRetriever,
    reranker: Reranker | None,
    router: ExactReferenceRouter,
) -> list[RetrievedChunk]:
    if mode in ("dense", "bm25", "hybrid"):
        return retriever.retrieve(
            query_text,
            mode=mode,
            top_k=eval_k,
            prefetch_limit=max(2 * candidate_k, 40),
            filters=filters,
        )

    candidates = retriever.retrieve(
        query_text,
        mode="hybrid",
        top_k=candidate_k,
        prefetch_limit=max(2 * candidate_k, 40),
        filters=filters,
    )
    if mode == "hybrid+rerank":
        if reranker is None:
            raise ValueError("reranker is required for 'hybrid+rerank'")
        return reranker.rerank(query_text, candidates, top_n=eval_k)

    # mode == "hybrid+rerank+router"
    if reranker is None:
        raise ValueError("reranker is required for 'hybrid+rerank+router'")
    reranked = reranker.rerank(query_text, candidates, top_n=eval_k)
    return router.route(
        query_text,
        reranked,
        filters=filters,
        reranker=reranker,
        top_n=eval_k,
    )


def run_retrieval_evaluation(
    queries: Sequence[RetrievalQuery],
    *,
    modes: Sequence[AblationMode] = ABLATION_MODES,
    dataset_path: str = "eval/retrieval_queries.jsonl",
    candidate_top_k: int | None = None,
    eval_top_k: int = 10,
    corpus_language: str = "fr",
    settings: Settings | None = None,
    client: QdrantClient | None = None,
    embedder: Embedder | None = None,
    sparse_encoder: SparseEncoder | None = None,
    reranker: Reranker | None = None,
) -> AblationReport:
    """Evaluate one or more retrieval configurations strictly on `(query, regulations)` inputs."""
    if not queries:
        raise ValueError("queries must be non-empty")
    requested_modes = list(dict.fromkeys(modes))
    if not requested_modes:
        raise ValueError("at least one evaluation mode is required")
    for mode in requested_modes:
        if mode not in MODE_LABELS:
            raise ValueError(f"unsupported ablation mode {mode!r}; expected {list(ABLATION_MODES)}")
    if eval_top_k < 10:
        raise ValueError("eval_top_k must be at least 10 to compute MRR@10 and nDCG@10")

    cfg = settings or get_settings()
    cand_k = max(cfg.retrieval_top_k if candidate_top_k is None else candidate_top_k, eval_top_k)

    needs_dense = any(m != "bm25" for m in requested_modes)
    needs_sparse = any(m != "dense" for m in requested_modes)
    needs_rerank = any(m in ("hybrid+rerank", "hybrid+rerank+router") for m in requested_modes)

    dense_enc: Embedder | None = embedder
    if dense_enc is None and needs_dense:
        from verilegal.indexing.embeddings import get_embedder

        dense_enc = get_embedder()

    sparse_enc: SparseEncoder | None = sparse_encoder
    if sparse_enc is None and needs_sparse:
        sparse_enc = get_sparse_encoder()

    active_reranker: Reranker | None = reranker
    if active_reranker is None and needs_rerank:
        active_reranker = CrossEncoderReranker(cfg.model_copy(update={"reranker_enabled": True}))

    owns_client = client is None
    qdrant = client or create_qdrant_client(cfg)
    try:
        store = RegulationStore(qdrant, collection_name=cfg.qdrant_regulations_collection)
        if not qdrant.collection_exists(cfg.qdrant_regulations_collection):
            raise RetrievalEvalError(
                f"Qdrant collection {cfg.qdrant_regulations_collection!r} does not exist; "
                "run `uv run verilegal index regulations` first"
            )
        indexed_children = store.count_points(role="child", language=corpus_language)
        if indexed_children == 0:
            raise RetrievalEvalError(
                f"Qdrant collection {cfg.qdrant_regulations_collection!r} has 0 child chunks "
                f"for language={corpus_language!r}; run `uv run verilegal index regulations` first"
            )

        retriever = HybridRetriever(
            qdrant,
            collection_name=cfg.qdrant_regulations_collection,
            embedder=dense_enc,
            sparse_encoder=sparse_enc,
            settings=cfg,
        )
        router = ExactReferenceRouter(
            qdrant,
            collection_name=cfg.qdrant_regulations_collection,
            settings=cfg,
        )

        config_reports: list[ConfigurationEvalReport] = []
        for mode in requested_modes:
            _warmup_mode(mode, retriever, active_reranker, corpus_language)

            mode_components: list[object] = []
            if mode != "bm25" and dense_enc is not None:
                mode_components.append(dense_enc)
            if mode in ("hybrid+rerank", "hybrid+rerank+router") and active_reranker is not None:
                mode_components.append(active_reranker)

            mode_cuda, mode_gpu_name = _active_cuda_info(*mode_components)
            mode_device = "cuda" if mode_cuda else "cpu"
            _reset_cuda_peak(mode_cuda)

            query_results: list[QueryEvalResult] = []
            for item in queries:
                # Benchmark hygiene: pass only query text + regulation scope (French corpus).
                q_filter = RetrievalFilter(
                    regulations=tuple(item.regulations),
                    language=corpus_language,
                )
                t0 = time.perf_counter()
                hits = _execute_mode_query(
                    item.query,
                    mode=mode,
                    filters=q_filter,
                    candidate_k=cand_k,
                    eval_k=eval_top_k,
                    retriever=retriever,
                    reranker=active_reranker,
                    router=router,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ranked_ids = [hit.chunk.chunk_id for hit in hits]
                query_results.append(
                    evaluate_query_ranking(item, ranked_ids, latency_ms=elapsed_ms)
                )

            mode_peak_vram = _read_cuda_peak_mb(mode_cuda)
            report = build_configuration_report(
                mode,
                query_results,
                device=mode_device,
                gpu_name=mode_gpu_name,
                peak_vram_mb=mode_peak_vram,
            )
            log.info(
                "retrieval_mode_evaluated",
                mode=mode,
                queries=len(query_results),
                recall_at_3=round(report.overall.recall_at_3, 4),
                mrr_at_10=round(report.overall.mrr_at_10, 4),
                latency_p95_ms=round(report.overall.latency_p95_ms, 1),
                device=mode_device,
                peak_vram_mb=mode_peak_vram,
            )
            config_reports.append(report)

        overall_cuda, overall_gpu = _active_cuda_info(dense_enc, active_reranker)
        peaks = [r.peak_vram_mb for r in config_reports if r.peak_vram_mb is not None]
        max_peak = max(peaks) if peaks else None
        within_budget = (max_peak <= VRAM_BUDGET_MB) if max_peak is not None else None
        target = cfg.qdrant_url or cfg.qdrant_path.as_posix()

        return AblationReport(
            generated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            dataset_path=dataset_path,
            query_count=len(queries),
            collection_name=cfg.qdrant_regulations_collection,
            qdrant_target=target,
            indexed_child_chunks=indexed_children,
            candidate_top_k=cand_k,
            eval_top_k=eval_top_k,
            embedding_model=cfg.embedding_model_name,
            sparse_model=cfg.sparse_model_name,
            reranker_model=cfg.reranker_model_name,
            device="cuda" if overall_cuda else "cpu",
            gpu_name=overall_gpu,
            peak_vram_mb=max_peak,
            vram_budget_mb=VRAM_BUDGET_MB,
            vram_within_budget=within_budget,
            configurations=config_reports,
        )
    finally:
        if owns_client:
            qdrant.close()


def _fmt_sec(ms: float) -> str:
    return f"{ms / 1000.0:.3f} s"


def render_ablation_markdown(report: AblationReport) -> str:
    """Render `AblationReport` as a reproducible Markdown report for `reports/`."""
    gpu_str = f"{report.device} ({report.gpu_name})" if report.gpu_name else report.device
    if report.peak_vram_mb is not None:
        status = "OK" if report.vram_within_budget else "EXCEEDED"
        vram_str = f"{report.peak_vram_mb:.1f} MB / {report.vram_budget_mb:.0f} MB ({status})"
    else:
        vram_str = "n/a (CPU mode)"

    lines: list[str] = [
        "# Retrieval Benchmark & Ablation Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at}`",
        f"- **Dataset:** `{report.dataset_path}` ({report.query_count} queries)",
        (
            f"- **Qdrant index:** `{report.collection_name}` at `{report.qdrant_target}` "
            f"({report.indexed_child_chunks} searchable child/recital chunks)"
        ),
        (
            f"- **Models:** dense=`{report.embedding_model}`, sparse=`{report.sparse_model}`, "
            f"reranker=`{report.reranker_model}`"
        ),
        (
            f"- **Retrieval depth:** candidate `top_k={report.candidate_top_k}` -> "
            f"evaluated `top_k={report.eval_top_k}`"
        ),
        f"- **Compute device:** `{gpu_str}` | **Peak CUDA VRAM:** `{vram_str}`",
        "",
        "## Summary Ablation Table (`docs/EVALUATION.md` format)",
        "",
        "| Configuration | Recall@3 | MRR@10 | Latency p95 |",
        "|---|---:|---:|---:|",
    ]
    for cfg_rep in report.configurations:
        ov = cfg_rep.overall
        lines.append(
            f"| {cfg_rep.label} | {ov.recall_at_3:.3f} | {ov.mrr_at_10:.3f} | "
            f"{_fmt_sec(ov.latency_p95_ms)} |"
        )

    lines.extend(
        [
            "",
            "## Full Retrieval Metrics",
            "",
            (
                "| Configuration | Hit@1 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 | "
                "Latency p50 | Latency p95 | Peak VRAM |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cfg_rep in report.configurations:
        ov = cfg_rep.overall
        vram_cell = f"{cfg_rep.peak_vram_mb:.1f} MB" if cfg_rep.peak_vram_mb is not None else "n/a"
        lines.append(
            f"| {cfg_rep.label} | {ov.hit_at_1:.3f} | {ov.recall_at_1:.3f} | "
            f"{ov.recall_at_3:.3f} | {ov.recall_at_5:.3f} | {ov.mrr_at_10:.3f} | "
            f"{ov.ndcg_at_10:.3f} | {ov.latency_p50_ms:.1f} ms | {ov.latency_p95_ms:.1f} ms | "
            f"{vram_cell} |"
        )

    # Breakdown for the richest / final configuration in the run
    primary = report.configurations[-1]
    lines.extend(
        [
            "",
            f"## Breakdown for `{primary.label}`",
            "",
            "### By Query Category",
            "",
            "| Category | Queries | Hit@1 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cat, summary in primary.by_category.items():
        lines.append(
            f"| `{cat}` | {summary.query_count} | {summary.hit_at_1:.3f} | "
            f"{summary.recall_at_1:.3f} | {summary.recall_at_3:.3f} | "
            f"{summary.recall_at_5:.3f} | {summary.mrr_at_10:.3f} | {summary.ndcg_at_10:.3f} |"
        )

    if len(report.configurations) > 1:
        lines.extend(
            [
                "",
                "### Exact-Reference `Hit@1` Across Configurations",
                "",
                "| Configuration | Exact-reference Hit@1 | Exact-reference Recall@3 |",
                "|---|---:|---:|",
            ]
        )
        for cfg_rep in report.configurations:
            exact = cfg_rep.by_category.get("exact_reference")
            if exact is not None:
                lines.append(
                    f"| {cfg_rep.label} | {exact.hit_at_1:.3f} | {exact.recall_at_3:.3f} |"
                )

    lines.extend(
        [
            "",
            "### By Question Language",
            "",
            "| Language | Queries | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lang, summary in primary.by_language.items():
        lines.append(
            f"| `{lang}` | {summary.query_count} | {summary.recall_at_1:.3f} | "
            f"{summary.recall_at_3:.3f} | {summary.recall_at_5:.3f} | "
            f"{summary.mrr_at_10:.3f} | {summary.ndcg_at_10:.3f} |"
        )

    lines.extend(
        [
            "",
            "### By Regulation Scope",
            "",
            "| Scope | Queries | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scope, summary in primary.by_regulation.items():
        lines.append(
            f"| `{scope}` | {summary.query_count} | {summary.recall_at_1:.3f} | "
            f"{summary.recall_at_3:.3f} | {summary.recall_at_5:.3f} | "
            f"{summary.mrr_at_10:.3f} | {summary.ndcg_at_10:.3f} |"
        )

    if primary.cross_regulation_full_coverage_at_5 is not None:
        cov5 = primary.cross_regulation_full_coverage_at_5
        cov10 = primary.cross_regulation_full_coverage_at_10 or 0.0
        lines.extend(
            [
                "",
                "### Cross-Regulation Complete Evidence Coverage (both acts retrieved)",
                "",
                f"- **Full coverage@5 (`{primary.label}`):** `{cov5:.3f}`",
                f"- **Full coverage@10 (`{primary.label}`):** `{cov10:.3f}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)
