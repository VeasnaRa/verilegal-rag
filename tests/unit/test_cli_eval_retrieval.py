"""Offline CLI unit tests for `verilegal eval retrieval` (`--ablation` and error handling)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import verilegal.cli as cli_mod
from verilegal.cli import app
from verilegal.config import Settings
from verilegal.domain.models import text_sha256
from verilegal.evaluation import (
    ABLATION_MODES,
    AblationReport,
    ConfigurationEvalReport,
    MetricSummary,
    QueryEvalResult,
    RelevanceEvidence,
    RetrievalEvalError,
    RetrievalQuery,
)

runner = CliRunner()


def _write_sample_dataset(path: Path) -> None:
    quote = "1. c) minimisation des données personnelles."
    row = RetrievalQuery(
        id="rgpd-001",
        query="Que prévoit l'article 5, paragraphe 1, point c), du RGPD ?",
        language="fr",
        category="exact_reference",
        regulations=["rgpd"],
        relevant_chunk_ids=["32016R0679_art5_p1_ptc"],
        evidence=[
            RelevanceEvidence(
                chunk_id="32016R0679_art5_p1_ptc",
                text_hash=text_sha256(quote),
                quote=quote,
            )
        ],
    )
    path.write_text(row.model_dump_json() + "\n", encoding="utf-8")


def _fake_report(
    *,
    within_budget: bool | None = None,
    peak_vram_mb: float | None = None,
) -> AblationReport:
    summary = MetricSummary(
        query_count=1,
        hit_at_1=1.0,
        recall_at_1=1.0,
        recall_at_3=1.0,
        recall_at_5=1.0,
        mrr_at_10=1.0,
        ndcg_at_10=1.0,
        latency_p50_ms=8.0,
        latency_p95_ms=12.0,
    )
    qres = QueryEvalResult(
        query_id="rgpd-001",
        category="exact_reference",
        language="fr",
        regulations=["rgpd"],
        relevant_chunk_ids=["32016R0679_art5_p1_ptc"],
        retrieved_chunk_ids=["32016R0679_art5_p1_ptc"],
        hit_at_1=1.0,
        recall_at_1=1.0,
        recall_at_3=1.0,
        recall_at_5=1.0,
        mrr_at_10=1.0,
        ndcg_at_10=1.0,
        full_coverage_at_5=1.0,
        full_coverage_at_10=1.0,
        latency_ms=10.0,
    )
    cfg = ConfigurationEvalReport(
        mode="hybrid+rerank+router",
        label="Hybrid + rerank + router",
        overall=summary,
        by_category={"exact_reference": summary},
        by_language={"fr": summary},
        by_regulation={"rgpd": summary},
        device="cuda" if peak_vram_mb is not None else "cpu",
        peak_vram_mb=peak_vram_mb,
        per_query=[qres],
    )
    return AblationReport(
        generated_at="2026-12-05T23:00:00Z",
        dataset_path="eval/retrieval_queries.jsonl",
        query_count=1,
        collection_name="regulations",
        qdrant_target="data/qdrant",
        indexed_child_chunks=2126,
        candidate_top_k=20,
        eval_top_k=10,
        embedding_model="BAAI/bge-m3",
        sparse_model="Qdrant/bm25",
        reranker_model="BAAI/bge-reranker-v2-m3",
        device="cuda" if peak_vram_mb is not None else "cpu",
        peak_vram_mb=peak_vram_mb,
        vram_within_budget=within_budget,
        configurations=[cfg],
    )


def test_cli_eval_retrieval_ablation_writes_markdown_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "queries.jsonl"
    _write_sample_dataset(dataset)
    out_md = tmp_path / "reports" / "retrieval_ablation.md"
    captured_modes: list[tuple[str, ...]] = []

    def fake_run(queries: object, **kwargs: object) -> AblationReport:
        modes = kwargs["modes"]
        assert isinstance(modes, tuple)
        captured_modes.append(modes)
        return _fake_report()

    monkeypatch.setattr(cli_mod, "get_settings", lambda: Settings(reports_dir=tmp_path / "reports"))
    monkeypatch.setattr(cli_mod, "run_retrieval_evaluation", fake_run)

    result = runner.invoke(
        app,
        [
            "eval",
            "retrieval",
            "--dataset",
            str(dataset),
            "--ablation",
            "--output",
            str(out_md),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured_modes == [ABLATION_MODES]
    assert out_md.exists()
    assert out_md.with_suffix(".json").exists()
    assert "| Hybrid + rerank + router | 1.000 | 1.000 | 0.012 s |" in out_md.read_text(
        encoding="utf-8"
    )
    assert "Retrieval benchmark (1 queries" in result.output


def test_cli_eval_retrieval_exits_nonzero_on_vram_budget_breach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "queries.jsonl"
    _write_sample_dataset(dataset)

    monkeypatch.setattr(cli_mod, "get_settings", lambda: Settings(reports_dir=tmp_path / "reports"))
    monkeypatch.setattr(
        cli_mod,
        "run_retrieval_evaluation",
        lambda *args, **kwargs: _fake_report(within_budget=False, peak_vram_mb=3900.0),
    )

    result = runner.invoke(app, ["eval", "retrieval", "--dataset", str(dataset)])
    assert result.exit_code == 1
    assert "exceeded budget" in result.output


def test_cli_eval_retrieval_surfaces_missing_index_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "queries.jsonl"
    _write_sample_dataset(dataset)

    def raise_missing(*args: object, **kwargs: object) -> AblationReport:
        raise RetrievalEvalError("collection 'regulations' does not exist")

    monkeypatch.setattr(cli_mod, "get_settings", lambda: Settings(reports_dir=tmp_path / "reports"))
    monkeypatch.setattr(cli_mod, "run_retrieval_evaluation", raise_missing)

    result = runner.invoke(app, ["eval", "retrieval", "--dataset", str(dataset)])
    assert result.exit_code == 1
    assert "does not exist" in result.output
