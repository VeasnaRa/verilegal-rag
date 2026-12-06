"""Typer command-line interface: the `verilegal` command."""

from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from verilegal import __version__
from verilegal.config import get_settings
from verilegal.evaluation.retrieval_dataset import (
    DatasetError,
    load_retrieval_corpus,
    load_retrieval_queries,
    validate_retrieval_queries,
)
from verilegal.evaluation.retrieval_metrics import (
    ABLATION_MODES,
    AblationMode,
    RetrievalEvalError,
    render_ablation_markdown,
    run_retrieval_evaluation,
)
from verilegal.indexing.pipeline import IndexingError, index_regulations
from verilegal.indexing.qdrant_store import QdrantStoreError
from verilegal.ingestion.fetch import FetchError, fetch_regulations
from verilegal.ingestion.pipeline import IngestionError, ingest_regulation, render_sanity_report
from verilegal.ingestion.sources import SOURCES

app = typer.Typer(
    name="verilegal",
    help=(
        "Obligation-driven compliance auditor for RGPD, DORA and the EU AI Act. "
        "Decision support for compliance teams, not legal advice."
    ),
    no_args_is_help=True,
)
ingest_app = typer.Typer(help="Parse and chunk documents into data/processed/*.jsonl.")
app.add_typer(ingest_app, name="ingest")
index_app = typer.Typer(help="Encode and upsert processed chunks into Qdrant.")
app.add_typer(index_app, name="index")
eval_app = typer.Typer(help="Validate evaluation datasets and run retrieval benchmarks.")
app.add_typer(eval_app, name="eval")
console = Console()

SourceOption = Annotated[
    list[str] | None,
    typer.Option(
        "--source",
        "-s",
        help=f"Regulation to process (repeatable): {', '.join(SOURCES)}. Default: all.",
    ),
]
LangOption = Annotated[str, typer.Option("--lang", help="Language of the text (fr, en).")]


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"verilegal {__version__}")
        raise typer.Exit()


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]error:[/red] {message}")
    return typer.Exit(code=1)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Global options."""


@app.command()
def fetch(source: SourceOption = None, lang: LangOption = "fr") -> None:
    """Download regulation XHTML snapshots from the Cellar API and update the manifest."""
    raw_dir = get_settings().regulations_raw_dir
    try:
        manifest = fetch_regulations(source or list(SOURCES), lang, raw_dir)
    except (FetchError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    table = Table("source", "CELEX", "size", "sha256", title=f"Snapshots in {raw_dir}")
    for record in manifest.snapshots.values():
        table.add_row(
            record.key, record.celex, f"{record.size_bytes / 1024:.0f} KB", record.sha256[:12]
        )
    console.print(table)


@ingest_app.callback()
def ingest() -> None:
    """Parse and chunk documents into data/processed/*.jsonl."""


@ingest_app.command("regulations")
def ingest_regulations(source: SourceOption = None, lang: LangOption = "fr") -> None:
    """Parse fetched snapshots, chunk them, validate, and write JSONL + a sanity report."""
    settings = get_settings()
    try:
        stats = [
            ingest_regulation(
                key,
                lang,
                settings.regulations_raw_dir,
                settings.processed_dir,
                max_chars=settings.max_chunk_chars,
            )
            for key in source or list(SOURCES)
        ]
    except (IngestionError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    report = settings.reports_dir / f"ingestion_sanity.{lang}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_sanity_report(stats, lang), encoding="utf-8")

    table = Table(
        "regulation", "articles", "recitals", "parents", "children", "split", "oversized", "status"
    )
    for s in stats:
        table.add_row(
            s.regulation,
            f"{s.articles}/{s.expected_articles}",
            f"{s.recitals}/{s.expected_recitals}",
            str(s.parent_chunks),
            str(s.child_chunks),
            str(s.split_children),
            str(s.oversized_chunks),
            "[green]OK[/green]" if s.ok else "[red]FAILED[/red]",
        )
    console.print(table)
    for s in stats:
        for problem in s.problems:
            console.print(f"[red]problem:[/red] {problem}")
        if s.output:
            console.print(f"wrote {s.output}")
    console.print(f"sanity report: {report.as_posix()}")
    if not all(s.ok for s in stats):
        raise typer.Exit(code=1)


@index_app.callback()
def index() -> None:
    """Encode and upsert processed chunks into Qdrant."""


@index_app.command("regulations")
def index_regulations_cmd(
    source: SourceOption = None,
    lang: LangOption = "fr",
    recreate: Annotated[
        bool,
        typer.Option(
            "--recreate/--no-recreate",
            help="Drop and recreate the Qdrant collection before indexing.",
        ),
    ] = False,
) -> None:
    """Encode processed regulation chunks and upsert them into Qdrant database."""
    settings = get_settings()
    try:
        stats = index_regulations(
            source,
            lang,
            recreate=recreate,
            settings=settings,
        )
    except (IndexingError, QdrantStoreError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    target = settings.qdrant_url or settings.qdrant_path.as_posix()
    table = Table(
        title=f"Indexed collection '{settings.qdrant_regulations_collection}' ({target})",
    )
    for col in (
        "regulation",
        "parents",
        "children",
        "recitals",
        "upserted",
        "stored",
        "device",
        "peak VRAM",
    ):
        table.add_column(col, no_wrap=(col == "peak VRAM"))
    for s in stats:
        vram_label = f"{s.peak_vram_mb:.1f} MB" if s.peak_vram_mb is not None else "n/a"
        table.add_row(
            s.regulation,
            str(s.parent_chunks),
            str(s.child_chunks),
            str(s.recital_chunks),
            str(s.upserted_points),
            str(s.collection_points),
            s.device,
            vram_label,
        )
    console.print(table)
    total_points = sum(s.upserted_points for s in stats)
    console.print(f"[green]OK[/green]: upserted {total_points} points into {target}.")


@eval_app.callback()
def eval_group() -> None:
    """Validate evaluation datasets and run retrieval benchmarks."""


@eval_app.command("validate-retrieval")
def validate_retrieval_dataset(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", exists=True, dir_okay=False, help="Retrieval benchmark JSONL."),
    ] = Path("eval/retrieval_queries.jsonl"),
) -> None:
    """Validate query labels against local snapshots without Qdrant, models or API calls."""
    settings = get_settings()
    try:
        queries = load_retrieval_queries(dataset)
        chunks = load_retrieval_corpus(
            queries, settings.regulations_raw_dir, max_chars=settings.max_chunk_chars
        )
        problems = validate_retrieval_queries(queries, chunks)
    except (OSError, ValueError, IngestionError) as exc:
        raise _fail(str(exc)) from exc
    if problems:
        for problem in problems:
            console.print(f"[red]problem:[/red] {problem}")
        raise typer.Exit(code=1)
    table = Table("category", "queries", title=f"Validated dataset: {dataset}")
    for category, count in sorted(Counter(query.category for query in queries).items()):
        table.add_row(category, str(count))
    console.print(table)
    console.print(
        f"[green]OK[/green]: {len(queries)} queries; all labels, hashes and quotes match."
    )
    console.print("Structural validation passed; human relevance review and retrieval runs remain.")


@eval_app.command("retrieval")
def evaluate_retrieval_cmd(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", exists=True, dir_okay=False, help="Retrieval benchmark JSONL."),
    ] = Path("eval/retrieval_queries.jsonl"),
    ablation: Annotated[
        bool,
        typer.Option(
            "--ablation/--no-ablation",
            help="Evaluate all 5 ablation modes (dense, bm25, hybrid, +rerank, +router).",
        ),
    ] = False,
    mode: Annotated[
        AblationMode,
        typer.Option(
            "--mode",
            "-m",
            help="Single configuration to run when `--ablation` is false.",
        ),
    ] = "hybrid+rerank+router",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            dir_okay=False,
            help="Markdown report path (default: reports/retrieval_ablation.md).",
        ),
    ] = None,
    top_k: Annotated[
        int | None,
        typer.Option("--top-k", help="Candidate depth before reranking (default: from settings)."),
    ] = None,
    eval_k: Annotated[
        int,
        typer.Option("--eval-k", help="Evaluated cutoff k (>= 10 for MRR@10 and nDCG@10)."),
    ] = 10,
) -> None:
    """Measure retrieval Recall@1/3/5, MRR@10, nDCG@10 and save Markdown/JSON ablation reports."""
    settings = get_settings()
    modes: tuple[AblationMode, ...] = ABLATION_MODES if ablation else (mode,)
    try:
        queries = load_retrieval_queries(dataset)
        report = run_retrieval_evaluation(
            queries,
            modes=modes,
            dataset_path=dataset.as_posix(),
            candidate_top_k=top_k,
            eval_top_k=eval_k,
            settings=settings,
        )
        md_path = output or (settings.reports_dir / "retrieval_ablation.md")
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
        json_path = md_path.with_suffix(".json")
        json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (DatasetError, RetrievalEvalError, QdrantStoreError, ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc

    table = Table(
        title=(
            f"Retrieval benchmark ({report.query_count} queries | "
            f"device={report.device} | collection='{report.collection_name}')"
        )
    )
    for col in (
        "configuration",
        "Hit@1",
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "MRR@10",
        "nDCG@10",
        "p95",
        "peak VRAM",
    ):
        table.add_column(col, justify="left" if col == "configuration" else "right")
    for cfg_rep in report.configurations:
        ov = cfg_rep.overall
        vram_cell = f"{cfg_rep.peak_vram_mb:.1f} MB" if cfg_rep.peak_vram_mb is not None else "n/a"
        table.add_row(
            cfg_rep.label,
            f"{ov.hit_at_1:.3f}",
            f"{ov.recall_at_1:.3f}",
            f"{ov.recall_at_3:.3f}",
            f"{ov.recall_at_5:.3f}",
            f"{ov.mrr_at_10:.3f}",
            f"{ov.ndcg_at_10:.3f}",
            f"{ov.latency_p95_ms / 1000.0:.3f} s",
            vram_cell,
        )
    console.print(table)
    console.print(f"markdown report: {md_path.as_posix()}")
    console.print(f"json report: {json_path.as_posix()}")
    if report.vram_within_budget is False:
        raise _fail(
            f"peak CUDA VRAM {report.peak_vram_mb:.1f} MB exceeded budget "
            f"{report.vram_budget_mb:.0f} MB"
        )
