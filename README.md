# VeriLegal AI — Hybrid RAG for Regulatory Intelligence

VeriLegal AI aims to help compliance teams **understand EU regulations** and **assess internal
policy coverage** through a hybrid retrieval-augmented generation (RAG) system. The project
combines semantic and lexical retrieval, reranking and LLM generation to produce answers and
audit findings that can be traced to their source passages.

The knowledge base uses the French versions of **RGPD/GDPR**, **DORA** and the **EU AI Act**.
Development follows two phases: a regulatory assistant, then an extension for policy auditing.

> **Current development phase: Phase 1 — Regulatory RAG assistant.**

## Project objectives

### Phase 1 — Regulatory RAG assistant

Deliver a web chat that lets users **ask questions about the regulations in natural language**
and obtain answers grounded in the indexed legal texts.

- **Conversational search:** ask questions, follow up in the same conversation and filter by
  regulation or compare the supported texts.
- **Hybrid retrieval:** combine BGE-M3 semantic embeddings and BM25 lexical search in Qdrant,
  fuse results with Reciprocal Rank Fusion (RRF), then rerank candidate passages with a
  cross-encoder. Route explicit article references directly to the relevant source text.
- **Grounded generation:** use a Mistral LLM to generate structured answers from the retrieved
  evidence, including article references, quoted excerpts and source links.
- **Evidence inspection:** validate response schemas, check citation identifiers and quotations
  against the source chunks, and display verification results. Explain when the corpus does
  not contain sufficient evidence to answer.

The final deliverable is a **Streamlit chat interface backed by a FastAPI service**, connecting
regulation ingestion and indexing to answers with inspectable citations.

Example questions:

- *Que prévoit l'article 32 du RGPD sur la sécurité des données personnelles ?*
- *Quelles sont les exigences de DORA concernant les prestataires de services TIC ?*
- *Quelles obligations de transparence l'article 50 de l'AI Act prévoit-il ?*

### Phase 2 — Policy auditing and gap analysis

Extend the assistant to **compare internal company policies with a versioned, human-reviewed
catalog of regulatory obligations**. The audit will check each obligation against policy
evidence, including requirements that the policy does not address.

- **Policy ingestion:** parse PDF and DOCX documents while preserving sections and tables;
  mask personal information before embedding or external LLM calls.
- **Obligation-driven assessment:** retrieve policy passages for each requirement and assess
  whether it is covered, partially covered, missing or not applicable.
- **Traceable findings:** connect policy excerpts to the corresponding regulatory articles,
  verify quotations and propose actions for identified gaps.
- **Reviewable reports:** present findings and evidence in the web interface, compute overall
  risk using documented rules, and export structured JSON and Markdown reports.

The initial audit scope will cover a reviewed subset of **RGPD and DORA obligations**. An
AI Act obligation catalog is a later extension. Phase 2 will reuse the retrieval, generation,
citation verification and application components delivered in Phase 1.

## Target architecture

```mermaid
flowchart TD
    subgraph phase1["Phase 1 — Regulatory RAG assistant"]
        sources["French regulation snapshots"] --> ingestion["Parse legal structure and chunk text"]
        ingestion --> index["BGE-M3 dense + BM25 sparse indexing"]
        index --> qdrant[("Qdrant")]
        chat["Streamlit chat + FastAPI"] --> retrieval["Hybrid search + RRF + article routing"]
        qdrant --> retrieval
        retrieval --> rerank["Cross-encoder reranking"]
        rerank --> generation["Mistral grounded generation"]
        generation --> verification["Schema and citation verification"]
        verification --> answer["Answer + excerpts + source links"]
        answer --> chat
    end

    subgraph phase2["Phase 2 — Policy auditing"]
        policy["Internal PDF / DOCX policy"] --> masking["Parse, mask personal data and index"]
        catalog["Human-reviewed obligation catalog"] --> audit["Assess policy evidence per obligation"]
        masking --> audit
        audit --> report["Verify citations, compute risk and export report"]
    end

    sources --> catalog
    rerank -. "Reuse retrieval pipeline" .-> audit
    generation -. "Reuse LLM adapter" .-> audit
```

Corpus preparation and indexing run before questions are asked. The application, encoders,
retrieval and Qdrant are designed to run locally; **Mistral answer generation uses an external
API** and requires internet access and provider credentials.

## Technical stack

| Layer | Technologies |
|---|---|
| Language and packaging | Python 3.12, uv, installable `src/` package |
| Regulation ingestion | Cellar API, HTTPX, Beautiful Soup, lxml |
| Dense and lexical representations | BGE-M3 via Sentence Transformers, BM25 via FastEmbed |
| Retrieval and reranking | Qdrant, RRF, BGE cross-encoder reranker |
| Generation and validation | Mistral API, Pydantic, RapidFuzz citation checks |
| API, interface and CLI | FastAPI, Streamlit, Typer |
| Policy parsing and masking — Phase 2 | Docling, Microsoft Presidio, spaCy |
| Evaluation and observability | Custom metrics, Ragas, Langfuse, structlog |
| Development checks | pytest, Ruff, mypy, GitHub Actions |

## Development setup

The commands below cover environment setup, CLI and task-runner usage, corpus indexing, and
component inspection.

### Requirements

- **Python 3.12** and [uv](https://docs.astral.sh/uv/) (all commands run through `uv run`; no
  global `pip` or `Makefile` is used).
- Internet access for initial dependency and model downloads, with several GB of free disk space.
- Optional: an **NVIDIA GPU** with a compatible CUDA driver. Encoders automatically fall back to
  CPU when CUDA is unavailable.
- Optional: **Docker Engine and Compose** only if running Qdrant as a standalone server instead of
  the default embedded local store (`data/qdrant/`).

### Install and configure

From the repository root, install Python 3.12 and project dependencies from `uv.lock`:

```bash
uv python install 3.12
uv sync --locked --all-extras
```

Create a local `.env` from [`.env.example`](.env.example) if one does not already exist:

```bash
cp .env.example .env
```

Verify Python, PyTorch and GPU/CPU detection:

```bash
uv run poe gpu
```

Key defaults in `.env`:

- `VERILEGAL_DEVICE=auto` selects CUDA when available and CPU otherwise (`cpu` forces CPU mode).
- `VERILEGAL_QDRANT_PATH=data/qdrant` stores the vector index locally on disk without Docker.
- Corpus preparation, indexing and retrieval examples run locally without an API key;
  `MISTRAL_API_KEY` is reserved for LLM generation.

### Command guide: `verilegal` CLI vs. `poe` tasks

Development workflows use two entry points inside `uv run`:

1. **Application CLI (`uv run verilegal ...`)** — runs corpus fetching, parsing/chunking, Qdrant
   indexing and dataset validation. Inspect available commands and options at any level with
   `--help`:

   ```bash
   uv run verilegal --help
   uv run verilegal ingest regulations --help
   uv run verilegal index regulations --help
   uv run verilegal eval retrieval --help
   ```

2. **Development task runner (`uv run poe ...`)** — runs formatting, linting, static typing, tests
   and developer utilities defined in [`pyproject.toml`](pyproject.toml). List configured tasks with:

   ```bash
   uv run poe --help
   ```

   | Task | Command | Purpose |
   |---|---|---|
   | Full quality gate | `uv run poe check` | Format (`ruff`), lint (`ruff`), type-check (`mypy`) and run unit tests |
   | CI check (read-only) | `uv run poe check-ci` | Non-mutating format/lint check, `mypy` and unit tests |
   | Unit tests | `uv run poe test` | Offline unit suite with coverage (`-m "not integration"`) |
   | All tests (`tests/`) | `uv run poe test-all` | Unit and integration tests under `tests/` |
   | Format / lint / types | `uv run poe fmt` / `lint` / `type` | Run individual code-quality checks |
   | GPU check | `uv run poe gpu` | Report CUDA availability and active GPU device |
   | Git hooks | `uv run poe setup-hooks` | Install `pre-commit` hooks |

### Prepare and index the regulation corpus

French XHTML snapshots are included in `data/raw/regulations/`. Run ingestion and indexing in
order:

```bash
# 1. Parse snapshots into parent/child JSONL chunks in data/processed/ + sanity report in reports/
uv run verilegal ingest regulations

# 2. Encode chunks (BGE-M3 dense + BM25 sparse) and upsert into Qdrant (data/qdrant/)
uv run verilegal index regulations
```

Useful flags (pass `--help` to inspect all options):

```bash
# Process a single regulation (-s rgpd | dora | aiact, repeatable) or rebuild the Qdrant collection
uv run verilegal index regulations -s rgpd --recreate

# Re-download official XHTML snapshots from EUR-Lex Cellar and update the manifest
uv run verilegal fetch
```

### Inspect encoders and hybrid retrieval

After ingestion and indexing, run the standalone scripts in `tests_components/` (the first run
downloads BGE-M3 and FastEmbed BM25 weights if not yet cached):

```bash
# Inspect dense (BGE-M3) and sparse (BM25) vectors on sample regulation passages
uv run python tests_components/demo_embeddings.py
uv run python tests_components/demo_sparse.py

# Compare dense, BM25 and RRF hybrid search + parent-article lookup on data/qdrant/
uv run python tests_components/demo_hybrid.py

# Rerank Hybrid RRF top-20 -> top-5 with the BGE cross-encoder
uv run python tests_components/demo_reranker.py

# Route explicit French/English article and recital references ahead of hybrid search
uv run python tests_components/demo_router.py

# Pass --help or custom query, regulation scope (-r) and result count (--top-k / --top-n)
uv run python tests_components/demo_hybrid.py --help
uv run python tests_components/demo_reranker.py --question "Délai de notification d'incident majeur TIC" -r dora --top-k 20 --top-n 3
```

Run all real-model component smoke tests with `pytest`:

```bash
uv run pytest tests_components -m integration -s -v
```

### Optional: Qdrant server mode via Docker

By default, Qdrant runs embedded on disk (`VERILEGAL_QDRANT_PATH=data/qdrant`). To run a Qdrant
server container instead (`localhost:6333` REST / `localhost:6334` gRPC), set
`VERILEGAL_QDRANT_URL=http://localhost:6333` in `.env` and start the service:

```bash
uv run poe qdrant
uv run pytest tests/integration/test_qdrant.py -v
```

## Validation and evaluation

Run the development quality checks:

```bash
uv run poe check
```

This runs formatting, linting, type checking and unit tests. Unit tests use fixtures and fake
model backends without network requests or model downloads.

Validate retrieval benchmark labels against the local regulation snapshots, and run the 5-mode
retrieval ablation (`dense`, `bm25`, `hybrid`, `hybrid+rerank`, `hybrid+rerank+router`) against an
indexed Qdrant collection:

```bash
uv run verilegal eval validate-retrieval
uv run verilegal eval retrieval --ablation
```

The development benchmark contains **90 questions**, spanning exact article references,
French paraphrases, English queries and cross-regulation comparisons. It is an AI-assisted
draft requiring human relevance review; validation checks source consistency. See the
[benchmark documentation](eval/README.md) for its schema, scope and annotation rules.

The evaluation plan covers:

| Scope | Measures |
|---|---|
| Phase 1 — Retrieval | Recall@k, MRR, nDCG and latency; dense, BM25, hybrid and reranking ablations |
| Phase 1 — Answers | Citation verification, faithfulness, follow-ups, insufficient-evidence handling, latency and cost |
| Phase 2 — Auditing | Obligation status macro-F1, gap-detection recall and personal-data masking recall |

Evaluation runs will write measured results under `reports/`. Citation verification checks
that quoted evidence exists; answer faithfulness is evaluated separately.

## Data sources and coverage

| Regulation | Subject | Official French text |
|---|---|---|
| **RGPD / GDPR** | Personal data protection | [Regulation (EU) 2016/679](https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32016R0679) |
| **DORA** | Digital operational resilience in the financial sector | [Regulation (EU) 2022/2554](https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32022R2554) |
| **EU AI Act** | Regulation of artificial intelligence | [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32024R1689) |

Texts are downloaded as XHTML from the Publications Office of the EU's
[Cellar repository](https://op.europa.eu/en/web/cellar). Snapshot provenance, download dates
and hashes are stored in `data/raw/regulations/manifest.fr.json`.

Coverage is limited to the indexed article and recital content of these snapshots. Source
updates are explicit; the initial corpus does not include AI Act annexes or automatically
track consolidated legislation.

VeriLegal AI is intended as **decision support for compliance teams**, with evidence available
for human review. It does not provide legal advice or certify regulatory compliance.

## Repository guide

| Path | Contents |
|---|---|
| [`src/verilegal/`](src/verilegal/) | Application package: configuration, domain models, ingestion, indexing, hybrid retrieval and evaluation tooling |
| [`data/raw/regulations/`](data/raw/regulations/) | Regulation snapshots and provenance manifest |
| `data/processed/` | Generated JSONL corpus |
| `data/qdrant/` | Local embedded Qdrant vector index (generated) |
| [`eval/`](eval/) | Development benchmark and annotation documentation |
| [`tests/`](tests/) | Unit and integration tests |
| [`tests_components/`](tests_components/) | Real-model demonstrations and component tests |
| [`docker/`](docker/) | Qdrant Compose configuration |
| [`reports/`](reports/) | Ingestion reports and evaluation outputs |
