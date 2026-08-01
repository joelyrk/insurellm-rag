# InsureLLM RAG

An evaluation-driven retrieval-augmented generation (RAG) assistant for a
synthetic insurance company. The project compares a straightforward vector
search baseline with an advanced pipeline that adds semantic chunking,
conversation-aware query rewriting, dual-query retrieval, LLM reranking, and
validated inline citations.

The goal is not simply to build a chatbot. It is to measure which RAG techniques
improve retrieval and answer quality, expose their latency tradeoffs, and keep the
result reproducible.

> All company, employee, product, and contract records are synthetic and are
> included only for demonstration and testing.

## Results

The latest benchmark uses the same `gpt-4.1-mini` answer model for both pipelines
so the comparison focuses on retrieval architecture. Advanced query rewriting
and reranking continue to use `gpt-4.1-nano`.

| Metric | Baseline | Advanced | Difference |
|---|---:|---:|---:|
| Retrieval MRR | 0.705 | 0.863 | +0.158 |
| Retrieval nDCG | 0.701 | 0.840 | +0.139 |
| Retrieval keyword coverage | 81.9% | 91.9% | +10.0 pp |
| Answer keyword coverage | 82.1% | 85.7% | +3.6 pp |
| Judge accuracy | 3.71/5 | 3.86/5 | +0.14 |
| Judge completeness | 3.64/5 | 3.71/5 | +0.07 |
| Judge relevance | 4.71/5 | 3.93/5 | -0.79 |
| Answer p50 latency | 1,964 ms | 4,028 ms | +2,064 ms |
| Error rate | 0% | 0% | — |

The advanced pipeline retrieves substantially better evidence and slightly
improves answer accuracy, but it is slower and still struggles with some
multi-document questions. This is a preliminary benchmark: it uses 35 retrieval
cases and 14 LLM-judged answer cases, so it should not be treated as a statistical
confidence interval or a production-readiness claim.

- [Latest Markdown report](benchmarks/results/latest.md)
- [Complete per-case JSON](benchmarks/results/latest.json)
- [Earlier nano-model comparison](benchmarks/results/nano_answers.md)

## How it works

```mermaid
flowchart LR
    KB["Synthetic Markdown<br/>knowledge base"] --> INGEST["Baseline or advanced<br/>ingestion"]
    INGEST --> DB[("Local Chroma<br/>vector indexes")]

    USER[User] --> UI[Gradio chat]
    UI --> RETRIEVE["Conversation-aware<br/>retrieval"]
    DB --> RETRIEVE
    RETRIEVE --> RERANK["Merge, deduplicate,<br/>and rerank"]
    RERANK --> GENERATE["Grounded answer<br/>generation"]
    GENERATE --> VALIDATE["Citation<br/>validation"]
    VALIDATE --> UI

    CASES["Evaluation<br/>dataset"] --> BENCH["Benchmark runner"]
    BENCH --> RETRIEVE
    BENCH --> JUDGE["LLM judge"]
    JUDGE --> REPORT["JSON and Markdown<br/>reports"]
```

See [the detailed architecture](docs/architecture.md) for the ingestion,
baseline, advanced, citation, and evaluation flows.

## Baseline versus advanced

| Stage | Baseline | Advanced |
|---|---|---|
| Chunking | Recursive fixed-size chunks | LLM-generated semantic chunks with overlap |
| Embeddings | `text-embedding-3-small` | `text-embedding-3-large` |
| Query handling | One conversation-aware query | Original/contextual query plus an LLM rewrite |
| Retrieval | One vector search | Two vector searches, merged and deduplicated |
| Ranking | Vector-store order | LLM reranking with malformed-output repair |
| Final context | Top 10 chunks | Top 10 reranked chunks |
| Answer model | `gpt-4.1-mini` | `gpt-4.1-mini` |
| Citations | Numbered and validated | Numbered and validated |

The Gradio chat application uses the advanced pipeline. The benchmark command
runs both pipelines over the same selected questions.

## Features

- Conversational retrieval that resolves follow-up questions using recent turns.
- Numbered inline citations linked to the exact context displayed beside the chat.
- Refusal behavior when retrieved evidence does not support an answer.
- Atomic index replacement: ingestion validates a staging collection before
  replacing the live collection.
- Retry handling for external model and embedding calls.
- A local evaluation dashboard and a reproducible CLI benchmark.
- Offline unit and integration tests with model and vector-service fakes.
- Environment-driven paths, models, retrieval limits, batching, and retry policy.

## Quick start

Prerequisites:

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key with access to the configured models

From this directory:

```bash
cp .env.example .env
# Replace the placeholder OPENAI_API_KEY in .env

uv sync --extra dev
uv run insurellm-ingest-advanced
uv run insurellm-chat
```

The chat opens in a browser and displays both the answer and its numbered source
extracts. The generated Chroma indexes live under `.insurellm/` by default and
are ignored by Git.

Ingestion and evaluation make paid API calls. Advanced ingestion is also more
expensive than baseline ingestion because it uses an LLM to produce semantic
chunks before embedding them.

## Run with Docker

The container runs as a non-root user, installs only runtime dependencies, and
stores generated indexes in a named volume. API credentials are supplied at
runtime and are not copied into the image.

```bash
cp .env.example .env
# Replace the placeholder OPENAI_API_KEY in .env

docker compose build
docker compose run --rm ingest-advanced
docker compose up chat
```

Open [http://localhost:7860](http://localhost:7860). Stop the application with
`Ctrl+C`; the `insurellm-data` volume preserves the index for the next run.

To build the optional baseline index for benchmarking:

```bash
docker compose run --rm ingest-baseline
```

## Commands

| Command | Purpose |
|---|---|
| `uv run insurellm-ingest-baseline` | Build the fixed-size baseline index |
| `uv run insurellm-ingest-advanced` | Build the semantic advanced index |
| `uv run insurellm-chat` | Launch the advanced conversational demo |
| `uv run insurellm-evaluator` | Launch the advanced evaluation dashboard |
| `uv run insurellm-evaluate <row>` | Evaluate one advanced-pipeline case |
| `uv run insurellm-benchmark` | Compare baseline and advanced pipelines |

Build both indexes before running the comparison benchmark:

```bash
uv run insurellm-ingest-baseline
uv run insurellm-ingest-advanced
uv run insurellm-benchmark
```

Use `uv run insurellm-benchmark --help` to change the number of cases, disable
the LLM judge, or select a different output path.

## Configuration

Copy `.env.example` to `.env`. The most useful settings are:

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | required | API credential; never commit `.env` |
| `INSURELLM_DATA_DIR` | `.insurellm` | Local vector-index directory |
| `BASELINE_MODEL` | `gpt-4.1-mini` | Baseline final-answer model |
| `ADVANCED_ANSWER_MODEL` | `openai/gpt-4.1-mini` | Advanced final-answer model |
| `ADVANCED_MODEL` | `openai/gpt-4.1-nano` | Semantic chunking, rewriting, and reranking model |
| `EVALUATION_MODEL` | `gpt-4.1-mini` | LLM judge model |
| `BASELINE_RETRIEVAL_K` | `10` | Baseline chunks returned |
| `ADVANCED_RETRIEVAL_K` | `20` | Candidates per advanced vector query |
| `ADVANCED_FINAL_K` | `10` | Advanced chunks sent to generation |
| `HISTORY_MESSAGES_FOR_RETRIEVAL` | `6` | Recent messages used for follow-up retrieval |

Additional chunking, batching, and retry settings are documented directly in
[`.env.example`](.env.example).

## Evaluation methodology

The packaged dataset contains 150 synthetic questions across direct fact,
temporal, comparative, numerical, relationship, spanning, and holistic
categories.

Retrieval evaluation reports:

- Mean Reciprocal Rank (MRR)
- normalized Discounted Cumulative Gain (nDCG)
- expected-keyword coverage
- p50 and p95 latency
- per-case errors

Answer evaluation reports:

- expected-keyword coverage
- LLM-judged accuracy, completeness, and relevance
- citation-number validity
- p50 and p95 generation latency
- per-case errors and judge feedback

Keyword occurrence is only a reproducible proxy for document relevance. Citation
validity checks that cited numbers exist; it does not yet prove that every claim
is entailed by its cited extract. LLM-judge results can also vary between runs.

## Testing

Tests are offline: external generation, embedding, and vector calls are replaced
with controlled fakes at service boundaries.

```bash
uv run --extra dev pytest
uv run --extra dev pytest --cov=insurellm --cov-report=term-missing
```

Run the layers independently:

```bash
uv run --extra dev pytest -m "not integration"
uv run --extra dev pytest -m integration
```

The project enforces at least 70% branch-aware coverage. The current suite has 81
passing tests and approximately 77% coverage.

GitHub Actions runs the following checks for changes under `insurellm-rag/`:

1. Reproduce the environment from the committed lockfile.
2. Check formatting and linting.
3. Run the offline test suite with branch coverage.
4. Build the installable Python package.
5. Build the Docker image and import the installed package inside it.

The workflow requires no API secrets because tests and the container smoke test
do not call external models.

## Project structure

```text
insurellm-rag/
├── benchmarks/results/       # Generated Markdown and per-case JSON reports
├── docs/architecture.md      # Detailed system diagram and component boundaries
├── src/insurellm/
│   ├── advanced/             # Semantic ingestion, dual retrieval, and reranking
│   ├── baseline/             # Fixed-size ingestion and single-query retrieval
│   ├── benchmarks/           # Reproducible baseline-versus-advanced runner
│   ├── data/                 # Packaged synthetic knowledge base and test cases
│   ├── evaluation/           # Metrics, LLM judge, and evaluation CLI
│   ├── ui/                   # Gradio chat and evaluation dashboard
│   ├── citations.py          # Citation formatting, validation, and source display
│   └── config.py             # Typed environment configuration
├── tests/integration/        # Multi-component tests with external boundaries faked
├── tests/unit/               # Fast component-level tests
├── Dockerfile                # Non-root, runtime-only application image
├── compose.yaml              # Chat and one-shot ingestion services
├── .env.example              # Safe configuration template
├── .dockerignore             # Excludes secrets, indexes, tests, and local artifacts
└── pyproject.toml            # Package metadata, dependencies, scripts, and tooling
```

The repository-level `.github/workflows/ci.yml` file scopes CI to this project.

## Known limitations

- Multi-hop and whole-corpus aggregation questions remain the weakest category.
- The benchmark answer sample is currently small and should be expanded before
  making strong statistical claims.
- Citation validation is structural rather than claim-level entailment checking.
- Chroma is local and designed for a single demonstration instance.
- There is no authentication or per-user authorization layer yet.
- Model calls introduce cost, latency, and nondeterminism.

These limitations are intentionally documented because they define the next
useful experiments instead of hiding unfavorable results.
