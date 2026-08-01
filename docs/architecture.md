# Architecture

InsureLLM separates offline indexing, online question answering, and offline
evaluation. Both RAG pipelines consume the same packaged synthetic knowledge
base, while their indexes remain separate so they can be compared without
cross-contamination.

## System diagram

```mermaid
flowchart TB
    subgraph Sources["Packaged data"]
        KB["Markdown knowledge base<br/>company, products, employees, contracts"]
        TESTS["150 evaluation questions<br/>references, keywords, categories"]
    end

    subgraph Ingestion["Offline ingestion"]
        B_SPLIT["Baseline fixed-size splitter<br/>500 characters, 200 overlap"]
        A_SPLIT["Advanced semantic chunker<br/>headline + summary + exact extract"]
        B_EMBED["text-embedding-3-small"]
        A_EMBED["text-embedding-3-large"]
        B_STAGE["Validate staging collection"]
        A_STAGE["Validate staging collection"]
    end

    subgraph Storage["Local runtime data"]
        B_DB[("Baseline Chroma index")]
        A_DB[("Advanced Chroma index")]
    end

    KB --> B_SPLIT --> B_EMBED --> B_STAGE --> B_DB
    KB --> A_SPLIT --> A_EMBED --> A_STAGE --> A_DB

    subgraph Runtime["Online question answering"]
        QUESTION["Question + bounded recent history"]

        subgraph Baseline["Baseline pipeline"]
            B_CONTEXT["Contextualize query"]
            B_SEARCH["Single vector search"]
            B_PROMPT["Number top-10 extracts"]
            B_ANSWER["gpt-4.1-mini answer"]
        end

        subgraph Advanced["Advanced pipeline"]
            A_CONTEXT["Contextualize original query"]
            A_REWRITE["gpt-4.1-nano rewrite"]
            A_SEARCH_1["Original-query vector search"]
            A_SEARCH_2["Rewritten-query vector search"]
            A_MERGE["Merge and deduplicate"]
            A_RERANK["gpt-4.1-nano rerank<br/>repair malformed rankings"]
            A_TOP["Select top-10 extracts"]
            A_ANSWER["gpt-4.1-mini answer"]
        end

        VALIDATE["Validate citation numbers<br/>retry invalid model output"]
        RESPONSE["Answer + matching source extracts"]
    end

    QUESTION --> B_CONTEXT --> B_SEARCH
    B_DB --> B_SEARCH
    B_SEARCH --> B_PROMPT --> B_ANSWER --> VALIDATE

    QUESTION --> A_CONTEXT --> A_SEARCH_1
    QUESTION --> A_REWRITE --> A_SEARCH_2
    A_DB --> A_SEARCH_1
    A_DB --> A_SEARCH_2
    A_SEARCH_1 --> A_MERGE
    A_SEARCH_2 --> A_MERGE
    A_MERGE --> A_RERANK --> A_TOP --> A_ANSWER --> VALIDATE

    VALIDATE --> RESPONSE

    subgraph Interfaces["Interfaces"]
        CHAT["Gradio chat<br/>local or Docker"]
        DASH["Gradio evaluation dashboard"]
        CLI["Benchmark and single-case CLIs"]
    end

    CHAT --> QUESTION
    RESPONSE --> CHAT

    subgraph Evaluation["Offline evaluation"]
        SELECT["Deterministic category-stratified selection"]
        BOTH["Run the same cases through both pipelines"]
        RET_METRICS["MRR, nDCG, keyword coverage,<br/>latency, error rate"]
        JUDGE["gpt-4.1-mini answer judge<br/>citations treated as required formatting"]
        ANSWER_METRICS["Accuracy, completeness, relevance,<br/>citations, latency, error rate"]
        OUTPUT["Markdown summary + per-case JSON"]
    end

    TESTS --> SELECT --> BOTH
    CLI --> SELECT
    DASH --> TESTS
    BOTH --> B_CONTEXT
    BOTH --> A_CONTEXT
    BOTH --> RET_METRICS --> OUTPUT
    RESPONSE --> JUDGE --> ANSWER_METRICS --> OUTPUT
```

## Boundaries and responsibilities

| Component | Responsibility |
|---|---|
| `config.py` | Loads validated model, path, retrieval, batching, and retry settings |
| `baseline/` | Builds fixed-size chunks and performs one vector retrieval |
| `advanced/` | Builds semantic chunks and performs rewrite, dual retrieval, and reranking |
| `citations.py` | Formats numbered context, validates answer references, and renders sources |
| `ui/` | Presents the advanced chat and evaluation dashboard |
| `evaluation/` | Loads cases, computes retrieval metrics, and judges answers |
| `benchmarks/` | Runs both pipelines consistently and persists comparable reports |

## Reliability decisions

### Atomic index replacement

Each ingestion pipeline writes to a uniquely named staging collection, verifies
the resulting vector count, and only then replaces the live collection. A failed
ingestion therefore does not silently leave a partially built live index.

### Bounded conversation history

Only a configurable number of recent user and assistant messages are passed to
retrieval. Old citation numbers are removed from assistant history because those
numbers apply only to the sources from their original turn.

### Reranker repair

Structured model output can still contain duplicates, invalid identifiers, or
omitted chunks. The advanced pipeline keeps valid unique identifiers in model
order and appends any missing candidates in their original retrieval order. One
malformed ranking cannot crash an otherwise answerable question.

### Citation validation

Retrieved extracts are numbered before generation. A factual response must cite
at least one available number, and a citation may not point outside the supplied
context. Invalid output is sent back to the answer model for correction up to the
configured retry limit. Clear refusals are allowed without a citation.

## Evaluation interpretation

The benchmark isolates architectural differences by using the same final-answer
model for baseline and advanced generation. It records failures separately from
successful-case quality averages so a pipeline cannot appear better by silently
dropping difficult cases.

The current metrics have deliberate limits:

- keyword matching is a proxy for retrieval relevance;
- citation validation checks numbering, not claim-level support;
- an LLM judge is nondeterministic and can have model-specific preferences;
- the current answer sample is too small for strong statistical conclusions.

These boundaries are part of the architecture because evaluation quality governs
which future retrieval or generation changes should be accepted.

## Container and CI boundaries

The Docker image contains the installed application and packaged synthetic data,
but it excludes `.env`, local indexes, tests, benchmark output, and Git metadata.
It runs as an unprivileged user, listens on port 7860, and stores Chroma data in a
mounted `/data` volume. Compose exposes separate one-shot ingestion services so
index creation is explicit rather than an automatic side effect of starting the
chat server.

GitHub Actions is intentionally independent of model credentials. It restores
the locked development environment, runs formatting, linting, coverage, and
package-build checks, then builds the production image and performs an import
smoke test. Live API and benchmark calls remain deliberate local operations
because they have cost and nondeterministic external dependencies.
