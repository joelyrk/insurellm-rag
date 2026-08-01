"""Advanced RAG pipeline with query rewriting, dual retrieval, and reranking."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from functools import lru_cache

from chromadb import PersistentClient
from chromadb.api.models.Collection import Collection
from litellm import completion
from openai import OpenAI
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from insurellm.citations import (
    CitationValidationError,
    format_citation_context,
    validate_citations,
)
from insurellm.config import contextualize_question, get_settings, recent_history

logger = logging.getLogger(__name__)
settings = get_settings()
retry_external_call = retry(
    wait=wait_exponential(
        multiplier=1,
        min=settings.retry_min_wait_seconds,
        max=settings.retry_max_wait_seconds,
    ),
    stop=stop_after_attempt(settings.retry_attempts),
    reraise=True,
)

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
Answer only with facts supported by the supplied extracts. If the extracts do not
support an answer, say that you do not know. Be accurate, relevant, and complete.
Every factual statement must include an inline citation such as [1]. Citation
numbers must match the numbered extracts below. Do not cite unavailable sources.

Knowledge-base extracts:
{context}
"""


class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="Every supplied chunk ID exactly once, ordered most to least relevant"
    )


def repair_rank_order(order: list[int], chunk_count: int) -> list[int]:
    """Keep valid unique rankings and append omitted chunks in retrieval order."""
    valid: list[int] = []
    seen: set[int] = set()
    for chunk_id in order:
        if 1 <= chunk_id <= chunk_count and chunk_id not in seen:
            valid.append(chunk_id)
            seen.add(chunk_id)
    valid.extend(chunk_id for chunk_id in range(1, chunk_count + 1) if chunk_id not in seen)
    return valid


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    return OpenAI()


@lru_cache(maxsize=1)
def get_chroma_client() -> PersistentClient:
    return PersistentClient(path=str(get_settings().advanced_db_path))


def get_collection() -> Collection:
    current = get_settings()
    client = get_chroma_client()
    available = {collection.name for collection in client.list_collections()}
    if current.advanced_collection not in available:
        raise RuntimeError(
            "The advanced vector index is missing. Run `insurellm-ingest-advanced` first."
        )
    collection = client.get_collection(current.advanced_collection)
    if collection.count() == 0:
        raise RuntimeError(
            "The advanced vector index is empty. Run `insurellm-ingest-advanced` first."
        )
    return collection


@retry_external_call
def rerank(question: str, chunks: list[Result]) -> list[Result]:
    if not chunks:
        return []
    system_prompt = """
You are a document reranker. Rank every supplied chunk by relevance to the
question, most relevant first. Return every chunk ID exactly once.
"""
    chunk_text = "\n\n".join(
        f"# CHUNK ID: {index}\n{chunk.page_content}" for index, chunk in enumerate(chunks, start=1)
    )
    user_prompt = (
        f"Question:\n{question}\n\nRank all chunks.\n\n{chunk_text}\n\n"
        "Return only the structured list of chunk IDs."
    )
    response = completion(
        model=get_settings().advanced_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RankOrder,
    )
    order = RankOrder.model_validate_json(response.choices[0].message.content).order
    repaired_order = repair_rank_order(order, len(chunks))
    if repaired_order != order:
        logger.warning("Repaired incomplete reranker output: received=%s", order)
    return [chunks[index - 1] for index in repaired_order]


def make_rag_messages(
    question: str, history: list[dict] | None, chunks: list[Result]
) -> list[dict]:
    context = format_citation_context(chunks)
    return (
        [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        + recent_history(history)
        + [{"role": "user", "content": question.strip()}]
    )


@retry_external_call
def rewrite_query(question: str, history: list[dict] | None = None) -> str:
    """Rewrite a potentially contextual user question into a standalone search query."""
    safe_history = recent_history(history)
    prompt = f"""
Rewrite the current question as a short, standalone knowledge-base search query.
Resolve references using the conversation history. Do not answer the question.
Respond only with the search query.

Conversation history:
{safe_history}

Current question:
{question.strip()}
"""
    response = completion(
        model=get_settings().advanced_model,
        messages=[{"role": "system", "content": prompt}],
    )
    rewritten = response.choices[0].message.content.strip()
    if not rewritten:
        raise ValueError("Query rewriting returned an empty query")
    return rewritten


def merge_chunks(*groups: list[Result]) -> list[Result]:
    """Merge retrieval results while preserving order and removing duplicates."""
    merged: list[Result] = []
    seen: set[tuple[str, str]] = set()
    for group in groups:
        for chunk in group:
            key = (str(chunk.metadata.get("source", "")), chunk.page_content)
            if key not in seen:
                seen.add(key)
                merged.append(chunk)
    return merged


def fetch_context_unranked(question: str) -> list[Result]:
    question = question.strip()
    if not question:
        raise ValueError("Retrieval query cannot be empty")
    current = get_settings()
    collection = get_collection()
    query = (
        get_openai_client()
        .embeddings.create(model=current.advanced_embedding_model, input=[question])
        .data[0]
        .embedding
    )
    result_count = min(current.advanced_retrieval_k, collection.count())
    results = collection.query(query_embeddings=[query], n_results=result_count)
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    return [
        Result(page_content=document, metadata=metadata or {})
        for document, metadata in zip(documents, metadatas)
        if document
    ]


def fetch_context(original_question: str, history: list[dict] | None = None) -> list[Result]:
    """Retrieve and rerank context using the current question and conversation."""
    safe_history = recent_history(history)
    contextual_question = contextualize_question(original_question, safe_history)
    rewritten_question = rewrite_query(original_question, safe_history)
    direct_chunks = fetch_context_unranked(contextual_question)
    rewritten_chunks = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(direct_chunks, rewritten_chunks)
    reranked = rerank(contextual_question, chunks)
    return reranked[: get_settings().advanced_final_k]


@retry_external_call
def _generate_answer(messages: list[dict]) -> str:
    response = completion(
        model=get_settings().advanced_answer_model,
        messages=messages,
    )
    return response.choices[0].message.content.strip()


def _stream_answer(messages: list[dict]) -> Iterator[str]:
    """Yield text deltas from the answer model as they arrive."""
    response = completion(
        model=get_settings().advanced_answer_model,
        messages=messages,
        stream=True,
    )
    for chunk in response:
        content = getattr(chunk.choices[0].delta, "content", None)
        if content:
            yield content


def stream_answer_question(
    question: str, history: list[dict] | None = None
) -> Iterator[tuple[str, list[Result]]]:
    """Stream a citation-validated advanced answer with its retrieved chunks."""
    safe_history = recent_history(history)
    chunks = fetch_context(question, safe_history)
    messages = make_rag_messages(question, safe_history, chunks)

    for attempt in range(settings.retry_attempts):
        answer = ""
        yield answer, chunks
        for delta in _stream_answer(messages):
            answer += delta
            yield answer, chunks

        answer = answer.strip()
        try:
            validate_citations(answer, len(chunks))
            return
        except CitationValidationError as exc:
            if attempt + 1 == settings.retry_attempts:
                raise
            messages.extend(
                [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": f"Revise the answer to fix this citation error: {exc}",
                    },
                ]
            )


def answer_question(question: str, history: list[dict] | None = None) -> tuple[str, list[Result]]:
    """Answer a question with advanced RAG and return its retrieved chunks."""
    safe_history = recent_history(history)
    chunks = fetch_context(question, safe_history)
    messages = make_rag_messages(question, safe_history, chunks)

    for attempt in range(settings.retry_attempts):
        answer = _generate_answer(messages)
        try:
            validate_citations(answer, len(chunks))
            return answer, chunks
        except CitationValidationError as exc:
            if attempt + 1 == settings.retry_attempts:
                raise
            messages.extend(
                [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": f"Revise the answer to fix this citation error: {exc}",
                    },
                ]
            )
    raise RuntimeError("Citation generation ended unexpectedly")
