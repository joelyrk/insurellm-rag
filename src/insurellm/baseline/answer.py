"""Baseline fixed-chunk RAG answering pipeline."""

from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, convert_to_messages
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential

from insurellm.citations import (
    CitationValidationError,
    format_citation_context,
    validate_citations,
)
from insurellm.config import contextualize_question, get_settings, recent_history

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
Use the supplied context when it is relevant. If the context does not support an
answer, say that you do not know. Do not invent company facts.
Every factual statement must include an inline citation such as [1]. Citation
numbers must match the numbered extracts below. Do not cite unavailable sources.

Context:
{context}
"""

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


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()
    return OpenAIEmbeddings(model=settings.baseline_embedding_model)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=settings.baseline_collection,
        persist_directory=str(settings.baseline_db_path),
        embedding_function=get_embeddings(),
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(temperature=0, model_name=get_settings().baseline_model)


def _require_populated_index(vectorstore: Chroma) -> None:
    if not vectorstore.get(limit=1).get("ids"):
        raise RuntimeError(
            "The baseline vector index is empty. Run `insurellm-ingest-baseline` first."
        )


def fetch_context(question: str, history: list[dict] | None = None) -> list[Document]:
    """Retrieve relevant documents using a conversation-aware query."""
    retrieval_query = contextualize_question(question, history)
    vectorstore = get_vectorstore()
    _require_populated_index(vectorstore)
    retriever = vectorstore.as_retriever(search_kwargs={"k": get_settings().baseline_retrieval_k})
    return retriever.invoke(retrieval_query)


@retry_external_call
def _generate_answer(messages: list) -> str:
    return str(get_llm().invoke(messages).content).strip()


def answer_question(question: str, history: list[dict] | None = None) -> tuple[str, list[Document]]:
    """Answer a question with baseline RAG and return its retrieved documents."""
    safe_history = recent_history(history)
    docs = fetch_context(question, safe_history)
    context = format_citation_context(docs)
    messages = [SystemMessage(content=SYSTEM_PROMPT.format(context=context))]
    messages.extend(convert_to_messages(safe_history))
    messages.append(HumanMessage(content=question.strip()))

    for attempt in range(settings.retry_attempts):
        answer = _generate_answer(messages)
        try:
            validate_citations(answer, len(docs))
            return answer, docs
        except CitationValidationError as exc:
            if attempt + 1 == settings.retry_attempts:
                raise
            messages.extend(
                [
                    AIMessage(content=answer),
                    HumanMessage(content=f"Revise the answer to fix this citation error: {exc}"),
                ]
            )
    raise RuntimeError("Citation generation ended unexpectedly")
