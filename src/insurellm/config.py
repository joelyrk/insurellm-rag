"""Central configuration for the InsureLLM applications and pipelines."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
load_dotenv(Path.cwd() / ".env", override=False)
_CITATION_PATTERN = re.compile(r"\[\d+\]")


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw_value!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    project_root: Path
    knowledge_base_path: Path
    baseline_db_path: Path
    advanced_db_path: Path
    baseline_collection: str
    advanced_collection: str
    baseline_model: str
    advanced_model: str
    advanced_answer_model: str
    evaluation_model: str
    baseline_embedding_model: str
    advanced_embedding_model: str
    baseline_retrieval_k: int
    advanced_retrieval_k: int
    advanced_final_k: int
    baseline_chunk_size: int
    baseline_chunk_overlap: int
    semantic_average_chunk_size: int
    ingestion_workers: int
    embedding_batch_size: int
    retry_attempts: int
    retry_min_wait_seconds: float
    retry_max_wait_seconds: float
    history_messages_for_retrieval: int
    chat_max_question_length: int
    chat_rate_limit_requests: int
    chat_rate_limit_window_seconds: int
    chat_concurrency_limit: int
    chat_queue_max_size: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    chunk_size = _env_int("BASELINE_CHUNK_SIZE", 500)
    chunk_overlap = _env_int("BASELINE_CHUNK_OVERLAP", 200, minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError("BASELINE_CHUNK_OVERLAP must be smaller than BASELINE_CHUNK_SIZE")

    retrieval_k = _env_int("ADVANCED_RETRIEVAL_K", 20)
    final_k = _env_int("ADVANCED_FINAL_K", 10)
    if final_k > retrieval_k * 2:
        raise ValueError("ADVANCED_FINAL_K cannot exceed twice ADVANCED_RETRIEVAL_K")

    retry_min = _env_float("RETRY_MIN_WAIT_SECONDS", 1.0)
    retry_max = _env_float("RETRY_MAX_WAIT_SECONDS", 30.0)
    if retry_max < retry_min:
        raise ValueError("RETRY_MAX_WAIT_SECONDS must be >= RETRY_MIN_WAIT_SECONDS")

    runtime_data_path = Path(
        os.getenv("INSURELLM_DATA_DIR", Path.cwd() / ".insurellm")
    ).expanduser()

    return Settings(
        project_root=PACKAGE_ROOT,
        knowledge_base_path=PACKAGE_ROOT / "data" / "knowledge_base",
        baseline_db_path=runtime_data_path / "vector_db",
        advanced_db_path=runtime_data_path / "preprocessed_db",
        baseline_collection=os.getenv("BASELINE_COLLECTION", "baseline_docs"),
        advanced_collection=os.getenv("ADVANCED_COLLECTION", "docs"),
        baseline_model=os.getenv("BASELINE_MODEL", "gpt-4.1-mini"),
        advanced_model=os.getenv("ADVANCED_MODEL", "openai/gpt-4.1-nano"),
        advanced_answer_model=os.getenv("ADVANCED_ANSWER_MODEL", "openai/gpt-4.1-mini"),
        evaluation_model=os.getenv("EVALUATION_MODEL", "gpt-4.1-mini"),
        baseline_embedding_model=os.getenv("BASELINE_EMBEDDING_MODEL", "text-embedding-3-small"),
        advanced_embedding_model=os.getenv("ADVANCED_EMBEDDING_MODEL", "text-embedding-3-large"),
        baseline_retrieval_k=_env_int("BASELINE_RETRIEVAL_K", 10),
        advanced_retrieval_k=retrieval_k,
        advanced_final_k=final_k,
        baseline_chunk_size=chunk_size,
        baseline_chunk_overlap=chunk_overlap,
        semantic_average_chunk_size=_env_int("SEMANTIC_AVERAGE_CHUNK_SIZE", 100),
        ingestion_workers=_env_int("INGESTION_WORKERS", 5),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 100),
        retry_attempts=_env_int("RETRY_ATTEMPTS", 3),
        retry_min_wait_seconds=retry_min,
        retry_max_wait_seconds=retry_max,
        history_messages_for_retrieval=_env_int("HISTORY_MESSAGES_FOR_RETRIEVAL", 6),
        chat_max_question_length=_env_int("CHAT_MAX_QUESTION_LENGTH", 500),
        chat_rate_limit_requests=_env_int("CHAT_RATE_LIMIT_REQUESTS", 8),
        chat_rate_limit_window_seconds=_env_int("CHAT_RATE_LIMIT_WINDOW_SECONDS", 60),
        chat_concurrency_limit=_env_int("CHAT_CONCURRENCY_LIMIT", 2),
        chat_queue_max_size=_env_int("CHAT_QUEUE_MAX_SIZE", 20),
    )


def recent_history(history: list[dict] | None) -> list[dict]:
    """Return a bounded, well-formed history suitable for model prompts."""
    if not history:
        return []
    limit = get_settings().history_messages_for_retrieval
    normalized: list[dict] = []
    for message in history[-limit:]:
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        if role == "assistant":
            # Citation numbers are local to one answer and must not leak into the next turn.
            content = _CITATION_PATTERN.sub("", content)
        normalized.append({"role": role, "content": content})
    return normalized


def contextualize_question(question: str, history: list[dict] | None = None) -> str:
    """Add recent conversation turns to a retrieval query."""
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty")
    turns = recent_history(history)
    if not turns:
        return question
    transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
    return f"Conversation:\n{transcript}\nCurrent question: {question}"
