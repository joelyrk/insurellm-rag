"""Shared formatting and validation for numbered RAG citations."""

from __future__ import annotations

import re
from typing import Protocol

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")
_KNOWLEDGE_BASE_PATH = re.compile(
    r"(?:^|/)(?:data/)?knowledge[-_]base/(?P<relative>.+)$",
    re.IGNORECASE,
)
_REFUSAL_PHRASES = (
    "do not know",
    "don't know",
    "cannot determine",
    "can't determine",
    "not enough information",
    "insufficient information",
    "not available in the",
    "not provided in the",
)


class SourceDocument(Protocol):
    page_content: str
    metadata: dict


class CitationValidationError(ValueError):
    """Raised when an answer contains missing or invalid source citations."""


def normalize_source_path(source: object) -> str:
    """Return a portable source label, including for indexes built before relocation."""
    if not source:
        return "unknown source"
    path = str(source).replace("\\", "/")
    match = _KNOWLEDGE_BASE_PATH.search(path)
    if match:
        relative = re.sub(r"/+", "/", match.group("relative")).lstrip("/")
        return f"data/knowledge_base/{relative}"
    return path


def source_path(document: SourceDocument) -> str:
    """Return a displayable source path for a retrieved document."""
    return normalize_source_path(document.metadata.get("source"))


def format_citation_context(documents: list[SourceDocument]) -> str:
    """Format retrieved documents as numbered extracts for an LLM prompt."""
    return "\n\n".join(
        f"[{number}] Source: {source_path(document)}\n"
        f"<extract>\n{document.page_content}\n</extract>"
        for number, document in enumerate(documents, start=1)
    )


def citation_numbers(answer: str) -> tuple[int, ...]:
    """Return unique citation numbers in their first-seen order."""
    return tuple(dict.fromkeys(int(match) for match in _CITATION_PATTERN.findall(answer)))


def is_refusal(answer: str) -> bool:
    """Detect an answer that says the sources do not contain the requested fact."""
    normalized = answer.casefold()
    return any(phrase in normalized for phrase in _REFUSAL_PHRASES)


def validate_citations(answer: str, source_count: int) -> tuple[int, ...]:
    """Validate that an answer cites only available sources and cites factual answers."""
    if not answer.strip():
        raise CitationValidationError("The model returned an empty answer")
    citations = citation_numbers(answer)
    invalid = [number for number in citations if number < 1 or number > source_count]
    if invalid:
        raise CitationValidationError(
            f"Answer cited unavailable sources {invalid}; valid citations are 1-{source_count}"
        )
    if source_count == 0 and not is_refusal(answer):
        raise CitationValidationError("An answer without sources must clearly say it does not know")
    if source_count and not citations and not is_refusal(answer):
        raise CitationValidationError("A factual answer must include at least one source citation")
    return citations


def format_sources_markdown(documents: list[SourceDocument]) -> str:
    """Render retrieved documents with labels matching inline answer citations."""
    if not documents:
        return "### Retrieved sources\n\n_No supporting sources were retrieved._"
    sections = ["### Retrieved sources"]
    for number, document in enumerate(documents, start=1):
        safe_path = source_path(document).replace("`", "'")
        sections.append(f"#### [{number}] `{safe_path}`\n\n{document.page_content}")
    return "\n\n---\n\n".join(sections)
