from dataclasses import dataclass, field

import pytest

from insurellm.citations import (
    CitationValidationError,
    citation_numbers,
    format_citation_context,
    format_sources_markdown,
    is_refusal,
    normalize_source_path,
    source_path,
    validate_citations,
)


@dataclass
class FakeDocument:
    page_content: str
    metadata: dict = field(default_factory=dict)


@pytest.fixture
def documents():
    return [
        FakeDocument("InsureLLM was founded in 2015.", {"source": "company/about.md"}),
        FakeDocument("Avery Lancaster founded InsureLLM.", {"source": "employees/avery.md"}),
    ]


def test_format_citation_context_numbers_sources(documents):
    context = format_citation_context(documents)

    assert "[1] Source: company/about.md" in context
    assert "[2] Source: employees/avery.md" in context
    assert "<extract>\nInsureLLM was founded in 2015.\n</extract>" in context


def test_source_path_has_safe_fallback():
    assert source_path(FakeDocument("text")) == "unknown source"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "/Users/example/projects/llm_engineering/week5/knowledge-base/employees/Avery.md",
            "data/knowledge_base/employees/Avery.md",
        ),
        (
            r"C:\\projects\\week5\\knowledge_base\\company\\about.md",
            "data/knowledge_base/company/about.md",
        ),
        ("data/knowledge_base/products/Carllm.md", "data/knowledge_base/products/Carllm.md"),
        ("external/source.md", "external/source.md"),
    ],
)
def test_source_paths_are_portable(source, expected):
    assert normalize_source_path(source) == expected


def test_citation_numbers_are_unique_and_keep_order():
    assert citation_numbers("First [2], then [1], and [2] again.") == (2, 1)


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know from the supplied extracts.",
        "There is not enough information to answer.",
        "I cannot determine that from the sources.",
    ],
)
def test_refusals_are_detected(answer):
    assert is_refusal(answer)


def test_valid_citations_are_returned():
    assert validate_citations("Founded in 2015 [1] by Avery [2].", 2) == (1, 2)


def test_refusal_does_not_require_a_citation():
    assert validate_citations("I don't know from the supplied extracts.", 2) == ()


@pytest.mark.parametrize(
    ("answer", "source_count", "message"),
    [
        ("", 2, "empty answer"),
        ("A factual answer without evidence.", 2, "at least one source"),
        ("Invalid source [3].", 2, "unavailable sources"),
        ("An unsupported fact.", 0, "without sources"),
    ],
)
def test_invalid_answers_are_rejected(answer, source_count, message):
    with pytest.raises(CitationValidationError, match=message):
        validate_citations(answer, source_count)


def test_source_markdown_uses_matching_numbers(documents):
    markdown = format_sources_markdown(documents)

    assert "#### [1] `company/about.md`" in markdown
    assert "#### [2] `employees/avery.md`" in markdown


def test_empty_source_markdown_is_explanatory():
    assert "No supporting sources" in format_sources_markdown([])
