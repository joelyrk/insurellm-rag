import pytest
from langchain_core.documents import Document

import insurellm.baseline.answer as baseline

pytestmark = pytest.mark.integration


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.query = None

    def invoke(self, query):
        self.query = query
        return self.documents


class FakeVectorstore:
    def __init__(self, documents):
        self.retriever = FakeRetriever(documents)

    def get(self, limit):
        return {"ids": ["chunk-1"]}

    def as_retriever(self, search_kwargs):
        assert search_kwargs["k"] > 0
        return self.retriever


def test_baseline_answer_uses_history_sources_and_citation_correction(monkeypatch):
    documents = [
        Document(
            page_content="Maxine Thompson won the IIOTY award in 2023.",
            metadata={"source": "employees/maxine.md"},
        )
    ]
    vectorstore = FakeVectorstore(documents)
    monkeypatch.setattr(baseline, "get_vectorstore", lambda: vectorstore)

    responses = iter(
        [
            "Maxine Thompson won the award in 2023.",
            "Maxine Thompson won the award in 2023 [1].",
        ]
    )
    generated_messages = []

    def fake_generate(messages):
        generated_messages.append(messages.copy())
        return next(responses)

    monkeypatch.setattr(baseline, "_generate_answer", fake_generate)
    history = [
        {"role": "user", "content": "Tell me about Maxine Thompson."},
        {"role": "assistant", "content": "She is an employee [4]."},
    ]

    answer, context = baseline.answer_question("What award did she win?", history)

    assert answer.endswith("[1].")
    assert context == documents
    assert "Maxine Thompson" in vectorstore.retriever.query
    assert "[4]" not in vectorstore.retriever.query
    assert "[1] Source: employees/maxine.md" in generated_messages[0][0].content
    assert "citation error" in generated_messages[1][-1].content


def test_baseline_rejects_an_empty_index(monkeypatch):
    class EmptyVectorstore:
        def get(self, limit):
            return {"ids": []}

    monkeypatch.setattr(baseline, "get_vectorstore", lambda: EmptyVectorstore())

    try:
        baseline.fetch_context("question")
    except RuntimeError as exc:
        assert "insurellm-ingest-baseline" in str(exc)
    else:
        raise AssertionError("An empty index was accepted")
