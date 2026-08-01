from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import insurellm.advanced.answer as advanced
from insurellm.baseline.ingest import create_chunks
from insurellm.config import get_settings


def _result(content: str, source: str) -> advanced.Result:
    return advanced.Result(page_content=content, metadata={"source": source})


def test_baseline_chunking_preserves_metadata():
    document = Document(page_content="A" * 800, metadata={"source": "company/about.md"})

    chunks = create_chunks([document])

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "company/about.md" for chunk in chunks)


def test_merge_chunks_removes_duplicates_but_preserves_order():
    first = _result("first", "one.md")
    duplicate = _result("first", "one.md")
    second = _result("second", "two.md")

    assert advanced.merge_chunks([first], [duplicate, second]) == [first, second]


def test_reranker_applies_valid_model_order(monkeypatch):
    chunks = [_result("first", "one.md"), _result("second", "two.md")]
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"order":[2,1]}'))]
    )
    monkeypatch.setattr(advanced, "completion", lambda **kwargs: response)

    assert advanced.rerank.__wrapped__("question", chunks) == [chunks[1], chunks[0]]


@pytest.mark.parametrize(
    ("order", "expected"),
    [([1, 1], [1, 2]), ([1, 3], [1, 2]), ([2], [2, 1])],
)
def test_reranker_repairs_invalid_ids(monkeypatch, order, expected):
    chunks = [_result("first", "one.md"), _result("second", "two.md")]
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f'{{"order":{order}}}'))]
    )
    monkeypatch.setattr(advanced, "completion", lambda **kwargs: response)

    result = advanced.rerank.__wrapped__("question", chunks)

    assert result == [chunks[index - 1] for index in expected]


def test_rank_repair_handles_empty_and_out_of_range_ids():
    assert advanced.repair_rank_order([], 3) == [1, 2, 3]
    assert advanced.repair_rank_order([4, -1, 2], 3) == [2, 1, 3]


def test_answer_generation_uses_dedicated_model(monkeypatch):
    observed = {}
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Supported answer [1]."))]
    )

    def fake_completion(**kwargs):
        observed.update(kwargs)
        return response

    monkeypatch.setenv("ADVANCED_MODEL", "routing-model")
    monkeypatch.setenv("ADVANCED_ANSWER_MODEL", "answer-model")
    get_settings.cache_clear()
    monkeypatch.setattr(advanced, "completion", fake_completion)

    assert advanced._generate_answer.__wrapped__([]) == "Supported answer [1]."
    assert observed["model"] == "answer-model"


def test_unranked_retrieval_caps_results_to_collection_size(monkeypatch):
    class FakeCollection:
        def count(self):
            return 1

        def query(self, query_embeddings, n_results):
            assert query_embeddings == [[0.1, 0.2]]
            assert n_results == 1
            return {
                "documents": [["retrieved text"]],
                "metadatas": [[{"source": "one.md"}]],
            }

    embedding_response = SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])
    fake_client = SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **kwargs: embedding_response)
    )
    monkeypatch.setattr(advanced, "get_collection", lambda: FakeCollection())
    monkeypatch.setattr(advanced, "get_openai_client", lambda: fake_client)

    assert advanced.fetch_context_unranked("question") == [_result("retrieved text", "one.md")]
