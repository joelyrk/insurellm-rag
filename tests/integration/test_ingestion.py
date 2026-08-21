from dataclasses import replace

import pytest
from chromadb import PersistentClient

import insurellm.advanced.ingest as advanced_ingest
import insurellm.baseline.ingest as baseline_ingest
from insurellm.advanced.ingest import Result
from insurellm.config import get_settings

pytestmark = pytest.mark.integration


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[float(index), 1.0] for index, _ in enumerate(texts)]

    def embed_query(self, text):
        return [0.0, 1.0]


def test_packaged_documents_feed_both_ingestion_pipelines():
    baseline_documents = baseline_ingest.fetch_documents()
    advanced_documents = advanced_ingest.fetch_documents()

    assert len(baseline_documents) == 76
    assert len(advanced_documents) == 76
    assert baseline_ingest.create_chunks(baseline_documents)


def test_baseline_builds_validated_local_chroma_index(monkeypatch, tmp_path):
    settings = replace(
        get_settings(),
        baseline_db_path=tmp_path / "baseline",
        baseline_collection="test_baseline",
    )
    monkeypatch.setattr(baseline_ingest, "get_settings", lambda: settings)
    monkeypatch.setattr(baseline_ingest, "get_embeddings", lambda: FakeEmbeddings())
    documents = baseline_ingest.fetch_documents()[:2]
    chunks = baseline_ingest.create_chunks(documents)

    baseline_ingest.create_embeddings(chunks)

    collection = PersistentClient(path=str(settings.baseline_db_path)).get_collection(
        settings.baseline_collection
    )
    assert collection.count() == len(chunks)


def test_advanced_builds_validated_local_chroma_index(monkeypatch, tmp_path):
    settings = replace(
        get_settings(),
        advanced_db_path=tmp_path / "advanced",
        advanced_collection="test_advanced",
    )
    monkeypatch.setattr(advanced_ingest, "get_settings", lambda: settings)
    monkeypatch.setattr(
        advanced_ingest,
        "_embed_texts",
        lambda texts: [[float(index), 1.0] for index, _ in enumerate(texts)],
    )
    chunks = [
        Result(page_content="first", metadata={"source": "one.md", "type": "company"}),
        Result(page_content="second", metadata={"source": "two.md", "type": "company"}),
    ]

    advanced_ingest.create_embeddings(chunks)

    collection = PersistentClient(path=str(settings.advanced_db_path)).get_collection(
        settings.advanced_collection
    )
    assert collection.count() == 2


def test_advanced_index_bootstrap_skips_a_populated_index(monkeypatch, tmp_path):
    settings = replace(
        get_settings(),
        advanced_db_path=tmp_path / "advanced",
        advanced_collection="test_advanced",
    )
    client = PersistentClient(path=str(settings.advanced_db_path))
    collection = client.create_collection(settings.advanced_collection)
    collection.add(ids=["one"], embeddings=[[0.0, 1.0]], documents=["ready"])
    monkeypatch.setattr(advanced_ingest, "get_settings", lambda: settings)
    monkeypatch.setattr(
        advanced_ingest,
        "main",
        lambda: pytest.fail("a populated index should not be rebuilt"),
    )

    advanced_ingest.ensure_index()


def test_advanced_index_bootstrap_builds_a_missing_index(monkeypatch, tmp_path):
    settings = replace(
        get_settings(),
        advanced_db_path=tmp_path / "advanced",
        advanced_collection="test_advanced",
    )
    called = []
    monkeypatch.setattr(advanced_ingest, "get_settings", lambda: settings)
    monkeypatch.setattr(advanced_ingest, "main", lambda: called.append(True))

    advanced_ingest.ensure_index()

    assert called == [True]
