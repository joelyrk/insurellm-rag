"""Build the baseline fixed-size-chunk vector index."""

from __future__ import annotations

from uuid import uuid4

from chromadb import PersistentClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from insurellm.config import get_settings


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=get_settings().baseline_embedding_model)


def fetch_documents() -> list[Document]:
    settings = get_settings()
    if not settings.knowledge_base_path.is_dir():
        raise FileNotFoundError(f"Knowledge base not found: {settings.knowledge_base_path}")

    documents: list[Document] = []
    for folder in sorted(path for path in settings.knowledge_base_path.iterdir() if path.is_dir()):
        for file in sorted(folder.rglob("*.md")):
            documents.append(
                Document(
                    page_content=file.read_text(encoding="utf-8"),
                    metadata={
                        "doc_type": folder.name,
                        "source": file.relative_to(settings.project_root).as_posix(),
                    },
                )
            )

    if not documents:
        raise RuntimeError(f"No Markdown documents found in {settings.knowledge_base_path}")
    return documents


def create_chunks(documents: list[Document]) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.baseline_chunk_size,
        chunk_overlap=settings.baseline_chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise RuntimeError("Chunking produced no documents")
    return chunks


def create_embeddings(chunks: list[Document]) -> Chroma:
    """Build a staging collection and replace the live index only after validation."""
    if not chunks:
        raise ValueError("Cannot create an index without chunks")

    settings = get_settings()
    embeddings = get_embeddings()
    staging_name = f"{settings.baseline_collection}_staging_{uuid4().hex}"
    client = PersistentClient(path=str(settings.baseline_db_path))

    try:
        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=staging_name,
            persist_directory=str(settings.baseline_db_path),
        )
        staging = client.get_collection(staging_name)
        if staging.count() != len(chunks):
            raise RuntimeError(
                f"Index validation failed: expected {len(chunks)} chunks, got {staging.count()}"
            )

        existing = {collection.name for collection in client.list_collections()}
        if settings.baseline_collection in existing:
            client.delete_collection(settings.baseline_collection)
        staging.modify(name=settings.baseline_collection)
    except Exception:
        existing = {collection.name for collection in client.list_collections()}
        if staging_name in existing:
            client.delete_collection(staging_name)
        raise

    vectorstore = Chroma(
        collection_name=settings.baseline_collection,
        persist_directory=str(settings.baseline_db_path),
        embedding_function=embeddings,
    )
    sample = client.get_collection(settings.baseline_collection).get(
        limit=1, include=["embeddings"]
    )
    dimensions = len(sample["embeddings"][0])
    print(f"Created {len(chunks):,} vectors with {dimensions:,} dimensions")
    return vectorstore


def main() -> None:
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
    print("Baseline ingestion complete")


if __name__ == "__main__":
    main()
