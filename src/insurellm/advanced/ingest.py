"""Build the advanced semantically chunked vector index."""

from __future__ import annotations

from multiprocessing import Pool
from uuid import uuid4

from chromadb import PersistentClient
from litellm import completion
from openai import OpenAI
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from insurellm.config import get_settings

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


class Result(BaseModel):
    page_content: str
    metadata: dict


class Chunk(BaseModel):
    headline: str = Field(description="A brief, search-friendly heading")
    summary: str = Field(description="A short factual summary of this chunk")
    original_text: str = Field(description="An exact extract from the source document")

    def as_result(self, document: dict) -> Result:
        return Result(
            page_content=f"{self.headline}\n\n{self.summary}\n\n{self.original_text}",
            metadata={"source": document["source"], "type": document["type"]},
        )


class Chunks(BaseModel):
    chunks: list[Chunk]


def fetch_documents() -> list[dict]:
    current = get_settings()
    if not current.knowledge_base_path.is_dir():
        raise FileNotFoundError(f"Knowledge base not found: {current.knowledge_base_path}")

    documents: list[dict] = []
    for folder in sorted(path for path in current.knowledge_base_path.iterdir() if path.is_dir()):
        for file in sorted(folder.rglob("*.md")):
            documents.append(
                {
                    "type": folder.name,
                    "source": file.relative_to(current.project_root).as_posix(),
                    "text": file.read_text(encoding="utf-8"),
                }
            )
    if not documents:
        raise RuntimeError(f"No Markdown documents found in {current.knowledge_base_path}")
    print(f"Loaded {len(documents)} documents")
    return documents


def make_prompt(document: dict) -> str:
    how_many = (len(document["text"]) // get_settings().semantic_average_chunk_size) + 1
    return f"""
Split this document into overlapping chunks for a company knowledge base.
Return the entire source text across the chunks without changing the original
extracts. Aim for roughly {how_many} chunks and approximately 25% overlap.
For each chunk, provide a search-friendly headline, a factual summary, and an
exact `original_text` extract from the document.

Document type: {document["type"]}
Source: {document["source"]}

Document:
{document["text"]}
"""


@retry_external_call
def process_document(document: dict) -> list[Result]:
    response = completion(
        model=get_settings().advanced_model,
        messages=[{"role": "user", "content": make_prompt(document)}],
        response_format=Chunks,
    )
    chunks = Chunks.model_validate_json(response.choices[0].message.content).chunks
    if not chunks:
        raise ValueError(f"Semantic chunking returned no chunks for {document['source']}")
    for chunk in chunks:
        if not chunk.original_text.strip() or chunk.original_text not in document["text"]:
            raise ValueError(f"Semantic chunker altered source text for {document['source']}")
    return [chunk.as_result(document) for chunk in chunks]


def create_chunks(documents: list[dict]) -> list[Result]:
    if not documents:
        raise ValueError("Cannot create chunks without documents")
    workers = min(get_settings().ingestion_workers, len(documents))
    chunks: list[Result] = []
    if workers == 1:
        for document in tqdm(documents):
            chunks.extend(process_document(document))
    else:
        with Pool(processes=workers) as pool:
            for result in tqdm(
                pool.imap_unordered(process_document, documents), total=len(documents)
            ):
                chunks.extend(result)
    if not chunks:
        raise RuntimeError("Semantic chunking produced no chunks")
    return chunks


def _embed_texts(texts: list[str]) -> list[list[float]]:
    current = get_settings()
    client = OpenAI()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), current.embedding_batch_size):
        batch = texts[start : start + current.embedding_batch_size]
        response = client.embeddings.create(model=current.advanced_embedding_model, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def create_embeddings(chunks: list[Result]) -> None:
    """Build a staging collection and replace the live index only after validation."""
    if not chunks:
        raise ValueError("Cannot create an index without chunks")
    current = get_settings()
    client = PersistentClient(path=str(current.advanced_db_path))
    staging_name = f"{current.advanced_collection}_staging_{uuid4().hex}"
    texts = [chunk.page_content for chunk in chunks]
    vectors = _embed_texts(texts)
    if len(vectors) != len(chunks):
        raise RuntimeError(f"Expected {len(chunks)} embeddings, received {len(vectors)}")

    try:
        staging = client.create_collection(staging_name)
        staging.add(
            ids=[str(index) for index in range(len(chunks))],
            embeddings=vectors,
            documents=texts,
            metadatas=[chunk.metadata for chunk in chunks],
        )
        if staging.count() != len(chunks):
            raise RuntimeError(
                f"Index validation failed: expected {len(chunks)} chunks, got {staging.count()}"
            )

        existing = {collection.name for collection in client.list_collections()}
        if current.advanced_collection in existing:
            client.delete_collection(current.advanced_collection)
        staging.modify(name=current.advanced_collection)
    except Exception:
        existing = {collection.name for collection in client.list_collections()}
        if staging_name in existing:
            client.delete_collection(staging_name)
        raise

    print(f"Created {len(chunks):,} vectors in the advanced index")


def main() -> None:
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
    print("Advanced ingestion complete")


def ensure_index() -> None:
    """Build the advanced index only when the configured live collection is absent or empty."""
    current = get_settings()
    client = PersistentClient(path=str(current.advanced_db_path))
    available = {collection.name for collection in client.list_collections()}
    if current.advanced_collection in available:
        collection = client.get_collection(current.advanced_collection)
        if collection.count() > 0:
            print(
                f"Advanced index already contains {collection.count():,} vectors; skipping ingestion"
            )
            return
    main()


if __name__ == "__main__":
    main()
