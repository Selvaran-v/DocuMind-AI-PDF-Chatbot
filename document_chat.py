from __future__ import annotations

from io import BytesIO
from typing import Any, Iterable, Protocol
from uuid import uuid4

from pypdf import PdfReader

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_BATCH_SIZE = 64


class AIProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def complete(self, messages: list[dict[str, str]]) -> str: ...


def extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(pdf_bytes))
    if reader.is_encrypted:
        raise ValueError("This PDF is password-protected. Upload an unlocked PDF.")

    text = " ".join(page.extract_text() or "" for page in reader.pages)
    text = " ".join(text.split())
    if not text:
        raise ValueError("No readable text was found in the PDF.")
    return text


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    normalized_text = " ".join(text.split())
    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        if end < len(normalized_text):
            boundary = normalized_text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized_text):
            break
        next_start = max(start + 1, end - overlap)
        word_boundary = normalized_text.rfind(" ", 0, next_start)
        if word_boundary >= start:
            start = word_boundary + 1
        else:
            word_boundary = normalized_text.find(" ", next_start, end)
            start = word_boundary + 1 if word_boundary >= 0 else next_start

    return chunks


def _create_embeddings(texts: list[str], provider: AIProvider) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[offset : offset + EMBEDDING_BATCH_SIZE]
        batch_embeddings = provider.embed(batch)
        if len(batch_embeddings) != len(batch):
            raise ValueError("The AI service returned an unexpected number of embeddings.")
        embeddings.extend(batch_embeddings)
    return embeddings


def index_documents(
    documents: Iterable[tuple[str, bytes]],
    collection: Any,
    provider: AIProvider,
) -> int:
    chunks: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for source_name, pdf_bytes in documents:
        text = extract_pdf_text(pdf_bytes)
        document_chunks = chunk_text(text)
        chunks.extend(document_chunks)
        metadatas.extend(
            {"source": source_name, "chunk": chunk_number}
            for chunk_number in range(len(document_chunks))
        )

    if not chunks:
        raise ValueError("No document text is available to index.")

    embeddings = _create_embeddings(chunks, provider)
    collection.add(
        ids=[uuid4().hex for _ in chunks],
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)


def retrieve_context(
    question: str,
    collection: Any,
    provider: AIProvider,
    top_k: int = 4,
) -> list[dict[str, str]]:
    if top_k <= 0:
        raise ValueError("The number of search results must be greater than zero.")
    available_chunks = collection.count()
    if available_chunks == 0:
        return []

    query_embedding = _create_embeddings([question], provider)[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, available_chunks),
        include=["documents", "metadatas"],
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    return [
        {
            "text": text,
            "source": metadata.get("source", "Uploaded document"),
        }
        for text, metadata in zip(documents, metadatas)
    ]


def generate_answer(
    question: str,
    context: list[dict[str, str]],
    provider: AIProvider,
) -> str:
    if not context:
        return "I couldn't find any indexed document content to answer from."

    context_text = "\n\n".join(
        f"[Source: {item['source']}]\n{item['text']}" for item in context
    )
    answer = provider.complete(
        [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the document excerpts "
                    "provided. If the excerpts do not contain the answer, say so. "
                    "Cite the relevant source filename in your answer."
                ),
            },
            {
                "role": "user",
                "content": f"Document excerpts:\n{context_text}\n\nQuestion: {question}",
            },
        ]
    )
    if not answer:
        raise ValueError("The AI service returned an empty answer.")
    return answer
