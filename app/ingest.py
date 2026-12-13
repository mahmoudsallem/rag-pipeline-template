"""Ingestion: load documents → chunk → embed → store.

Usage: python -m app.ingest data/sample/
The embed/store steps are seams: plug your embedding model and vector
store (pgvector/Qdrant) where marked.
"""
import sys
from pathlib import Path

from .chunking import Chunk, chunk_text


def load_documents(folder: Path) -> list[tuple[str, str]]:
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append((str(path), path.read_text(encoding="utf-8")))
    return docs


def embed_and_store(chunks: list[Chunk]) -> None:
    """Seam: embed chunk.text with your model, upsert (text, source, index,
    embedding) into your vector store; index text for BM25 at the same time."""
    raise NotImplementedError("wire your embedding model + vector store here")


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample")
    all_chunks: list[Chunk] = []
    for source, text in load_documents(folder):
        all_chunks.extend(chunk_text(text, source=source))
    print(f"{len(all_chunks)} chunks from {folder}")
    embed_and_store(all_chunks)


if __name__ == "__main__":
    main()
