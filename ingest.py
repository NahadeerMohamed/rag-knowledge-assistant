"""Build (or refresh) the vector store from a folder of Markdown files.

Usage:
    python ingest.py                 # add/update chunks from ./data
    python ingest.py --reset         # wipe the vector store first (use after deleting/editing docs)
    python ingest.py --data-dir path/to/docs
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import rag_core

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
BATCH_SIZE = 100


def load_documents(data_dir: str) -> list[Document]:
    """Read every Markdown file under data_dir (recursively)."""
    return [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": str(path)})
        for path in sorted(Path(data_dir).glob("**/*.md"))
    ]


def split_documents(documents, data_dir: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:  # source filename (relative to the data folder) travels with every chunk
        source = chunk.metadata.get("source", "unknown")
        try:
            chunk.metadata["filename"] = Path(source).resolve().relative_to(Path(data_dir).resolve()).as_posix()
        except ValueError:
            chunk.metadata["filename"] = Path(source).name
    return chunks


def make_ids(chunks) -> list[str]:
    """Deterministic chunk IDs, so re-running ingestion updates chunks instead of duplicating them."""
    counters: dict[str, int] = defaultdict(int)
    ids = []
    for chunk in chunks:
        name = chunk.metadata["filename"]
        position = counters[name]
        counters[name] += 1
        digest = hashlib.sha256(f"{name}|{position}|{chunk.page_content}".encode("utf-8")).hexdigest()
        ids.append(digest[:32])
    return ids


def ingest(data_dir: str, chroma_dir: str, embeddings=None, reset: bool = False) -> int:
    if reset and Path(chroma_dir).exists():
        shutil.rmtree(chroma_dir)

    documents = load_documents(data_dir)
    if not documents:
        raise ValueError(f"No .md files found in {data_dir!r}")

    chunks = split_documents(documents, data_dir)
    ids = make_ids(chunks)
    store = rag_core.get_vectorstore(embeddings, chroma_dir)

    for start in range(0, len(chunks), BATCH_SIZE):
        store.add_documents(chunks[start:start + BATCH_SIZE], ids=ids[start:start + BATCH_SIZE])
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=rag_core.settings.data_dir)
    parser.add_argument("--chroma-dir", default=rag_core.settings.chroma_dir)
    parser.add_argument("--reset", action="store_true", help="delete the existing vector store first")
    args = parser.parse_args()

    print(f"Ingesting {args.data_dir} -> {args.chroma_dir}")
    count = ingest(args.data_dir, args.chroma_dir, reset=args.reset)
    print(f"Done. {count} chunks stored.")


if __name__ == "__main__":
    main()
