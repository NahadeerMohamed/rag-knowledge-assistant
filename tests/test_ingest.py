import shutil

import pytest

import ingest
import rag_core
from conftest import SAMPLE_DATA, HashEmbeddings, clear_chroma_cache


def stored_ids(chroma_dir, embeddings):
    return rag_core.get_vectorstore(embeddings, chroma_dir).get()["ids"]


def test_chunks_carry_filename_and_unique_ids():
    chunks = ingest.split_documents(ingest.load_documents(str(SAMPLE_DATA)), str(SAMPLE_DATA))
    assert {c.metadata["filename"] for c in chunks} == {"leave_policy.md", "expense_policy.md", "remote_work.md"}
    ids = ingest.make_ids(chunks)
    assert len(ids) == len(set(ids)) == len(chunks)


def test_ingest_is_idempotent(tmp_path):
    emb, chroma = HashEmbeddings(), str(tmp_path / "chroma")
    first = ingest.ingest(str(SAMPLE_DATA), chroma, emb)
    second = ingest.ingest(str(SAMPLE_DATA), chroma, emb)  # same docs again: must not duplicate
    assert first == second
    assert len(stored_ids(chroma, emb)) == first


def test_reset_removes_stale_chunks(tmp_path):
    emb, chroma = HashEmbeddings(), str(tmp_path / "chroma")
    docs = tmp_path / "docs"
    shutil.copytree(SAMPLE_DATA, docs)
    total = ingest.ingest(str(docs), chroma, emb)

    (docs / "remote_work.md").unlink()
    ingest.ingest(str(docs), chroma, emb)  # without reset the stale chunk stays
    assert len(stored_ids(chroma, emb)) == total

    clear_chroma_cache()
    ingest.ingest(str(docs), chroma, emb, reset=True)
    assert len(stored_ids(chroma, emb)) < total


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        ingest.ingest(str(tmp_path), str(tmp_path / "chroma"), HashEmbeddings())
