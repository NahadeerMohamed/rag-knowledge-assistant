"""Shared fixtures. Tests run WITHOUT Ollama: embeddings and the LLM are small deterministic fakes."""
import hashlib
import os
import re
import tempfile
from pathlib import Path

# Keep the intent log out of the repo while testing (must be set before db_utils is imported).
os.environ.setdefault("RAG_INTENT_DB", str(Path(tempfile.mkdtemp()) / "intents.db"))

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import ingest
import rag_core

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATA = ROOT / "data"
_STOP = {"the", "a", "an", "of", "do", "is", "how", "many", "what", "i", "to", "per", "are", "for", "and", "or", "my", "can"}


class HashEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: deterministic, no model download, good enough to test plumbing."""

    dim = 512

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token not in _STOP:
                v[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def clear_chroma_cache():
    """Chroma caches clients per path inside one process; clear it when a test deletes a store."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def make_llm(intent: str = "doubt", answer: str = "You get 18 days of annual leave."):
    """Fake chat model: answers intent-classification prompts (plain strings) and RAG prompts (prompt values)."""

    def respond(value):
        return AIMessage(content=intent if isinstance(value, str) else answer)

    return RunnableLambda(respond)


def make_retriever(filename: str = "leave_policy.md", text: str = "Employees receive 18 days of annual leave."):
    return RunnableLambda(lambda _q: [Document(page_content=text, metadata={"filename": filename})])


@pytest.fixture
def embeddings():
    return HashEmbeddings()


@pytest.fixture
def store(tmp_path, embeddings):
    chroma_dir = str(tmp_path / "chroma")
    ingest.ingest(str(SAMPLE_DATA), chroma_dir, embeddings)
    return rag_core.get_vectorstore(embeddings, chroma_dir)
