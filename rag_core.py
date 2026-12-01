"""Shared building blocks for the RAG assistant: settings, models, retrieval, answering.

Everything that used to be copy-pasted across the CLI and the Streamlit apps lives here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

try:  # maintained integration
    from langchain_chroma import Chroma
except ImportError:  # older installs
    from langchain_community.vectorstores import Chroma

NO_ANSWER = "I don't have that information in my knowledge base."

_TEMPLATE = (
    "You are an expert internal assistant for employees.\n\n"
    "RULES:\n"
    "1. Answer ONLY from the provided context.\n"
    '2. If the answer is not explicitly in the context, reply exactly: "' + NO_ANSWER + '"\n'
    "3. Be concise. Use bullet points or numbered lists when the answer has several points.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)
PROMPT = ChatPromptTemplate.from_template(_TEMPLATE)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, overridable with environment variables."""

    ollama_url: str = field(default_factory=lambda: _env("RAG_OLLAMA_URL", "http://localhost:11434"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "llama3.2"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "nomic-embed-text"))
    chroma_dir: str = field(default_factory=lambda: _env("RAG_CHROMA_DIR", "./chroma_db"))
    data_dir: str = field(default_factory=lambda: _env("RAG_DATA_DIR", "./data"))
    k: int = field(default_factory=lambda: int(_env("RAG_K", "5")))
    fetch_k: int = field(default_factory=lambda: int(_env("RAG_FETCH_K", "20")))


settings = Settings()


# --------------------------------------------------------------------------- models
def get_embeddings():
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_url)


def get_llm():
    from langchain_ollama import ChatOllama

    # temperature 0: strict, repeatable answers rather than creative ones
    return ChatOllama(model=settings.llm_model, base_url=settings.ollama_url, temperature=0)


# ------------------------------------------------------------------------ retrieval
def get_vectorstore(embeddings=None, persist_directory: str | None = None):
    return Chroma(
        persist_directory=persist_directory or settings.chroma_dir,
        embedding_function=embeddings or get_embeddings(),
    )


def get_retriever(vectorstore, k: int | None = None, fetch_k: int | None = None):
    """MMR retrieval: fetch a wider candidate pool, keep a diverse top-k."""
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k or settings.k, "fetch_k": fetch_k or settings.fetch_k},
    )


def source_name(doc) -> str:
    meta = doc.metadata or {}
    return meta.get("filename") or os.path.basename(meta.get("source", "unknown"))


def unique_sources(docs) -> list[str]:
    seen: list[str] = []
    for doc in docs:
        name = source_name(doc)
        if name not in seen:
            seen.append(name)
    return seen


def format_context(docs) -> str:
    return "\n\n".join(f"[{source_name(d)}]\n{d.page_content}" for d in docs)


# ------------------------------------------------------------------------ answering
@dataclass
class Answer:
    text: str
    sources: list[str]


def answer_question(question: str, retriever, llm) -> Answer:
    """Retrieve context, ask the model, and return the answer with its source files.

    Sources are dropped when the model says it has no answer, so the UI never cites
    documents for a refusal.
    """
    docs = retriever.invoke(question)
    chain = PROMPT | llm | StrOutputParser()
    text = chain.invoke({"context": format_context(docs), "question": question}).strip()
    sources = [] if NO_ANSWER in text else unique_sources(docs)
    return Answer(text=text, sources=sources)
