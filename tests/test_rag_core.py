from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import rag_core
from conftest import make_llm, make_retriever


def test_answer_includes_sources():
    answer = rag_core.answer_question("How many leave days?", make_retriever(), make_llm())
    assert answer.text == "You get 18 days of annual leave."
    assert answer.sources == ["leave_policy.md"]


def test_refusal_has_no_sources():
    llm = make_llm(answer=rag_core.NO_ANSWER)
    answer = rag_core.answer_question("What is the CEO's favourite colour?", make_retriever(), llm)
    assert answer.sources == []


def test_prompt_contains_context_with_source_label_and_the_question():
    seen = {}

    def spy(prompt_value):
        seen["prompt"] = prompt_value.to_string()
        return AIMessage(content="ok")

    rag_core.answer_question("How many leave days?", make_retriever(), RunnableLambda(spy))
    assert "[leave_policy.md]" in seen["prompt"]
    assert "18 days of annual leave" in seen["prompt"]
    assert "How many leave days?" in seen["prompt"]
    assert rag_core.NO_ANSWER in seen["prompt"]  # the grounding rule is part of the prompt


def test_mmr_retriever_returns_relevant_chunk_first(store):
    docs = rag_core.get_retriever(store, k=2, fetch_k=3).invoke("annual leave days")
    assert rag_core.source_name(docs[0]) == "leave_policy.md"
    assert len(docs) == 2


def test_unique_sources_keeps_order_and_dedupes():
    from langchain_core.documents import Document

    docs = [Document(page_content="x", metadata={"filename": n}) for n in ("a.md", "b.md", "a.md")]
    assert rag_core.unique_sources(docs) == ["a.md", "b.md"]
