"""End-to-end test of the Streamlit chat flow using Streamlit's AppTest and fake models."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import rag_core
from conftest import make_llm, make_retriever
from db_utils import get_recent_intents

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app(monkeypatch, intent):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(rag_core, "get_vectorstore", lambda *a, **k: None)
    monkeypatch.setattr(rag_core, "get_retriever", lambda *a, **k: make_retriever())
    monkeypatch.setattr(rag_core, "get_llm", lambda: make_llm(intent=intent))
    return AppTest.from_file(APP, default_timeout=30).run()


def texts(at):
    return [m.value for m in at.markdown] + [c.value for c in at.caption]


def test_question_is_answered_directly_with_sources(monkeypatch):
    at = run_app(monkeypatch, intent="doubt")
    at.chat_input[0].set_value("What is the leave policy?").run()  # contains trigger words but is a doubt
    assert not at.exception
    assert any("18 days" in t for t in texts(at))
    assert any(t == "Sources: leave_policy.md" for t in texts(at))
    assert not any("more details" in t for t in texts(at))  # no interrogation for a plain question


def test_task_request_runs_the_clarification_flow_and_logs_the_intent(monkeypatch):
    at = run_app(monkeypatch, intent="task")
    at.chat_input[0].set_value("I want to schedule a meeting with my team").run()
    assert any("more details" in t for t in texts(at))

    for answer in ["Plan Q1", "An agreed plan", "skip", "skip", "skip"]:  # 2 mandatory + 3 optional
        at.chat_input[0].set_value(answer).run()
    assert not at.exception

    assert any("18 days" in t for t in texts(at))  # final RAG answer arrives after the last question
    rows = get_recent_intents(at.session_state["session_id"])
    assert len(rows) == 1 and rows[0][1] == "task"
    assert at.session_state["clar"] is None
