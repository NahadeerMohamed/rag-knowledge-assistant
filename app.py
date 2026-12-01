"""Streamlit chat UI for the internal knowledge assistant.

Run with:  streamlit run app.py
"""
import uuid

import streamlit as st

import clarify
import rag_core
from db_utils import init_intent_db, save_intent

st.set_page_config(page_title="Internal Knowledge Assistant", page_icon="🤖")
init_intent_db()


@st.cache_resource
def load_rag():
    """Load the retriever and LLM once per server process."""
    store = rag_core.get_vectorstore()
    return rag_core.get_retriever(store), rag_core.get_llm()


retriever, llm = load_rag()

# ---------------------------------------------------------------- session state
state = st.session_state
if "session_id" not in state:
    state.session_id = str(uuid.uuid4())
if "clar" not in state:
    state.clar = None  # active ClarificationSession, or None
if "messages" not in state:
    state.messages = [{"role": "assistant", "content": "Hello! How can I help you today?", "sources": []}]


def add_message(role, content, sources=None):
    state.messages.append({"role": role, "content": content, "sources": sources or []})


def ask_knowledge_base(query):
    with st.spinner("Searching the knowledge base..."):
        answer = rag_core.answer_question(query, retriever, llm)
    add_message("assistant", answer.text, answer.sources)


# --------------------------------------------------------------------------- UI
st.title("Internal Knowledge Assistant")
st.caption("Ask about company policies, or describe a task and I'll ask for the details I need.")

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))

user_input = st.chat_input("Type your question or request...")
if user_input:
    add_message("user", user_input)
    with st.chat_message("user"):
        st.markdown(user_input)

    if state.clar is not None:
        # Mid-clarification: this message answers the current question.
        if state.clar.record(user_input):
            save_intent(
                session_id=state.session_id,
                original_query=state.clar.original_query,
                intent_type=state.clar.intent,
                mandatory=state.clar.mandatory,
                secondary=state.clar.secondary,
                tertiary=state.clar.tertiary,
            )
            query = state.clar.enhanced_query()
            state.clar = None
            ask_knowledge_base(query)
        else:
            add_message("assistant", f"❓ {state.clar.current_question}")
    else:
        intent = clarify.classify_intent(user_input, llm) if clarify.looks_task_like(user_input) else None
        if intent and clarify.needs_clarification(intent):
            state.clar = clarify.ClarificationSession.start(user_input, intent)
            add_message("assistant", f"I need a few more details to help you.\n\n❓ {state.clar.current_question}")
        else:
            ask_knowledge_base(user_input)
    st.rerun()
