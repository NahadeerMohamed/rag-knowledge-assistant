import clarify
from conftest import make_llm


def test_trigger_words():
    assert clarify.looks_task_like("I want to schedule a meeting")
    assert not clarify.looks_task_like("Where is the cafeteria?")


def test_unknown_intent_falls_back_to_doubt():
    assert clarify.normalize_intent("banana") == "doubt"
    assert clarify.normalize_intent("  Task\n") == "task"
    assert clarify.normalize_intent(None) == "doubt"


def test_classify_intent_uses_model_output():
    assert clarify.classify_intent("assign this to Priya", make_llm(intent=" Task_Management \n")) == "task_management"


def test_only_task_intents_trigger_questions():
    assert clarify.needs_clarification("task")
    assert clarify.needs_clarification("task_management")
    assert not clarify.needs_clarification("doubt")  # a doubt is a question: answer it directly


def test_question_levels():
    questions = clarify.build_question_list("task_management")
    assert [level for level, _ in questions] == ["mandatory"] * 3 + ["secondary"] * 2 + ["tertiary"]


def test_session_collects_answers_and_allows_skipping_optional_questions():
    session = clarify.ClarificationSession.start("schedule a meeting", "task")
    answers = ["Plan Q1", "A agreed plan", "skip", "3", "skip"]  # 2 mandatory, 2 secondary, 1 tertiary
    finished = [session.record(a) for a in answers]

    assert finished == [False, False, False, False, True]
    assert session.done and session.current_question is None
    assert list(session.mandatory.values()) == ["Plan Q1", "A agreed plan"]
    assert list(session.secondary.values()) == ["3"]  # the skipped one is not stored
    assert session.tertiary == {}


def test_mandatory_questions_cannot_be_skipped():
    session = clarify.ClarificationSession.start("schedule a meeting", "task")
    session.record("skip")
    assert "skip" in session.mandatory.values()


def test_enhanced_query_contains_original_and_details():
    session = clarify.ClarificationSession.start("schedule a meeting", "task")
    session.record("Plan Q1")
    query = session.enhanced_query()
    assert query.startswith("schedule a meeting")
    assert "Plan Q1" in query
