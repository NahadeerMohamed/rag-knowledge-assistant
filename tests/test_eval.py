import json
from pathlib import Path

import rag_core
from conftest import SAMPLE_DATA, make_llm, make_retriever
from eval.run_eval import check_refusals, evaluate

QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions.json"


def test_evaluate_reports_hit_rate_and_mrr(store):
    cases = [
        {"question": "annual leave days", "expected_source": "leave_policy.md"},
        {"question": "expense receipts upload", "expected_source": "expense_policy.md"},
        {"question": "remote work probation days", "expected_source": "remote_work.md"},
        {"question": "unanswerable thing", "expected_source": None},  # skipped by the retrieval metric
    ]
    summary = evaluate(store, cases, k=3)
    assert len(summary["rows"]) == 3
    assert summary["hit_at_1"] == 1.0
    assert summary["mrr"] == 1.0


def test_check_refusals():
    cases = [{"question": "CEO favourite colour?", "expected_source": None}]
    assert check_refusals(make_retriever(), make_llm(answer=rag_core.NO_ANSWER), cases)[0]["refused"] is True
    assert check_refusals(make_retriever(), make_llm(answer="Blue"), cases)[0]["refused"] is False


def test_question_file_points_at_real_documents():
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    files = {p.name for p in SAMPLE_DATA.glob("*.md")}
    assert cases and all(c["expected_source"] in files or c["expected_source"] is None for c in cases)
