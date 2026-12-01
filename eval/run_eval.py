"""Measure retrieval quality against a small labelled question set.

Usage:
    python eval/run_eval.py                  # retrieval hit-rate (needs Ollama + an ingested store)
    python eval/run_eval.py --with-llm       # also check the model refuses out-of-scope questions

Each case in questions.json has a `question` and the `expected_source` file that should answer it
(null means the knowledge base does not contain the answer).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag_core  # noqa: E402


def evaluate(vectorstore, cases, k: int = 3) -> dict:
    """Rank of the expected source among the top-k results, for every answerable question."""
    rows = []
    for case in cases:
        expected = case.get("expected_source")
        if expected is None:
            continue
        names = [rag_core.source_name(d) for d in vectorstore.similarity_search(case["question"], k=k)]
        rank = names.index(expected) if expected in names else None
        rows.append({"question": case["question"], "expected": expected, "retrieved": names, "rank": rank})

    n = len(rows) or 1
    return {
        "rows": rows,
        "hit_at_1": sum(r["rank"] == 0 for r in rows) / n,
        f"hit_at_{k}": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / (r["rank"] + 1) for r in rows if r["rank"] is not None) / n,
        "k": k,
    }


def check_refusals(retriever, llm, cases) -> list[dict]:
    """For questions the knowledge base cannot answer, the model should reply with the fallback sentence."""
    results = []
    for case in cases:
        if case.get("expected_source") is None:
            answer = rag_core.answer_question(case["question"], retriever, llm)
            results.append({"question": case["question"], "refused": rag_core.NO_ANSWER in answer.text})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(Path(__file__).with_name("questions.json")))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--with-llm", action="store_true")
    args = parser.parse_args()

    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    store = rag_core.get_vectorstore()
    summary = evaluate(store, cases, k=args.k)

    for row in summary["rows"]:
        mark = "ok " if row["rank"] == 0 else ("~  " if row["rank"] is not None else "MISS")
        print(f"[{mark}] {row['question']}\n       expected={row['expected']} retrieved={row['retrieved']}")
    print(f"\nhit@1={summary['hit_at_1']:.2f}  hit@{args.k}={summary[f'hit_at_{args.k}']:.2f}  MRR={summary['mrr']:.2f}")

    if args.with_llm:
        for r in check_refusals(rag_core.get_retriever(store), rag_core.get_llm(), cases):
            print(f"[{'ok ' if r['refused'] else 'FAIL'}] refusal: {r['question']}")


if __name__ == "__main__":
    main()
