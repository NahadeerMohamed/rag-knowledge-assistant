"""Minimal terminal chat. Run `python ingest.py` first."""
import rag_core


def main() -> None:
    print("Loading models and knowledge base...")
    retriever = rag_core.get_retriever(rag_core.get_vectorstore())
    llm = rag_core.get_llm()
    print("Chatbot ready. Type 'quit' to exit.\n" + "-" * 50)

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit", "stop"}:
            print("Goodbye!")
            break
        if not question:
            continue
        answer = rag_core.answer_question(question, retriever, llm)
        print(f"\nBot: {answer.text}")
        if answer.sources:
            print("Sources:", ", ".join(answer.sources))


if __name__ == "__main__":
    main()
