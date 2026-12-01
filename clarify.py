"""Intent classification and the tiered clarification flow (pure logic, no UI)."""
from __future__ import annotations

from dataclasses import dataclass, field

INTENTS = ("doubt", "task", "task_management")
CLARIFY_INTENTS = ("task", "task_management")  # a "doubt" is just a question: answer it directly

# Cheap pre-filter so we only spend an LLM call on messages that might be requests.
TRIGGER_WORDS = (
    "doubt", "task", "schedule", "meeting", "assign", "deadline", "confused", "leave", "policy", "apply",
)

QUESTIONS = {
    "task_management": {
        "mandatory": ["What is the task title?", "Who is the assignee?", "What is the deadline (YYYY-MM-DD)?"],
        "secondary": ["What is the priority (high/medium/low)?", "Any dependencies?"],
        "tertiary": ["Attach any reference document ID?"],
    },
    "task": {
        "mandatory": ["Describe the task in one sentence.", "What is the expected outcome?"],
        "secondary": ["Any subtasks?", "Estimated hours?"],
        "tertiary": ["Related project name?"],
    },
    "doubt": {
        "mandatory": ["What specific topic is your doubt about?", "What do you already know about this?"],
        "secondary": ["Any related policy or document you recall?", "Is this for a current project?"],
        "tertiary": ["Would you like me to search for similar past doubts?"],
    },
}


def looks_task_like(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in TRIGGER_WORDS)


def normalize_intent(raw: str) -> str:
    intent = (raw or "").strip().lower()
    return intent if intent in INTENTS else "doubt"


def classify_intent(text: str, llm) -> str:
    prompt = (
        "Classify the following query into one word: doubt, task, task_management. "
        f"Only output the word.\nQuery: {text}\nIntent:"
    )
    return normalize_intent(llm.invoke(prompt).content)


def needs_clarification(intent: str) -> bool:
    return intent in CLARIFY_INTENTS


def build_question_list(intent: str) -> list[tuple[str, str]]:
    groups = QUESTIONS.get(intent, QUESTIONS["doubt"])
    return [(level, q) for level in ("mandatory", "secondary", "tertiary") for q in groups[level]]


@dataclass
class ClarificationSession:
    """Walks the user through the question list; optional questions can be skipped with 'skip'."""

    original_query: str
    intent: str
    questions: list[tuple[str, str]]
    index: int = 0
    mandatory: dict = field(default_factory=dict)
    secondary: dict = field(default_factory=dict)
    tertiary: dict = field(default_factory=dict)

    @classmethod
    def start(cls, original_query: str, intent: str) -> "ClarificationSession":
        return cls(original_query, intent, build_question_list(intent))

    @property
    def done(self) -> bool:
        return self.index >= len(self.questions)

    @property
    def current_question(self) -> str | None:
        return None if self.done else self.questions[self.index][1]

    def record(self, answer: str) -> bool:
        """Store an answer for the current question. Returns True when all questions are answered."""
        level, question = self.questions[self.index]
        skipped = answer.strip().lower() == "skip"
        if level == "mandatory":
            self.mandatory[question] = answer
        elif not skipped:
            getattr(self, level)[question] = answer
        self.index += 1
        return self.done

    def enhanced_query(self) -> str:
        """The original request plus everything the user clarified, used as the retrieval query."""
        lines = [f"- {q} {a}" for group in (self.mandatory, self.secondary, self.tertiary) for q, a in group.items()]
        return f"{self.original_query}\nDetails:\n" + "\n".join(lines)
