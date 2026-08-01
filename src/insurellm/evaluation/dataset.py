import json
from pathlib import Path

from pydantic import BaseModel, Field

TEST_FILE = Path(__file__).parent.parent / "data" / "evaluation_cases.jsonl"


class TestQuestion(BaseModel):
    """A test question with expected keywords and reference answer."""

    question: str = Field(description="The question to ask the RAG system")
    keywords: list[str] = Field(description="Keywords that must appear in retrieved context")
    reference_answer: str = Field(description="The reference answer for this question")
    category: str = Field(description="Question category (e.g., direct_fact, spanning, temporal)")


def load_tests() -> list[TestQuestion]:
    """Load test questions from JSONL file."""
    test_path = TEST_FILE
    if not test_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {test_path}")
    tests = []
    with test_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {test_path} at line {line_number}") from exc
            tests.append(TestQuestion(**data))
    if not tests:
        raise RuntimeError(f"No evaluation cases found in {test_path}")
    return tests
