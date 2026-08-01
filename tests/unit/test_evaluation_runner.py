from types import SimpleNamespace

import pytest

from insurellm.advanced.answer import Result
from insurellm.evaluation import runner
from insurellm.evaluation.dataset import TestQuestion as EvaluationCase


def _case(number=1):
    return EvaluationCase(
        question=f"Question {number}",
        keywords=["answer"],
        reference_answer="Reference answer",
        category="direct_fact",
    )


def test_answer_evaluation_uses_generated_and_reference_answers(monkeypatch):
    source = Result(page_content="support", metadata={"source": "source.md"})
    monkeypatch.setattr(
        runner,
        "answer_question",
        lambda question: ("Generated answer [1].", [source]),
    )
    observed = {}

    def fake_completion(**kwargs):
        observed.update(kwargs)
        content = '{"feedback":"Supported","accuracy":5,"completeness":4,"relevance":5}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(runner, "completion", fake_completion)

    result = runner.judge_answer.__wrapped__(_case(), "Generated answer [1].")

    assert result.accuracy == 5
    assert "Reference answer" in observed["messages"][1]["content"]
    assert "Generated answer [1]." in observed["messages"][1]["content"]
    assert "required formatting" in observed["messages"][0]["content"]
    assert "Do not treat them as extra information" in observed["messages"][1]["content"]


def test_answer_evaluation_combines_generation_and_judging(monkeypatch):
    source = Result(page_content="support", metadata={"source": "source.md"})
    judged = runner.AnswerEval(feedback="ok", accuracy=5, completeness=4, relevance=5)
    monkeypatch.setattr(
        runner,
        "answer_question",
        lambda question: ("Generated answer [1].", [source]),
    )
    monkeypatch.setattr(runner, "judge_answer", lambda test, answer: judged)

    result, answer, sources = runner.evaluate_answer(_case())

    assert result == judged
    assert answer == "Generated answer [1]."
    assert sources == [source]


def test_retrieval_generator_reports_progress(monkeypatch):
    cases = [_case(1), _case(2)]
    monkeypatch.setattr(runner, "load_tests", lambda: cases)
    monkeypatch.setattr(
        runner,
        "evaluate_retrieval",
        lambda test: runner.RetrievalEval(
            mrr=1,
            ndcg=1,
            keywords_found=1,
            total_keywords=1,
            keyword_coverage=100,
        ),
    )

    results = list(runner.evaluate_all_retrieval())

    assert [item[2] for item in results] == [0.5, 1.0]


def test_answer_generator_reports_progress(monkeypatch):
    cases = [_case(1), _case(2)]
    answer_eval = runner.AnswerEval(feedback="ok", accuracy=4, completeness=4, relevance=4)
    monkeypatch.setattr(runner, "load_tests", lambda: cases)
    monkeypatch.setattr(runner, "evaluate_answer", lambda test: (answer_eval, "answer", []))

    results = list(runner.evaluate_all_answers())

    assert [item[2] for item in results] == [0.5, 1.0]


def test_cli_rejects_out_of_range_test_number(monkeypatch):
    monkeypatch.setattr(runner, "load_tests", lambda: [_case()])

    with pytest.raises(SystemExit):
        runner.run_cli_evaluation(4)
