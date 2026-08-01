import math

import pytest

from insurellm.advanced.answer import Result
from insurellm.evaluation import runner
from insurellm.evaluation.dataset import TestQuestion as EvaluationCase


def _doc(text: str) -> Result:
    return Result(page_content=text, metadata={"source": "source.md"})


def test_reciprocal_rank_is_case_insensitive():
    assert runner.calculate_mrr("MAXINE", [_doc("other"), _doc("Maxine Thompson")]) == 0.5
    assert runner.calculate_mrr("missing", [_doc("text")]) == 0.0


def test_dcg_discounting():
    assert runner.calculate_dcg([1, 1, 0], 3) == pytest.approx(1 + 1 / math.log2(3))


def test_ndcg_rewards_earlier_relevance():
    early = runner.calculate_ndcg("target", [_doc("target"), _doc("other")], 2)
    late = runner.calculate_ndcg("target", [_doc("other"), _doc("target")], 2)

    assert early == 1.0
    assert 0 < late < early


def test_retrieval_evaluation_aggregates_keyword_metrics(monkeypatch):
    test = EvaluationCase(
        question="Who founded InsureLLM?",
        keywords=["Avery", "Lancaster"],
        reference_answer="Avery Lancaster.",
        category="direct_fact",
    )
    monkeypatch.setattr(
        runner,
        "fetch_context",
        lambda question: [_doc("Avery Lancaster founded the company")],
    )

    result = runner.evaluate_retrieval(test)

    assert result.mrr == 1.0
    assert result.ndcg == 1.0
    assert result.keyword_coverage == 100.0
