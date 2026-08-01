import json

import pytest

from insurellm.advanced.answer import Result
from insurellm.benchmarks import runner
from insurellm.evaluation.dataset import TestQuestion as EvaluationCase
from insurellm.evaluation.runner import AnswerEval


def _case(number: int, category: str = "direct_fact") -> EvaluationCase:
    return EvaluationCase(
        question=f"Question {number}",
        keywords=["answer", str(number)],
        reference_answer=f"Reference answer {number}",
        category=category,
    )


def test_select_cases_is_stratified_and_deterministic():
    cases = [
        _case(1, "fact"),
        _case(2, "fact"),
        _case(3, "temporal"),
        _case(4, "temporal"),
    ]

    assert runner.select_cases(cases, 1) == [cases[0], cases[2]]
    assert runner.select_cases(cases, 0) == []


@pytest.mark.parametrize(
    ("values", "percentage", "expected"),
    [([], 0.5, 0), ([10], 0.95, 10), ([10, 20, 30], 0.5, 20), ([0, 100], 0.95, 95)],
)
def test_percentile(values, percentage, expected):
    assert runner.percentile(values, percentage) == expected


def test_keyword_coverage_is_case_insensitive():
    assert runner.keyword_coverage(["Avery", "2015"], "avery founded it in 2015") == 100
    assert runner.keyword_coverage([], "answer") == 0


def test_summaries_include_errors_quality_and_latency():
    retrieval_rows = [
        {
            "error": None,
            "mrr": 1,
            "ndcg": 0.8,
            "keyword_coverage_percent": 100,
            "latency_ms": 10,
        },
        {"error": "failed", "latency_ms": 20},
    ]
    answer_rows = [
        {
            "error": None,
            "citation_valid": 100,
            "keyword_coverage_percent": 50,
            "judge_accuracy": 4,
            "judge_completeness": 3,
            "judge_relevance": 5,
            "latency_ms": 30,
        }
    ]

    retrieval = runner.summarize_retrieval(retrieval_rows)
    answers = runner.summarize_answers(answer_rows)

    assert retrieval["error_rate_percent"] == 50
    assert retrieval["mean_mrr"] == 1
    assert answers["mean_judge_accuracy"] == 4
    assert answers["citation_validity_percent"] == 100


def test_benchmark_compares_pipelines_and_writes_both_formats(monkeypatch, tmp_path):
    cases = [_case(1, "fact"), _case(2, "temporal")]
    source = Result(page_content="answer 1 2", metadata={"source": "source.md"})

    def fetch_context(question):
        return [source]

    def answer_question(question):
        number = question.rsplit(maxsplit=1)[-1]
        return f"answer {number} [1]", [source]

    pipelines = [
        runner.Pipeline(
            name="baseline", fetch_context=fetch_context, answer_question=answer_question
        ),
        runner.Pipeline(
            name="advanced", fetch_context=fetch_context, answer_question=answer_question
        ),
    ]
    monkeypatch.setattr(
        runner,
        "judge_answer",
        lambda case, answer: AnswerEval(
            feedback="supported", accuracy=5, completeness=5, relevance=5
        ),
    )

    report = runner.run_benchmark(
        options=runner.BenchmarkOptions(
            retrieval_cases_per_category=1,
            answer_cases_per_category=1,
            judge_answers=True,
        ),
        cases=cases,
        pipelines=pipelines,
    )
    json_path, markdown_path = runner.write_report(report, tmp_path / "comparison")

    assert set(report["pipelines"]) == {"baseline", "advanced"}
    assert report["methodology"]["retrieval_case_count"] == 2
    assert report["pipelines"]["baseline"]["answer_summary"]["mean_judge_accuracy"] == 5
    assert json.loads(json_path.read_text())["schema_version"] == 1
    markdown = markdown_path.read_text()
    assert "| Metric | Baseline | Advanced" in markdown
    assert "Retrieval cases: 2" in markdown


def test_benchmark_keeps_running_after_pipeline_error():
    pipeline = runner.Pipeline(
        name="broken",
        fetch_context=lambda question: (_ for _ in ()).throw(RuntimeError("offline")),
        answer_question=lambda question: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    cases = [_case(1)]

    report = runner.run_benchmark(
        options=runner.BenchmarkOptions(
            retrieval_cases_per_category=1,
            answer_cases_per_category=1,
            judge_answers=False,
        ),
        cases=cases,
        pipelines=[pipeline],
    )

    result = report["pipelines"]["broken"]
    assert result["retrieval_summary"]["error_rate_percent"] == 100
    assert result["answer_summary"]["error_rate_percent"] == 100
