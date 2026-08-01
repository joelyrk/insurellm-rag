"""Run reproducible baseline-versus-advanced RAG benchmarks."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from insurellm import __version__
from insurellm.advanced import answer as advanced
from insurellm.baseline import answer as baseline
from insurellm.citations import (
    citation_numbers,
    is_refusal,
    normalize_source_path,
    validate_citations,
)
from insurellm.config import get_settings
from insurellm.evaluation.dataset import TestQuestion, load_tests
from insurellm.evaluation.runner import evaluate_retrieved_documents, judge_answer


class Pipeline(BaseModel):
    """Callable pair used by the benchmark runner."""

    name: str
    fetch_context: Callable
    answer_question: Callable

    model_config = {"arbitrary_types_allowed": True}


class BenchmarkOptions(BaseModel):
    retrieval_cases_per_category: int = Field(default=5, ge=0)
    answer_cases_per_category: int = Field(default=2, ge=0)
    judge_answers: bool = True


def default_pipelines() -> list[Pipeline]:
    return [
        Pipeline(
            name="baseline",
            fetch_context=baseline.fetch_context,
            answer_question=baseline.answer_question,
        ),
        Pipeline(
            name="advanced",
            fetch_context=advanced.fetch_context,
            answer_question=advanced.answer_question,
        ),
    ]


def select_cases(cases: list[TestQuestion], per_category: int) -> list[TestQuestion]:
    """Select the first N cases per category, preserving dataset order."""
    if per_category == 0:
        return []
    selected: list[TestQuestion] = []
    counts: defaultdict[str, int] = defaultdict(int)
    for case in cases:
        if counts[case.category] < per_category:
            selected.append(case)
            counts[case.category] += 1
    return selected


def percentile(values: list[float], percentage: float) -> float:
    """Calculate a linearly interpolated percentile without third-party dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def keyword_coverage(keywords: list[str], text: str) -> float:
    if not keywords:
        return 0.0
    normalized = text.casefold()
    found = sum(keyword.casefold() in normalized for keyword in keywords)
    return found / len(keywords) * 100


def _average(rows: list[dict], field: str) -> float:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return mean(values) if values else 0.0


def summarize_retrieval(rows: list[dict]) -> dict:
    successful = [row for row in rows if row["error"] is None]
    latencies = [row["latency_ms"] for row in successful]
    return {
        "cases": len(rows),
        "successful_cases": len(successful),
        "error_rate_percent": (len(rows) - len(successful)) / len(rows) * 100 if rows else 0,
        "mean_mrr": _average(successful, "mrr"),
        "mean_ndcg": _average(successful, "ndcg"),
        "mean_keyword_coverage_percent": _average(successful, "keyword_coverage_percent"),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
    }


def summarize_answers(rows: list[dict]) -> dict:
    successful = [row for row in rows if row["error"] is None]
    judged = [row for row in successful if row.get("judge_accuracy") is not None]
    latencies = [row["latency_ms"] for row in successful]
    return {
        "cases": len(rows),
        "successful_cases": len(successful),
        "judged_cases": len(judged),
        "error_rate_percent": (len(rows) - len(successful)) / len(rows) * 100 if rows else 0,
        "citation_validity_percent": _average(successful, "citation_valid"),
        "mean_keyword_coverage_percent": _average(successful, "keyword_coverage_percent"),
        "mean_judge_accuracy": _average(judged, "judge_accuracy"),
        "mean_judge_completeness": _average(judged, "judge_completeness"),
        "mean_judge_relevance": _average(judged, "judge_relevance"),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
    }


def run_retrieval_cases(pipeline: Pipeline, cases: list[TestQuestion]) -> list[dict]:
    rows: list[dict] = []
    for index, case in enumerate(cases, start=1):
        started = perf_counter()
        try:
            documents = pipeline.fetch_context(case.question)
            latency_ms = (perf_counter() - started) * 1000
            metrics = evaluate_retrieved_documents(case, documents)
            row = {
                "question": case.question,
                "category": case.category,
                "mrr": metrics.mrr,
                "ndcg": metrics.ndcg,
                "keyword_coverage_percent": metrics.keyword_coverage,
                "retrieved_sources": [
                    normalize_source_path(document.metadata.get("source"))
                    for document in documents
                ],
                "latency_ms": latency_ms,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - one failed case must not abort a benchmark
            row = {
                "question": case.question,
                "category": case.category,
                "latency_ms": (perf_counter() - started) * 1000,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(row)
        print(f"[{pipeline.name}] retrieval {index}/{len(cases)}", flush=True)
    return rows


def run_answer_cases(
    pipeline: Pipeline, cases: list[TestQuestion], *, judge_answers: bool
) -> list[dict]:
    rows: list[dict] = []
    for index, case in enumerate(cases, start=1):
        started = perf_counter()
        try:
            answer, documents = pipeline.answer_question(case.question)
            latency_ms = (perf_counter() - started) * 1000
            citations = citation_numbers(answer)
            validate_citations(answer, len(documents))
            judged = judge_answer(case, answer) if judge_answers else None
            row = {
                "question": case.question,
                "category": case.category,
                "answer": answer,
                "reference_answer": case.reference_answer,
                "keyword_coverage_percent": keyword_coverage(case.keywords, answer),
                "citation_valid": 100.0,
                "citation_count": len(citations),
                "refused": is_refusal(answer),
                "source_count": len(documents),
                "judge_accuracy": judged.accuracy if judged else None,
                "judge_completeness": judged.completeness if judged else None,
                "judge_relevance": judged.relevance if judged else None,
                "judge_feedback": judged.feedback if judged else None,
                "latency_ms": latency_ms,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - one failed case must not abort a benchmark
            row = {
                "question": case.question,
                "category": case.category,
                "latency_ms": (perf_counter() - started) * 1000,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(row)
        print(f"[{pipeline.name}] answer {index}/{len(cases)}", flush=True)
    return rows


def run_benchmark(
    *,
    options: BenchmarkOptions | None = None,
    cases: list[TestQuestion] | None = None,
    pipelines: list[Pipeline] | None = None,
) -> dict[str, Any]:
    """Benchmark configured pipelines and return a JSON-serializable report."""
    options = options or BenchmarkOptions()
    cases = load_tests() if cases is None else cases
    pipelines = default_pipelines() if pipelines is None else pipelines
    retrieval_cases = select_cases(cases, options.retrieval_cases_per_category)
    answer_cases = select_cases(cases, options.answer_cases_per_category)
    settings = get_settings()
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "insurellm_version": __version__,
        "methodology": {
            **options.model_dump(),
            "retrieval_case_count": len(retrieval_cases),
            "answer_case_count": len(answer_cases),
            "retrieval_relevance": "case-insensitive expected-keyword occurrence proxy",
            "latency": "wall-clock milliseconds; answer latency excludes judge latency",
        },
        "models": {
            "baseline_generation": settings.baseline_model,
            "advanced_generation": settings.advanced_answer_model,
            "advanced_routing": settings.advanced_model,
            "judge": settings.evaluation_model if options.judge_answers else None,
            "baseline_embedding": settings.baseline_embedding_model,
            "advanced_embedding": settings.advanced_embedding_model,
        },
        "pipelines": {},
    }
    for pipeline in pipelines:
        retrieval_rows = run_retrieval_cases(pipeline, retrieval_cases)
        answer_rows = run_answer_cases(pipeline, answer_cases, judge_answers=options.judge_answers)
        report["pipelines"][pipeline.name] = {
            "retrieval_summary": summarize_retrieval(retrieval_rows),
            "answer_summary": summarize_answers(answer_rows),
            "retrieval_cases": retrieval_rows,
            "answer_cases": answer_rows,
        }
    return report


def render_markdown(report: dict) -> str:
    """Render the headline comparison as a portfolio-friendly Markdown table."""
    baseline_result = report["pipelines"].get("baseline", {})
    advanced_result = report["pipelines"].get("advanced", {})
    metrics = [
        ("Retrieval MRR", "retrieval_summary", "mean_mrr", ".3f"),
        ("Retrieval nDCG", "retrieval_summary", "mean_ndcg", ".3f"),
        (
            "Retrieval keyword coverage (%)",
            "retrieval_summary",
            "mean_keyword_coverage_percent",
            ".1f",
        ),
        ("Retrieval error rate (%)", "retrieval_summary", "error_rate_percent", ".1f"),
        ("Retrieval p50 latency (ms)", "retrieval_summary", "latency_p50_ms", ".0f"),
        ("Retrieval p95 latency (ms)", "retrieval_summary", "latency_p95_ms", ".0f"),
        ("Citation validity (%)", "answer_summary", "citation_validity_percent", ".1f"),
        (
            "Answer keyword coverage (%)",
            "answer_summary",
            "mean_keyword_coverage_percent",
            ".1f",
        ),
        ("Judge accuracy (1-5)", "answer_summary", "mean_judge_accuracy", ".2f"),
        ("Judge completeness (1-5)", "answer_summary", "mean_judge_completeness", ".2f"),
        ("Judge relevance (1-5)", "answer_summary", "mean_judge_relevance", ".2f"),
        ("Answer error rate (%)", "answer_summary", "error_rate_percent", ".1f"),
        ("Answer p50 latency (ms)", "answer_summary", "latency_p50_ms", ".0f"),
        ("Answer p95 latency (ms)", "answer_summary", "latency_p95_ms", ".0f"),
    ]
    lines = [
        "# InsureLLM baseline vs. advanced benchmark",
        "",
        f"Generated: {report['created_at']}",
        "",
        "| Metric | Baseline | Advanced | Advanced - baseline |",
        "|---|---:|---:|---:|",
    ]
    for label, section, field, number_format in metrics:
        baseline_value = float(baseline_result.get(section, {}).get(field, 0))
        advanced_value = float(advanced_result.get(section, {}).get(field, 0))
        lines.append(
            f"| {label} | {baseline_value:{number_format}} | "
            f"{advanced_value:{number_format}} | "
            f"{advanced_value - baseline_value:+{number_format}} |"
        )
    methodology = report["methodology"]
    lines.extend(
        [
            "",
            "## Methodology",
            "",
            f"- Retrieval cases: {methodology['retrieval_case_count']}",
            f"- Answer cases: {methodology['answer_case_count']}",
            "- Selection: first N cases per category in dataset order (deterministic)",
            f"- LLM judge enabled: {methodology['judge_answers']}",
            f"- Retrieval relevance: {methodology['retrieval_relevance']}",
            f"- Latency scope: {methodology['latency']}",
            "- Quality averages include successful cases only; error rates are reported separately.",
            "",
            "> Keyword relevance is a reproducible proxy, not human document-level relevance judgment.",
            "> Generation and LLM-judge scores can vary between runs; this report is one run, not a statistical confidence interval.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(report: dict, output: Path) -> tuple[Path, Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_suffix(".json")
    markdown_path = output.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-cases-per-category", type=int, default=5)
    parser.add_argument("--answer-cases-per-category", type=int, default=2)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/latest"),
        help="Output path without extension",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    options = BenchmarkOptions(
        retrieval_cases_per_category=args.retrieval_cases_per_category,
        answer_cases_per_category=args.answer_cases_per_category,
        judge_answers=not args.no_judge,
    )
    report = run_benchmark(options=options)
    json_path, markdown_path = write_report(report, args.output)
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
