from types import SimpleNamespace

import pandas as pd
import pytest

import insurellm.ui.chat as chat_ui
import insurellm.ui.evaluator as evaluator_ui
from insurellm.advanced.answer import Result
from insurellm.evaluation.runner import AnswerEval, RetrievalEval


def _source(text="source text", source="company/about.md"):
    return Result(page_content=text, metadata={"source": source})


def test_chat_context_uses_numbered_source_markdown():
    rendered = chat_ui.format_context([_source()])

    assert "#### [1] `company/about.md`" in rendered


def test_chat_ignores_history_without_a_latest_user_message():
    history = [{"role": "assistant", "content": "Hello"}]

    returned_history, context = list(chat_ui.chat(history))[-1]

    assert returned_history == history
    assert "Ask a question" in context


def test_chat_passes_only_prior_turns_to_pipeline(monkeypatch):
    history = [
        {"role": "user", "content": "Who founded InsureLLM?"},
        {"role": "assistant", "content": "Avery Lancaster [1]."},
        {"role": "user", "content": "When?"},
    ]
    observed = {}

    def fake_stream(question, prior):
        observed["question"] = question
        observed["prior"] = prior
        yield "", [_source()]
        yield "In 2015", [_source()]
        yield "In 2015 [1].", [_source()]

    monkeypatch.setattr(chat_ui, "stream_answer_question", fake_stream)

    updates = list(chat_ui.chat(history))
    returned_history, context = updates[-1]

    assert observed == {"question": "When?", "prior": history[:2]}
    assert [update[0][-1]["content"] for update in updates] == [
        "",
        "In 2015",
        "In 2015 [1].",
    ]
    assert returned_history[-1] == {"role": "assistant", "content": "In 2015 [1]."}
    assert "[1]" in context


def test_session_rate_limiter_isolated_by_session_and_resets_after_window():
    now = [100.0]
    limiter = chat_ui.SessionRateLimiter(2, 10, clock=lambda: now[0])

    assert limiter.allow("first")
    assert limiter.allow("first")
    assert not limiter.allow("first")
    assert limiter.allow("second")

    now[0] = 111.0
    assert limiter.allow("first")


def test_chat_rejects_oversized_questions_before_model_calls(monkeypatch):
    settings = SimpleNamespace(chat_max_question_length=5)
    monkeypatch.setattr(chat_ui, "get_settings", lambda: settings)
    monkeypatch.setattr(
        chat_ui,
        "stream_answer_question",
        lambda *args: (_ for _ in () if False),
    )
    history = [{"role": "user", "content": "too long"}]

    returned_history, context = list(chat_ui.chat(history))[-1]

    assert "5 characters or fewer" in returned_history[-1]["content"]
    assert "No context" in context


def test_chat_rate_limits_by_gradio_session(monkeypatch):
    class DenyAll:
        def allow(self, session_id):
            assert session_id == "browser-session"
            return False

    monkeypatch.setattr(chat_ui, "get_rate_limiter", lambda: DenyAll())
    request = SimpleNamespace(session_hash="browser-session")

    returned_history, context = list(
        chat_ui.chat([{"role": "user", "content": "Who founded InsureLLM?"}], request)
    )[-1]

    assert "Too many questions" in returned_history[-1]["content"]
    assert "No context" in context


def test_chat_launch_options_support_containers(monkeypatch):
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7860")
    monkeypatch.setenv("GRADIO_INBROWSER", "false")

    assert chat_ui.launch_options() == {
        "server_name": "0.0.0.0",
        "server_port": 7860,
        "inbrowser": False,
        "auth": None,
        "show_api": False,
    }


def test_chat_launch_options_use_render_port(monkeypatch):
    monkeypatch.delenv("GRADIO_SERVER_PORT", raising=False)
    monkeypatch.setenv("PORT", "10000")

    assert chat_ui.launch_options()["server_port"] == 10000


def test_chat_launch_options_support_optional_authentication(monkeypatch):
    monkeypatch.setenv("GRADIO_AUTH_USERNAME", "portfolio")
    monkeypatch.setenv("GRADIO_AUTH_PASSWORD", "secret")

    assert chat_ui.launch_options()["auth"] == ("portfolio", "secret")


def test_chat_launch_options_require_complete_authentication(monkeypatch):
    monkeypatch.setenv("GRADIO_AUTH_USERNAME", "portfolio")

    with pytest.raises(ValueError, match="must be set together"):
        chat_ui.launch_options()


def test_chat_launch_options_reject_invalid_port(monkeypatch):
    monkeypatch.setenv("GRADIO_SERVER_PORT", "web")

    with pytest.raises(ValueError, match="must be an integer"):
        chat_ui.launch_options()


def test_chat_queue_is_bounded(monkeypatch):
    monkeypatch.setattr(
        chat_ui,
        "get_settings",
        lambda: SimpleNamespace(chat_queue_max_size=20, chat_concurrency_limit=2),
    )

    assert chat_ui.queue_options() == {
        "api_open": False,
        "max_size": 20,
        "default_concurrency_limit": 2,
    }


@pytest.mark.parametrize(
    ("value", "metric", "expected"),
    [
        (0.95, "mrr", "green"),
        (0.80, "mrr", "orange"),
        (0.50, "mrr", "red"),
        (0.95, "ndcg", "green"),
        (95.0, "coverage", "green"),
        (80.0, "coverage", "orange"),
        (60.0, "coverage", "red"),
        (4.8, "accuracy", "green"),
        (4.2, "completeness", "orange"),
        (3.0, "relevance", "red"),
        (1.0, "unknown", "black"),
    ],
)
def test_metric_colors(value, metric, expected):
    assert evaluator_ui.get_color(value, metric) == expected


def test_metric_html_supports_percentage_and_score_formats():
    assert "91.2%" in evaluator_ui.format_metric_html(
        "Coverage", 91.2, "coverage", is_percentage=True
    )
    assert "4.50/5" in evaluator_ui.format_metric_html(
        "Accuracy", 4.5, "accuracy", score_format=True
    )


def test_retrieval_dashboard_aggregates_cases(monkeypatch):
    cases = [
        (
            SimpleNamespace(category="direct_fact"),
            RetrievalEval(
                mrr=1.0,
                ndcg=0.8,
                keywords_found=2,
                total_keywords=2,
                keyword_coverage=100,
            ),
            0.5,
        ),
        (
            SimpleNamespace(category="direct_fact"),
            RetrievalEval(
                mrr=0.5,
                ndcg=0.6,
                keywords_found=1,
                total_keywords=2,
                keyword_coverage=50,
            ),
            1.0,
        ),
    ]
    monkeypatch.setattr(evaluator_ui, "evaluate_all_retrieval", lambda: iter(cases))
    progress_updates = []

    html, frame = evaluator_ui.run_retrieval_evaluation(
        progress=lambda value, desc: progress_updates.append((value, desc))
    )

    assert "0.7500" in html
    assert "75.0%" in html
    assert frame.to_dict("records") == [{"Category": "direct_fact", "Average MRR": 0.75}]
    assert progress_updates[-1][0] == 1.0


def test_answer_dashboard_aggregates_cases(monkeypatch):
    cases = [
        (
            SimpleNamespace(category="direct_fact"),
            AnswerEval(feedback="good", accuracy=5, completeness=4, relevance=5),
            1.0,
        )
    ]
    monkeypatch.setattr(evaluator_ui, "evaluate_all_answers", lambda: iter(cases))

    html, frame = evaluator_ui.run_answer_evaluation(progress=lambda value, desc: None)

    assert "5.00/5" in html
    assert isinstance(frame, pd.DataFrame)
    assert frame.iloc[0]["Average Accuracy"] == 5


@pytest.mark.parametrize(
    ("function_name", "message"),
    [
        ("evaluate_all_retrieval", "No retrieval evaluation cases"),
        ("evaluate_all_answers", "No answer evaluation cases"),
    ],
)
def test_dashboards_reject_empty_datasets(monkeypatch, function_name, message):
    monkeypatch.setattr(evaluator_ui, function_name, lambda: iter(()))
    runner = (
        evaluator_ui.run_retrieval_evaluation
        if function_name == "evaluate_all_retrieval"
        else evaluator_ui.run_answer_evaluation
    )

    with pytest.raises(RuntimeError, match=message):
        runner(progress=lambda value, desc: None)
