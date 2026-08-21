from pathlib import Path

import pytest

from insurellm.config import contextualize_question, get_settings, recent_history


def test_settings_use_packaged_knowledge_base_and_configurable_runtime_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("INSURELLM_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.knowledge_base_path.is_dir()
    assert settings.baseline_db_path == tmp_path / "vector_db"
    assert settings.advanced_db_path == tmp_path / "preprocessed_db"


def test_answer_and_judge_models_are_configured_independently(monkeypatch):
    monkeypatch.setenv("BASELINE_MODEL", "baseline-answer")
    monkeypatch.setenv("ADVANCED_MODEL", "advanced-routing")
    monkeypatch.setenv("ADVANCED_ANSWER_MODEL", "advanced-answer")
    monkeypatch.setenv("EVALUATION_MODEL", "judge")
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.baseline_model == "baseline-answer"
    assert settings.advanced_model == "advanced-routing"
    assert settings.advanced_answer_model == "advanced-answer"
    assert settings.evaluation_model == "judge"


def test_public_chat_limits_are_configurable(monkeypatch):
    monkeypatch.setenv("CHAT_MAX_QUESTION_LENGTH", "240")
    monkeypatch.setenv("CHAT_RATE_LIMIT_REQUESTS", "4")
    monkeypatch.setenv("CHAT_RATE_LIMIT_WINDOW_SECONDS", "30")
    monkeypatch.setenv("CHAT_CONCURRENCY_LIMIT", "1")
    monkeypatch.setenv("CHAT_QUEUE_MAX_SIZE", "12")
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.chat_max_question_length == 240
    assert settings.chat_rate_limit_requests == 4
    assert settings.chat_rate_limit_window_seconds == 30
    assert settings.chat_concurrency_limit == 1
    assert settings.chat_queue_max_size == 12


def test_invalid_integer_setting_has_clear_error(monkeypatch):
    monkeypatch.setenv("BASELINE_RETRIEVAL_K", "many")
    get_settings.cache_clear()

    with pytest.raises(ValueError, match="BASELINE_RETRIEVAL_K must be an integer"):
        get_settings()


def test_chunk_overlap_must_be_smaller_than_chunk_size(monkeypatch):
    monkeypatch.setenv("BASELINE_CHUNK_SIZE", "100")
    monkeypatch.setenv("BASELINE_CHUNK_OVERLAP", "100")
    get_settings.cache_clear()

    with pytest.raises(ValueError, match="must be smaller"):
        get_settings()


def test_recent_history_filters_bounds_and_removes_stale_citations(monkeypatch):
    monkeypatch.setenv("HISTORY_MESSAGES_FOR_RETRIEVAL", "2")
    get_settings.cache_clear()
    history = [
        {"role": "user", "content": "Old message"},
        {"role": "tool", "content": "Hidden tool output"},
        {"role": "assistant", "content": "  Maxine is CTO [4].  "},
        {"role": "user", "content": "  What award did she win?  "},
    ]

    assert recent_history(history) == [
        {"role": "assistant", "content": "Maxine is CTO ."},
        {"role": "user", "content": "What award did she win?"},
    ]


def test_contextualize_question_includes_recent_conversation():
    result = contextualize_question(
        "What did she win?",
        [{"role": "user", "content": "Tell me about Maxine Thompson."}],
    )

    assert "Maxine Thompson" in result
    assert result.endswith("Current question: What did she win?")


def test_contextualize_question_rejects_blank_question():
    with pytest.raises(ValueError, match="cannot be empty"):
        contextualize_question("   ")


def test_default_runtime_path_is_based_on_working_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("INSURELLM_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()

    assert get_settings().baseline_db_path == Path(tmp_path) / ".insurellm" / "vector_db"
