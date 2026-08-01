import json

import pytest

from insurellm.evaluation import dataset


def _case():
    return {
        "question": "When was InsureLLM founded?",
        "keywords": ["2015"],
        "reference_answer": "InsureLLM was founded in 2015.",
        "category": "direct_fact",
    }


def test_packaged_dataset_loads_all_cases():
    tests = dataset.load_tests()

    assert len(tests) == 150
    assert {test.category for test in tests} >= {"direct_fact", "spanning", "temporal"}


def test_blank_lines_are_ignored(monkeypatch, tmp_path):
    test_file = tmp_path / "cases.jsonl"
    test_file.write_text(f"\n{json.dumps(_case())}\n\n", encoding="utf-8")
    monkeypatch.setattr(dataset, "TEST_FILE", test_file)

    assert len(dataset.load_tests()) == 1


def test_invalid_json_reports_line_number(monkeypatch, tmp_path):
    test_file = tmp_path / "cases.jsonl"
    test_file.write_text(f"{json.dumps(_case())}\nnot-json\n", encoding="utf-8")
    monkeypatch.setattr(dataset, "TEST_FILE", test_file)

    with pytest.raises(ValueError, match="line 2"):
        dataset.load_tests()


def test_missing_dataset_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "TEST_FILE", tmp_path / "missing.jsonl")

    with pytest.raises(FileNotFoundError, match="Evaluation dataset not found"):
        dataset.load_tests()


def test_empty_dataset_is_rejected(monkeypatch, tmp_path):
    test_file = tmp_path / "cases.jsonl"
    test_file.write_text("\n", encoding="utf-8")
    monkeypatch.setattr(dataset, "TEST_FILE", test_file)

    with pytest.raises(RuntimeError, match="No evaluation cases"):
        dataset.load_tests()
