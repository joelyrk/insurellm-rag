import pytest

import insurellm.advanced.answer as advanced

pytestmark = pytest.mark.integration


def test_advanced_answer_orchestrates_conversational_dual_retrieval(monkeypatch):
    direct = advanced.Result(
        page_content="Maxine Thompson won the IIOTY award.",
        metadata={"source": "employees/maxine.md"},
    )
    rewritten = advanced.Result(
        page_content="The award was received in 2023.",
        metadata={"source": "company/awards.md"},
    )
    observed = {"queries": [], "answers": []}

    def fake_rewrite(question, history=None):
        observed["rewrite_history"] = history
        return "Maxine Thompson IIOTY award year"

    def fake_retrieve(question):
        observed["queries"].append(question)
        return [rewritten] if question == "Maxine Thompson IIOTY award year" else [direct]

    def fake_rerank(question, chunks):
        observed["rerank_question"] = question
        return chunks

    responses = iter(
        [
            "Maxine won the IIOTY award in 2023.",
            "Maxine won the IIOTY award in 2023 [1] [2].",
        ]
    )

    def fake_generate(messages):
        observed["answers"].append(messages.copy())
        return next(responses)

    monkeypatch.setattr(advanced, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(advanced, "fetch_context_unranked", fake_retrieve)
    monkeypatch.setattr(advanced, "rerank", fake_rerank)
    monkeypatch.setattr(advanced, "_generate_answer", fake_generate)

    history = [
        {"role": "user", "content": "Tell me about Maxine Thompson."},
        {"role": "assistant", "content": "She is an employee [8]."},
    ]
    answer, sources = advanced.answer_question("When did she win the award?", history)

    assert answer.endswith("[1] [2].")
    assert sources == [direct, rewritten]
    assert "Maxine Thompson" in observed["queries"][0]
    assert observed["queries"][1] == "Maxine Thompson IIOTY award year"
    assert "[8]" not in observed["rerank_question"]
    assert observed["rewrite_history"][-1]["content"] == "She is an employee ."
    assert "[1] Source: employees/maxine.md" in observed["answers"][0][0]["content"]
    assert "citation error" in observed["answers"][1][-1]["content"]
