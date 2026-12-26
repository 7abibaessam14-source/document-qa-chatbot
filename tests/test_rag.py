import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import rag  # noqa: E402
from evaluate_retrieval import evaluate  # noqa: E402


def test_chunks_overlap_and_cover_all_words():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = rag.split_into_chunks(text, "a.txt", size=100, overlap=20)
    assert len(chunks) == 4  # starts at 0, 80, 160, 240
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert chunks[-1].text.split()[-1] == "w299"
    assert all(c.text for c in chunks)


def test_short_text_is_one_chunk_and_empty_text_is_none():
    assert len(rag.split_into_chunks("just a few words", "a.txt")) == 1
    assert rag.split_into_chunks("   \n  ", "a.txt") == []


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        rag.split_into_chunks("a b c", "a.txt", size=10, overlap=10)


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        rag.load_folder(tmp_path)


def test_retriever_finds_the_right_file():
    r = rag.Retriever(rag.load_folder(ROOT / "docs"))
    top = r.search("Which status code is returned for invalid input?", k=1)[0][0]
    assert top.source == "churn_api.md" and "422" in top.text


class FakeClient:
    """Stands in for the Groq client so the tests need no key and no internet."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature):
        self.calls.append(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  It returns 422. [1]  "))])


def test_answer_sends_numbered_passages_and_returns_sources():
    r = rag.Retriever(rag.load_folder(ROOT / "docs"))
    client = FakeClient()
    out = rag.answer("What status code does invalid input return?", r, client, k=2)
    assert out["answer"] == "It returns 422. [1]"
    assert out["sources"][0]["n"] == 1 and out["sources"][0]["file"].endswith(".md")
    system, user = client.calls[0]
    assert "ONLY" in system["content"]
    assert "[1] (" in user["content"] and "Question: What status code" in user["content"]


def test_question_with_no_overlap_does_not_call_the_llm():
    r = rag.Retriever(rag.load_folder(ROOT / "docs"))
    client = FakeClient()
    out = rag.answer("zzzxxx qqqwww", r, client)
    assert out["sources"] == [] and "could not find" in out["answer"]
    assert client.calls == []


def test_retrieval_quality_on_the_hand_written_question_set():
    result = evaluate(ROOT / "docs", k=3)
    assert result["hit@3"] >= 0.8
