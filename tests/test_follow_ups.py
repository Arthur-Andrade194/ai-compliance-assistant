"""Follow-up questions keep their context. OpenAI is faked, so no cost."""

import re
import zlib
from types import SimpleNamespace

import openai
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import search_index
import usage_limits
from conversation import recent_history
from regulations import BY_KEY


class ScriptedOpenAI:
    """Embeds text as a bag of words and replies with scripted answers."""

    def __init__(self):
        self.embedding_inputs = []
        self.response_inputs = []
        self.pick_inputs = []
        self.answers = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.responses = SimpleNamespace(create=self._respond)

    def _embed(self, model, input):
        self.embedding_inputs.append(input)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=self._vector(text)) for text in input]
        )

    @staticmethod
    def _vector(text):
        vector = [0.0] * 512
        for word in re.findall(r"[a-z]{4,}", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1.0
        return vector

    def _respond(self, input, **kwargs):
        if "text" in kwargs:  # the search step, which fails here
            self.pick_inputs.append(input)
            raise RuntimeError("no choice")
        self.response_inputs.append(input)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(output_text=answer, status="completed")


@pytest.fixture
def fake_openai(monkeypatch, index_dir):
    fake = ScriptedOpenAI()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", lambda api_key: fake)
    monkeypatch.setattr(usage_limits.daily_counter, "_count", 0)
    st.cache_resource.clear()
    yield fake
    st.cache_resource.clear()


@pytest.fixture
def chat(fake_openai):
    """The running app, driven like a browser."""
    page = AppTest.from_file(str(search_index.PROJECT_DIR / "app.py"), default_timeout=60).run()
    assert not page.exception and not page.error
    page.pills[0].set_value(["dora"]).run()
    fake_openai.embedding_inputs.clear()  # drop the indexing calls
    return page


def test_history_is_bounded():
    messages = []
    for number in range(10):
        messages.append({"role": "user", "content": f"Q{number} " + "q" * 5000})
        messages.append({"role": "assistant", "content": f"A{number} " + "a" * 5000})

    history = recent_history(messages)

    assert [message["content"][:2] for message in history] == [
        "Q7", "A7", "Q8", "A8", "Q9", "A9",
    ]
    assert {len(m["content"]) for m in history if m["role"] == "user"} == {500}
    assert {len(m["content"]) for m in history if m["role"] == "assistant"} == {1500}


def test_first_question_sends_no_history(fake_openai, chat):
    fake_openai.answers = ["Answer."]
    chat.chat_input[0].set_value("Who reports major incidents?").run()

    assert fake_openai.embedding_inputs == [["Who reports major incidents?"]]
    [sent] = fake_openai.response_inputs
    assert [message["role"] for message in sent] == ["user"]
    assert sent[0]["content"].count("[Source ") == 4


def test_follow_up_uses_history_for_retrieval_and_answer(fake_openai, chat):
    first = "Requirements for testers for the carrying out of TLPT?"
    follow_up = "What about small firms?"
    first_answer = "Testers must qualify [DORA Article 27(1)]."
    fake_openai.answers = [first_answer, "Second answer."]

    chat.chat_input[0].set_value(first).run()
    chat.chat_input[0].set_value(follow_up).run()
    assert not chat.exception and not chat.error

    assert fake_openai.embedding_inputs[1] == [f"{first}\n{follow_up}", follow_up]

    # Choosing the provisions also needs to know what the follow-up refers to.
    assert [message["content"] for message in fake_openai.pick_inputs[-1]] == [
        first, first_answer, follow_up,
    ]

    sent = fake_openai.response_inputs[1]
    # The stored answer is sent without the long link addresses.
    assert sent[:2] == [
        {"role": "user", "content": first},
        {"role": "assistant", "content": first_answer},
    ]
    prompt = sent[2]["content"]
    assert f"User question: {follow_up}" in prompt
    # Article 27 is about testers, which only the first question mentions.
    assert "| DORA Article 27 (" in prompt
    sources = re.findall(r"\[Source \d+ .*?\]\n.{80}", prompt, re.S)
    assert 3 <= len(sources) == len(set(sources)) <= 6

    # The first answer is still shown with its link after the rerun.
    shown = [markdown.value for markdown in chat.markdown]
    assert (
        f"Testers must qualify [DORA Article 27(1)]({BY_KEY['en']['dora'].articles_url}#art_27)." in shown
    )


def test_failed_question_is_left_out_of_history(fake_openai, chat):
    fake_openai.answers = [RuntimeError("down"), "Answer."]
    chat.chat_input[0].set_value("First question?").run()
    assert "down" in chat.error[0].value

    chat.chat_input[0].set_value("Second question?").run()
    assert [message["role"] for message in fake_openai.response_inputs[1]] == ["user"]
    assert fake_openai.embedding_inputs[1] == ["Second question?"]
