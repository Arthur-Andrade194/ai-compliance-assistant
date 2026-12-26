"""Run the real Streamlit app on the real texts, with a fake OpenAI client."""

import re

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import search_index
import usage_limits
from conftest import FakeOpenAI
from regulations import BY_KEY

APP_PATH = str(search_index.PROJECT_DIR / "app.py")


@pytest.fixture
def start_app(index_dir, monkeypatch):
    def start():
        # A restarted app has an empty in-memory cache.
        st.cache_resource.clear()
        client = FakeOpenAI(answer="Yes [GDPR Article 33(1)].")
        monkeypatch.setattr("openai.OpenAI", lambda api_key: client)
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setattr(usage_limits.daily_counter, "_count", 0)
        app = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not app.exception
        assert not app.error
        return app, client

    yield start
    st.cache_resource.clear()


def source_labels(client):
    """Return the regulation of each legal text in the last prompt."""
    prompt = client.requests[-1]["input"][-1]["content"]
    return re.findall(r"\[Source \d+ \| (DORA|GDPR|NIS2|AI Act) ", prompt)


def test_restarted_app_embeds_only_the_question(start_app, all_chunks):
    _, first_client = start_app()
    assert len(first_client.embedded_texts) == sum(map(len, all_chunks["en"].values()))

    app, second_client = start_app()
    assert second_client.embedded_texts == []

    app.chat_input[0].set_value("Who must be notified?").run()
    assert not app.error
    assert second_client.embedded_texts == ["Who must be notified?"]
    assert any(
        "[GDPR Article 33(1)](https://eur-lex.europa.eu/" in markdown.value
        for markdown in app.markdown
    )


def test_all_regulations_are_searched_by_default(start_app):
    app, client = start_app()
    app.chat_input[0].set_value("Who must be notified?").run()
    assert source_labels(client) == (
        ["DORA"] * 3 + ["GDPR"] * 3 + ["NIS2"] * 3 + ["AI Act"] * 3
    )


def test_deselected_regulations_are_not_searched(start_app):
    app, client = start_app()

    app.pills[0].set_value(["nis2"]).run()
    app.chat_input[0].set_value("Who must be notified?").run()
    assert source_labels(client) == ["NIS2"] * 4
    assert "applies through each Member State's national law" in (
        client.requests[-1]["input"][-1]["content"]
    )

    app.pills[0].set_value(["gdpr", "ai_act"]).run()
    app.chat_input[0].set_value("And who else?").run()
    assert not app.exception and not app.error
    assert set(source_labels(client)) == {"GDPR", "AI Act"}
    # Each answer keeps showing what was searched for it.
    assert [c.value for c in app.caption if c.value.startswith("Searched")] == [
        "Searched: NIS2",
        "Searched: GDPR, AI Act",
    ]


def test_model_is_told_not_to_mention_excerpts(start_app):
    app, client = start_app()
    app.chat_input[0].set_value("My spreadsheet was leaked").run()
    request = client.requests[-1]
    assert "Never mention excerpts" in request["instructions"]
    # The model repeats the words of its prompt, so the prompt avoids this one.
    assert "excerpt" not in request["input"][-1]["content"].lower()


def test_model_knows_the_date(start_app):
    app, client = start_app()
    app.chat_input[0].set_value("Does the AI Act apply already?").run()
    assert re.match(r"Today's date: 20\d\d-\d\d-\d\d\n", client.requests[-1]["input"][-1]["content"])


def test_nothing_selected_disables_the_question_box(start_app):
    app, client = start_app()
    app.pills[0].set_value([]).run()
    assert not app.exception
    assert app.chat_input[0].disabled
    assert len(app.button) == 0


def test_example_question_can_be_clicked(start_app):
    app, client = start_app()
    app.pills[0].set_value(["gdpr"]).run()
    [button] = app.button
    button.click().run()
    assert not app.exception and not app.error
    assert client.embedded_texts[-1] == BY_KEY["en"]["gdpr"].example_question
    assert [message["role"] for message in app.session_state.messages] == [
        "user",
        "assistant",
    ]


def test_app_without_a_key_asks_for_one(index_dir):
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert "API key is not configured" in app.warning[0].value
