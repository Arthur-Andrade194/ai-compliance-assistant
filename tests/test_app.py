"""Run the real Streamlit app on the real PDF, with a fake OpenAI client."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import dora_index
from conftest import FakeOpenAI

APP_PATH = str(dora_index.PROJECT_DIR / "app.py")


@pytest.fixture
def start_app(index_path, monkeypatch):
    def start():
        # A restarted app has an empty in-memory cache.
        st.cache_resource.clear()
        client = FakeOpenAI(answer="Yes [Article 6, PDF page 30].")
        monkeypatch.setattr("openai.OpenAI", lambda api_key: client)
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        app = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not app.exception
        assert not app.error
        return app, client

    yield start
    st.cache_resource.clear()


def test_restarted_app_embeds_only_the_question(start_app, dora_chunks):
    _, first_client = start_app()
    assert len(first_client.embedded_texts) == len(dora_chunks)

    app, second_client = start_app()
    assert second_client.embedded_texts == []

    app.chat_input[0].set_value("What is ICT risk?").run()
    assert not app.error
    assert second_client.embedded_texts == ["What is ICT risk?"]
    assert any(
        "[Article 6, PDF page 30](https://eur-lex.europa.eu/" in markdown.value
        for markdown in app.markdown
    )


def test_app_without_a_key_asks_for_one(index_path):
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert "API key is not configured" in app.warning[0].value
